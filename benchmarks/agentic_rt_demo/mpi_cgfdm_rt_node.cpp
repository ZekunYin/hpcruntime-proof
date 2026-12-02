// =============================================================================
// mpi_cgfdm_rt_node.cpp
// 面向 Agentic DAG 闭环验证的多进程 MPI + OpenMP 曲网格波场与模态滤波求解节点
// 完整集成验证：
//   1. 4 函数轻量 SDK (hpc_rt_init / register_knob / step / finalize)
//   2. PMPI 透明拦截：分离纯计算耗时、跨进程 MPI_FLOAT Halo 2N+4B 半精度自描述压缩、Barrier 松弛度 Slack
//   3. 真实负载不均：边界进程 (PML 吸收层) 负载重于内部纯波场进程，触发 Slack-Aware 非对称切档
//   4. L1 算子快环：hpc_rt_adaptive_gemm 同时覆盖小矩阵原生直通 (24x24) 与大矩阵动态分片重建 (96x96)
//      及写回前 NaN 异常拦截当步 Gear 0 原地重算保护
// =============================================================================

#include "hpc_rt.h"
#include "mp_types.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#if defined(HPC_RT_USE_MPI)
  #include <mpi.h>
#endif

#if defined(_OPENMP)
  #include <omp.h>
#endif

namespace {

void parse_decomp(const char* s, int& px, int& py, int& pz) {
  if (std::sscanf(s, "%dx%dx%d", &px, &py, &pz) != 3) {
    px = 1; py = 1; pz = 1;
  }
}

// 三维曲网格 9 度量张量波场推进 + 边界 PML 多分量记忆场耗散
//   - base_tier == 0: 9 个度量张量以 FP64 读取求值（高访存带宽压力）
//   - base_tier >= 1: 9 个只读度量张量以紧凑 BF16 存储读取 + FP32 累加写回（主波场 u 始终固定 double）
//   - aux_gear (Runtime 动态旋钮): 控制重负载 PML 边界记忆场精度 (0=FP64 多分量精确记忆, 1=BF16 快速记忆, 2=退化慢档用于测试回滚)
void step_curvilinear_wave(int lnx, int lny, int lnz,
                           const std::vector<double>& metrics9_fp64,
                           const std::vector<mp::bf16_t>& metrics9_bf16,
                           std::vector<double>& u_curr,
                           std::vector<double>& u_next,
                           std::vector<double>& pml_mem_fp64,
                           std::vector<mp::bf16_t>& pml_mem_bf16,
                           bool is_pml_boundary,
                           int base_tier,
                           int aux_gear,
                           double dt_cfl) {
  const size_t stride_y = static_cast<size_t>(lnz);
  const size_t stride_x = static_cast<size_t>(lny) * lnz;

  const int repeat_stencil = (aux_gear == 2) ? 3 : 1;  // Gear 2 模拟失配分块导致的缓存抖动劣化档
  for (int rep = 0; rep < repeat_stencil; ++rep) {
    if (base_tier >= 1 && aux_gear != 2) {
#pragma omp parallel for schedule(static)
      for (int i = 1; i < lnx - 1; ++i) {
        for (int j = 1; j < lny - 1; ++j) {
          for (int k = 1; k < lnz - 1; ++k) {
            size_t id = i * stride_x + j * stride_y + k;
            size_t m9 = id * 9;
            float m_xx = static_cast<float>(metrics9_bf16[m9 + 0]);
            float m_yy = static_cast<float>(metrics9_bf16[m9 + 4]);
            float m_zz = static_cast<float>(metrics9_bf16[m9 + 8]);
            float m_xy = static_cast<float>(metrics9_bf16[m9 + 1]);
            float m_xz = static_cast<float>(metrics9_bf16[m9 + 2]);
            float m_yz = static_cast<float>(metrics9_bf16[m9 + 5]);

            float dx2 = static_cast<float>(u_curr[id + stride_x] - 2.0 * u_curr[id] + u_curr[id - stride_x]);
            float dy2 = static_cast<float>(u_curr[id + stride_y] - 2.0 * u_curr[id] + u_curr[id - stride_y]);
            float dz2 = static_cast<float>(u_curr[id + 1]        - 2.0 * u_curr[id] + u_curr[id - 1]);
            float rhs = m_xx * dx2 + m_yy * dy2 + m_zz * dz2 +
                        0.05f * (m_xy * dx2 + m_xz * dz2 + m_yz * dy2);
            u_next[id] = u_curr[id] + static_cast<double>(dt_cfl) * static_cast<double>(rhs);
          }
        }
      }
    } else {
#pragma omp parallel for schedule(static)
      for (int i = 1; i < lnx - 1; ++i) {
        for (int j = 1; j < lny - 1; ++j) {
          for (int k = 1; k < lnz - 1; ++k) {
            size_t id = i * stride_x + j * stride_y + k;
            size_t m9 = id * 9;
            double m_xx = metrics9_fp64[m9 + 0];
            double m_yy = metrics9_fp64[m9 + 4];
            double m_zz = metrics9_fp64[m9 + 8];
            double m_xy = metrics9_fp64[m9 + 1];
            double m_xz = metrics9_fp64[m9 + 2];
            double m_yz = metrics9_fp64[m9 + 5];

            double dx2 = u_curr[id + stride_x] - 2.0 * u_curr[id] + u_curr[id - stride_x];
            double dy2 = u_curr[id + stride_y] - 2.0 * u_curr[id] + u_curr[id - stride_y];
            double dz2 = u_curr[id + 1]        - 2.0 * u_curr[id] + u_curr[id - 1];
            double rhs = m_xx * dx2 + m_yy * dy2 + m_zz * dz2 +
                         0.05 * (m_xy * dx2 + m_xz * dz2 + m_yz * dy2);
            u_next[id] = u_curr[id] + dt_cfl * rhs;
          }
        }
      }
    }
  }

  // 边界进程承担 6 分量复频移 PML 卷积记忆场更新（制造真实的边界慢进程负载不均）
  if (is_pml_boundary) {
    if (aux_gear == 1) {
      // BF16 紧凑 6 分量 PML 记忆场（访存量降至 1/4，数值阻尼一致）
#pragma omp parallel for schedule(static)
      for (int i = 1; i < lnx - 1; ++i) {
        for (int j = 1; j < lny - 1; ++j) {
          for (int k = 1; k < lnz - 1; ++k) {
            size_t id = i * stride_x + j * stride_y + k;
            size_t p6 = id * 6;
            float u_val = static_cast<float>(u_next[id]);
            float acc_damp = 0.0f;
            for (int c = 0; c < 6; ++c) {
              float prev_m = static_cast<float>(pml_mem_bf16[p6 + c]);
              float upd_m  = 0.94f * prev_m + 0.06f * u_val;
              pml_mem_bf16[p6 + c] = mp::bf16_t(upd_m);
              acc_damp += upd_m;
            }
            u_next[id] -= 0.0002 * static_cast<double>(acc_damp);
          }
        }
      }
    } else {
      const int extra_pml = (aux_gear == 2) ? 2 : 1;
      for (int er = 0; er < extra_pml; ++er) {
#pragma omp parallel for schedule(static)
        for (int i = 1; i < lnx - 1; ++i) {
          for (int j = 1; j < lny - 1; ++j) {
            for (int k = 1; k < lnz - 1; ++k) {
              size_t id = i * stride_x + j * stride_y + k;
              size_t p6 = id * 6;
              double u_val = u_next[id];
              double acc_damp = 0.0;
              for (int c = 0; c < 6; ++c) {
                double upd_m = 0.94 * pml_mem_fp64[p6 + c] + 0.06 * u_val;
                if (er == 0) pml_mem_fp64[p6 + c] = upd_m;
                acc_damp += upd_m;
              }
              if (er == 0) u_next[id] -= 0.0002 * acc_damp;
            }
          }
        }
      }
    }
  }
}

struct PmlSyncCtx {
  std::vector<double>*     fp64_buf = nullptr;
  std::vector<mp::bf16_t>* bf16_buf = nullptr;
  int                      active_gear = 0;
};

PmlSyncCtx g_pml_sync;

// 注册给 hpc_rt_register_knob 的切档边界回调：仅在切档发生的那一步同步一次辅助场表示，保持物理连续性
void on_aux_gear_change(int new_gear) {
  if (g_pml_sync.fp64_buf == nullptr || g_pml_sync.bf16_buf == nullptr) return;
  auto& d_vec = *g_pml_sync.fp64_buf;
  auto& b_vec = *g_pml_sync.bf16_buf;
  if (d_vec.size() != b_vec.size()) return;

  if (g_pml_sync.active_gear == 1 && new_gear != 1) {
    for (size_t i = 0; i < d_vec.size(); ++i) {
      d_vec[i] = static_cast<double>(static_cast<float>(b_vec[i]));
    }
  } else if (g_pml_sync.active_gear != 1 && new_gear == 1) {
    for (size_t i = 0; i < b_vec.size(); ++i) {
      b_vec[i] = mp::bf16_t(static_cast<float>(d_vec[i]));
    }
  }
  g_pml_sync.active_gear = new_gear;
}

}  // namespace

int main(int argc, char** argv) {
#if defined(HPC_RT_USE_MPI)
  MPI_Init(&argc, &argv);
  int rank = 0, world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
#else
  int rank = 0, world_size = 1;
#endif

  int nx = 96, ny = 96, nz = 48;
  int nt = 48;
  int px = world_size, py = 1, pz = 1;
  int base_tier = 0;          // 0=FP64 exact, 1=Mixed BF16 valid, 2=Over-aggressive drift
  double scale_cs = 1.0;
  bool test_nan_guard = false;
  bool skip_gold_recompute = false;
  std::string out_dtype = "fp64";
  std::string result_json;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--nx") == 0 && i + 1 < argc) nx = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--ny") == 0 && i + 1 < argc) ny = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--nz") == 0 && i + 1 < argc) nz = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--nt") == 0 && i + 1 < argc) nt = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--tier") == 0 && i + 1 < argc) base_tier = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--decomp") == 0 && i + 1 < argc) parse_decomp(argv[++i], px, py, pz);
    else if (std::strcmp(argv[i], "--scale-cs") == 0 && i + 1 < argc) scale_cs = std::atof(argv[++i]);
    else if (std::strcmp(argv[i], "--out-dtype") == 0 && i + 1 < argc) out_dtype = argv[++i];
    else if (std::strcmp(argv[i], "--result-json") == 0 && i + 1 < argc) result_json = argv[++i];
    else if (std::strcmp(argv[i], "--test-nan-guard") == 0) test_nan_guard = true;
    else if (std::strcmp(argv[i], "--fast-probe-verify") == 0) skip_gold_recompute = true;
  }
  if (result_json.empty()) {
    const char* env_rj = std::getenv("HPC_RT_RESULT_JSON");
    if (env_rj) result_json = env_rj;
  }
  if (px * py * pz != world_size) {
    px = world_size; py = 1; pz = 1;
  }

  // [SDK 第 1 步] 初始化连接 /dev/shm 控制槽
  hpc_rt_init();

  const int rx = rank / (py * pz);
  const int ry = (rank / pz) % py;
  const bool is_boundary = (world_size > 1) ? ((rx == 0 || rx == px - 1) && (ry == 0)) : true;
  hpc_rt_mark_boundary_rank(is_boundary ? 1 : 0);

  const int lnx = std::max(8, nx / px + 2);
  const int lny = std::max(8, ny / py + 2);
  const int lnz = std::max(8, nz / pz + 2);
  const size_t local_n3 = static_cast<size_t>(lnx) * lny * lnz;

  std::vector<double> metrics9_fp64(local_n3 * 9, 0.0);
  std::vector<mp::bf16_t> metrics9_bf16(local_n3 * 9);
  std::vector<double> u_init(local_n3, 0.0);
  std::vector<double> u_curr(local_n3, 0.0);
  std::vector<double> u_next(local_n3, 0.0);
  std::vector<double> pml_mem_fp64(local_n3 * 6, 0.0);
  std::vector<mp::bf16_t> pml_mem_bf16(local_n3 * 6, mp::bf16_t(0.0f));

  // [SDK 第 2 步] 注册业务可调旋钮 stencil_aux_gear 与切档状态同步回调
  int aux_gear = 0;
  g_pml_sync.fp64_buf    = &pml_mem_fp64;
  g_pml_sync.bf16_buf    = &pml_mem_bf16;
  g_pml_sync.active_gear = aux_gear;
  hpc_rt_register_knob("stencil_aux_gear", HPC_KNOB_PRECISION, 0, 2,
                       aux_gear, &aux_gear, on_aux_gear_change);

  for (size_t id = 0; id < local_n3; ++id) {
    double base_m = 0.85 + 0.12 * std::sin(0.01 * static_cast<double>(id + rank * 97));
    for (int c = 0; c < 9; ++c) {
      double mv = (c == 0 || c == 4 || c == 8) ? base_m : (0.15 * base_m);
      metrics9_fp64[id * 9 + c] = mv;
      metrics9_bf16[id * 9 + c] = mp::bf16_t(static_cast<float>(mv));
    }
    double u0 = std::exp(-0.002 * static_cast<double>((id % 251))) * (1.0 + 0.05 * rank);
    u_init[id] = u0;
    u_curr[id] = u0;
  }

  // Halo 缓冲区大小与三维分解截面严格成正比（体现 2x2x1 vs 4x1x1 的真实通信差异）
  const int halo_floats = std::max(
      64, ((px > 1 ? lny * lnz : 0) + (py > 1 ? lnx * lnz : 0) + (pz > 1 ? lnx * lny : 0)) * 8);
  std::vector<float> send_halo(static_cast<size_t>(halo_floats), 0.25f);
  std::vector<float> recv_halo(static_cast<size_t>(halo_floats), 0.0f);

  // 模态滤波矩阵：24x24 小矩阵（验证快环直通防倒挂）与 96x96 中大矩阵（验证 Ozaki 动态减分片）
  const int small_m = 24, big_m = 96;
  std::vector<double> sm_A(small_m * small_m, 0.1), sm_B(small_m * small_m, 0.2), sm_C(small_m * small_m, 0.0);
  std::vector<double> bg_A(big_m * big_m), bg_B(big_m * big_m), bg_C(big_m * big_m, 0.0);
  for (int i = 0; i < big_m * big_m; ++i) {
    bg_A[static_cast<size_t>(i)] = 1.0 + 0.5 * std::sin(0.07 * i);
    bg_B[static_cast<size_t>(i)] = 1.0 + 0.5 * std::cos(0.05 * i);
  }

  // 轻量 64 点一维探针参考线（零计时污染，用于在运行期向 Runtime 提供在线漂移估计）
  const size_t probe_stride = std::max<size_t>(1, local_n3 / 64);
  double init_energy_probe = 0.0;
  for (size_t id = 0; id < local_n3; id += probe_stride) {
    init_energy_probe += u_init[id] * u_init[id];
  }

  const double dt_cfl = 0.035;
  int gear_switches_observed = 0;
  int prev_gear = aux_gear;
  int nan_guard_recomputes = 0;
  double online_drift_est = 0.0;

  // ==================== 正式受护航主计算计时区间 ====================
  auto t_loop_start = std::chrono::steady_clock::now();

  for (int it = 0; it < nt; ++it) {
    const int is_io_step = (it == 26) ? 1 : 0;

    // [SDK 第 3 步] 时间步边界心跳上报
    hpc_rt_step(static_cast<uint64_t>(it), online_drift_est, is_io_step);
    if (aux_gear != prev_gear) {
      ++gear_switches_observed;
      prev_gear = aux_gear;
    }

#if defined(HPC_RT_USE_MPI)
    if (world_size > 1) {
      int left  = (rank + world_size - 1) % world_size;
      int right = (rank + 1) % world_size;
      send_halo[0] = static_cast<float>(u_curr[local_n3 / 2]);
      for (int rep = 0; rep < 6; ++rep) {
        MPI_Sendrecv(send_halo.data(), halo_floats, MPI_FLOAT, right, 100 + rep,
                     recv_halo.data(), halo_floats, MPI_FLOAT, left,  100 + rep,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      }
    }
#endif

    step_curvilinear_wave(lnx, lny, lnz, metrics9_fp64, metrics9_bf16,
                          u_curr, u_next, pml_mem_fp64, pml_mem_bf16,
                          is_boundary, base_tier, aux_gear, dt_cfl);

    if (base_tier == 2) {
      // 模拟过度激进 FP16 变体在强介质对比下累积振幅漂移（供验证 Agent RETRY_ESCALATE 捕获）
      for (size_t id = 0; id < local_n3; id += 8) {
        u_next[id] *= 1.0035;
      }
      online_drift_est = 0.0012 * (it + 1);
    } else {
      online_drift_est = (base_tier == 1 || aux_gear == 1) ? 3.5e-4 : 0.0;
    }

    std::swap(u_curr, u_next);

    if (it % 4 == 0) {
      hpc_rt_adaptive_gemm(small_m, small_m, small_m, 1.0,
                           sm_A.data(), small_m, sm_B.data(), small_m,
                           0.0, sm_C.data(), small_m, 1e-3);
      if (test_nan_guard && it == 8) {
        std::vector<double> nan_A = bg_A;
        nan_A[0] = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> protect_C(big_m * big_m, 3.14159);
        int rc = hpc_rt_adaptive_gemm(big_m, big_m, big_m, 1.0,
                                      nan_A.data(), big_m, bg_B.data(), big_m,
                                      0.0, protect_C.data(), big_m, 1e-4);
        if (rc == -1) ++nan_guard_recomputes;
      } else {
        hpc_rt_adaptive_gemm(big_m, big_m, big_m, 1.0,
                             bg_A.data(), big_m, bg_B.data(), big_m,
                             0.0, bg_C.data(), big_m, 1e-4);
      }
    }

    // 模拟周期性快照写盘步（检验五状态机过滤 HAS_IO_STEP 噪声）
    if (is_io_step) {
      std::string stage_out = std::getenv("HPC_RT_STAGE_OUT") ? std::getenv("HPC_RT_STAGE_OUT") : "";
      if (rank == 0 && !stage_out.empty()) {
        std::ofstream ofs(stage_out, std::ios::out | std::ios::trunc);
        ofs << "{\"snapshot_step\":" << it << ",\"dtype\":\"" << out_dtype
            << "\",\"scale_cs\":" << scale_cs << "}\n";
      }
      auto io_t0 = std::chrono::steady_clock::now();
      while (std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - io_t0).count() < 10.0) {}
    }

#if defined(HPC_RT_USE_MPI)
    if (world_size > 1) {
      MPI_Barrier(MPI_COMM_WORLD);
    }
#endif
  }

  double loop_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t_loop_start).count();

  // [SDK 第 4 步] 结束并刷出最终遥测统计（计时结束）
  hpc_rt_finalize();

  // ==================== 计时外精确黄金 FP64 对照核验 ====================
  // 当 base_tier == 0 且未发生低精度切换时误差严格为 0，无需重复跑第二遍全网格 FP64；
  // 其余情况跑完全同初边值条件（含相同 is_boundary PML 阻尼）的 FP64 基准解计算严格相对 L2 误差
  double exact_rel_err = 0.0;
  double global_pgv = 0.0;
  if (base_tier == 0 && aux_gear == 0 && gear_switches_observed == 0 && skip_gold_recompute) {
    for (size_t id = 0; id < local_n3; ++id) {
      global_pgv = std::max(global_pgv, std::fabs(u_curr[id]));
    }
#if defined(HPC_RT_USE_MPI)
    if (world_size > 1) {
      double lpgv = global_pgv;
      PMPI_Allreduce(&lpgv, &global_pgv, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }
#endif
  } else {
    std::vector<double> u_gold = u_init;
    std::vector<double> u_gold_next(local_n3, 0.0);
    std::vector<double> pml_gold(local_n3 * 6, 0.0);
    std::vector<mp::bf16_t> dummy_bf16;
    for (int it = 0; it < nt; ++it) {
      step_curvilinear_wave(lnx, lny, lnz, metrics9_fp64, metrics9_bf16,
                            u_gold, u_gold_next, pml_gold, dummy_bf16,
                            is_boundary, 0, 0, dt_cfl);
      std::swap(u_gold, u_gold_next);
    }

    double diff_sq = 0.0, ref_sq = 0.0, local_pgv = 0.0;
    for (size_t id = 0; id < local_n3; ++id) {
      double d = u_curr[id] - u_gold[id];
      diff_sq += d * d;
      ref_sq  += u_gold[id] * u_gold[id];
      local_pgv = std::max(local_pgv, std::fabs(u_curr[id]));
    }
    double global_diff_sq = diff_sq, global_ref_sq = ref_sq;
    global_pgv = local_pgv;

#if defined(HPC_RT_USE_MPI)
    if (world_size > 1) {
      PMPI_Allreduce(&diff_sq, &global_diff_sq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      PMPI_Allreduce(&ref_sq,  &global_ref_sq,  1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      PMPI_Allreduce(&local_pgv, &global_pgv, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }
#endif
    exact_rel_err = std::sqrt(global_diff_sq / std::max(1e-30, global_ref_sq));
  }
  (void)init_energy_probe;

  if (rank == 0 && !result_json.empty()) {
    std::ofstream rjf(result_json, std::ios::out | std::ios::trunc);
    rjf << "{\n"
        << "  \"ranks\": " << world_size << ",\n"
        << "  \"decomp\": \"" << px << "x" << py << "x" << pz << "\",\n"
        << "  \"base_tier\": " << base_tier << ",\n"
        << "  \"final_aux_gear\": " << aux_gear << ",\n"
        << "  \"gear_switches_observed\": " << gear_switches_observed << ",\n"
        << "  \"nan_guard_recomputes\": " << nan_guard_recomputes << ",\n"
        << "  \"rel_error\": " << exact_rel_err << ",\n"
        << "  \"pgv_max\": " << global_pgv << ",\n"
        << "  \"loop_wall_ms\": " << loop_ms << ",\n"
        << "  \"out_dtype\": \"" << out_dtype << "\"\n"
        << "}\n";
  }

#if defined(HPC_RT_USE_MPI)
  MPI_Finalize();
#endif
  return 0;
}
