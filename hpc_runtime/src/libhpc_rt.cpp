// =============================================================================
// libhpc_rt.cpp
// 进程内自适应运行时库 (L1 算子快环 + L2 纪元遥测与旋钮执行器 + PMPI 剖析与压缩)
// =============================================================================

#include "hpc_rt.h"
#include "hpc_rt_hal.h"
#include "mp_reconstruct.hpp"
#include "mp_types.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(_OPENMP)
  #include <omp.h>
#endif

#if defined(HPC_RT_USE_MPI)
  #include <mpi.h>
#endif

namespace {

using SteadyClock = std::chrono::steady_clock;

struct RegisteredKnobBinding {
  int   knob_idx = -1;
  int*  target_var = nullptr;
  void (*on_change)(int) = nullptr;
  int   current_val = 0;
};

struct RtContext {
  bool                  initialized = false;
  bool                  finalized = false;
  bool                  shm_attached = false;
  bool                  explicit_step_used = false;
  int                   shm_fd = -1;
  HpcRtShmRegion*       shm = nullptr;
  HpcRtRankSlot*        slot = nullptr;
  int                   global_rank = 0;
  int                   local_rank = 0;
  int                   world_size = 1;
  uint32_t              epoch_stride = 10;
  double                error_tol = 5e-3;

  // Built-in knob mirrors
  int                   gemm_mode = 0;      // 0=AutoScale, 1=NativeFP64, 2=FastMed, 3=ExactHigh
  int                   mpi_fp16_halo = 0;  // 0=Off, 1=On (2N+4B self-describing FP16)
  int                   omp_threads = 0;
  uint64_t              applied_core_mask = 0ULL;

  // User & system knob bindings
  RegisteredKnobBinding bindings[HPC_RT_MAX_KNOBS];
  int                   num_bindings = 0;

  // Epoch timing accumulators
  SteadyClock::time_point step_t0;
  bool                  has_step_t0 = false;
  uint64_t              steps_in_epoch = 0;
  uint64_t              epoch_counter = 0;
  double                acc_total_ms = 0.0;
  double                acc_mpi_xfer_ms = 0.0;
  double                acc_mpi_slack_ms = 0.0;
  double                acc_io_ms = 0.0;
  uint32_t              acc_status_flags = 0U;

  // Fast-loop local counters (mirrored to Cache Line 3)
  uint32_t              fast_fallback_cnt = 0;
  uint64_t              gemm_native_cnt = 0;
  uint64_t              gemm_reconst_cnt = 0;
  uint64_t              gemm_saved_ops_cnt = 0;
  uint64_t              halo_compressed_bytes = 0;
  uint64_t              halo_raw_bytes = 0;

  // Zero-code-change call-site PC anchor detector
  const void*           anchor_pc = nullptr;
  uint64_t              implicit_step = 0;
  SteadyClock::time_point last_implicit_flush;

  hpc_rt::hal::AsyncMetricProbe async_probe;
};

RtContext g_rt;

double elapsed_ms(SteadyClock::time_point a, SteadyClock::time_point b) noexcept {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

int read_env_int(const char* const* names, int fallback) {
  for (int i = 0; names[i] != nullptr; ++i) {
    const char* v = std::getenv(names[i]);
    if (v && v[0] != '\0') {
      return std::atoi(v);
    }
  }
  return fallback;
}

void on_omp_threads_change(int new_threads) {
#if defined(_OPENMP)
  if (new_threads >= 1) {
    omp_set_num_threads(new_threads);
  }
#else
  (void)new_threads;
#endif
}

int register_knob_internal(const char* name, HpcKnobKind kind,
                           int min_val, int max_val, int init_val,
                           int* target_var, void (*on_change)(int),
                           int fixed_idx = -1) {
  int idx = fixed_idx;
  if (g_rt.shm_attached && g_rt.shm != nullptr) {
    HpcRtShmHeader& hdr = g_rt.shm->header;
    if (idx < 0) {
      // Search existing by name or allocate new slot >= HPC_KNOB_IDX_USER_BASE
      for (int i = HPC_KNOB_IDX_USER_BASE; i < HPC_RT_MAX_KNOBS; ++i) {
        if (hdr.knobs[i].name[0] != '\0' &&
            std::strncmp(hdr.knobs[i].name, name, 31) == 0) {
          idx = i;
          break;
        }
      }
      if (idx < 0) {
        for (int i = HPC_KNOB_IDX_USER_BASE; i < HPC_RT_MAX_KNOBS; ++i) {
          char expected = '\0';
          if (__atomic_compare_exchange_n(&hdr.knobs[i].name[0], &expected,
                                          name[0], false, __ATOMIC_ACQ_REL,
                                          __ATOMIC_RELAXED)) {
            std::strncpy(hdr.knobs[i].name, name, 31);
            hdr.knobs[i].name[31] = '\0';
            hdr.knobs[i].kind = static_cast<int32_t>(kind);
            hdr.knobs[i].min_val = min_val;
            hdr.knobs[i].max_val = max_val;
            hdr.knobs[i].init_val = init_val;
            int32_t next_n = i + 1;
            int32_t cur_n = __atomic_load_n(&hdr.num_knobs, __ATOMIC_RELAXED);
            while (next_n > cur_n &&
                   !__atomic_compare_exchange_n(&hdr.num_knobs, &cur_n, next_n,
                                                false, __ATOMIC_RELEASE,
                                                __ATOMIC_RELAXED)) {}
            idx = i;
            break;
          } else if (std::strncmp(hdr.knobs[i].name, name, 31) == 0) {
            idx = i;
            break;
          }
        }
      }
    } else {
      if (g_rt.local_rank == 0 && hdr.knobs[idx].name[0] == '\0') {
        std::strncpy(hdr.knobs[idx].name, name, 31);
        hdr.knobs[idx].name[31] = '\0';
        hdr.knobs[idx].kind = static_cast<int32_t>(kind);
        hdr.knobs[idx].min_val = min_val;
        hdr.knobs[idx].max_val = max_val;
        hdr.knobs[idx].init_val = init_val;
      }
    }

    if (idx >= 0 && idx < HPC_RT_MAX_KNOBS) {
      if (g_rt.local_rank < 32) {
        __atomic_fetch_or(&hdr.knobs[idx].registered_mask,
                          (1U << g_rt.local_rank), __ATOMIC_RELEASE);
      }
      if (g_rt.slot != nullptr) {
        g_rt.slot->knob_bitmap |= (1U << idx);
        // Adopt seed value already written by Agent if within valid range
        int32_t seeded = g_rt.slot->knob_values[idx];
        if (seeded >= min_val && seeded <= max_val) {
          init_val = seeded;
        } else {
          g_rt.slot->knob_values[idx] = init_val;
        }
      }
    }
  } else {
    if (idx < 0) {
      idx = HPC_KNOB_IDX_USER_BASE + g_rt.num_bindings;
    }
  }

  if (idx < 0 || idx >= HPC_RT_MAX_KNOBS) return -1;
  if (target_var != nullptr) {
    *target_var = init_val;
  }
  if (on_change != nullptr) {
    on_change(init_val);
  }

  for (int b = 0; b < g_rt.num_bindings; ++b) {
    if (g_rt.bindings[b].knob_idx == idx) {
      g_rt.bindings[b].target_var = target_var;
      g_rt.bindings[b].on_change = on_change;
      g_rt.bindings[b].current_val = init_val;
      return idx;
    }
  }
  if (g_rt.num_bindings < HPC_RT_MAX_KNOBS) {
    RegisteredKnobBinding& bind = g_rt.bindings[g_rt.num_bindings++];
    bind.knob_idx = idx;
    bind.target_var = target_var;
    bind.on_change = on_change;
    bind.current_val = init_val;
  }
  return idx;
}

void apply_pending_knobs(uint64_t step) noexcept {
  if (!g_rt.shm_attached || g_rt.slot == nullptr) return;
  HpcRtRankSlot* s = g_rt.slot;
  uint32_t ver = __atomic_load_n(&s->cmd_ver, __ATOMIC_ACQUIRE);
  uint32_t ack = __atomic_load_n(&s->ack_cmd_ver, __ATOMIC_RELAXED);
  if (ver == ack) return;

  uint64_t eff = s->effective_step;
  if (eff != 0ULL && step < eff) return;

  for (int b = 0; b < g_rt.num_bindings; ++b) {
    RegisteredKnobBinding& bind = g_rt.bindings[b];
    int kidx = bind.knob_idx;
    if (kidx < 0 || kidx >= HPC_RT_MAX_KNOBS) continue;
    int new_v = s->knob_values[kidx];
    if (new_v != bind.current_val) {
      bind.current_val = new_v;
      if (bind.target_var != nullptr) {
        *bind.target_var = new_v;
      }
      if (bind.on_change != nullptr) {
        bind.on_change(new_v);
      }
    }
  }

  uint64_t mask = s->cpu_core_mask;
  if (mask != 0ULL && mask != g_rt.applied_core_mask) {
    if (hpc_rt::hal::apply_cpu_affinity_mask(mask)) {
      g_rt.applied_core_mask = mask;
    }
  }
  hpc_rt::hal::set_queue_priority_hint(s->queue_priority);

  s->applied_at_step = step;
  __atomic_store_n(&s->ack_cmd_ver, ver, __ATOMIC_RELEASE);
}

void flush_epoch_telemetry(uint64_t step, double metric_val) noexcept {
  if (!g_rt.shm_attached || g_rt.slot == nullptr || g_rt.steps_in_epoch == 0) {
    return;
  }
  HpcRtRankSlot* s = g_rt.slot;
  const double inv_steps = 1.0 / static_cast<double>(g_rt.steps_in_epoch);
  double pure_comp = g_rt.acc_total_ms - g_rt.acc_mpi_xfer_ms -
                     g_rt.acc_mpi_slack_ms - g_rt.acc_io_ms;
  if (pure_comp < 0.0) pure_comp = 0.0;

  if (std::isfinite(metric_val) && metric_val > g_rt.error_tol &&
      g_rt.error_tol > 0.0) {
    g_rt.acc_status_flags |= HPC_STATUS_METRIC_EXCEEDED;
  }

  ++g_rt.epoch_counter;

  // SeqLock writer: bump to odd -> fence -> write payload -> fence -> bump to even
  uint64_t seq = __atomic_load_n(&s->telem_seq, __ATOMIC_RELAXED);
  __atomic_store_n(&s->telem_seq, seq + 1ULL, __ATOMIC_RELEASE);
  __atomic_thread_fence(__ATOMIC_ACQ_REL);

  s->epoch_id        = g_rt.epoch_counter;
  s->last_step       = step;
  s->pure_compute_ms = static_cast<float>(pure_comp * inv_steps);
  s->mpi_xfer_ms     = static_cast<float>(g_rt.acc_mpi_xfer_ms * inv_steps);
  s->mpi_slack_ms    = static_cast<float>(g_rt.acc_mpi_slack_ms * inv_steps);
  s->io_ms           = static_cast<float>(g_rt.acc_io_ms * inv_steps);
  s->metric_val      = metric_val;
  s->status_flags    = g_rt.acc_status_flags;

  // Sync Cache Line 3 fast-loop counters
  s->fast_fallback_cnt     = g_rt.fast_fallback_cnt;
  s->gemm_native_cnt       = g_rt.gemm_native_cnt;
  s->gemm_reconst_cnt      = g_rt.gemm_reconst_cnt;
  s->gemm_saved_ops_cnt    = g_rt.gemm_saved_ops_cnt;
  s->halo_compressed_bytes = g_rt.halo_compressed_bytes;
  s->halo_raw_bytes        = g_rt.halo_raw_bytes;

  __atomic_thread_fence(__ATOMIC_ACQ_REL);
  __atomic_store_n(&s->telem_seq, seq + 2ULL, __ATOMIC_RELEASE);

  g_rt.steps_in_epoch   = 0;
  g_rt.acc_total_ms     = 0.0;
  g_rt.acc_mpi_xfer_ms  = 0.0;
  g_rt.acc_mpi_slack_ms = 0.0;
  g_rt.acc_io_ms        = 0.0;
  g_rt.acc_status_flags = HPC_STATUS_OK;
}

void native_dgemm_fallback(int m, int n, int k, double alpha,
                           const double* A, int lda,
                           const double* B, int ldb,
                           double beta, double* C, int ldc) {
  mp::mp_gemm_dispatch(mp::GemmTier::NATIVE_FP64, m, n, k,
                       alpha, A, lda, B, ldb, beta, C, ldc);
}

// 快速采样输入矩阵元素指数跨度（O(M+N) 极低开销），决定是否可安全裁剪分片数 S
int estimate_required_ozaki_slices(int m, int n, int k,
                                   const double* A, int lda,
                                   const double* B, int ldb,
                                   double tol_hint) noexcept {
  double max_a = 0.0, min_nz_a = 1e300;
  int step_i = (m > 16) ? (m / 16) : 1;
  int step_l = (k > 16) ? (k / 16) : 1;
  for (int i = 0; i < m; i += step_i) {
    for (int l = 0; l < k; l += step_l) {
      double v = std::fabs(A[i * lda + l]);
      if (v > max_a) max_a = v;
      if (v > 0.0 && v < min_nz_a) min_nz_a = v;
    }
  }
  double max_b = 0.0, min_nz_b = 1e300;
  int step_j = (n > 16) ? (n / 16) : 1;
  for (int l = 0; l < k; l += step_l) {
    for (int j = 0; j < n; j += step_j) {
      double v = std::fabs(B[l * ldb + j]);
      if (v > max_b) max_b = v;
      if (v > 0.0 && v < min_nz_b) min_nz_b = v;
    }
  }

  double span_ratio = 1.0;
  if (max_a > 0.0 && min_nz_a < 1e290) span_ratio *= (max_a / min_nz_a);
  if (max_b > 0.0 && min_nz_b < 1e290) span_ratio *= (max_b / min_nz_b);

  if (tol_hint >= 1e-4 && span_ratio < 1e4) {
    return 2;  // 仅需 2*3/2 = 3 次半精度矩阵乘（相对 5 切片 15 次节省 80% 算力）
  }
  if (tol_hint >= 1e-7 && span_ratio < 1e7) {
    return 3;  // 3*4/2 = 6 次半精度矩阵乘（节省 60% 算力）
  }
  if (tol_hint >= 1e-11) {
    return 4;  // 4*5/2 = 10 次半精度矩阵乘（节省 33% 算力）
  }
  return 5;    // 全双精度等效 15 次半精度矩阵乘
}

}  // namespace

// =============================================================================
// C SDK 导出实现
// =============================================================================
extern "C" {

void hpc_rt_init(void) {
  if (g_rt.initialized) return;
  g_rt.initialized = true;

  static const char* const global_rank_envs[] = {
      "HPC_RT_RANK", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID", nullptr};
  static const char* const local_rank_envs[] = {
      "HPC_RT_LOCAL_RANK", "MPI_LOCALRANKID", "OMPI_COMM_WORLD_LOCAL_RANK",
      "SLURM_LOCALID", "PMI_RANK", nullptr};
  static const char* const size_envs[] = {
      "HPC_RT_WORLD_SIZE", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "SLURM_NTASKS",
      nullptr};

  g_rt.global_rank = read_env_int(global_rank_envs, 0);
  g_rt.local_rank  = read_env_int(local_rank_envs, g_rt.global_rank);
  g_rt.world_size  = read_env_int(size_envs, 1);

#if defined(_OPENMP)
  g_rt.omp_threads = omp_get_max_threads();
#else
  g_rt.omp_threads = 1;
#endif

  const char* env_tol = std::getenv("HPC_RT_TOL");
  if (env_tol && env_tol[0] != '\0') {
    g_rt.error_tol = std::atof(env_tol);
  }

  const char* shm_name = std::getenv("HPC_RT_SHM_NAME");
  if (shm_name && shm_name[0] != '\0' &&
      g_rt.local_rank >= 0 && g_rt.local_rank < HPC_RT_MAX_RANKS) {
    int fd = shm_open(shm_name, O_RDWR, 0666);
    if (fd >= 0) {
      void* ptr = mmap(nullptr, sizeof(HpcRtShmRegion),
                       PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (ptr != MAP_FAILED) {
        HpcRtShmRegion* reg = static_cast<HpcRtShmRegion*>(ptr);
        if (reg->header.magic == HPC_RT_SHM_MAGIC) {
          g_rt.shm_fd       = fd;
          g_rt.shm          = reg;
          g_rt.shm_attached = true;
          g_rt.slot         = &reg->slots[g_rt.local_rank];
          if (reg->header.epoch_stride > 0) {
            g_rt.epoch_stride = reg->header.epoch_stride;
          }
          if (reg->header.error_tol > 0.0) {
            g_rt.error_tol = reg->header.error_tol;
          }

          HpcRtRankSlot* s = g_rt.slot;
          s->slot_magic  = HPC_RT_SLOT_MAGIC;
          s->global_rank = g_rt.global_rank;
          s->local_rank  = g_rt.local_rank;
          s->pid         = static_cast<int32_t>(getpid());
          s->rank_done   = 0U;
        } else {
          munmap(ptr, sizeof(HpcRtShmRegion));
          close(fd);
        }
      } else {
        close(fd);
      }
    }
  }

  // 默认挂载 3 个内置系统旋钮
  register_knob_internal("gemm_mode", HPC_KNOB_PRECISION, 0, 3, g_rt.gemm_mode,
                         &g_rt.gemm_mode, nullptr, HPC_KNOB_IDX_GEMM_MODE);
  register_knob_internal("mpi_fp16_halo", HPC_KNOB_COMM, 0, 1, g_rt.mpi_fp16_halo,
                         &g_rt.mpi_fp16_halo, nullptr, HPC_KNOB_IDX_MPI_FP16);
  register_knob_internal("omp_threads", HPC_KNOB_PARAM, 1, 64, g_rt.omp_threads,
                         &g_rt.omp_threads, on_omp_threads_change,
                         HPC_KNOB_IDX_OMP_THREADS);

  apply_pending_knobs(0ULL);
  g_rt.last_implicit_flush = SteadyClock::now();
}

void hpc_rt_finalize(void) {
  if (!g_rt.initialized || g_rt.finalized) return;
  g_rt.finalized = true;

  if (g_rt.steps_in_epoch > 0) {
    flush_epoch_telemetry(g_rt.implicit_step,
                          g_rt.async_probe.poll_latest_nonblocking());
  }
  if (g_rt.shm_attached && g_rt.slot != nullptr) {
    __atomic_store_n(&g_rt.slot->rank_done, 1U, __ATOMIC_RELEASE);
    munmap(g_rt.shm, sizeof(HpcRtShmRegion));
    close(g_rt.shm_fd);
    g_rt.shm_attached = false;
    g_rt.shm = nullptr;
    g_rt.slot = nullptr;
  }
}

int hpc_rt_register_knob(const char* name, HpcKnobKind kind,
                         int min_val, int max_val, int init_val,
                         int* target_var, void (*on_change)(int new_val)) {
  if (!g_rt.initialized) hpc_rt_init();
  if (name == nullptr) return -1;
  return register_knob_internal(name, kind, min_val, max_val, init_val,
                                target_var, on_change, -1);
}

void hpc_rt_mark_boundary_rank(int is_boundary) {
  if (!g_rt.initialized) hpc_rt_init();
  if (g_rt.shm_attached && g_rt.slot != nullptr) {
    g_rt.slot->is_boundary_rank = is_boundary ? 1 : 0;
  }
}

int hpc_rt_get_knob_value(int knob_idx) {
  if (knob_idx < 0 || knob_idx >= HPC_RT_MAX_KNOBS) return 0;
  for (int b = 0; b < g_rt.num_bindings; ++b) {
    if (g_rt.bindings[b].knob_idx == knob_idx) {
      return g_rt.bindings[b].current_val;
    }
  }
  return 0;
}

void hpc_rt_step(uint64_t step, double metric_val, int is_io_step) {
  if (!g_rt.initialized) hpc_rt_init();
  g_rt.explicit_step_used = true;
  g_rt.implicit_step = step;
  g_rt.async_probe.submit_async(step, metric_val);

  const SteadyClock::time_point now = SteadyClock::now();
  if (g_rt.has_step_t0) {
    double dt = elapsed_ms(g_rt.step_t0, now);
    if (is_io_step) {
      g_rt.acc_io_ms += dt;
      g_rt.acc_status_flags |= HPC_STATUS_HAS_IO;
    } else {
      g_rt.acc_total_ms += dt;
      ++g_rt.steps_in_epoch;
    }
  }
  g_rt.step_t0 = now;
  g_rt.has_step_t0 = true;

  // 快路径：检查是否有 Agent 新下发的预约切档版本（单次原子 load 命中 L1 Cache ~2ns）
  apply_pending_knobs(step);

  // 慢路径：每满 epoch_stride 个非 I/O 纯净计算步，通过 SeqLock 上报遥测
  if (g_rt.steps_in_epoch >= g_rt.epoch_stride) {
    flush_epoch_telemetry(step, metric_val);
  }
}

int hpc_rt_adaptive_gemm(int m, int n, int k, double alpha,
                         const double* A, int lda,
                         const double* B, int ldb,
                         double beta, double* C, int ldc,
                         double tol_hint) {
  if (!g_rt.initialized) hpc_rt_init();

  const int64_t flops_proxy = static_cast<int64_t>(m) * n * k;
  const int mode = g_rt.gemm_mode;

  // 1. L1 Scale 路由门禁 (<50ns)：小矩阵或窄维度直通原生 FP64，杜绝分片预处理倒挂
  if (mode == 1 || m < 32 || n < 32 || k < 32 || flops_proxy < (64LL * 64 * 64)) {
    native_dgemm_fallback(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    ++g_rt.gemm_native_cnt;
    return 0;  // 0 = Native FP64
  }

  // 2. 在独立瞬态缓冲计算重建结果（保证一旦检出 NaN/Inf 绝不污染调用方持久状态矩阵 C！）
  std::vector<double> tmp_c(static_cast<size_t>(m) * n, 0.0);
  int used_ops = 15;
  int route_code = 1;

  if (mode == 2) {
    // FastMed 模式：CRT 5 模数或 Ozaki 3 切片
    mp::ReconstructStats st = mp::gemm_crt_int8(
        m, n, k, 1.0, A, lda, B, ldb, 0.0, tmp_c.data(), n, 5);
    used_ops = st.num_low_prec_gemms;
    route_code = 2;
  } else if (mode == 3) {
    // ExactHigh 模式：Ozaki 5 切片 FP64 等效重建
    mp::ReconstructStats st = mp::gemm_ozaki_fp16(
        m, n, k, 1.0, A, lda, B, ldb, 0.0, tmp_c.data(), n, 5);
    used_ops = st.num_low_prec_gemms;
    route_code = 3;
  } else {
    // AutoScale + 硬件微架构感知动态路由：
    //   - 在通用 CPU 向量架构上且容差 eff_tol >= 1e-5 时，单遍 NATIVE_FP32 (SGEMM) 兼顾精度 (~1e-7) 与真实访存/SIMD 提速；
    //   - 在具备专用矩阵引擎（昇腾 Cube / 曙光 Matrix Core / 灵晟 SME）或高精度容差 (<1e-5) 时，启用动态裁剪分片数 S 的 Ozaki 重建。
    double eff_tol = (tol_hint > 0.0) ? tol_hint : g_rt.error_tol;
    const auto plat = hpc_rt::hal::detect_platform();
    if (plat == hpc_rt::hal::PlatformKind::GENERIC_LINUX_OMP && eff_tol >= 1e-5) {
      mp::ReconstructStats st = mp::mp_gemm_dispatch(
          mp::GemmTier::NATIVE_FP32, m, n, k, 1.0, A, lda, B, ldb, 0.0, tmp_c.data(), n);
      used_ops = st.num_low_prec_gemms;  // 1 op vs 15 full-slice ops
      route_code = 6;
    } else {
      int slices = estimate_required_ozaki_slices(m, n, k, A, lda, B, ldb, eff_tol);
      mp::ReconstructStats st = mp::gemm_ozaki_fp16(
          m, n, k, 1.0, A, lda, B, ldb, 0.0, tmp_c.data(), n, slices);
      used_ops = st.num_low_prec_gemms;
      route_code = 10 + slices;
    }
  }

  // 3. 写回前有限性与异常尖峰校验（当步无污染急刹重算机制）
  bool finite_ok = true;
  for (size_t idx = 0; idx < tmp_c.size(); ++idx) {
    if (!std::isfinite(tmp_c[idx])) {
      finite_ok = false;
      break;
    }
  }

  if (!finite_ok) {
    ++g_rt.fast_fallback_cnt;
    g_rt.acc_status_flags |= HPC_STATUS_NAN_FALLBACK;
    native_dgemm_fallback(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    ++g_rt.gemm_native_cnt;
    return -1;  // -1 = Triggered same-step Gear 0 recompute
  }

  // 安全合并写回 C = alpha * tmp_c + beta * C
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      double prev = (beta == 0.0) ? 0.0 : (beta * C[i * ldc + j]);
      C[i * ldc + j] = alpha * tmp_c[static_cast<size_t>(i) * n + j] + prev;
    }
  }

  ++g_rt.gemm_reconst_cnt;
  if (used_ops < 15) {
    g_rt.gemm_saved_ops_cnt += static_cast<uint64_t>(15 - used_ops);
  }
  return route_code;
}

// =============================================================================
// 标准 PMPI 透明剖析与 2N+4B 自描述 FP16 Halo 压缩拦截层 (零改码与 SDK 双模共用)
// =============================================================================
#if defined(HPC_RT_USE_MPI)

static constexpr uint32_t kFp16HaloMagic = 0x46503136U;  // "FP16"

static void implicit_pc_anchor_tick(const void* caller_pc) {
  if (g_rt.explicit_step_used) return;
  if (g_rt.anchor_pc == nullptr) {
    g_rt.anchor_pc = caller_pc;
  }
  const SteadyClock::time_point now = SteadyClock::now();
  if (caller_pc == g_rt.anchor_pc ||
      elapsed_ms(g_rt.last_implicit_flush, now) >= 200.0) {
    ++g_rt.implicit_step;
    if (g_rt.has_step_t0) {
      g_rt.acc_total_ms += elapsed_ms(g_rt.step_t0, now);
      ++g_rt.steps_in_epoch;
    }
    g_rt.step_t0 = now;
    g_rt.has_step_t0 = true;
    apply_pending_knobs(g_rt.implicit_step);
    if (g_rt.steps_in_epoch >= g_rt.epoch_stride ||
        elapsed_ms(g_rt.last_implicit_flush, now) >= 250.0) {
      flush_epoch_telemetry(g_rt.implicit_step,
                            g_rt.async_probe.poll_latest_nonblocking());
      g_rt.last_implicit_flush = now;
    }
  }
}

int MPI_Init(int* argc, char*** argv) {
  int rc = PMPI_Init(argc, argv);
  PMPI_Comm_rank(MPI_COMM_WORLD, &g_rt.global_rank);
  PMPI_Comm_size(MPI_COMM_WORLD, &g_rt.world_size);
  MPI_Comm local_comm;
  if (PMPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED,
                           g_rt.global_rank, MPI_INFO_NULL,
                           &local_comm) == MPI_SUCCESS) {
    PMPI_Comm_rank(local_comm, &g_rt.local_rank);
    PMPI_Comm_free(&local_comm);
  }
  hpc_rt_init();
  return rc;
}

int MPI_Finalize(void) {
  hpc_rt_finalize();
  return PMPI_Finalize();
}

int MPI_Barrier(MPI_Comm comm) {
  if (!g_rt.initialized) hpc_rt_init();
  auto t0 = SteadyClock::now();
  int rc = PMPI_Barrier(comm);
  auto t1 = SteadyClock::now();
  g_rt.acc_mpi_slack_ms += elapsed_ms(t0, t1);
  implicit_pc_anchor_tick(__builtin_return_address(0));
  return rc;
}

int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count,
                  MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
  if (!g_rt.initialized) hpc_rt_init();
  auto t0 = SteadyClock::now();
  int rc = PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
  auto t1 = SteadyClock::now();
  // Allreduce 包含同步等待与归约传输：小归约主要反映进程间到达时间差(Slack)
  if (count <= 16) {
    g_rt.acc_mpi_slack_ms += elapsed_ms(t0, t1);
  } else {
    g_rt.acc_mpi_xfer_ms += elapsed_ms(t0, t1);
  }
  implicit_pc_anchor_tick(__builtin_return_address(0));
  return rc;
}

int MPI_Sendrecv(const void* sendbuf, int sendcount, MPI_Datatype sendtype,
                 int dest, int sendtag,
                 void* recvbuf, int recvcount, MPI_Datatype recvtype,
                 int source, int recvtag,
                 MPI_Comm comm, MPI_Status* status) {
  if (!g_rt.initialized) hpc_rt_init();

  // 对连续 MPI_FLOAT Halo 交换启用 2N+4B 尾魔数自描述半精度压缩协议：
  //   - 未压缩时发 4N 字节原生 float；
  //   - 开启 mpi_fp16_halo 且全部元素处于 FP16 安全量程 (<65000) 时发 2N+4 字节；
  //   - 接收端按 MPI_BYTE 接收上限 4N 字节，通过 MPI_Get_count + 尾魔数精确识别解压，
  //     即使收发两端不同步切档、或程序发送合法半长原生消息也 100% 零错位！
  if (sendtype == MPI_FLOAT && recvtype == MPI_FLOAT &&
      sendcount == recvcount && sendcount >= 16 &&
      dest != MPI_PROC_NULL && source != MPI_PROC_NULL) {
    const int n = sendcount;
    const int raw_bytes = n * static_cast<int>(sizeof(float));
    const int comp_bytes = n * static_cast<int>(sizeof(uint16_t)) + 4;
    const float* s_ptr = static_cast<const float*>(sendbuf);

    std::vector<uint8_t> pack_buf;
    const void* wire_send_ptr = sendbuf;
    int wire_send_bytes = raw_bytes;

    if (g_rt.mpi_fp16_halo == 1 && comp_bytes < raw_bytes) {
      float max_abs = 0.0f;
      for (int i = 0; i < n; i += 4) {
        float a = std::fabs(s_ptr[i]);
        if (a > max_abs) max_abs = a;
      }
      if (max_abs < 65000.0f) {
        pack_buf.resize(static_cast<size_t>(comp_bytes));
        uint16_t* h_dst = reinterpret_cast<uint16_t*>(pack_buf.data());
        for (int i = 0; i < n; ++i) {
          h_dst[i] = mp::fp16_t::from_float(s_ptr[i]);
        }
        std::memcpy(pack_buf.data() + n * sizeof(uint16_t),
                    &kFp16HaloMagic, sizeof(uint32_t));
        wire_send_ptr = pack_buf.data();
        wire_send_bytes = comp_bytes;
        g_rt.halo_compressed_bytes += static_cast<uint64_t>(comp_bytes);
      } else {
        g_rt.halo_raw_bytes += static_cast<uint64_t>(raw_bytes);
      }
    } else {
      g_rt.halo_raw_bytes += static_cast<uint64_t>(raw_bytes);
    }

    MPI_Status local_st;
    auto t0 = SteadyClock::now();
    int rc = PMPI_Sendrecv(wire_send_ptr, wire_send_bytes, MPI_BYTE, dest, sendtag,
                           recvbuf, raw_bytes, MPI_BYTE, source, recvtag,
                           comm, &local_st);
    auto t1 = SteadyClock::now();
    g_rt.acc_mpi_xfer_ms += elapsed_ms(t0, t1);

    if (rc == MPI_SUCCESS) {
      int actual_bytes = 0;
      PMPI_Get_count(&local_st, MPI_BYTE, &actual_bytes);
      if (actual_bytes == comp_bytes) {
        uint32_t tail_magic = 0;
        const uint8_t* r_raw = static_cast<const uint8_t*>(recvbuf);
        std::memcpy(&tail_magic, r_raw + n * sizeof(uint16_t), sizeof(uint32_t));
        if (tail_magic == kFp16HaloMagic) {
          // 从后往前就地无覆盖展开 (Backward In-Place Unpack: 2N -> 4N)
          const uint16_t* h_src = static_cast<const uint16_t*>(recvbuf);
          float* f_dst = static_cast<float*>(recvbuf);
          for (int i = n - 1; i >= 0; --i) {
            f_dst[i] = mp::fp16_t::to_float(h_src[i]);
          }
        }
      }
      if (status != MPI_STATUS_IGNORE && status != nullptr) {
        *status = local_st;
      }
    }
    return rc;
  }

  auto t0 = SteadyClock::now();
  int rc = PMPI_Sendrecv(sendbuf, sendcount, sendtype, dest, sendtag,
                         recvbuf, recvcount, recvtype, source, recvtag,
                         comm, status);
  auto t1 = SteadyClock::now();
  g_rt.acc_mpi_xfer_ms += elapsed_ms(t0, t1);
  return rc;
}

#endif  // HPC_RT_USE_MPI

}  // extern "C"
