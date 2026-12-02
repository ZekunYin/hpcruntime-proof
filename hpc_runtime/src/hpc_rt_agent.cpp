// =============================================================================
// hpc_rt_agent.cpp
// 节点级守护进程 (L2 慢环控制面)
//   - 读取静态优化层生成的 rt_seed_plan.json，初始化 /dev/shm 256B 无锁控制槽
//   - 通过 SeqLock 零锁竞争轮询全节点 Rank 遥测，计算关键路径松弛度 Slack
//   - 执行五状态防劣化控制机 (WARMUP -> MONITOR -> CANARY -> EVALUATE -> COMMIT/ROLLBACK)
//   - 剔除快照写盘步噪声，负收益或误差超限在 1 个纪元内自动回滚并写入 Tabu 冷却表
//   - 输出结构化 rt_trace.jsonl 供上层 Orchestrator 与历史知识库归档自学习
// =============================================================================

#include "hpc_rt_shm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

enum class FsmState : int {
  WARMUP   = 0,
  MONITOR  = 1,
  CANARY   = 2,
  EVALUATE = 3
};

const char* fsm_state_name(FsmState s) {
  switch (s) {
    case FsmState::WARMUP:   return "WARMUP";
    case FsmState::MONITOR:  return "MONITOR";
    case FsmState::CANARY:   return "CANARY";
    case FsmState::EVALUATE: return "EVALUATE";
  }
  return "UNKNOWN";
}

struct RankTelemetrySnap {
  int      rank = 0;
  int      is_boundary = 0;
  uint64_t epoch_id = 0;
  uint64_t last_step = 0;
  float    comp_ms = 0.0f;
  float    xfer_ms = 0.0f;
  float    slack_ms = 0.0f;
  float    io_ms = 0.0f;
  double   metric_val = 0.0;
  uint32_t status_flags = 0U;
  uint32_t ack_ver = 0U;
  uint32_t fast_fallbacks = 0U;
  uint64_t gemm_native = 0ULL;
  uint64_t gemm_reconst = 0ULL;
  uint64_t gemm_saved_ops = 0ULL;
  uint64_t halo_comp_bytes = 0ULL;
  uint64_t halo_raw_bytes = 0ULL;
};

struct CandidateAction {
  std::string label;
  std::string knob_name;
  int         target_scope = 0;  // 0=all ranks, 1=stragglers only, 2=fast slack ranks only
  int         new_val = 0;
  bool        is_free_accuracy_upgrade = false;
};

struct SeedPlan {
  std::string task_id = "task_default";
  std::string platform_id = "generic_linux_omp";
  int         num_ranks = 1;
  uint32_t    epoch_stride = 10;
  double      error_tol = 5e-3;
  int         init_gemm_mode = 0;
  int         init_mpi_fp16 = 0;
  int         init_omp_threads = 2;
  int         init_user_knob0 = 0;
  std::string user_knob0_name = "stencil_aux_gear";
  int         user_knob0_max = 2;
  std::vector<uint64_t> rank_core_masks;
  std::vector<CandidateAction> scripted_trials;
};

// 极简无依赖 JSON 字段提取（兼容所有 C++17 编译器，无需外部第三方库）
std::string extract_json_str(const std::string& s, const std::string& key,
                             const std::string& def_val) {
  std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return def_val;
  size_t c = s.find(':', p + pat.size());
  if (c == std::string::npos) return def_val;
  size_t q1 = s.find('"', c + 1);
  if (q1 == std::string::npos) return def_val;
  size_t q2 = s.find('"', q1 + 1);
  if (q2 == std::string::npos) return def_val;
  return s.substr(q1 + 1, q2 - q1 - 1);
}

double extract_json_num(const std::string& s, const std::string& key,
                        double def_val) {
  std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return def_val;
  size_t c = s.find(':', p + pat.size());
  if (c == std::string::npos) return def_val;
  size_t i = c + 1;
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) {
    ++i;
  }
  char* endp = nullptr;
  double v = std::strtod(s.c_str() + i, &endp);
  if (endp == s.c_str() + i) return def_val;
  return v;
}

void parse_scripted_trials(const std::string& s, std::vector<CandidateAction>& out) {
  size_t arr_pos = s.find("\"scripted_trials\"");
  if (arr_pos == std::string::npos) return;
  size_t lb = s.find('[', arr_pos);
  size_t rb = s.find(']', lb);
  if (lb == std::string::npos || rb == std::string::npos) return;
  std::string body = s.substr(lb + 1, rb - lb - 1);
  size_t pos = 0;
  while (true) {
    size_t o1 = body.find('{', pos);
    if (o1 == std::string::npos) break;
    size_t o2 = body.find('}', o1);
    if (o2 == std::string::npos) break;
    std::string item = body.substr(o1, o2 - o1 + 1);
    CandidateAction act;
    act.label = extract_json_str(item, "label", "trial_action");
    act.knob_name = extract_json_str(item, "knob", "");
    act.target_scope = static_cast<int>(extract_json_num(item, "scope", 0));
    act.new_val = static_cast<int>(extract_json_num(item, "value", 0));
    if (!act.knob_name.empty()) {
      out.push_back(act);
    }
    pos = o2 + 1;
  }
}

SeedPlan load_seed_plan(const std::string& path, int cli_ranks) {
  SeedPlan plan;
  plan.num_ranks = cli_ranks;
  if (path.empty()) return plan;
  std::ifstream ifs(path);
  if (!ifs) return plan;
  std::stringstream buf;
  buf << ifs.rdbuf();
  std::string content = buf.str();

  plan.task_id         = extract_json_str(content, "task_id", plan.task_id);
  plan.platform_id     = extract_json_str(content, "platform_id", plan.platform_id);
  plan.num_ranks       = static_cast<int>(extract_json_num(content, "num_ranks", cli_ranks));
  plan.epoch_stride    = static_cast<uint32_t>(extract_json_num(content, "epoch_stride", 10));
  plan.error_tol       = extract_json_num(content, "error_tol", 5e-3);
  plan.init_gemm_mode  = static_cast<int>(extract_json_num(content, "init_gemm_mode", 0));
  plan.init_mpi_fp16   = static_cast<int>(extract_json_num(content, "init_mpi_fp16", 0));
  plan.init_omp_threads= static_cast<int>(extract_json_num(content, "init_omp_threads", 2));
  plan.init_user_knob0 = static_cast<int>(extract_json_num(content, "init_aux_gear", 0));
  plan.user_knob0_name = extract_json_str(content, "user_knob0_name", "stencil_aux_gear");
  plan.user_knob0_max  = static_cast<int>(extract_json_num(content, "max_aux_gear", 2));
  parse_scripted_trials(content, plan.scripted_trials);
  return plan;
}

bool seqlock_read_slot(const HpcRtRankSlot& slot, RankTelemetrySnap& out) {
  for (int retry = 0; retry < 8; ++retry) {
    uint64_t s1 = __atomic_load_n(&slot.telem_seq, __ATOMIC_ACQUIRE);
    if (s1 & 1ULL) continue;  // Writer in progress
    out.rank            = slot.global_rank;
    out.is_boundary     = slot.is_boundary_rank;
    out.epoch_id        = slot.epoch_id;
    out.last_step       = slot.last_step;
    out.comp_ms         = slot.pure_compute_ms;
    out.xfer_ms         = slot.mpi_xfer_ms;
    out.slack_ms        = slot.mpi_slack_ms;
    out.io_ms           = slot.io_ms;
    out.metric_val      = slot.metric_val;
    out.status_flags    = slot.status_flags;
    out.ack_ver         = __atomic_load_n(&slot.ack_cmd_ver, __ATOMIC_ACQUIRE);
    out.fast_fallbacks  = slot.fast_fallback_cnt;
    out.gemm_native     = slot.gemm_native_cnt;
    out.gemm_reconst    = slot.gemm_reconst_cnt;
    out.gemm_saved_ops  = slot.gemm_saved_ops_cnt;
    out.halo_comp_bytes = slot.halo_compressed_bytes;
    out.halo_raw_bytes  = slot.halo_raw_bytes;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint64_t s2 = __atomic_load_n(&slot.telem_seq, __ATOMIC_ACQUIRE);
    if (s1 == s2) return true;
  }
  return false;
}

int find_knob_index(const HpcRtShmHeader& hdr, const std::string& name) {
  for (int i = 0; i < HPC_RT_MAX_KNOBS; ++i) {
    if (hdr.knobs[i].name[0] != '\0' && name == hdr.knobs[i].name) {
      return i;
    }
  }
  return -1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string shm_name = "/hpc_rt_default";
  std::string plan_path;
  std::string trace_path = "rt_trace.jsonl";
  std::string ready_file;
  int cli_ranks = 1;
  int timeout_sec = 120;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--shm") == 0 && i + 1 < argc) {
      shm_name = argv[++i];
    } else if (std::strcmp(argv[i], "--plan") == 0 && i + 1 < argc) {
      plan_path = argv[++i];
    } else if (std::strcmp(argv[i], "--trace") == 0 && i + 1 < argc) {
      trace_path = argv[++i];
    } else if (std::strcmp(argv[i], "--ready-file") == 0 && i + 1 < argc) {
      ready_file = argv[++i];
    } else if (std::strcmp(argv[i], "--ranks") == 0 && i + 1 < argc) {
      cli_ranks = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) {
      timeout_sec = std::atoi(argv[++i]);
    }
  }

  SeedPlan plan = load_seed_plan(plan_path, cli_ranks);
  const int P = std::max(1, std::min(plan.num_ranks, HPC_RT_MAX_RANKS));

  shm_unlink(shm_name.c_str());
  int fd = shm_open(shm_name.c_str(), O_CREAT | O_RDWR, 0666);
  if (fd < 0) {
    std::perror("hpc-rt-agent shm_open");
    return 1;
  }
  if (ftruncate(fd, sizeof(HpcRtShmRegion)) != 0) {
    std::perror("hpc-rt-agent ftruncate");
    close(fd);
    shm_unlink(shm_name.c_str());
    return 1;
  }
  void* ptr = mmap(nullptr, sizeof(HpcRtShmRegion),
                   PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    std::perror("hpc-rt-agent mmap");
    close(fd);
    shm_unlink(shm_name.c_str());
    return 1;
  }

  HpcRtShmRegion* reg = static_cast<HpcRtShmRegion*>(ptr);
  std::memset(reg, 0, sizeof(HpcRtShmRegion));

  // 初始化共享内存头与初始种子配置
  reg->header.magic        = HPC_RT_SHM_MAGIC;
  reg->header.abi_version  = HPC_RT_ABI_VERSION;
  reg->header.num_ranks    = P;
  reg->header.epoch_stride = plan.epoch_stride;
  reg->header.error_tol    = plan.error_tol;
  reg->header.num_knobs    = HPC_KNOB_IDX_USER_BASE + 1;
  std::strncpy(reg->header.task_id, plan.task_id.c_str(), 63);
  std::strncpy(reg->header.platform_id, plan.platform_id.c_str(), 31);

  auto init_hdr_knob = [&](int idx, const char* name, HpcKnobKind kind,
                           int min_v, int max_v, int init_v) {
    std::strncpy(reg->header.knobs[idx].name, name, 31);
    reg->header.knobs[idx].kind     = static_cast<int32_t>(kind);
    reg->header.knobs[idx].min_val  = min_v;
    reg->header.knobs[idx].max_val  = max_v;
    reg->header.knobs[idx].init_val = init_v;
  };
  init_hdr_knob(HPC_KNOB_IDX_GEMM_MODE, "gemm_mode", HPC_KNOB_PRECISION,
                0, 3, plan.init_gemm_mode);
  init_hdr_knob(HPC_KNOB_IDX_MPI_FP16, "mpi_fp16_halo", HPC_KNOB_COMM,
                0, 1, plan.init_mpi_fp16);
  init_hdr_knob(HPC_KNOB_IDX_OMP_THREADS, "omp_threads", HPC_KNOB_PARAM,
                1, 64, plan.init_omp_threads);
  init_hdr_knob(HPC_KNOB_IDX_USER_BASE, plan.user_knob0_name.c_str(),
                HPC_KNOB_PRECISION, 0, plan.user_knob0_max, plan.init_user_knob0);

  for (int r = 0; r < P; ++r) {
    HpcRtRankSlot& s = reg->slots[r];
    s.local_rank  = r;
    s.global_rank = r;
    s.knob_values[HPC_KNOB_IDX_GEMM_MODE]   = plan.init_gemm_mode;
    s.knob_values[HPC_KNOB_IDX_MPI_FP16]    = plan.init_mpi_fp16;
    s.knob_values[HPC_KNOB_IDX_OMP_THREADS] = plan.init_omp_threads;
    s.knob_values[HPC_KNOB_IDX_USER_BASE]   = plan.init_user_knob0;
    s.cmd_ver     = 1U;
    s.ack_cmd_ver = 0U;
  }
  __atomic_store_n(&reg->header.agent_ready, 1U, __ATOMIC_RELEASE);

  if (!ready_file.empty()) {
    std::ofstream rf(ready_file);
    rf << getpid() << "\n";
  }

  std::ofstream trace_ofs(trace_path, std::ios::out | std::ios::trunc);

  // 五状态防劣化控制机运行状态（分别维护纯计算基线与通信基线，隔离多租户节点外部抖动）
  FsmState state = FsmState::WARMUP;
  uint64_t last_processed_epoch = 0;
  double   t_base_ms = 0.0;
  double   base_comp_ms = 0.0;
  double   base_xfer_ms = 0.0;
  int      active_trial_kind = HPC_KNOB_PRECISION;
  int      cooldown_epochs = 0;
  uint32_t current_cmd_ver = 1U;
  size_t   scripted_cursor = 0;

  // 回滚快照与带上下文阶段签名的 Tabu 禁忌冷却表
  int32_t prev_knobs[HPC_RT_MAX_RANKS][HPC_RT_MAX_KNOBS] = {{0}};
  CandidateAction active_trial;
  std::map<std::string, uint64_t> tabu_until_epoch;

  auto start_wall = std::chrono::steady_clock::now();
  bool any_rank_connected = false;

  while (true) {
    auto now_wall = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(now_wall - start_wall).count();
    if (elapsed_s > static_cast<double>(timeout_sec)) {
      break;
    }

    int done_count = 0;
    int connected_count = 0;
    uint64_t min_epoch = UINT64_MAX;
    std::vector<RankTelemetrySnap> snaps(static_cast<size_t>(P));

    for (int r = 0; r < P; ++r) {
      if (reg->slots[r].slot_magic == HPC_RT_SLOT_MAGIC) {
        ++connected_count;
        any_rank_connected = true;
      }
      if (__atomic_load_n(&reg->slots[r].rank_done, __ATOMIC_ACQUIRE) != 0U) {
        ++done_count;
      }
      seqlock_read_slot(reg->slots[r], snaps[static_cast<size_t>(r)]);
      if (snaps[static_cast<size_t>(r)].epoch_id < min_epoch) {
        min_epoch = snaps[static_cast<size_t>(r)].epoch_id;
      }
    }

    if (any_rank_connected && done_count >= P) {
      // 写出最终收尾汇总记录
      uint64_t total_native = 0, total_reconst = 0, total_saved = 0;
      uint64_t total_comp_b = 0, total_raw_b = 0;
      uint32_t total_fallbacks = 0;
      for (int r = 0; r < P; ++r) {
        total_native    += snaps[static_cast<size_t>(r)].gemm_native;
        total_reconst   += snaps[static_cast<size_t>(r)].gemm_reconst;
        total_saved     += snaps[static_cast<size_t>(r)].gemm_saved_ops;
        total_comp_b    += snaps[static_cast<size_t>(r)].halo_comp_bytes;
        total_raw_b     += snaps[static_cast<size_t>(r)].halo_raw_bytes;
        total_fallbacks += snaps[static_cast<size_t>(r)].fast_fallbacks;
      }
      trace_ofs << "{\"event\":\"SUMMARY\",\"task_id\":\"" << plan.task_id
                << "\",\"ranks\":" << P
                << ",\"final_t_base_ms\":" << t_base_ms
                << ",\"gemm_native_cnt\":" << total_native
                << ",\"gemm_reconst_cnt\":" << total_reconst
                << ",\"gemm_saved_subgemms\":" << total_saved
                << ",\"halo_compressed_bytes\":" << total_comp_b
                << ",\"halo_raw_bytes\":" << total_raw_b
                << ",\"fast_fallback_cnt\":" << total_fallbacks << "}\n";
      trace_ofs.flush();
      break;
    }

    if (connected_count < P || min_epoch == 0 || min_epoch <= last_processed_epoch) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }

    last_processed_epoch = min_epoch;

    // 汇总全节点关键路径耗时 T_max、纯计算峰值 max_comp_ms、通信峰值 max_xfer_ms 与状态标志
    double t_max_active = 0.0;
    double max_comp_ms  = 0.0;
    double max_xfer_ms  = 0.0;
    double max_step_wall = 0.0;
    double max_metric   = 0.0;
    uint64_t max_step   = 0;
    uint32_t union_flags = 0U;

    std::vector<double> active_ms(static_cast<size_t>(P), 0.0);
    for (int r = 0; r < P; ++r) {
      const auto& sn = snaps[static_cast<size_t>(r)];
      double act = static_cast<double>(sn.comp_ms) + static_cast<double>(sn.xfer_ms);
      double wall = act + static_cast<double>(sn.slack_ms);
      active_ms[static_cast<size_t>(r)] = act;
      if (sn.comp_ms > max_comp_ms) max_comp_ms = sn.comp_ms;
      if (act > t_max_active) t_max_active = act;
      if (sn.xfer_ms > max_xfer_ms) max_xfer_ms = sn.xfer_ms;
      if (wall > max_step_wall) max_step_wall = wall;
      if (sn.metric_val > max_metric) max_metric = sn.metric_val;
      if (sn.last_step > max_step) max_step = sn.last_step;
      union_flags |= sn.status_flags;
    }

    std::vector<double> slack_ratio(static_cast<size_t>(P), 0.0);
    int num_stragglers = 0, num_fast_ranks = 0;
    for (int r = 0; r < P; ++r) {
      slack_ratio[static_cast<size_t>(r)] =
          (t_max_active > 1e-6) ? ((t_max_active - active_ms[static_cast<size_t>(r)]) / t_max_active)
                                : 0.0;
      if (slack_ratio[static_cast<size_t>(r)] < 0.08) ++num_stragglers;
      if (slack_ratio[static_cast<size_t>(r)] > 0.18) ++num_fast_ranks;
    }

    const bool has_io_noise = ((union_flags & HPC_STATUS_HAS_IO) != 0U);
    const bool metric_bad   = ((union_flags & HPC_STATUS_METRIC_EXCEEDED) != 0U) ||
                              (plan.error_tol > 0.0 && max_metric > plan.error_tol);

    // 构造阶段签名（用于 Tabu 禁忌表区分不同运行阶段）
    std::string phase_sig = (max_xfer_ms > 0.20 * std::max(t_max_active, 1e-3))
                                ? "COMM_HEAVY"
                                : ((num_fast_ranks > 0) ? "IMBALANCED" : "BALANCED");

    std::string decision_note = "HOLD";

    auto issue_knob_command = [&](const CandidateAction& act) -> bool {
      int kidx = find_knob_index(reg->header, act.knob_name);
      if (kidx < 0) return false;
      for (int r = 0; r < P; ++r) {
        for (int k = 0; k < HPC_RT_MAX_KNOBS; ++k) {
          prev_knobs[r][k] = reg->slots[r].knob_values[k];
        }
      }
      int clamped = std::max(reg->header.knobs[kidx].min_val,
                             std::min(reg->header.knobs[kidx].max_val, act.new_val));
      uint64_t eff_step = max_step + plan.epoch_stride;
      ++current_cmd_ver;
      int changed_ranks = 0;
      for (int r = 0; r < P; ++r) {
        bool match = (act.target_scope == 0) ||
                     (act.target_scope == 1 && (slack_ratio[static_cast<size_t>(r)] < 0.08 ||
                                                snaps[static_cast<size_t>(r)].is_boundary == 1)) ||
                     (act.target_scope == 2 && slack_ratio[static_cast<size_t>(r)] > 0.18);
        if (match && reg->slots[r].knob_values[kidx] != clamped) {
          reg->slots[r].knob_values[kidx] = clamped;
          ++changed_ranks;
        }
        reg->slots[r].effective_step = eff_step;
        __atomic_store_n(&reg->slots[r].cmd_ver, current_cmd_ver, __ATOMIC_RELEASE);
      }
      if (changed_ranks == 0) {
        --current_cmd_ver;
        return false;
      }
      active_trial = act;
      active_trial_kind = reg->header.knobs[kidx].kind;
      state = FsmState::CANARY;
      return true;
    };

    // =========================================================================
    // 五状态防劣化控制机转移逻辑
    // =========================================================================
    if (state == FsmState::WARMUP) {
      if (!has_io_noise && min_epoch >= 1) {
        t_base_ms    = max_step_wall;
        base_comp_ms = std::max(0.05, max_comp_ms);
        base_xfer_ms = std::max(0.01, max_xfer_ms);
        state = FsmState::MONITOR;
        decision_note = "BASELINE_LOCKED";
      } else {
        decision_note = "SKIP_WARMUP_OR_IO";
      }
    } else if (state == FsmState::CANARY) {
      bool all_acked = true;
      for (int r = 0; r < P; ++r) {
        if (snaps[static_cast<size_t>(r)].ack_ver < current_cmd_ver) {
          all_acked = false;
          break;
        }
      }
      if (all_acked) {
        state = FsmState::EVALUATE;
        decision_note = "CANARY_ACKED_WAIT_CLEAN_EPOCH";
      } else {
        decision_note = "WAITING_RANK_ACK";
      }
    } else if (state == FsmState::EVALUATE) {
      if (has_io_noise && !metric_bad) {
        // 关键设计：剔除周期写盘步耗时干扰，等待下一个纯净计算纪元再评估性能
        decision_note = "FILTERED_IO_STEP_NOISE";
      } else {
        // 按旋钮物理作用域对齐评估指标：计算/参数旋钮对比纯计算耗时 max_comp_ms，通信旋钮对比 max_xfer_ms，
        // 彻底避免共享节点上外部进程抢核导致的 MPI 等待抖动掩盖计算退化！
        bool perf_regressed = false;
        if (active_trial_kind == HPC_KNOB_COMM) {
          // 通信压缩必须严格带来净传输耗时下降 (>5%)，否则单节点共享内存场景自动回滚不保留无效压缩！
          perf_regressed = (max_xfer_ms > 0.95 * base_xfer_ms);
        } else if (active_trial.is_free_accuracy_upgrade) {
          perf_regressed = (max_comp_ms > 1.15 * base_comp_ms) && (max_step_wall > 1.03 * t_base_ms);
        } else {
          perf_regressed = (max_comp_ms > 0.98 * base_comp_ms);
        }
        if (metric_bad || perf_regressed) {
          // 单纪元自动回滚并记入带阶段签名的 Tabu 冷却表
          ++current_cmd_ver;
          uint64_t eff_step = max_step + 1;
          for (int r = 0; r < P; ++r) {
            for (int k = 0; k < HPC_RT_MAX_KNOBS; ++k) {
              reg->slots[r].knob_values[k] = prev_knobs[r][k];
            }
            reg->slots[r].effective_step = eff_step;
            __atomic_store_n(&reg->slots[r].cmd_ver, current_cmd_ver, __ATOMIC_RELEASE);
          }
          std::string tabu_key = phase_sig + ":" + active_trial.label;
          tabu_until_epoch[tabu_key] = min_epoch + 12;
          state = FsmState::MONITOR;
          cooldown_epochs = 1;
          decision_note = metric_bad ? ("ROLLBACK_METRIC_EXCEEDED:" + active_trial.label)
                                     : ("ROLLBACK_PERF_DEGRADED:" + active_trial.label);
        } else {
          // 净收益显著为正且误差合规 -> 提交新基线
          if (!active_trial.is_free_accuracy_upgrade) {
            if (max_step_wall < t_base_ms) t_base_ms = max_step_wall;
            if (max_comp_ms < base_comp_ms) base_comp_ms = std::max(0.05, max_comp_ms);
            if (max_xfer_ms < base_xfer_ms) base_xfer_ms = std::max(0.01, max_xfer_ms);
          }
          state = FsmState::MONITOR;
          cooldown_epochs = 1;
          decision_note = "COMMIT:" + active_trial.label;
        }
      }
    } else if (state == FsmState::MONITOR) {
      if (cooldown_epochs > 0) {
        --cooldown_epochs;
        decision_note = "COOLDOWN";
      } else {
        bool issued = false;
        // 1. 优先执行种子计划下发的试探序列（用于可控消融与负优化注入验证）
        while (scripted_cursor < plan.scripted_trials.size()) {
          CandidateAction cand = plan.scripted_trials[scripted_cursor++];
          std::string tkey = phase_sig + ":" + cand.label;
          if (tabu_until_epoch.count(tkey) && min_epoch < tabu_until_epoch[tkey]) {
            continue;
          }
          if (issue_knob_command(cand)) {
            decision_note = "ISSUE_SCRIPTED:" + cand.label;
            issued = true;
            break;
          }
        }

        // 2. 自主 Slack-Aware 非对称精度与通信规则引擎
        if (!issued) {
          // 规则 A：关键路径慢进程（如 PML 边界）定向切瞬态辅助场低精度档消瓶颈
          int aux_idx = HPC_KNOB_IDX_USER_BASE;
          if (P > 1 && num_fast_ranks > 0 && reg->header.knobs[aux_idx].max_val >= 1) {
            CandidateAction act{"slack_straggler_aux_bf16",
                                reg->header.knobs[aux_idx].name, 1,
                                reg->header.knobs[aux_idx].max_val, false};
            std::string tkey = phase_sig + ":" + act.label;
            if ((!tabu_until_epoch.count(tkey) || min_epoch >= tabu_until_epoch[tkey]) &&
                issue_knob_command(act)) {
              decision_note = "ISSUE_RULE:" + act.label;
              issued = true;
            }
          }
          // 规则 B：仅当跨节点通信显著受限（占比 > 35% 且单步通信 > 5ms）时才试探开启 FP16 Halo 压缩
          if (!issued && max_xfer_ms > 5.0 && max_xfer_ms > 0.35 * std::max(t_max_active, 1e-3)) {
            CandidateAction act{"enable_mpi_fp16_halo", "mpi_fp16_halo", 0, 1, false};
            std::string tkey = phase_sig + ":" + act.label;
            if ((!tabu_until_epoch.count(tkey) || min_epoch >= tabu_until_epoch[tkey]) &&
                issue_knob_command(act)) {
              decision_note = "ISSUE_RULE:" + act.label;
              issued = true;
            }
          }
          // 规则 C：非关键路径高松弛快进程回调至 Gear 0 白赚数值精度（零工期损失）
          if (!issued && P > 1 && num_fast_ranks > 0) {
            CandidateAction act{"slack_fast_rank_promote_gear0",
                                reg->header.knobs[aux_idx].name, 2, 0, true};
            std::string tkey = phase_sig + ":" + act.label;
            if ((!tabu_until_epoch.count(tkey) || min_epoch >= tabu_until_epoch[tkey]) &&
                issue_knob_command(act)) {
              decision_note = "ISSUE_RULE:" + act.label;
              issued = true;
            }
          }
        }
      }
    }

    trace_ofs << "{\"event\":\"EPOCH\",\"epoch\":" << min_epoch
              << ",\"step\":" << max_step
              << ",\"fsm\":\"" << fsm_state_name(state) << "\""
              << ",\"phase\":\"" << phase_sig << "\""
              << ",\"t_base_ms\":" << t_base_ms
              << ",\"base_comp_ms\":" << base_comp_ms
              << ",\"t_wall_ms\":" << max_step_wall
              << ",\"max_comp_ms\":" << max_comp_ms
              << ",\"t_active_max_ms\":" << t_max_active
              << ",\"max_xfer_ms\":" << max_xfer_ms
              << ",\"max_metric\":" << max_metric
              << ",\"has_io\":" << (has_io_noise ? 1 : 0)
              << ",\"stragglers\":" << num_stragglers
              << ",\"fast_ranks\":" << num_fast_ranks
              << ",\"decision\":\"" << decision_note << "\"}\n";
    trace_ofs.flush();
  }

  munmap(reg, sizeof(HpcRtShmRegion));
  close(fd);
  shm_unlink(shm_name.c_str());
  if (!ready_file.empty()) {
    unlink(ready_file.c_str());
  }
  return 0;
}
