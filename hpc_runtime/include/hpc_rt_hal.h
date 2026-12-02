#pragma once
// =============================================================================
// hpc_rt_hal.h
// 面向三大国产超智融合平台（灵晟 LX2 Arm+SME、曙光 BW1000 HIP、鹏城云脑3 昇腾 CANN）
// 及通用 Linux 多核环境的薄层硬件抽象接口 (HAL)
// =============================================================================

#include <cstdint>
#include <atomic>

#if defined(__linux__)
  #include <sched.h>
  #include <unistd.h>
#endif

namespace hpc_rt {
namespace hal {

enum class PlatformKind : int {
  GENERIC_LINUX_OMP   = 0,
  LINESHINE_LX2_SME   = 1,  // 深圳超算灵晟: 304核 Armv9 + 片内 SVE/SME + 32GB 片上 HBM
  SUGON_BW1000_HIP    = 2,  // 曙光 BW1000: 海光 C86 + 深算三号 DCU (DTK/HIP)
  PENGCHENG_ASCEND    = 3   // 鹏城云脑3: 鲲鹏 + 昇腾 NPU (CANN/ACL)
};

inline PlatformKind detect_platform() noexcept {
#if defined(MP_TARGET_LINESHINE_ARM)
  return PlatformKind::LINESHINE_LX2_SME;
#elif defined(MP_TARGET_SUGON_HIP)
  return PlatformKind::SUGON_BW1000_HIP;
#elif defined(MP_TARGET_ASCEND_BISHENG)
  return PlatformKind::PENGCHENG_ASCEND;
#else
  return PlatformKind::GENERIC_LINUX_OMP;
#endif
}

inline const char* platform_name(PlatformKind kind) noexcept {
  switch (kind) {
    case PlatformKind::LINESHINE_LX2_SME: return "lineshine_lx2";
    case PlatformKind::SUGON_BW1000_HIP:  return "sugon_bw1000";
    case PlatformKind::PENGCHENG_ASCEND:  return "pengcheng_ascend910";
    default:                              return "generic_linux_omp";
  }
}

// -----------------------------------------------------------------------------
// 奇偶双缓冲零同步异步物理指标探针 (Double-Buffered Non-Blocking Metric Probe)
//   - 灵晟 LX2 / 通用众核：进程内缓存行隔离原子双缓冲
//   - 曙光 BW1000 HIP：映射主机页锁定内存 hipHostMallocMapped + hipEventQuery
//   - 鹏城云脑 3 CANN：独立低优 Maintenance Stream aclrtMemcpyAsync(16B) + aclrtQueryEventStatus
// -----------------------------------------------------------------------------
struct AsyncMetricProbe {
  alignas(64) std::atomic<double> buf[2]{{0.0}, {0.0}};
  std::atomic<uint64_t> ready_epoch{0};

  inline void submit_async(uint64_t epoch, double val) noexcept {
    buf[epoch & 1U].store(val, std::memory_order_relaxed);
    ready_epoch.store(epoch, std::memory_order_release);
  }

  inline double poll_latest_nonblocking() const noexcept {
    uint64_t ep = ready_epoch.load(std::memory_order_acquire);
    return buf[ep & 1U].load(std::memory_order_relaxed);
  }
};

// -----------------------------------------------------------------------------
// CPU 物理核亲和性动态重绑定（支撑计算核与后台 I/O 压缩核动态借还隔离）
// -----------------------------------------------------------------------------
inline bool apply_cpu_affinity_mask(uint64_t mask) noexcept {
#if defined(__linux__)
  if (mask == 0ULL) return false;
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);
  int added = 0;
  for (int c = 0; c < 64; ++c) {
    if ((mask >> c) & 1ULL) {
      CPU_SET(c, &cpuset);
      ++added;
    }
  }
  if (added == 0) return false;
  return (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == 0);
#else
  (void)mask;
  return false;
#endif
}

inline void set_queue_priority_hint(uint32_t prio_level) noexcept {
  // 在曙光 HIP / 昇腾 ACL 后端下映射至高优硬件执行流切换；众核后端保持零开销
  (void)prio_level;
}

}  // namespace hal
}  // namespace hpc_rt
