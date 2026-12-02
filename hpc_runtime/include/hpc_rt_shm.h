#pragma once
// =============================================================================
// hpc_rt_shm.h
// /dev/shm 无锁共享内存控制块协议 (Header 通用旋钮表 + 每 Rank 256B 缓存行隔离槽)
// =============================================================================

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HPC_RT_SHM_MAGIC   0x5452435048ULL  // "HPCRT"
#define HPC_RT_SLOT_MAGIC  0x544F4C53U      // "SLOT"
#define HPC_RT_ABI_VERSION 2U

#define HPC_RT_MAX_RANKS   128
#define HPC_RT_MAX_KNOBS   10

// 内置系统旋钮固定槽位下标
#define HPC_KNOB_IDX_GEMM_MODE    0  // 0=AutoScale, 1=NativeFP64, 2=FastMed, 3=ExactHigh
#define HPC_KNOB_IDX_MPI_FP16     1  // 0=Raw FP32/FP64, 1=2N/4N Self-Describing FP16 Halo
#define HPC_KNOB_IDX_OMP_THREADS  2  // OpenMP 计算线程配额 (其余核可借给后台异步 I/O 压缩)
#define HPC_KNOB_IDX_USER_BASE    3  // 应用注册自定义旋钮起始下标 (如 stencil/aux 精度档位)

// 遥测状态位标志
#define HPC_STATUS_OK               0x00U
#define HPC_STATUS_HAS_IO           0x01U  // 本纪元包含快照写盘步，Agent 评估耗时需剔除噪声
#define HPC_STATUS_NAN_FALLBACK     0x02U  // 快环触发了当步异常拦截与 Gear 0 原地重算
#define HPC_STATUS_METRIC_EXCEEDED  0x04U  // 物理残差/误差指标超出种子计划阈值

typedef enum {
  HPC_KNOB_PRECISION = 0,  // 算子精度档位 / 重建分片模式
  HPC_KNOB_COMM      = 1,  // MPI 通信压缩开关
  HPC_KNOB_PARAM     = 2,  // 线程数 / 分块 Tile 参数
  HPC_KNOB_RESOURCE  = 3   // CPU 亲和掩码 / 硬件队列优先级
} HpcKnobKind;

typedef struct {
  char     name[32];
  int32_t  kind;
  int32_t  min_val;
  int32_t  max_val;
  int32_t  init_val;
  uint32_t registered_mask;  // 记录哪些 Rank 已声明支持该旋钮
  int32_t  reserved[2];
} HpcRtKnobDesc;  // 64 Bytes

// -----------------------------------------------------------------------------
// 每 Rank 专属 256-Byte 无锁控制槽：严格拆分为 4 条 64-Byte Cache Line 消除伪共享
// -----------------------------------------------------------------------------
typedef struct __attribute__((aligned(64))) {
  // === Cache Line 0 [0..63]: 握手与静态拓扑元数据 (MPI_Init 时写一次) ===
  uint32_t slot_magic;
  int32_t  global_rank;
  int32_t  local_rank;
  int32_t  pid;
  int32_t  is_boundary_rank;  // 1=包含 PML/自由地表等重边界进程, 0=内部纯波场进程
  int32_t  accel_dev_id;
  uint32_t knob_bitmap;
  uint32_t rank_done;
  uint64_t reserved_cl0[4];

  // === Cache Line 1 [64..127]: 遥测上行区 (Rank 写 / Agent 读，奇偶 SeqLock) ===
  volatile uint64_t telem_seq;    // 奇数=写入中，偶数=一致可读
  uint64_t          epoch_id;
  uint64_t          last_step;
  float             pure_compute_ms;
  float             mpi_xfer_ms;
  float             mpi_slack_ms;
  float             io_ms;
  double            metric_val;   // 当前物理监控量/残差/相对误差估计
  uint32_t          status_flags;
  uint32_t          reserved_cl1[3];

  // === Cache Line 2 [128..191]: 旋钮下行区 (Agent 写 / Rank 读) ===
  volatile uint32_t cmd_ver;
  uint32_t          queue_priority;
  uint64_t          effective_step;  // 预约全局同步切档步号 (0 表示下一次轮询立即生效)
  int32_t           knob_values[HPC_RT_MAX_KNOBS];  // 40 Bytes
  uint64_t          cpu_core_mask;                  // 8 Bytes -> 共 64 Bytes

  // === Cache Line 3 [192..255]: 执行回执与快环计数器 (Rank 写 / Agent 读) ===
  volatile uint32_t ack_cmd_ver;
  uint32_t          fast_fallback_cnt;
  uint64_t          applied_at_step;
  uint64_t          gemm_native_cnt;
  uint64_t          gemm_reconst_cnt;
  uint64_t          gemm_saved_ops_cnt;
  uint64_t          halo_compressed_bytes;
  uint64_t          halo_raw_bytes;
  uint64_t          reserved_cl3;
} HpcRtRankSlot;

#ifdef __cplusplus
static_assert(sizeof(HpcRtRankSlot) == 256, "HpcRtRankSlot must be exactly 256 bytes (4x64B)");
static_assert(offsetof(HpcRtRankSlot, telem_seq) == 64, "Cache Line 1 must start at byte 64");
static_assert(offsetof(HpcRtRankSlot, cmd_ver) == 128, "Cache Line 2 must start at byte 128");
static_assert(offsetof(HpcRtRankSlot, ack_cmd_ver) == 192, "Cache Line 3 must start at byte 192");
#endif

// -----------------------------------------------------------------------------
// 共享内存总区头部 (4096 Bytes 对齐页边界)
// -----------------------------------------------------------------------------
typedef struct __attribute__((aligned(64))) {
  uint64_t      magic;
  uint32_t      abi_version;
  int32_t       num_ranks;
  uint32_t      epoch_stride;
  volatile uint32_t agent_ready;
  volatile uint32_t job_done;
  int32_t       num_knobs;
  double        error_tol;
  char          task_id[64];
  char          platform_id[32];
  uint8_t       pad_hdr[4096 - 136 - sizeof(HpcRtKnobDesc) * HPC_RT_MAX_KNOBS];
  HpcRtKnobDesc knobs[HPC_RT_MAX_KNOBS];
} HpcRtShmHeader;

typedef struct {
  HpcRtShmHeader header;
  HpcRtRankSlot  slots[HPC_RT_MAX_RANKS];
} HpcRtShmRegion;

#ifdef __cplusplus
static_assert(sizeof(HpcRtShmHeader) == 4096, "HpcRtShmHeader must occupy 1 page (4096B)");
}  // extern "C"
#endif
