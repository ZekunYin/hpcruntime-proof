#pragma once
// =============================================================================
// hpc_rt.h
// 自适应 HPC Runtime 轻量级 C/C++ SDK 接口
//   - 核心仅 4 个生命周期与旋钮注册接口 (init / register_knob / step / finalize)
//   - 当定义 HPC_RT_DISABLE 编译时，所有接口零开销退化为空操作 (no-op)
//   - 提供对接低精度高保真矩阵重建算子的 L1 快环动态路由入口 hpc_rt_adaptive_gemm
// =============================================================================

#include <stdint.h>
#include "hpc_rt_shm.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(HPC_RT_DISABLE)

static inline void hpc_rt_init(void) {}
static inline void hpc_rt_finalize(void) {}
static inline int hpc_rt_register_knob(const char* name, HpcKnobKind kind,
                                       int min_val, int max_val, int init_val,
                                       int* target_var,
                                       void (*on_change)(int new_val)) {
  (void)name; (void)kind; (void)min_val; (void)max_val; (void)on_change;
  if (target_var) *target_var = init_val;
  return -1;
}
static inline void hpc_rt_step(uint64_t step, double metric_val, int is_io_step) {
  (void)step; (void)metric_val; (void)is_io_step;
}
static inline void hpc_rt_mark_boundary_rank(int is_boundary) { (void)is_boundary; }
static inline int hpc_rt_get_knob_value(int knob_idx) { (void)knob_idx; return 0; }

#else

// 1. 初始化并按本地 Rank 映射 /dev/shm 控制槽，自动挂载内置系统旋钮
void hpc_rt_init(void);

// 2. 刷出最终统计计数并断开共享内存槽
void hpc_rt_finalize(void);

// 3. 注册业务可调旋钮（如手写 Stencil/PML 辅助场精度档位或求解器内迭代档位）
int hpc_rt_register_knob(const char* name, HpcKnobKind kind,
                         int min_val, int max_val, int init_val,
                         int* target_var, void (*on_change)(int new_val));

// 4. 主时间步/外层迭代边界轻量心跳（非纪元步仅 2 次整数比较，<2ns 返回）
void hpc_rt_step(uint64_t step, double metric_val, int is_io_step);

// 标记当前进程是否包含重边界负载（如 PML 吸收边界 + 自由地表）
void hpc_rt_mark_boundary_rank(int is_boundary);

// 读取内置或已注册旋钮的当前生效值
int hpc_rt_get_knob_value(int knob_idx);

// L1 进程内快环算子入口：按实时矩阵规模 (M,N,K) 与输入元素动态范围自动路由原生/Ozaki/CRT 重建，
// 并在写回持久矩阵 C 之前执行有限性安全校验（异常当步原地回退 Gear 0 重算，零状态污染）
int hpc_rt_adaptive_gemm(int m, int n, int k, double alpha,
                         const double* A, int lda,
                         const double* B, int ldb,
                         double beta, double* C, int ldc,
                         double tol_hint);

#endif

// 便捷作用域标记宏（供显式接入代码标记快照写盘区间）
#define HPC_RT_IO_FLAG(cond) ((cond) ? 1 : 0)

#ifdef __cplusplus
}  // extern "C"
#endif
