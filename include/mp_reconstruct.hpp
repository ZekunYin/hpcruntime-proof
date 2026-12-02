#pragma once
// =============================================================================
// mp_reconstruct.hpp
// 跨三平台低精度高保真矩阵乘数值重建算子库 (Ozaki-I 尾数切片 & Ozaki-II CRT 模数重构)
// 统一暴露给自动混合精度搜索器与源码改写器的 C++ 接口。
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include "mp_types.hpp"

namespace mp {

enum class GemmTier : int {
  NATIVE_FP64 = 0,       // 原始 IEEE-754 双精度 DGEMM
  CRT_INT8_HIGH = 1,     // Ozaki-II CRT 方案 (7 个互素 INT8 模数, ~53-bit FP64 等效精度)
  OZAKI_BF16_HIGH = 2,   // Ozaki-I 尾数切片方案 (6 切片 BF16 矩阵乘, ~46-50 bit 精度)
  OZAKI_FP16_HIGH = 3,   // Ozaki-I 尾数切片方案 (5 切片 FP16 矩阵乘, ~53-bit FP64 等效精度)
  CRT_INT8_MED = 4,      // Ozaki-II CRT 方案 (5 个互素 INT8 模数, ~38-bit 超单精度)
  OZAKI_FP16_MED = 5,    // Ozaki-I 尾数切片方案 (3 切片 FP16 矩阵乘, ~33-bit 超单精度)
  NATIVE_FP32 = 6,       // 单精度 SGEMM
  NATIVE_BF16_ACC32 = 7, // BF16 输入 + FP32 累加矩阵乘
  NATIVE_FP16_ACC32 = 8  // FP16 输入 + FP32 累加矩阵乘
};

struct ReconstructStats {
  GemmTier tier = GemmTier::NATIVE_FP64;
  int num_low_prec_gemms = 1;  // 实际触发的底层低精度矩阵乘次数 (CRT 为 M, Ozaki-I 为 S(S+1)/2)
  double elapsed_ms = 0.0;
};

// 字符串与枚举互转（便于配置解析与日志报告）
const char* gemm_tier_name(GemmTier tier);
GemmTier parse_gemm_tier(const std::string& name);

// 底层显式参数化算子接口（支持研究实验自定义任意切片数 S 与模数个数 M）
// C = alpha * A * B + beta * C (Row-major, A: m*k, B: k*n, C: m*n)
ReconstructStats gemm_ozaki_fp16(int m, int n, int k, double alpha,
                                 const double* A, int lda,
                                 const double* B, int ldb,
                                 double beta, double* C, int ldc,
                                 int num_slices);

ReconstructStats gemm_ozaki_bf16(int m, int n, int k, double alpha,
                                 const double* A, int lda,
                                 const double* B, int ldb,
                                 double beta, double* C, int ldc,
                                 int num_slices);

ReconstructStats gemm_crt_int8(int m, int n, int k, double alpha,
                               const double* A, int lda,
                               const double* B, int ldb,
                               double beta, double* C, int ldc,
                               int num_moduli);

// 统一档位调度接口（供搜索器与 AST 改写器直接替换 cblas_dgemm / 矩阵乘调用点）
ReconstructStats mp_gemm_dispatch(GemmTier tier, int m, int n, int k,
                                  double alpha, const double* A, int lda,
                                  const double* B, int ldb,
                                  double beta, double* C, int ldc);

template <GemmTier Tier>
inline ReconstructStats mp_gemm(int m, int n, int k, double alpha,
                                const double* A, int lda,
                                const double* B, int ldb,
                                double beta, double* C, int ldc) {
  return mp_gemm_dispatch(Tier, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

}  // namespace mp
