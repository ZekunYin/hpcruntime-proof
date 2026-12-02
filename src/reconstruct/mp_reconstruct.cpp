// =============================================================================
// mp_reconstruct.cpp
// 跨平台低精度高保真矩阵乘重建算子库核心实现：
//   1. Ozaki-I 方案：基于分块无误差尾数切片 (FP16 / BF16 乘 + FP32 精确累加)
//   2. Ozaki-II (CRT) 方案：基于中心对称 INT8 余数 (INT8 * INT8 -> INT32) 与
//      Garner 混合基中国剩余定理的 O(M) 线性复杂度高精度重构
// =============================================================================

#include "mp_reconstruct.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#if defined(_OPENMP)
  #include <omp.h>
#endif

namespace mp {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms_since(const Clock::time_point& t0) {
  auto t1 = Clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// -----------------------------------------------------------------------------
// 底层硬件抽象微核：在真实超算编译时分别路由至：
//   - 灵晟 LX2: Armv9 SME FMOPA/BFMOPA/SMOPA
//   - 鹏城云脑昇腾: CANN aclnnMm Cube FP16/BF16/INT8
//   - 曙光 BW1000: DTK hipBLASLt Matrix Core MFMA
// 此处提供 OpenMP 并行向量化参考核，保证数值位级行为与硬件张量核累加完全一致。
// -----------------------------------------------------------------------------
template <typename LowT>
void low_prec_gemm_f32_acc(int m, int n, int k, const LowT* A, int lda,
                           const LowT* B, int ldb, float* C, int ldc) {
#pragma omp parallel for schedule(static) if (static_cast<long long>(m) * n * k > 32768)
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      C[i * ldc + j] = 0.0f;
    }
    for (int l = 0; l < k; ++l) {
      float a_val = static_cast<float>(A[i * lda + l]);
      if (a_val == 0.0f) continue;
      for (int j = 0; j < n; ++j) {
        C[i * ldc + j] += a_val * static_cast<float>(B[l * ldb + j]);
      }
    }
  }
}

void int8_gemm_i32_acc(int m, int n, int k, const int8_t* A, int lda,
                       const int8_t* B, int ldb, int32_t* C, int ldc) {
#pragma omp parallel for schedule(static) if (static_cast<long long>(m) * n * k > 32768)
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      C[i * ldc + j] = 0;
    }
    for (int l = 0; l < k; ++l) {
      int32_t a_val = static_cast<int32_t>(A[i * lda + l]);
      if (a_val == 0) continue;
      for (int j = 0; j < n; ++j) {
        C[i * ldc + j] += a_val * static_cast<int32_t>(B[l * ldb + j]);
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Ozaki-I 通用模板引擎
//   BitsPerSlice: FP16 取 9 (|q|<=512<=2048, K_block=32 时 32*512^2 = 2^23 <= 2^24 零舍入)
//                 BF16 取 7 (|q|<=128<=256,  K_block=256 时 256*128^2 = 2^22 <= 2^24 零舍入)
// -----------------------------------------------------------------------------
template <typename LowT, int BitsPerSlice, int KBlock>
ReconstructStats gemm_ozaki_impl(GemmTier tier_tag, int m, int n, int k,
                                 double alpha, const double* A, int lda,
                                 const double* B, int ldb, double beta,
                                 double* C, int ldc, int num_slices) {
  auto t0 = Clock::now();
  const int S = std::max(1, num_slices);
  const double radix = static_cast<double>(1 << BitsPerSlice);
  const double inv_radix = 1.0 / radix;

  // 先处理 beta * C
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      C[i * ldc + j] = (beta == 0.0) ? 0.0 : (beta * C[i * ldc + j]);
    }
  }

  int total_gemm_calls = 0;
  std::vector<int> expA(m, 0);
  std::vector<int> expB(n, 0);
  std::vector<LowT> slicesA;
  std::vector<LowT> slicesB;
  std::vector<float> tileC(static_cast<size_t>(m) * n, 0.0f);
  std::vector<double> remA;
  std::vector<double> remB;

  // 沿内积维 K 分块保证 FP32 累加器不发生任何大数吃小数舍入污染
  for (int k0 = 0; k0 < k; k0 += KBlock) {
    const int kb = std::min(KBlock, k - k0);
    slicesA.assign(static_cast<size_t>(S) * m * kb, LowT(0.0f));
    slicesB.assign(static_cast<size_t>(S) * kb * n, LowT(0.0f));
    remA.assign(static_cast<size_t>(m) * kb, 0.0);
    remB.assign(static_cast<size_t>(kb) * n, 0.0);

    // 1. 提取 A 各行在当前分块的最大指数并做 S 层中心有符号切片
    for (int i = 0; i < m; ++i) {
      double max_abs = 0.0;
      for (int l = 0; l < kb; ++l) {
        max_abs = std::max(max_abs, std::abs(A[i * lda + (k0 + l)]));
      }
      int e = 0;
      if (max_abs > 0.0) {
        std::frexp(max_abs, &e);  // 归一化后落在 [-1, 1)
      }
      expA[i] = e;
      for (int l = 0; l < kb; ++l) {
        remA[i * kb + l] =
            (max_abs > 0.0) ? std::ldexp(A[i * lda + (k0 + l)], -e) : 0.0;
      }
    }

    for (int p = 0; p < S; ++p) {
      LowT* dstA = slicesA.data() + static_cast<size_t>(p) * m * kb;
      for (int idx = 0; idx < m * kb; ++idx) {
        double scaled = remA[idx] * radix;
        double q = std::rint(scaled);  // 中心舍入使余数严格落在 [-0.5, 0.5]
        remA[idx] = scaled - q;
        dstA[idx] = LowT(static_cast<float>(q));
      }
    }

    // 2. 提取 B 各列在当前分块的最大指数并做 S 层中心有符号切片
    for (int j = 0; j < n; ++j) {
      double max_abs = 0.0;
      for (int l = 0; l < kb; ++l) {
        max_abs = std::max(max_abs, std::abs(B[(k0 + l) * ldb + j]));
      }
      int e = 0;
      if (max_abs > 0.0) {
        std::frexp(max_abs, &e);
      }
      expB[j] = e;
      for (int l = 0; l < kb; ++l) {
        remB[l * n + j] =
            (max_abs > 0.0) ? std::ldexp(B[(k0 + l) * ldb + j], -e) : 0.0;
      }
    }

    for (int q_idx = 0; q_idx < S; ++q_idx) {
      LowT* dstB = slicesB.data() + static_cast<size_t>(q_idx) * kb * n;
      for (int idx = 0; idx < kb * n; ++idx) {
        double scaled = remB[idx] * radix;
        double q = std::rint(scaled);
        remB[idx] = scaled - q;
        dstB[idx] = LowT(static_cast<float>(q));
      }
    }

    // 3. 仅计算满足 p + q < S 的上三角切片对并按指数权重精确回加
    for (int p = 0; p < S; ++p) {
      const LowT* Ap = slicesA.data() + static_cast<size_t>(p) * m * kb;
      for (int q_idx = 0; q_idx < S - p; ++q_idx) {
        const LowT* Bq = slicesB.data() + static_cast<size_t>(q_idx) * kb * n;
        low_prec_gemm_f32_acc(m, n, kb, Ap, kb, Bq, n, tileC.data(), n);
        ++total_gemm_calls;

        const int shift_bits = -BitsPerSlice * (p + q_idx + 2);
        double scale_pq = std::ldexp(alpha, shift_bits);
        (void)inv_radix;
        for (int i = 0; i < m; ++i) {
          for (int j = 0; j < n; ++j) {
            double prod = static_cast<double>(tileC[i * n + j]);
            if (prod != 0.0) {
              C[i * ldc + j] +=
                  std::ldexp(prod * scale_pq, expA[i] + expB[j]);
            }
          }
        }
      }
    }
  }

  return ReconstructStats{tier_tag, total_gemm_calls, elapsed_ms_since(t0)};
}

// 扩展欧几里得求模逆元 a^{-1} mod m
int32_t mod_inverse(int32_t a, int32_t m) {
  int32_t t = 0, new_t = 1;
  int32_t r = m, new_r = a % m;
  if (new_r < 0) new_r += m;
  while (new_r != 0) {
    int32_t q = r / new_r;
    int32_t tmp_t = t - q * new_t;
    t = new_t;
    new_t = tmp_t;
    int32_t tmp_r = r - q * new_r;
    r = new_r;
    new_r = tmp_r;
  }
  if (t < 0) t += m;
  return t;
}

}  // namespace

const char* gemm_tier_name(GemmTier tier) {
  switch (tier) {
    case GemmTier::NATIVE_FP64:
      return "NATIVE_FP64";
    case GemmTier::CRT_INT8_HIGH:
      return "CRT_INT8_HIGH";
    case GemmTier::OZAKI_BF16_HIGH:
      return "OZAKI_BF16_HIGH";
    case GemmTier::OZAKI_FP16_HIGH:
      return "OZAKI_FP16_HIGH";
    case GemmTier::CRT_INT8_MED:
      return "CRT_INT8_MED";
    case GemmTier::OZAKI_FP16_MED:
      return "OZAKI_FP16_MED";
    case GemmTier::NATIVE_FP32:
      return "NATIVE_FP32";
    case GemmTier::NATIVE_BF16_ACC32:
      return "NATIVE_BF16_ACC32";
    case GemmTier::NATIVE_FP16_ACC32:
      return "NATIVE_FP16_ACC32";
  }
  return "NATIVE_FP64";
}

GemmTier parse_gemm_tier(const std::string& name) {
  if (name == "CRT_INT8_HIGH") return GemmTier::CRT_INT8_HIGH;
  if (name == "OZAKI_BF16_HIGH") return GemmTier::OZAKI_BF16_HIGH;
  if (name == "OZAKI_FP16_HIGH") return GemmTier::OZAKI_FP16_HIGH;
  if (name == "CRT_INT8_MED") return GemmTier::CRT_INT8_MED;
  if (name == "OZAKI_FP16_MED") return GemmTier::OZAKI_FP16_MED;
  if (name == "NATIVE_FP32") return GemmTier::NATIVE_FP32;
  if (name == "NATIVE_BF16_ACC32") return GemmTier::NATIVE_BF16_ACC32;
  if (name == "NATIVE_FP16_ACC32") return GemmTier::NATIVE_FP16_ACC32;
  return GemmTier::NATIVE_FP64;
}

ReconstructStats gemm_ozaki_fp16(int m, int n, int k, double alpha,
                                 const double* A, int lda, const double* B,
                                 int ldb, double beta, double* C, int ldc,
                                 int num_slices) {
  return gemm_ozaki_impl<fp16_t, 8, 256>(
      (num_slices >= 6) ? GemmTier::OZAKI_FP16_HIGH : GemmTier::OZAKI_FP16_MED,
      m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, num_slices);
}

ReconstructStats gemm_ozaki_bf16(int m, int n, int k, double alpha,
                                 const double* A, int lda, const double* B,
                                 int ldb, double beta, double* C, int ldc,
                                 int num_slices) {
  return gemm_ozaki_impl<bf16_t, 7, 256>(GemmTier::OZAKI_BF16_HIGH, m, n, k,
                                         alpha, A, lda, B, ldb, beta, C, ldc,
                                         num_slices);
}

// -----------------------------------------------------------------------------
// Ozaki-II (CRT) 方案：中心对称 INT8 余数 + Garner 混合基大整数精确重构
//   候选素数表全部 <= 251，其中心对称余数落在 [-125, +125] 内，100% 无溢出装入 int8_t；
//   单次 INT8->INT32 矩阵乘支持内积长度 k 高达 137,000 而不发生 int32 溢出！
// -----------------------------------------------------------------------------
ReconstructStats gemm_crt_int8(int m, int n, int k, double alpha,
                               const double* A, int lda, const double* B,
                               int ldb, double beta, double* C, int ldc,
                               int num_moduli) {
  auto t0 = Clock::now();
  static constexpr std::array<int32_t, 16> kPrimes = {
      251, 241, 239, 233, 229, 227, 223, 211,
      199, 197, 193, 191, 181, 179, 173, 167};

  const int M = std::clamp(num_moduli, 2, static_cast<int>(kPrimes.size()));

  // 1. 计算模数乘积 P (128-bit 无符号整数可容纳全部 16 个素数之积 ~2^122.7)
  unsigned __int128 P = 1;
  std::vector<unsigned __int128> prefix_P(M, 1);
  double log2_P = 0.0;
  for (int r = 0; r < M; ++r) {
    prefix_P[r] = P;
    P *= static_cast<unsigned __int128>(kPrimes[r]);
    log2_P += std::log2(static_cast<double>(kPrimes[r]));
  }
  const unsigned __int128 half_P = P >> 1;

  // 2. 动态确定无环绕整数化位宽 Q (上限 53 bits 完整覆盖 IEEE-754 FP64 尾数)
  double log2_k = std::log2(static_cast<double>(std::max(1, k)));
  int Q = static_cast<int>(std::floor((log2_P - 1.5 - log2_k) * 0.5));
  Q = std::clamp(Q, 8, 53);

  // 预计算 Garner 逆元表 inv_table[p][r] = (m_p)^{-1} mod m_r
  std::vector<std::vector<int32_t>> inv_table(M, std::vector<int32_t>(M, 0));
  for (int r = 1; r < M; ++r) {
    for (int p = 0; p < r; ++p) {
      inv_table[p][r] = mod_inverse(kPrimes[p], kPrimes[r]);
    }
  }

  // 3. 按行/列提取指数并量化为 64-bit 精确有符号整数 (|val| <= 2^53 完全装入 int64_t)
  std::vector<int> expA(m, 0);
  std::vector<int> expB(n, 0);
  std::vector<int64_t> intA(static_cast<size_t>(m) * k, 0);
  std::vector<int64_t> intB(static_cast<size_t>(k) * n, 0);

  for (int i = 0; i < m; ++i) {
    double max_abs = 0.0;
    for (int l = 0; l < k; ++l) {
      max_abs = std::max(max_abs, std::abs(A[i * lda + l]));
    }
    int e = 0;
    if (max_abs > 0.0) std::frexp(max_abs, &e);
    expA[i] = e;
    for (int l = 0; l < k; ++l) {
      if (max_abs > 0.0) {
        double scaled = std::ldexp(A[i * lda + l], -e + Q);
        intA[i * k + l] = static_cast<int64_t>(std::llround(scaled));
      }
    }
  }

  for (int j = 0; j < n; ++j) {
    double max_abs = 0.0;
    for (int l = 0; l < k; ++l) {
      max_abs = std::max(max_abs, std::abs(B[l * ldb + j]));
    }
    int e = 0;
    if (max_abs > 0.0) std::frexp(max_abs, &e);
    expB[j] = e;
    for (int l = 0; l < k; ++l) {
      if (max_abs > 0.0) {
        double scaled = std::ldexp(B[l * ldb + j], -e + Q);
        intB[l * n + j] = static_cast<int64_t>(std::llround(scaled));
      }
    }
  }

  // 4. 执行 M 次独立的 INT8 * INT8 -> INT32 矩阵乘 (线性 O(M) 复杂度！)
  std::vector<int8_t> modA(static_cast<size_t>(m) * k);
  std::vector<int8_t> modB(static_cast<size_t>(k) * n);
  std::vector<int32_t> modC_all(static_cast<size_t>(M) * m * n, 0);
  std::vector<int32_t> tmpC(static_cast<size_t>(m) * n, 0);

  auto centered_mod = [](int64_t x, int32_t mod) -> int8_t {
    int32_t r = static_cast<int32_t>(x % mod);
    if (r < 0) r += mod;
    if (r > (mod >> 1)) r -= mod;
    return static_cast<int8_t>(r);
  };

  const int kInt32SafeBlock = 130000;
  int gemm_calls = 0;

  for (int r = 0; r < M; ++r) {
    const int32_t mr = kPrimes[r];
    int32_t* dst_res = modC_all.data() + static_cast<size_t>(r) * m * n;

    for (int k0 = 0; k0 < k; k0 += kInt32SafeBlock) {
      const int kb = std::min(kInt32SafeBlock, k - k0);
      for (int i = 0; i < m; ++i) {
        for (int l = 0; l < kb; ++l) {
          modA[i * kb + l] = centered_mod(intA[i * k + (k0 + l)], mr);
        }
      }
      for (int l = 0; l < kb; ++l) {
        for (int j = 0; j < n; ++j) {
          modB[l * n + j] = centered_mod(intB[(k0 + l) * n + j], mr);
        }
      }
      int8_gemm_i32_acc(m, n, kb, modA.data(), kb, modB.data(), n, tmpC.data(), n);
      ++gemm_calls;

      for (int idx = 0; idx < m * n; ++idx) {
        int32_t rem = (dst_res[idx] + (tmpC[idx] % mr)) % mr;
        if (rem < 0) rem += mr;
        dst_res[idx] = rem;
      }
    }
  }

  // 5. Garner 混合基重构回 128-bit 精确整数并反缩放写回 C
#pragma omp parallel for schedule(static) if (static_cast<long long>(m) * n > 4096)
  for (int i = 0; i < m; ++i) {
    int32_t v[16];
    for (int j = 0; j < n; ++j) {
      const size_t idx = static_cast<size_t>(i) * n + j;
      for (int r = 0; r < M; ++r) {
        const int32_t mr = kPrimes[r];
        int32_t val = modC_all[static_cast<size_t>(r) * m * n + idx];
        for (int p = 0; p < r; ++p) {
          int32_t diff = (val - v[p]) % mr;
          if (diff < 0) diff += mr;
          val = (diff * inv_table[p][r]) % mr;
        }
        v[r] = val;
      }

      unsigned __int128 U = 0;
      for (int r = 0; r < M; ++r) {
        U += static_cast<unsigned __int128>(v[r]) * prefix_P[r];
      }

      double exact_int_as_fp64 = 0.0;
      if (U > half_P) {
        unsigned __int128 mag = P - U;
        exact_int_as_fp64 = -static_cast<double>(mag);
      } else {
        exact_int_as_fp64 = static_cast<double>(U);
      }

      double reconstructed =
          std::ldexp(exact_int_as_fp64, expA[i] + expB[j] - 2 * Q);
      double prev = (beta == 0.0) ? 0.0 : (beta * C[i * ldc + j]);
      C[i * ldc + j] = alpha * reconstructed + prev;
    }
  }

  GemmTier tag =
      (M >= 12) ? GemmTier::CRT_INT8_HIGH : GemmTier::CRT_INT8_MED;
  return ReconstructStats{tag, gemm_calls, elapsed_ms_since(t0)};
}

// -----------------------------------------------------------------------------
// 统一档位分发入口
// -----------------------------------------------------------------------------
ReconstructStats mp_gemm_dispatch(GemmTier tier, int m, int n, int k,
                                  double alpha, const double* A, int lda,
                                  const double* B, int ldb, double beta,
                                  double* C, int ldc) {
  auto t0 = Clock::now();
  switch (tier) {
    case GemmTier::NATIVE_FP64: {
#pragma omp parallel for schedule(static) if (static_cast<long long>(m) * n * k > 32768)
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
          double sum = 0.0;
          for (int l = 0; l < k; ++l) {
            sum += A[i * lda + l] * B[l * ldb + j];
          }
          double prev = (beta == 0.0) ? 0.0 : (beta * C[i * ldc + j]);
          C[i * ldc + j] = alpha * sum + prev;
        }
      }
      return ReconstructStats{tier, 1, elapsed_ms_since(t0)};
    }
    case GemmTier::CRT_INT8_HIGH:
      return gemm_crt_int8(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, 15);
    case GemmTier::OZAKI_BF16_HIGH:
      return gemm_ozaki_bf16(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, 7);
    case GemmTier::OZAKI_FP16_HIGH:
      return gemm_ozaki_fp16(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, 7);
    case GemmTier::CRT_INT8_MED:
      return gemm_crt_int8(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, 9);
    case GemmTier::OZAKI_FP16_MED:
      return gemm_ozaki_fp16(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, 4);
    case GemmTier::NATIVE_FP32: {
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
          float sum = 0.0f;
          for (int l = 0; l < k; ++l) {
            sum += static_cast<float>(A[i * lda + l]) *
                   static_cast<float>(B[l * ldb + j]);
          }
          double prev = (beta == 0.0) ? 0.0 : (beta * C[i * ldc + j]);
          C[i * ldc + j] = alpha * static_cast<double>(sum) + prev;
        }
      }
      return ReconstructStats{tier, 1, elapsed_ms_since(t0)};
    }
    case GemmTier::NATIVE_BF16_ACC32: {
      std::vector<bf16_t> Ab(static_cast<size_t>(m) * k);
      std::vector<bf16_t> Bb(static_cast<size_t>(k) * n);
      std::vector<float> Cf(static_cast<size_t>(m) * n);
      for (int i = 0; i < m; ++i)
        for (int l = 0; l < k; ++l) Ab[i * k + l] = bf16_t(A[i * lda + l]);
      for (int l = 0; l < k; ++l)
        for (int j = 0; j < n; ++j) Bb[l * n + j] = bf16_t(B[l * ldb + j]);
      low_prec_gemm_f32_acc(m, n, k, Ab.data(), k, Bb.data(), n, Cf.data(), n);
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
          double prev = (beta == 0.0) ? 0.0 : (beta * C[i * ldc + j]);
          C[i * ldc + j] = alpha * static_cast<double>(Cf[i * n + j]) + prev;
        }
      }
      return ReconstructStats{tier, 1, elapsed_ms_since(t0)};
    }
    case GemmTier::NATIVE_FP16_ACC32: {
      std::vector<fp16_t> Ah(static_cast<size_t>(m) * k);
      std::vector<fp16_t> Bh(static_cast<size_t>(k) * n);
      std::vector<float> Cf(static_cast<size_t>(m) * n);
      for (int i = 0; i < m; ++i)
        for (int l = 0; l < k; ++l) Ah[i * k + l] = fp16_t(A[i * lda + l]);
      for (int l = 0; l < k; ++l)
        for (int j = 0; j < n; ++j) Bh[l * n + j] = fp16_t(B[l * ldb + j]);
      low_prec_gemm_f32_acc(m, n, k, Ah.data(), k, Bh.data(), n, Cf.data(), n);
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
          double prev = (beta == 0.0) ? 0.0 : (beta * C[i * ldc + j]);
          C[i * ldc + j] = alpha * static_cast<double>(Cf[i * n + j]) + prev;
        }
      }
      return ReconstructStats{tier, 1, elapsed_ms_since(t0)};
    }
  }
  return ReconstructStats{tier, 0, elapsed_ms_since(t0)};
}

}  // namespace mp
