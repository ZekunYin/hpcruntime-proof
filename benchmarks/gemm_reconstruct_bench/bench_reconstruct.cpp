// =============================================================================
// bench_reconstruct.cpp
// 验证并评测 Ozaki-I (FP16/BF16 尾数切片) 与 Ozaki-II (INT8 CRT 中国剩余定理)
// 在高动态范围/病态矩阵乘下的重构精度曲线（相对 Frobenius 误差 vs 低精度矩阵乘次数）。
// =============================================================================

#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "mp_reconstruct.hpp"

namespace {

double rel_frobenius_error(const std::vector<double>& ref,
                           const std::vector<double>& test) {
  long double diff_sq = 0.0L;
  long double ref_sq = 0.0L;
  for (size_t i = 0; i < ref.size(); ++i) {
    long double r = static_cast<long double>(ref[i]);
    long double t = static_cast<long double>(test[i]);
    if (!std::isfinite(static_cast<double>(t))) {
      return std::numeric_limits<double>::infinity();
    }
    long double d = t - r;
    diff_sq += d * d;
    ref_sq += r * r;
  }
  return static_cast<double>(std::sqrt(diff_sq / std::max(ref_sq, 1e-300L)));
}

}  // namespace

int main() {
  const int M = 64, N = 64, K = 128;
  std::mt19937_64 rng(20261128ULL);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_real_distribution<double> exp_dist(-4.0, 6.0);

  // 构造跨数量级（含 > 65504 超出原生 FP16 上限的行/列）的科学计算典型测试矩阵
  std::vector<double> A(M * K);
  std::vector<double> B(K * N);
  for (int i = 0; i < M; ++i) {
    double row_scale = std::pow(10.0, exp_dist(rng));  // 最高达 10^6 (> 65504!)
    for (int l = 0; l < K; ++l) {
      A[i * K + l] = normal(rng) * row_scale;
    }
  }
  for (int j = 0; j < N; ++j) {
    double col_scale = std::pow(10.0, exp_dist(rng));
    for (int l = 0; l < K; ++l) {
      B[l * N + j] = normal(rng) * col_scale;
    }
  }

  // 128-bit 扩展精度参考真值
  std::vector<double> C_ref(M * N, 0.0);
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      long double acc = 0.0L;
      for (int l = 0; l < K; ++l) {
        acc += static_cast<long double>(A[i * K + l]) *
               static_cast<long double>(B[l * N + j]);
      }
      C_ref[i * N + j] = static_cast<double>(acc);
    }
  }

  std::cout << "=========================================================================\n";
  std::cout << " 矩阵乘低精度高保真数值重建评测 (M=" << M << ", N=" << N << ", K=" << K
            << ", 含 >1e5 超 FP16 量程元素)\n";
  std::cout << "=========================================================================\n";
  std::cout << std::left << std::setw(24) << "算子档位 / 参数"
            << std::setw(18) << "底层低精GEMM次数"
            << std::setw(20) << "相对Frobenius误差"
            << "有效精度评估\n";
  std::cout << "-------------------------------------------------------------------------\n";

  const mp::GemmTier tiers[] = {
      mp::GemmTier::NATIVE_FP16_ACC32,
      mp::GemmTier::NATIVE_BF16_ACC32,
      mp::GemmTier::NATIVE_FP32,
      mp::GemmTier::OZAKI_FP16_MED,
      mp::GemmTier::CRT_INT8_MED,
      mp::GemmTier::OZAKI_BF16_HIGH,
      mp::GemmTier::OZAKI_FP16_HIGH,
      mp::GemmTier::CRT_INT8_HIGH,
      mp::GemmTier::NATIVE_FP64,
  };

  int failures = 0;
  for (auto tier : tiers) {
    std::vector<double> C_out(M * N, 0.0);
    auto stats = mp::mp_gemm_dispatch(tier, M, N, K, 1.0, A.data(), K, B.data(),
                                      N, 0.0, C_out.data(), N);
    double err = rel_frobenius_error(C_ref, C_out);
    std::string note = "OK";
    if (!std::isfinite(err)) {
      note = "OVERFLOW (Inf/NaN - 原生FP16动态范围溢出!)";
    } else if (err < 1e-14) {
      note = "FP64 双精度级 (~53 bits)";
    } else if (err < 1e-8) {
      note = "超单精度级 (~32-40 bits)";
    } else if (err < 1e-6) {
      note = "FP32 单精度级 (~24 bits)";
    } else {
      note = "BF16 低精度级 (~8 bits)";
    }

    std::cout << std::left << std::setw(24) << mp::gemm_tier_name(tier)
              << std::setw(18) << stats.num_low_prec_gemms
              << std::scientific << std::setprecision(3) << std::setw(20) << err
              << note << "\n";

    // 断言验证：高档位 Ozaki-I 与 CRT 必须达到双精度级 (< 1e-13)，中档位必须显著优于原生 FP32 (< 1e-8)
    if ((tier == mp::GemmTier::CRT_INT8_HIGH ||
         tier == mp::GemmTier::OZAKI_FP16_HIGH) &&
        !(err < 1e-14)) {
      ++failures;
    }
    if (tier == mp::GemmTier::OZAKI_BF16_HIGH && !(err < 1e-13)) {
      ++failures;
    }
    if ((tier == mp::GemmTier::CRT_INT8_MED ||
         tier == mp::GemmTier::OZAKI_FP16_MED) &&
        !(err < 1e-8)) {
      ++failures;
    }
  }

  std::cout << "-------------------------------------------------------------------------\n";
  if (failures > 0) {
    std::cerr << "[FAIL] 存在 " << failures << " 项重建精度未达预期阈值！\n";
    return 1;
  }
  std::cout << "[PASS] Ozaki-I (FP16/BF16) 与 Ozaki-II (INT8 CRT) 全部通过高精度重建校验！\n";
  return 0;
}
