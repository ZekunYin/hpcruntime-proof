#pragma once
// =============================================================================
// mp_types.hpp
// 跨三大超算平台（灵晟 Armv9 SVE/SME、曙光 BW1000 HIP、鹏城云脑昇腾毕昇）及通用宿主机的
// 零开销混合精度基础类型抽象与“存储-运算分离”边界转换单头文件。
// =============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(MP_TARGET_SUGON_HIP) && defined(__HIPCC__)
  #include <hip/hip_bf16.h>
  #include <hip/hip_fp16.h>
  #define MP_HOST_DEVICE __host__ __device__ __forceinline__
#else
  #define MP_HOST_DEVICE inline __attribute__((always_inline))
#endif

namespace mp {

// -----------------------------------------------------------------------------
// 1. 精确位级 IEEE-754 Binary16 (FP16) 与 BFloat16 (BF16) 可移植实现
//    - 在目标超算开启硬件原生宏时直接映射到底层硬件半精度类型；
//    - 在通用 x86_64/CPU 开发环境提供 100% 符合 IEEE-754 最近偶数舍入 (RNE) 与溢出语义的
//      紧凑 2 字节存储类型，保证离线敏感度测试与动态溢出检测与真实硬件完全一致。
// -----------------------------------------------------------------------------

#if defined(MP_TARGET_SUGON_HIP) && defined(__HIPCC__)
using fp16_t = __half;
using bf16_t = __hip_bfloat16;
#elif (defined(MP_TARGET_LINESHINE_ARM) || defined(MP_TARGET_ASCEND_BISHENG)) && \
    defined(__aarch64__)
using fp16_t = _Float16;
using bf16_t = __bf16;
#else

struct alignas(2) bf16_t {
  uint16_t bits = 0;

  MP_HOST_DEVICE bf16_t() = default;
  template <typename U, std::enable_if_t<std::is_arithmetic_v<U>, int> = 0>
  MP_HOST_DEVICE explicit bf16_t(U val) noexcept
      : bits(from_float(static_cast<float>(val))) {}

  MP_HOST_DEVICE operator float() const noexcept { return to_float(bits); }
  MP_HOST_DEVICE explicit operator double() const noexcept {
    return static_cast<double>(to_float(bits));
  }

  MP_HOST_DEVICE static uint16_t from_float(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // NaN 传播保持
    if ((u & 0x7fffffffU) > 0x7f800000U) {
      return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    // Round-to-Nearest-Even (RNE)
    uint32_t rounding_bias = 0x00007fffU + ((u >> 16) & 1U);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
  }

  MP_HOST_DEVICE static float to_float(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  }
};

struct alignas(2) fp16_t {
  uint16_t bits = 0;

  MP_HOST_DEVICE fp16_t() = default;
  template <typename U, std::enable_if_t<std::is_arithmetic_v<U>, int> = 0>
  MP_HOST_DEVICE explicit fp16_t(U val) noexcept
      : bits(from_float(static_cast<float>(val))) {}

  MP_HOST_DEVICE operator float() const noexcept { return to_float(bits); }
  MP_HOST_DEVICE explicit operator double() const noexcept {
    return static_cast<double>(to_float(bits));
  }

  MP_HOST_DEVICE static uint16_t from_float(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xffU) - 127 + 15;
    uint32_t mant = u & 0x007fffffU;

    if (exp <= 0) {
      if (exp < -10) {
        return static_cast<uint16_t>(sign);  // 下溢归零
      }
      mant |= 0x00800000U;
      int32_t shift = 14 - exp;
      uint32_t half_bit = 1U << (shift - 1);
      uint32_t mask = (1U << shift) - 1U;
      uint32_t rem = mant & mask;
      uint32_t res = mant >> shift;
      if (rem > half_bit || (rem == half_bit && (res & 1U))) {
        ++res;
      }
      return static_cast<uint16_t>(sign | res);
    } else if (exp == 0xff - 127 + 15) {
      if (mant == 0) {
        return static_cast<uint16_t>(sign | 0x7c00U);  // Inf
      }
      return static_cast<uint16_t>(sign | 0x7e00U | (mant >> 13));  // qNaN
    } else if (exp > 30) {
      return static_cast<uint16_t>(sign | 0x7c00U);  // > 65504 上溢为 Inf
    }

    // 规格化数 RNE 舍入
    uint32_t rem = mant & 0x1fffU;
    uint32_t res_mant = mant >> 13;
    if (rem > 0x1000U || (rem == 0x1000U && (res_mant & 1U))) {
      ++res_mant;
      if (res_mant == 0x0400U) {
        res_mant = 0;
        ++exp;
        if (exp > 30) {
          return static_cast<uint16_t>(sign | 0x7c00U);
        }
      }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                                 res_mant);
  }

  MP_HOST_DEVICE static float to_float(uint16_t h) noexcept {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000U)) << 16;
    uint32_t exp = (h >> 10) & 0x1fU;
    uint32_t mant = h & 0x03ffU;
    uint32_t u = 0;

    if (exp == 0) {
      if (mant == 0) {
        u = sign;
      } else {
        exp = 1;
        while ((mant & 0x0400U) == 0) {
          mant <<= 1;
          --exp;
        }
        mant &= 0x03ffU;
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
      }
    } else if (exp == 31) {
      u = sign | 0x7f800000U | (mant << 13);
    } else {
      u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  }
};

// 支持半精度类型直接作为运算类型时的算术运算符
#define MP_DEFINE_HALF_ARITH(TYPE)                                         \
  MP_HOST_DEVICE TYPE operator+(TYPE a, TYPE b) noexcept {                 \
    return TYPE(static_cast<float>(a) + static_cast<float>(b));            \
  }                                                                        \
  MP_HOST_DEVICE TYPE operator-(TYPE a, TYPE b) noexcept {                 \
    return TYPE(static_cast<float>(a) - static_cast<float>(b));            \
  }                                                                        \
  MP_HOST_DEVICE TYPE operator*(TYPE a, TYPE b) noexcept {                 \
    return TYPE(static_cast<float>(a) * static_cast<float>(b));            \
  }                                                                        \
  MP_HOST_DEVICE TYPE operator/(TYPE a, TYPE b) noexcept {                 \
    return TYPE(static_cast<float>(a) / static_cast<float>(b));            \
  }                                                                        \
  MP_HOST_DEVICE TYPE& operator+=(TYPE& a, TYPE b) noexcept {              \
    a = a + b;                                                             \
    return a;                                                              \
  }                                                                        \
  MP_HOST_DEVICE TYPE& operator-=(TYPE& a, TYPE b) noexcept {              \
    a = a - b;                                                             \
    return a;                                                              \
  }

MP_DEFINE_HALF_ARITH(bf16_t)
MP_DEFINE_HALF_ARITH(fp16_t)
#undef MP_DEFINE_HALF_ARITH

#endif

static_assert(sizeof(fp16_t) == 2, "mp::fp16_t must occupy exactly 2 bytes");
static_assert(sizeof(bf16_t) == 2, "mp::bf16_t must occupy exactly 2 bytes");

// -----------------------------------------------------------------------------
// 2. 双单精度补偿类型 df64_t (Double-Float)
//    针对昇腾 NPU Vector 单元等缺乏快速原生 FP64 的平台，用一对 float (hi, lo)
//    提供 ~48 bits 有效尾数精度的高保真累加与残差计算。
// -----------------------------------------------------------------------------
struct alignas(8) df64_t {
  float hi = 0.0f;
  float lo = 0.0f;

  MP_HOST_DEVICE df64_t() = default;
  MP_HOST_DEVICE df64_t(float v) noexcept : hi(v), lo(0.0f) {}
  MP_HOST_DEVICE df64_t(double v) noexcept {
    hi = static_cast<float>(v);
    lo = static_cast<float>(v - static_cast<double>(hi));
  }
  MP_HOST_DEVICE df64_t(float h, float l) noexcept : hi(h), lo(l) {}

  MP_HOST_DEVICE operator double() const noexcept {
    return static_cast<double>(hi) + static_cast<double>(lo);
  }
  MP_HOST_DEVICE operator float() const noexcept { return hi + lo; }
};

MP_HOST_DEVICE df64_t two_sum(float a, float b) noexcept {
  float s = a + b;
  float v = s - a;
  float e = (a - (s - v)) + (b - v);
  return df64_t(s, e);
}

MP_HOST_DEVICE df64_t operator+(df64_t a, df64_t b) noexcept {
  df64_t s = two_sum(a.hi, b.hi);
  s.lo += (a.lo + b.lo);
  return two_sum(s.hi, s.lo);
}

MP_HOST_DEVICE df64_t operator-(df64_t a, df64_t b) noexcept {
  return a + df64_t(-b.hi, -b.lo);
}

MP_HOST_DEVICE df64_t operator*(df64_t a, df64_t b) noexcept {
  float p = a.hi * b.hi;
  float err = std::fma(a.hi, b.hi, -p);
  err += a.hi * b.lo + a.lo * b.hi;
  return two_sum(p, err);
}

MP_HOST_DEVICE df64_t& operator+=(df64_t& a, df64_t b) noexcept {
  a = a + b;
  return a;
}

// -----------------------------------------------------------------------------
// 3. 存储精度与运算精度解耦的零开销边界转换原语
// -----------------------------------------------------------------------------
template <typename ComputeT, typename StorageT>
MP_HOST_DEVICE ComputeT mp_load(const StorageT& src) noexcept {
  if constexpr (std::is_same_v<ComputeT, StorageT>) {
    return src;
  } else {
    return static_cast<ComputeT>(src);
  }
}

template <typename StorageT, typename ComputeT>
MP_HOST_DEVICE void mp_store(StorageT& dst, ComputeT val) noexcept {
  if constexpr (std::is_same_v<StorageT, ComputeT>) {
    dst = val;
  } else {
    dst = static_cast<StorageT>(val);
  }
}

// Kahan / Neumaier 补偿累加辅助器（保护长时积分与大规模归约不丢失尾数）
template <typename T>
struct CompensatedAccumulator {
  T sum = T(0);
  T err = T(0);

  MP_HOST_DEVICE void add(T val) noexcept {
    T y = val - err;
    T t = sum + y;
    err = (t - sum) - y;
    sum = t;
  }
};

}  // namespace mp

// 兼容 C++ 改写器直接使用的全局类型别名
using mp_fp64 = double;
using mp_fp32 = float;
using mp_df64 = mp::df64_t;
using mp_bf16 = mp::bf16_t;
using mp_fp16 = mp::fp16_t;
using mp::mp_load;
using mp::mp_store;
