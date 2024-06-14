#pragma once

#include <cmath>
#include <concepts>
#include <cstdint>
#include <mdspan>
#include <numbers>
#include <numeric>

namespace volaris {

namespace engine {

template <typename F, typename Real>
concept Curve =
    std::floating_point<Real> && std::regular_invocable<const F &, Real> &&
    std::convertible_to<std::invoke_result_t<const F &, Real>, Real>;

template <typename F, typename Real>
concept LocalVol =
    std::floating_point<Real> &&
    std::regular_invocable<const F &, Real, Real> &&
    std::convertible_to<std::invoke_result_t<const F &, Real, Real>, Real>;

template <std::floating_point Real = double>
using SurfaceView =
    std::mdspan<const Real, std::extents<std::size_t, std::dynamic_extent,
                                         std::dynamic_extent>>;

} // namespace engine

namespace core {

template <typename Real> inline Real normal_cdf(Real x) {
  return Real{0.5} * std::erfc(-x / std::numbers::sqrt2_v<Real>);
}

template <typename Real, engine::Curve<Real> Fn>
inline Real simpson_rule(const Fn &f, Real a, Real b) {
  const Real mid = std::midpoint(a, b);
  return (b - a) * (f(a) + Real{4} * f(mid) + f(b)) / Real{6};
}

/// 在单调递增映射 F 上用牛顿-二分法反解 F(s) = target
template <typename Real, typename Func, typename Deriv>
inline Real newton_bisection(const Func &F, const Deriv &dF, Real target,
                             Real lo, Real hi, Real s, Real tol) {
  const Real eff_tol = tol > Real{0} ? tol : Real{0};
  while (true) {
    const Real residual = F(s) - target;
    if (std::abs(residual) <= eff_tol)
      return s;
    (residual < Real{0} ? lo : hi) = s;

    const Real next = s - residual / dF(s);
    if (lo < next && next < hi) {
      s = next;
    } else {
      if (next == s) {
        // 牛顿步长下溢不足 0.5 ULP：检查相邻浮点值是否已跨过 target，
        // 若已跨过则已达机器精度，否则收紧区间并回退二分。
        const Real adj = std::nextafter(s, residual < Real{0} ? hi : lo);
        if (adj == s)
          return s;
        const Real adj_res = F(adj) - target;
        if (std::abs(adj_res) <= eff_tol)
          return adj;
        if ((adj_res < Real{0}) != (residual < Real{0}))
          return std::abs(residual) <= std::abs(adj_res) ? s : adj;
        (adj_res < Real{0} ? lo : hi) = adj;
      }
      s = std::midpoint(lo, hi);
      if (s == lo || s == hi)
        return s;
    }
  }
}

/// SplitMix64 64 位无状态混合/种子派生函数（Stafford Mix13）。
/// 参考来源：Sebastiano Vigna (Public Domain):
/// https://prng.di.unimi.it/splitmix64.c
constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

} // namespace core
} // namespace volaris