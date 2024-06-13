#pragma once

#include <cmath>
#include <numbers>
#include <numeric>

namespace volaris::core {

template <typename Real> inline Real normal_cdf(Real x) {
  return Real{0.5} * std::erfc(-x / std::numbers::sqrt2_v<Real>);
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
} // namespace volaris::core