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
static Real newton_bisection(const Func &F, const Deriv &dF, Real target,
                             Real lo, Real hi, Real s, Real tol) {
  while (true) {
    const Real residual = F(s) - target;
    if (residual == 0)
      return s;
    (residual < 0 ? lo : hi) = s;

    const Real step = residual / dF(s);
    const Real next = s - step;
    if (next == s)
      return s;
    if (lo < next && next < hi) {
      s = next;
      if (std::abs(step) <= tol)
        return s;
    } else {
      s = std::midpoint(lo, hi);
      if (s == lo || s == hi)
        return s;
    }
  }
}
} // namespace volaris::core