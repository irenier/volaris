#pragma once

#include "volaris/core/common.hpp"
#include <cmath>

namespace volaris {

template <typename Real>
inline Real european_call_price(Real S, Real K, Real r, Real Sigma, Real T) {
  Real d1 = (std::log(S / K) + (r + Real{0.5} * Sigma * Sigma) * T) /
            (Sigma * std::sqrt(T));
  Real d2 = d1 - Sigma * std::sqrt(T);
  return S * core::normal_cdf(d1) - K * std::exp(-r * T) * core::normal_cdf(d2);
}

template <typename Real>
inline Real european_put_price(Real S, Real K, Real r, Real Sigma, Real T) {
  Real d1 = (std::log(S / K) + (r + Real{0.5} * Sigma * Sigma) * T) /
            (Sigma * std::sqrt(T));
  Real d2 = d1 - Sigma * std::sqrt(T);
  return K * std::exp(-r * T) * core::normal_cdf(-d2) -
         S * core::normal_cdf(-d1);
}
} // namespace volaris