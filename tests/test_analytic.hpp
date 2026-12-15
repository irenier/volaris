#pragma once

#include "volaris/core/common.hpp"

#include <cmath>
#include <numbers>

namespace volaris::test::analytic {

template <typename Real> inline Real normal_pdf(Real x) {
  constexpr Real inv_sqrt_2pi =
      std::numbers::inv_sqrtpi_v<Real> / std::numbers::sqrt2_v<Real>;
  return inv_sqrt_2pi * std::exp(-Real{0.5} * x * x);
}

template <typename Real> inline Real normal_cdf(Real x) {
  return volaris::core::normal_cdf(x);
}

template <typename Real> struct BSResult {
  Real price{};
  Real delta{};
  Real gamma{};
  Real theta{}; // ∂V/∂t (annualized, calendar time)
  Real vega{};  // ∂V/∂σ
};

/// Exact Black-Scholes-Merton price and Greeks with continuous dividend yield
/// q.
template <typename Real>
inline BSResult<Real> bs_european(Real S, Real K, Real r, Real q, Real sigma,
                                  Real T, bool is_call) {
  const Real sqrt_T = std::sqrt(T);
  const Real vol_sqrt_T = sigma * sqrt_T;
  const Real d1 =
      (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_T;
  const Real d2 = d1 - vol_sqrt_T;

  const Real df_q = std::exp(-q * T);
  const Real df_r = std::exp(-r * T);
  const Real pdf_d1 = normal_pdf(d1);

  const Real gamma = df_q * pdf_d1 / (S * vol_sqrt_T);
  const Real vega = S * df_q * pdf_d1 * sqrt_T;
  const Real common_theta = -0.5 * S * df_q * pdf_d1 * sigma / sqrt_T;

  if (is_call) {
    const Real nd1 = normal_cdf(d1);
    const Real nd2 = normal_cdf(d2);
    return {
        .price = S * df_q * nd1 - K * df_r * nd2,
        .delta = df_q * nd1,
        .gamma = gamma,
        .theta = common_theta + q * S * df_q * nd1 - r * K * df_r * nd2,
        .vega = vega,
    };
  } else {
    const Real nmd1 = normal_cdf(-d1);
    const Real nmd2 = normal_cdf(-d2);
    return {
        .price = K * df_r * nmd2 - S * df_q * nmd1,
        .delta = -df_q * nmd1,
        .gamma = gamma,
        .theta = common_theta - q * S * df_q * nmd1 + r * K * df_r * nmd2,
        .vega = vega,
    };
  }
}

/// Exact Black-Scholes Cash-or-Nothing digital option (pays 1 if S_T > K for
/// call, or S_T < K for put).
template <typename Real>
inline Real bs_digital_cash(Real S, Real K, Real r, Real q, Real sigma, Real T,
                            bool is_call) {
  const Real vol_sqrt_T = sigma * std::sqrt(T);
  const Real d2 =
      (std::log(S / K) + (r - q - 0.5 * sigma * sigma) * T) / vol_sqrt_T;
  return std::exp(-r * T) * normal_cdf(is_call ? d2 : -d2);
}

/// Reiner-Rubinstein (1991) closed-form price for continuous single-barrier
/// knock-out options with constant rebate R paid IMMEDIATELY at hit time tau.
/// - is_down == true : down-and-out (requires S > H)
/// - is_down == false: up-and-out   (requires S < H)
template <typename Real>
inline Real continuous_knock_out(Real S, Real K, Real H, Real R, Real r, Real q,
                                 Real sigma, Real T, bool is_call,
                                 bool is_down) {
  if (is_down && S <= H)
    return R;
  if (!is_down && S >= H)
    return R;

  const Real b = r - q;
  const Real s2 = sigma * sigma;
  const Real v = sigma * std::sqrt(T);
  const Real mu = (b - 0.5 * s2) / s2;
  const Real lambda = std::sqrt(mu * mu + 2.0 * r / s2);

  const Real df_q = std::exp(-q * T);
  const Real df_r = std::exp(-r * T);

  const Real x1 = std::log(S / K) / v + (1.0 + mu) * v;
  const Real x2 = std::log(S / H) / v + (1.0 + mu) * v;
  const Real y1 = std::log((H * H) / (S * K)) / v + (1.0 + mu) * v;
  const Real y2 = std::log(H / S) / v + (1.0 + mu) * v;
  const Real z = std::log(H / S) / v + lambda * v;

  const Real hs = H / S;
  const Real hs_2mu = std::pow(hs, 2.0 * mu);
  const Real hs_2mu2 = hs_2mu * hs * hs;

  const Real phi = is_call ? 1.0 : -1.0;
  const Real eta = is_down ? 1.0 : -1.0;

  const Real A = phi * S * df_q * normal_cdf(phi * x1) -
                 phi * K * df_r * normal_cdf(phi * x1 - phi * v);
  const Real B = phi * S * df_q * normal_cdf(phi * x2) -
                 phi * K * df_r * normal_cdf(phi * x2 - phi * v);
  const Real C = phi * S * df_q * hs_2mu2 * normal_cdf(eta * y1) -
                 phi * K * df_r * hs_2mu * normal_cdf(eta * y1 - eta * v);
  const Real D = phi * S * df_q * hs_2mu2 * normal_cdf(eta * y2) -
                 phi * K * df_r * hs_2mu * normal_cdf(eta * y2 - eta * v);
  const Real F = R * (std::pow(hs, mu + lambda) * normal_cdf(eta * z) +
                      std::pow(hs, mu - lambda) *
                          normal_cdf(eta * z - 2.0 * eta * lambda * v));

  if (is_call && is_down) {
    // Down-and-out call
    return (K > H ? (A - C) : (B - D)) + F;
  }
  if (is_call && !is_down) {
    // Up-and-out call
    return (K < H ? (A - B + C - D) : 0.0) + F;
  }
  if (!is_call && is_down) {
    // Down-and-out put
    return (K > H ? (A - B + C - D) : 0.0) + F;
  }
  // Up-and-out put
  return (K < H ? (A - C) : (B - D)) + F;
}

} // namespace volaris::test::analytic
