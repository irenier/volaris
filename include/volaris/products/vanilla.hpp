#pragma once

#include "volaris/core/common.hpp"
#include "volaris/products/barrier_product.hpp"

namespace volaris::products {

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

/// 欧式香草期权。价格、执行价、网格与 volatility(t, S)
/// 使用统一价格单位（不要求归一化）。
template <std::floating_point Real = double>
class Vanilla : public BarrierProduct<Real> {
public:
  struct Terms {
    Real time_settle{}; // 到期日
    Real K{};           // 执行价
    bool is_call{true}; // true: 看涨，false: 看跌
  };

  /// valuation_time 与到期日使用同一起息日。volatility(t, S)
  /// 接收与网格同单位的标的现价。
  template <engine::Curve<Real> RateCurve, engine::Curve<Real> DivCurve,
            engine::LocalVol<Real> VolModel>
  Vanilla(Real valuation_time, const Terms &terms,
          typename engine::BarrierPDE<Real>::Grid grid, const RateCurve &rate,
          const DivCurve &dividend, const VolModel &volatility,
          std::vector<Real> extra_dates = {}, bool store_surfaces = false) {
    const Real K = terms.K;
    const Real T = terms.time_settle;
    if (!(grid.min_spot < K && K < grid.max_spot))
      throw std::invalid_argument("Vanilla requires min_spot < K < max_spot");
    if (!(Real{0} <= valuation_time && valuation_time <= T && std::isfinite(T)))
      throw std::invalid_argument("Invalid Vanilla terms");

    using PDE = engine::BarrierPDE<Real>;
    const typename PDE::ContinuousBarrier no_continuous_barrier{};

    std::vector<typename PDE::Segment> segments;
    if (terms.is_call) {
      // Call: (S - K)^+
      segments = {{.upper_bound = K}, {.slope = Real{1}, .intercept = -K}};
    } else {
      // Put: (K - S)^+
      segments = {{.upper_bound = K, .slope = Real{-1}, .intercept = K}, {}};
    }

    std::vector<typename PDE::Observation> observations{
        {T, std::move(segments)}};
    this->legs_.reserve(1);
    this->legs_.emplace_back(
        valuation_time, std::move(observations), no_continuous_barrier, grid,
        rate, dividend, volatility, std::move(extra_dates), store_surfaces);

    this->accumulate_surfaces();
  }
};

/// 欧式香草期权组合：标的头寸与多条同到期日欧式香草期权的线性组合。
/// 组合终值合并为单条分段线性到期条件，经单次 BarrierPDE 求解。
template <std::floating_point Real = double>
class VanillaPortfolio : public BarrierProduct<Real> {
public:
  struct Leg {
    Real K{};           // 执行价
    bool is_call{true}; // true: 看涨，false: 看跌
    Real position{1};   // 持仓数量（正为多头，负为空头）
  };

  struct Terms {
    Real time_settle{};         // 到期日
    Real underlying_position{}; // 标的资产头寸 n_S
    std::vector<Leg> legs;      // 欧式香草期权腿

    /// 价差（Spread）：eps * (C_{K_low} - C_{K_high})，要求 K_low < K_high。
    static Terms spread(Real time_settle, Real K_low, Real K_high,
                        bool is_call = true) {
      if (!(K_low < K_high))
        throw std::invalid_argument("Spread requires K_low < K_high");
      const Real eps = is_call ? Real{1} : Real{-1};
      return {.time_settle = time_settle,
              .legs = {{.K = K_low, .is_call = true, .position = eps},
                       {.K = K_high, .is_call = true, .position = -eps}}};
    }

    /// 蝶式（Butterfly）：eps * (C_{K_low} - 2 C_{K_mid} + C_{K_high})。
    static Terms butterfly(Real time_settle, Real K_low, Real K_mid,
                           Real K_high, bool is_call = true) {
      if (!(K_low < K_mid && K_mid < K_high))
        throw std::invalid_argument(
            "Butterfly requires K_low < K_mid < K_high");
      const Real eps = is_call ? Real{1} : Real{-1};
      return {
          .time_settle = time_settle,
          .legs = {{.K = K_low, .is_call = true, .position = eps},
                   {.K = K_mid, .is_call = true, .position = -Real{2} * eps},
                   {.K = K_high, .is_call = true, .position = eps}}};
    }

    /// 宽跨式（Strangle，PriceLib 口径）：eps * (C_{K_low} + C_{K_high})。
    static Terms strangle(Real time_settle, Real K_low, Real K_high,
                          bool is_call = true) {
      if (!(K_low < K_high))
        throw std::invalid_argument("Strangle requires K_low < K_high");
      const Real eps = is_call ? Real{1} : Real{-1};
      return {.time_settle = time_settle,
              .legs = {{.K = K_low, .is_call = true, .position = eps},
                       {.K = K_high, .is_call = true, .position = eps}}};
    }

    /// 跨式（Straddle）：eps * (P_K + C_K)。
    static Terms straddle(Real time_settle, Real K, bool is_call = true) {
      const Real eps = is_call ? Real{1} : Real{-1};
      return {.time_settle = time_settle,
              .legs = {{.K = K, .is_call = false, .position = eps},
                       {.K = K, .is_call = true, .position = eps}}};
    }

    /// 鹰式（Condor）：eps * (C_{K1} - C_{K2} - C_{K3} + C_{K4})。
    static Terms condor(Real time_settle, Real K1, Real K2, Real K3, Real K4,
                        bool is_call = true) {
      if (!(K1 < K2 && K2 < K3 && K3 < K4))
        throw std::invalid_argument("Condor requires K1 < K2 < K3 < K4");
      const Real eps = is_call ? Real{1} : Real{-1};
      return {.time_settle = time_settle,
              .legs = {{.K = K1, .is_call = true, .position = eps},
                       {.K = K2, .is_call = true, .position = -eps},
                       {.K = K3, .is_call = true, .position = -eps},
                       {.K = K4, .is_call = true, .position = eps}}};
    }

    /// 折价看涨（DiscountCall）：C_{K_low} - participation * C_K。
    static Terms discount_call(Real time_settle, Real K, Real participation,
                               Real K_low) {
      if (!std::isfinite(participation))
        throw std::invalid_argument("Invalid DiscountCall participation");
      return {.time_settle = time_settle,
              .legs = {{.K = K_low, .is_call = true, .position = Real{1}},
                       {.K = K, .is_call = true, .position = -participation}}};
    }

    /// 折价看涨（默认低执行价 K_low = participation * K）。
    static Terms discount_call(Real time_settle, Real K, Real participation) {
      return discount_call(time_settle, K, participation, participation * K);
    }

    /// 领式（Collar）：S_T + eps * (C_{K_low} - C_{K_high})。
    static Terms collar(Real time_settle, Real K_low, Real K_high,
                        bool is_call = true) {
      if (!(K_low < K_high))
        throw std::invalid_argument("Collar requires K_low < K_high");
      const Real eps = is_call ? Real{1} : Real{-1};
      return {.time_settle = time_settle,
              .underlying_position = Real{1},
              .legs = {{.K = K_low, .is_call = true, .position = eps},
                       {.K = K_high, .is_call = true, .position = -eps}}};
    }

    /// 风险反转（RiskReversal，PriceLib 口径）：eps * (C_{K_high} -
    /// C_{K_low})。
    static Terms risk_reversal(Real time_settle, Real K_low, Real K_high,
                               bool is_call = true) {
      if (!(K_low < K_high))
        throw std::invalid_argument("RiskReversal requires K_low < K_high");
      const Real eps = is_call ? Real{1} : Real{-1};
      return {.time_settle = time_settle,
              .legs = {{.K = K_high, .is_call = true, .position = eps},
                       {.K = K_low, .is_call = true, .position = -eps}}};
    }
  };

  /// valuation_time 与到期日使用同一起息日。volatility(t, S)
  /// 接收与网格同单位的标的现价。
  template <engine::Curve<Real> RateCurve, engine::Curve<Real> DivCurve,
            engine::LocalVol<Real> VolModel>
  VanillaPortfolio(Real valuation_time, const Terms &terms,
                   typename engine::BarrierPDE<Real>::Grid grid,
                   const RateCurve &rate, const DivCurve &dividend,
                   const VolModel &volatility,
                   std::vector<Real> extra_dates = {},
                   bool store_surfaces = false) {
    const Real T = terms.time_settle;
    if (!(Real{0} <= valuation_time && valuation_time <= T &&
          std::isfinite(T)) ||
        !std::isfinite(terms.underlying_position))
      throw std::invalid_argument("Invalid VanillaPortfolio terms");

    std::vector<Leg> sorted_legs = terms.legs;
    for (const auto &leg : sorted_legs) {
      if (!(grid.min_spot < leg.K && leg.K < grid.max_spot))
        throw std::invalid_argument(
            "VanillaPortfolio requires min_spot < K < max_spot for all legs");
      if (!std::isfinite(leg.position))
        throw std::invalid_argument("Invalid VanillaPortfolio leg position");
    }

    std::sort(sorted_legs.begin(), sorted_legs.end(),
              [](const Leg &a, const Leg &b) { return a.K < b.K; });

    // 初始斜率与截距对应 S <= min(K) 区间：
    // 标的贡献 n_S * S；Put 贡献 n_j * (K_j - S)；Call 贡献 0。
    Real slope = terms.underlying_position;
    Real intercept = Real{0};
    for (const auto &leg : sorted_legs) {
      if (!leg.is_call) {
        slope -= leg.position;
        intercept += leg.position * leg.K;
      }
    }

    using PDE = engine::BarrierPDE<Real>;
    std::vector<typename PDE::Segment> segments;
    for (std::size_t i = 0; i < sorted_legs.size();) {
      const Real k = sorted_legs[i].K;
      segments.push_back(
          {.upper_bound = k, .slope = slope, .intercept = intercept});
      // 跨过 S = k 时，无论 Call 或 Put，斜率变化 +n_j、截距变化 -n_j * k。
      while (i < sorted_legs.size() && sorted_legs[i].K == k) {
        slope += sorted_legs[i].position;
        intercept -= sorted_legs[i].position * k;
        ++i;
      }
    }
    segments.push_back({.slope = slope, .intercept = intercept});

    std::vector<typename PDE::Observation> observations{
        {T, std::move(segments)}};
    const typename PDE::ContinuousBarrier no_continuous_barrier{};
    this->legs_.reserve(1);
    this->legs_.emplace_back(
        valuation_time, std::move(observations), no_continuous_barrier, grid,
        rate, dividend, volatility, std::move(extra_dates), store_surfaces);

    this->accumulate_surfaces();
  }
};

} // namespace volaris::products
