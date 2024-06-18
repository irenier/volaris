#pragma once

#include "volaris/core/common.hpp"
#include "volaris/engine/barrier_mc.hpp"
#include "volaris/products/barrier_product.hpp"
#include "volaris/products/terms.hpp"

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
  using Terms = VanillaTerms<Real>;

  /// valuation_time 与到期日使用同一起息日。volatility(t, S)
  /// 接收与网格同单位的标的现价。
  template <engine::Curve<Real> RateCurve, engine::Curve<Real> DivCurve,
            engine::LocalVol<Real> VolModel>
  Vanilla(Real valuation_time, const Terms &terms,
          typename engine::BarrierPDE<Real>::Grid grid, const RateCurve &rate,
          const DivCurve &dividend, const VolModel &volatility,
          std::vector<Real> extra_dates = {}, bool store_surfaces = false) {
    terms.validate(valuation_time);
    const Real K = terms.K;
    const Real T = terms.time_settle;
    if (!(grid.min_spot < K && K < grid.max_spot))
      throw std::invalid_argument("Vanilla requires min_spot < K < max_spot");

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

/// 欧式香草期权的蒙特卡洛定价。
template <std::floating_point Real = double>
class VanillaMC : public engine::MonteCarloBase<VanillaMC<Real>, Real> {
  friend engine::MonteCarloBase<VanillaMC<Real>, Real>;

public:
  using Terms = VanillaTerms<Real>;

  explicit VanillaMC(Terms terms) : terms_(std::move(terms)) {
    terms_.validate();
  }

private:
  Terms terms_;

  Real maturity() const noexcept { return terms_.time_settle; }

  std::vector<engine::MCEvent<Real>> events(Real valuation_time) const {
    detail::validate_valuation_time(valuation_time, maturity());
    return {};
  }

  Real on_maturity(
      Real spot,
      typename engine::MonteCarloBase<VanillaMC<Real>, Real>::EmptyState)
      const noexcept {
    return std::max(Real{0},
                    terms_.is_call ? spot - terms_.K : terms_.K - spot);
  }
};

/// 欧式香草期权组合：标的头寸与多条同到期日欧式香草期权的线性组合。
/// 组合终值合并为单条分段线性到期条件，经单次 BarrierPDE 求解。
template <std::floating_point Real = double>
class VanillaPortfolio : public BarrierProduct<Real> {
public:
  using Leg = VanillaLeg<Real>;
  using Terms = VanillaPortfolioTerms<Real>;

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
    terms.validate(valuation_time);
    const Real T = terms.time_settle;

    std::vector<Leg> sorted_legs = terms.legs;
    for (const auto &leg : sorted_legs) {
      if (!(grid.min_spot < leg.K && leg.K < grid.max_spot))
        throw std::invalid_argument(
            "VanillaPortfolio requires min_spot < K < max_spot for all legs");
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

/// 同到期日的组合各腿使用同一条模拟路径结算。
template <std::floating_point Real = double>
class VanillaPortfolioMC
    : public engine::MonteCarloBase<VanillaPortfolioMC<Real>, Real> {
  friend engine::MonteCarloBase<VanillaPortfolioMC<Real>, Real>;

public:
  using Terms = VanillaPortfolioTerms<Real>;

  explicit VanillaPortfolioMC(Terms terms) : terms_(std::move(terms)) {
    terms_.validate();
  }

private:
  Terms terms_;

  Real maturity() const noexcept { return terms_.time_settle; }

  std::vector<engine::MCEvent<Real>> events(Real valuation_time) const {
    detail::validate_valuation_time(valuation_time, maturity());
    return {};
  }

  Real on_maturity(
      Real spot,
      typename engine::MonteCarloBase<VanillaPortfolioMC<Real>,
                                      Real>::EmptyState) const noexcept {
    Real payoff = terms_.underlying_position * spot;
    for (const auto &leg : terms_.legs)
      payoff += leg.position *
                std::max(Real{0}, leg.is_call ? spot - leg.K : leg.K - spot);
    return payoff;
  }
};

} // namespace volaris::products
