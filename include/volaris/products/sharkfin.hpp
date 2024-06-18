#pragma once

#include "volaris/engine/barrier_mc.hpp"
#include "volaris/products/barrier_product.hpp"
#include "volaris/products/terms.hpp"

namespace volaris::products {

/// 鲨鱼鳍期权（支持单边向上、单边向下及双边敲出，敲出时按存续时间支付年化票息）。
/// 价格、执行价、障碍、票息、网格与 volatility(t, S)
/// 使用统一价格单位（不要求归一化）。
template <std::floating_point Real = double>
class SharkFin : public BarrierProduct<Real> {
public:
  using Terms = SharkFinTerms<Real>;

  /// valuation_time 与观察日使用同一起息日。volatility(t, S)
  /// 接收与网格同单位的标的现价。
  template <engine::Curve<Real> RateCurve, engine::Curve<Real> DivCurve,
            engine::LocalVol<Real> VolModel>
  SharkFin(Real valuation_time, const Terms &terms,
           typename engine::BarrierPDE<Real>::Grid grid, const RateCurve &rate,
           const DivCurve &dividend, const VolModel &volatility,
           std::vector<Real> extra_dates = {}, bool store_surfaces = false) {
    terms.validate(valuation_time);
    const Real K_lower = terms.K_lower;
    const Real K_upper = terms.K_upper;
    const Real B_lower = terms.B_lower;
    const Real B_upper = terms.B_upper;
    const Real c_L = terms.c_L;
    const Real c_U = terms.c_U;
    const Real p_L = terms.p_L;
    const Real p_U = terms.p_U;
    const Real T = terms.time_settle;

    const bool has_lower_barrier = std::isfinite(B_lower);
    const bool has_upper_barrier = std::isfinite(B_upper);
    const bool has_put = has_lower_barrier && (p_L > Real{0});
    const bool has_call = has_upper_barrier && (p_U > Real{0});

    if ((has_lower_barrier &&
         !(grid.min_spot < B_lower && B_lower < grid.max_spot)) ||
        (has_upper_barrier &&
         !(grid.min_spot < B_upper && B_upper < grid.max_spot)))
      throw std::invalid_argument(
          "SharkFin requires min_spot < B_lower < B_upper < max_spot");

    if (has_put && !(grid.min_spot < K_lower && K_lower < grid.max_spot))
      throw std::invalid_argument(
          "SharkFin requires B_lower < K_lower < B_upper inside grid");

    if (has_call && !(grid.min_spot < K_upper && K_upper < grid.max_spot))
      throw std::invalid_argument(
          "SharkFin requires B_lower < K_upper < B_upper inside grid");

    const auto out_dates =
        this->normalize_schedule(terms.time_out, valuation_time, T);

    using PDE = engine::BarrierPDE<Real>;
    const typename PDE::ContinuousBarrier no_continuous_barrier{};
    std::vector<typename PDE::Observation> observations;
    observations.reserve(out_dates.size() + 1);

    for (Real t : out_dates) {
      std::vector<typename PDE::Segment> segments;
      if (has_lower_barrier)
        segments.push_back({.upper_bound = B_lower, .intercept = c_L * t});
      if (has_upper_barrier) {
        segments.push_back({.upper_bound = B_upper,
                            .include_upper = false,
                            .continues = true});
        segments.push_back({.intercept = c_U * t});
      } else {
        segments.push_back({.continues = true});
      }
      observations.push_back({t, std::move(segments)});
    }

    // 到期日自动观察敲出与结算，所有分段均终止。
    // 未敲出收益：p_L * max(K_lower - S, 0) + p_U * max(S - K_upper, 0)。
    std::vector<typename PDE::Segment> maturity;
    if (has_lower_barrier)
      maturity.push_back({.upper_bound = B_lower, .intercept = c_L * T});
    if (has_put)
      maturity.push_back(
          {.upper_bound = K_lower, .slope = -p_L, .intercept = p_L * K_lower});
    if (has_call) {
      if (!has_put || K_lower < K_upper)
        maturity.push_back({.upper_bound = K_upper});
      maturity.push_back({.upper_bound = B_upper,
                          .include_upper = false,
                          .slope = p_U,
                          .intercept = -p_U * K_upper});
      maturity.push_back({.intercept = c_U * T});
    } else if (has_upper_barrier) {
      maturity.push_back({.upper_bound = B_upper, .include_upper = false});
      maturity.push_back({.intercept = c_U * T});
    } else {
      maturity.push_back({});
    }
    observations.push_back({T, std::move(maturity)});

    this->legs_.reserve(1);
    this->legs_.emplace_back(
        valuation_time, std::move(observations), no_continuous_barrier, grid,
        rate, dividend, volatility, std::move(extra_dates), store_surfaces);

    this->accumulate_surfaces();
  }
};

template <std::floating_point Real = double>
class SharkFinMC : public engine::MonteCarloBase<SharkFinMC<Real>, Real> {
  friend class engine::MonteCarloBase<SharkFinMC<Real>, Real>;

public:
  using Terms = SharkFinTerms<Real>;

  explicit SharkFinMC(Terms terms) : terms_(std::move(terms)) {
    terms_.validate();
  }

private:
  using typename engine::MonteCarloBase<SharkFinMC<Real>, Real>::EmptyState;

  Terms terms_;

  Real maturity() const noexcept { return terms_.time_settle; }

  std::vector<engine::MCEvent<Real>> events(Real valuation_time) const {
    if (!(Real{0} <= valuation_time))
      throw std::invalid_argument("valuation_time must be non-negative");
    std::vector<engine::MCEvent<Real>> dates;
    dates.reserve(terms_.time_out.size());
    for (Real t : terms_.time_out)
      dates.push_back({t, engine::EventFlag::KnockOut});
    return dates;
  }

  engine::StepResult<Real> on_observation(engine::EventFlag flag, Real t,
                                          Real spot,
                                          EmptyState) const noexcept {
    if (engine::has_flag(flag, engine::EventFlag::KnockOut)) {
      if (std::isfinite(terms_.B_lower) && spot <= terms_.B_lower)
        return {.cashflow = terms_.c_L * t, .terminated = true};
      if (std::isfinite(terms_.B_upper) && spot >= terms_.B_upper)
        return {.cashflow = terms_.c_U * t, .terminated = true};
    }
    return {};
  }

  Real on_maturity(Real spot, EmptyState state) const noexcept {
    const auto result =
        on_observation(engine::EventFlag::KnockOut, maturity(), spot, state);
    if (result.terminated)
      return result.cashflow;

    Real payoff = Real{0};
    if (std::isfinite(terms_.B_lower))
      payoff += terms_.p_L * std::max(Real{0}, terms_.K_lower - spot);
    if (std::isfinite(terms_.B_upper))
      payoff += terms_.p_U * std::max(Real{0}, spot - terms_.K_upper);
    return payoff;
  }
};

} // namespace volaris::products
