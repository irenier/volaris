#pragma once

#include "volaris/engine/barrier_mc.hpp"
#include "volaris/products/barrier_product.hpp"
#include "volaris/products/terms.hpp"
#include <iterator>

namespace volaris::products {

/// 经典雪球。价格、障碍和支付均按初始标的价格 S0 = 1 归一化。
template <std::floating_point Real = double>
class SnowBall : public BarrierProduct<Real> {
public:
  using Terms = SnowBallTerms<Real>;

  /// valuation_time 与观察日使用同一起息日。volatility(t, S) 接收归一化现价。
  template <engine::Curve<Real> RateCurve, engine::Curve<Real> DivCurve,
            engine::LocalVol<Real> VolModel>
  SnowBall(Real valuation_time, const Terms &terms,
           typename engine::BarrierPDE<Real>::Grid grid, const RateCurve &rate,
           const DivCurve &dividend, const VolModel &volatility,
           std::vector<Real> extra_dates = {}, bool store_surfaces = false) {
    terms.validate(valuation_time);
    const Real B_in = terms.B_in;
    const Real B_out = terms.B_out;
    const Real T = terms.time_settle;
    if (!(grid.min_spot < B_in && B_out < grid.max_spot))
      throw std::invalid_argument(
          "Snowball requires min_spot < B_in < 1 < B_out < max_spot");

    // 两条腿共用空间加密中心，以便逐点相加。
    grid.extra_centers.insert(grid.extra_centers.cend(),
                              {B_in, Real{1}, B_out});
    const auto in_dates =
        this->normalize_schedule(terms.time_in, valuation_time, T);
    const auto out_dates =
        this->normalize_schedule(terms.time_out, valuation_time, T);

    using PDE = engine::BarrierPDE<Real>;
    this->legs_.reserve(terms.already_knocked_in ? 1 : 2);
    const typename PDE::ContinuousBarrier no_continuous_barrier{};

    // 第一腿：本金、敲入损失与敲出票息。敲出时支付 margin + c_out * t。
    std::vector<typename PDE::Observation> observations0;
    observations0.reserve(out_dates.size() + 1);
    for (Real t : out_dates) {
      observations0.push_back(
          {t,
           {{.upper_bound = B_out, .include_upper = false, .continues = true},
            {.intercept = terms.margin + terms.c_out * t}}});
    }
    // 到期未敲出时支付 margin - p_in * max(1 - S, 0)。
    observations0.push_back({T,
                             {{.upper_bound = Real{1},
                               .slope = terms.p_in,
                               .intercept = terms.margin - terms.p_in},
                              {.upper_bound = B_out,
                               .include_upper = false,
                               .intercept = terms.margin},
                              {.intercept = terms.margin + terms.c_out * T}}});
    // 敲入日也纳入第一腿的时间网格，使两条腿的半步节点一致。
    auto first_leg_dates = extra_dates;
    first_leg_dates.insert(first_leg_dates.cend(), in_dates.cbegin(),
                           in_dates.cend());
    this->legs_.emplace_back(
        valuation_time, std::move(observations0), no_continuous_barrier, grid,
        rate, dividend, volatility, std::move(first_leg_dates), store_surfaces);

    // 第二腿：未敲入补偿。历史已敲入时本腿价值恒为 0。
    if (!terms.already_knocked_in) {
      std::vector<Real> dates;
      std::set_union(in_dates.cbegin(), in_dates.cend(), out_dates.cbegin(),
                     out_dates.cend(), std::back_inserter(dates));
      std::vector<typename PDE::Observation> observations1;
      observations1.reserve(dates.size() + 1);
      for (Real t : dates) {
        const bool checks_in =
            std::binary_search(in_dates.cbegin(), in_dates.cend(), t);
        const bool checks_out =
            std::binary_search(out_dates.cbegin(), out_dates.cend(), t);
        if (checks_in && checks_out) {
          // 同日观察：仅 B_in < S < B_out 存续。
          observations1.push_back({t,
                                   {{.upper_bound = B_in, .intercept = 0},
                                    {.upper_bound = B_out,
                                     .include_upper = false,
                                     .continues = true},
                                    {.intercept = 0}}});
        } else if (checks_in) {
          // 仅观察敲入：S <= B_in 归零。
          observations1.push_back(
              {t,
               {{.upper_bound = B_in, .intercept = 0}, {.continues = true}}});
        } else {
          // 仅观察敲出：S >= B_out 归零。
          observations1.push_back({t,
                                   {{.upper_bound = B_out,
                                     .include_upper = false,
                                     .continues = true},
                                    {.intercept = 0}}});
        }
      }
      // 到期：两侧触障均为 0。区间内支付 c_div * T + p_in * max(1 - S, 0)。
      const Real coupon = terms.c_div * T;
      observations1.push_back(
          {T,
           {{.upper_bound = B_in, .intercept = 0},
            {.upper_bound = Real{1},
             .slope = -terms.p_in,
             .intercept = coupon + terms.p_in},
            {.upper_bound = B_out, .include_upper = false, .intercept = coupon},
            {.intercept = 0}}});
      this->legs_.emplace_back(
          valuation_time, std::move(observations1), no_continuous_barrier, grid,
          rate, dividend, volatility, std::move(extra_dates), store_surfaces);
    }

    this->accumulate_surfaces();
  }
};

template <std::floating_point Real = double>
class SnowBallMC : public engine::MonteCarloBase<SnowBallMC<Real>, Real> {
  friend class engine::MonteCarloBase<SnowBallMC<Real>, Real>;

public:
  using Terms = SnowBallTerms<Real>;

  explicit SnowBallMC(Terms terms) : terms_(std::move(terms)) {
    terms_.validate();
  }

private:
  Terms terms_;

  Real maturity() const noexcept { return terms_.time_settle; }

  std::vector<engine::MCEvent<Real>> events(Real valuation_time) const {
    if (!(Real{0} <= valuation_time))
      throw std::invalid_argument("valuation_time must be non-negative");
    std::vector<engine::MCEvent<Real>> dates;
    dates.reserve(terms_.time_in.size() + terms_.time_out.size());
    for (Real t : terms_.time_in)
      dates.push_back({t, engine::EventFlag::KnockIn});
    for (Real t : terms_.time_out)
      dates.push_back({t, engine::EventFlag::KnockOut});
    return dates;
  }

  bool init_state() const noexcept { return terms_.already_knocked_in; }

  engine::StepResult<Real> on_observation(engine::EventFlag flag, Real t,
                                          Real spot,
                                          bool &knocked_in) const noexcept {
    if (engine::has_flag(flag, engine::EventFlag::KnockOut) &&
        spot >= terms_.B_out) {
      return {.cashflow = terms_.margin + terms_.c_out * t, .terminated = true};
    }
    if (engine::has_flag(flag, engine::EventFlag::KnockIn) &&
        spot <= terms_.B_in) {
      knocked_in = true;
    }
    return {};
  }

  Real on_maturity(Real spot, bool knocked_in) const noexcept {
    const auto res =
        on_observation(engine::EventFlag::KnockIn | engine::EventFlag::KnockOut,
                       maturity(), spot, knocked_in);
    if (res.terminated)
      return res.cashflow;
    if (knocked_in)
      return terms_.margin - terms_.p_in * std::max(Real{1} - spot, Real{0});
    else
      return terms_.margin + terms_.c_div * maturity();
  }
};

} // namespace volaris::products
