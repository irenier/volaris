#pragma once

#include "volaris/engine/barrier_mc.hpp"
#include "volaris/products/barrier_product.hpp"
#include "volaris/products/terms.hpp"
#include <iterator>

namespace volaris::products {

/// 经典凤凰。价格、障碍和支付均按初始标的价格 S0 = 1 归一化。
template <std::floating_point Real = double>
class Phoenix : public BarrierProduct<Real> {
public:
  using Terms = PhoenixTerms<Real>;

  /// valuation_time 与观察日使用同一起息日。volatility(t, S) 接收归一化现价。
  template <engine::Curve<Real> RateCurve, engine::Curve<Real> DivCurve,
            engine::LocalVol<Real> VolModel>
  Phoenix(Real valuation_time, const Terms &terms,
          typename engine::BarrierPDE<Real>::Grid grid, const RateCurve &rate,
          const DivCurve &dividend, const VolModel &volatility,
          std::vector<Real> extra_dates = {}, bool store_surfaces = false) {
    terms.validate(valuation_time);
    const Real B_in = terms.B_in;
    const Real B_out = terms.B_out;
    const Real B_yield = terms.B_yield;
    const Real T = terms.time_settle;
    const bool has_yield_barrier = (B_yield > Real{0});
    if (!(grid.min_spot < B_in && B_out < grid.max_spot))
      throw std::invalid_argument(
          "Phoenix requires min_spot < B_in < 1 <= B_out < max_spot");
    if (has_yield_barrier && !(grid.min_spot < B_yield))
      throw std::invalid_argument(
          "Phoenix requires B_yield == 0 or min_spot < B_yield < 1");

    // 两条腿共用空间加密中心，以便逐点相加。
    grid.extra_centers.insert(grid.extra_centers.cend(),
                              {B_in, Real{1}, B_out});
    if (has_yield_barrier)
      grid.extra_centers.push_back(B_yield);

    const auto in_dates =
        this->normalize_schedule(terms.time_in, valuation_time, T);
    const auto out_dates =
        this->normalize_schedule(terms.time_out, valuation_time, T);
    const auto yield_dates =
        this->normalize_schedule(terms.time_yield, valuation_time, T);

    using PDE = engine::BarrierPDE<Real>;
    this->legs_.reserve(terms.already_knocked_in ? 1 : 2);
    const typename PDE::ContinuousBarrier no_continuous_barrier{};

    // 第一腿：已敲入状态（本金、敲入损失、每期固定派息与敲出兑付）。
    std::vector<Real> leg0_dates;
    std::set_union(out_dates.cbegin(), out_dates.cend(), yield_dates.cbegin(),
                   yield_dates.cend(), std::back_inserter(leg0_dates));
    std::vector<typename PDE::Observation> observations0;
    observations0.reserve(leg0_dates.size() + 1);
    for (Real t : leg0_dates) {
      const bool checks_out =
          std::binary_search(out_dates.cbegin(), out_dates.cend(), t);
      const bool checks_yield =
          std::binary_search(yield_dates.cbegin(), yield_dates.cend(), t);
      std::vector<typename PDE::Segment> segments;
      if (checks_out && checks_yield) {
        if (has_yield_barrier)
          segments.push_back({.upper_bound = B_yield,
                              .include_upper = false,
                              .continues = true});
        segments.push_back({.upper_bound = B_out,
                            .include_upper = false,
                            .continues = true,
                            .intercept = terms.c});
        segments.push_back({.intercept = terms.margin + terms.c});
      } else if (checks_yield) {
        // 仅观察派息（例如锁定期内）：S >= B_yield 派息 c，继续存续。
        if (has_yield_barrier)
          segments.push_back({.upper_bound = B_yield,
                              .include_upper = false,
                              .continues = true});
        segments.push_back({.continues = true, .intercept = terms.c});
      } else {
        // 仅观察敲出：S >= B_out 返还本金 margin。
        segments = {
            {.upper_bound = B_out, .include_upper = false, .continues = true},
            {.intercept = terms.margin}};
      }
      observations0.push_back({t, std::move(segments)});
    }
    // 到期支付：margin - p_in * max(1 - S, 0) + c * 1_{S >= B_yield}。
    // 因 B_yield < 1 <= B_out，S >= B_out 时敲入损失为 0，与到期敲出兑付一致。
    std::vector<typename PDE::Segment> maturity0;
    if (has_yield_barrier)
      maturity0.push_back({.upper_bound = B_yield,
                           .include_upper = false,
                           .slope = terms.p_in,
                           .intercept = terms.margin - terms.p_in});
    maturity0.push_back({.upper_bound = Real{1},
                         .slope = terms.p_in,
                         .intercept = terms.margin + terms.c - terms.p_in});
    maturity0.push_back({.intercept = terms.margin + terms.c});
    observations0.push_back({T, std::move(maturity0)});

    // 敲入日也纳入第一腿的时间网格，使两条腿的半步节点一致。
    auto first_leg_dates = extra_dates;
    first_leg_dates.insert(first_leg_dates.cend(), in_dates.cbegin(),
                           in_dates.cend());
    this->legs_.emplace_back(
        valuation_time, std::move(observations0), no_continuous_barrier, grid,
        rate, dividend, volatility, std::move(first_leg_dates), store_surfaces);

    // 第二腿：未敲入补偿（V_NoKI - V_KI）。派息与敲入状态无关，本腿中完全抵消。
    // 历史已敲入时本腿价值恒为 0。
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
      // 到期：S <= B_in 或 S > 1 均为 0；(B_in, 1] 内支付 p_in * (1 - S)（S = 1
      // 处为 0）。
      observations1.push_back({T,
                               {{.upper_bound = B_in, .intercept = 0},
                                {.upper_bound = Real{1},
                                 .slope = -terms.p_in,
                                 .intercept = terms.p_in},
                                {.intercept = 0}}});
      // 派息日也纳入第二腿的时间网格，使两条腿的半步节点一致。
      auto second_leg_dates = std::move(extra_dates);
      second_leg_dates.insert(second_leg_dates.cend(), yield_dates.cbegin(),
                              yield_dates.cend());
      this->legs_.emplace_back(valuation_time, std::move(observations1),
                               no_continuous_barrier, grid, rate, dividend,
                               volatility, std::move(second_leg_dates),
                               store_surfaces);
    }

    this->accumulate_surfaces();
  }
};

template <std::floating_point Real = double>
class PhoenixMC : public engine::MonteCarloBase<PhoenixMC<Real>, Real> {
  friend class engine::MonteCarloBase<PhoenixMC<Real>, Real>;

public:
  using Terms = PhoenixTerms<Real>;

  explicit PhoenixMC(Terms terms) : terms_(std::move(terms)) {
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
    for (Real t : terms_.time_yield)
      dates.push_back({t, engine::EventFlag::Yield});
    return dates;
  }

  bool init_state() const noexcept { return terms_.already_knocked_in; }

  engine::StepResult<Real> on_observation(engine::EventFlag flag, Real /*t*/,
                                          Real spot,
                                          bool &knocked_in) const noexcept {
    const Real coupon = engine::has_flag(flag, engine::EventFlag::Yield) &&
                                spot >= terms_.B_yield
                            ? terms_.c
                            : Real{0};
    if (engine::has_flag(flag, engine::EventFlag::KnockOut) &&
        spot >= terms_.B_out) {
      return {.cashflow = terms_.margin + coupon, .terminated = true};
    }
    if (engine::has_flag(flag, engine::EventFlag::KnockIn) &&
        spot <= terms_.B_in) {
      knocked_in = true;
    }
    return {.cashflow = coupon};
  }

  Real on_maturity(Real spot, bool knocked_in) const noexcept {
    const auto res = on_observation(engine::EventFlag::KnockIn |
                                        engine::EventFlag::KnockOut |
                                        engine::EventFlag::Yield,
                                    maturity(), spot, knocked_in);
    if (res.terminated)
      return res.cashflow;
    if (knocked_in)
      return terms_.margin + res.cashflow -
             terms_.p_in * std::max(Real{1} - spot, Real{0});
    else
      return terms_.margin + res.cashflow;
  }
};

} // namespace volaris::products
