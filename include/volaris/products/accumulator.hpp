#pragma once

#include "volaris/engine/barrier_mc.hpp"
#include "volaris/products/barrier_product.hpp"
#include "volaris/products/terms.hpp"
#include <iterator>

namespace volaris::products {

/// 逐期结算型累计期权（累购 AQ / 累沽 DQ）。
/// 价格、执行价、障碍、网格与 volatility(t, S)
/// 使用统一价格单位（不要求归一化）。
template <std::floating_point Real = double>
class Accumulator : public BarrierProduct<Real> {
public:
  using Terms = AccumulatorTerms<Real>;

  /// valuation_time 与观察日使用同一起息日。volatility(t, S)
  /// 接收与网格同单位的标的现价。
  template <engine::Curve<Real> RateCurve, engine::Curve<Real> DivCurve,
            engine::LocalVol<Real> VolModel>
  Accumulator(Real valuation_time, const Terms &terms,
              typename engine::BarrierPDE<Real>::Grid grid,
              const RateCurve &rate, const DivCurve &dividend,
              const VolModel &volatility, std::vector<Real> extra_dates = {},
              bool store_surfaces = false) {
    terms.validate(valuation_time);
    const Real K = terms.K;
    const Real B_out = terms.B_out;
    const Real G = terms.G;
    const Real T = terms.time_settle;
    if (terms.is_call) {
      if (!(grid.min_spot < K && B_out < grid.max_spot))
        throw std::invalid_argument(
            "Call Accumulator requires min_spot < K < B_out < max_spot");
    } else {
      if (!(grid.min_spot < B_out && K < grid.max_spot))
        throw std::invalid_argument(
            "Put Accumulator requires min_spot < B_out < K < max_spot");
    }

    const auto out_dates =
        this->normalize_schedule(terms.time_out, valuation_time, T);
    const auto yield_dates =
        this->normalize_schedule(terms.time_yield, valuation_time, T);

    std::vector<Real> dates;
    std::set_union(out_dates.cbegin(), out_dates.cend(), yield_dates.cbegin(),
                   yield_dates.cend(), std::back_inserter(dates));

    using PDE = engine::BarrierPDE<Real>;
    const typename PDE::ContinuousBarrier no_continuous_barrier{};
    std::vector<typename PDE::Observation> observations;
    observations.reserve(dates.size() + 1);

    for (Real t : dates) {
      const bool checks_out =
          std::binary_search(out_dates.cbegin(), out_dates.cend(), t);
      const bool checks_yield =
          std::binary_search(yield_dates.cbegin(), yield_dates.cend(), t);
      std::vector<typename PDE::Segment> segments;
      if (terms.is_call) {
        if (checks_out && checks_yield) {
          // 累购重合日：S < K 交割 G 份，K <= S < B_out 交割 1 份，S >= B_out
          // 敲出。
          segments = {
              {.upper_bound = K,
               .include_upper = false,
               .continues = true,
               .slope = G,
               .intercept = -G * K},
              {.upper_bound = B_out,
               .include_upper = false,
               .continues = true,
               .slope = Real{1},
               .intercept = -K},
              terms.overlap_settle
                  ? typename PDE::Segment{.slope = Real{1}, .intercept = -K}
                  : typename PDE::Segment{}};
        } else if (checks_yield) {
          // 仅交割（例如锁定期内）：S < K 交割 G 份，S >= K 交割 1 份。
          segments = {{.upper_bound = K,
                       .include_upper = false,
                       .continues = true,
                       .slope = G,
                       .intercept = -G * K},
                      {.continues = true, .slope = Real{1}, .intercept = -K}};
        } else {
          // 仅观察敲出：S >= B_out 敲出归零。
          segments = {
              {.upper_bound = B_out, .include_upper = false, .continues = true},
              {}};
        }
      } else {
        if (checks_out && checks_yield) {
          // 累沽重合日：S <= B_out 敲出，B_out < S <= K 交割 1 份，S > K 交割 G
          // 份。
          segments = {terms.overlap_settle
                          ? typename PDE::Segment{.upper_bound = B_out,
                                                  .slope = Real{-1},
                                                  .intercept = K}
                          : typename PDE::Segment{.upper_bound = B_out},
                      {.upper_bound = K,
                       .continues = true,
                       .slope = Real{-1},
                       .intercept = K},
                      {.continues = true, .slope = -G, .intercept = G * K}};
        } else if (checks_yield) {
          // 仅交割（例如锁定期内）：S <= K 交割 1 份，S > K 交割 G 份。
          segments = {{.upper_bound = K,
                       .continues = true,
                       .slope = Real{-1},
                       .intercept = K},
                      {.continues = true, .slope = -G, .intercept = G * K}};
        } else {
          // 仅观察敲出：S <= B_out 敲出归零。
          segments = {{.upper_bound = B_out}, {.continues = true}};
        }
      }
      observations.push_back({t, std::move(segments)});
    }

    // 到期日自动观察敲出与交割，所有分段均终止结算。
    std::vector<typename PDE::Segment> maturity;
    if (terms.is_call) {
      maturity.push_back({.upper_bound = K,
                          .include_upper = false,
                          .slope = G,
                          .intercept = -G * K});
      if (terms.overlap_settle) {
        maturity.push_back({.slope = Real{1}, .intercept = -K});
      } else {
        maturity.push_back({.upper_bound = B_out,
                            .include_upper = false,
                            .slope = Real{1},
                            .intercept = -K});
        maturity.push_back({});
      }
    } else {
      if (terms.overlap_settle) {
        maturity.push_back(
            {.upper_bound = K, .slope = Real{-1}, .intercept = K});
      } else {
        maturity.push_back({.upper_bound = B_out});
        maturity.push_back(
            {.upper_bound = K, .slope = Real{-1}, .intercept = K});
      }
      maturity.push_back({.slope = -G, .intercept = G * K});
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
class AccumulatorMC : public engine::MonteCarloBase<AccumulatorMC<Real>, Real> {
  friend class engine::MonteCarloBase<AccumulatorMC<Real>, Real>;

public:
  using Terms = AccumulatorTerms<Real>;

  explicit AccumulatorMC(Terms terms) : terms_(std::move(terms)) {
    terms_.validate();
  }

private:
  using typename engine::MonteCarloBase<AccumulatorMC<Real>, Real>::EmptyState;

  Terms terms_;

  Real maturity() const noexcept { return terms_.time_settle; }

  std::vector<engine::MCEvent<Real>> events(Real valuation_time) const {
    if (!(Real{0} <= valuation_time))
      throw std::invalid_argument("valuation_time must be non-negative");
    std::vector<engine::MCEvent<Real>> dates;
    dates.reserve(terms_.time_out.size() + terms_.time_yield.size());
    for (Real t : terms_.time_out)
      dates.push_back({t, engine::EventFlag::KnockOut});
    for (Real t : terms_.time_yield)
      dates.push_back({t, engine::EventFlag::Yield});
    return dates;
  }

  // 判断是否触发敲出障碍。
  bool hit_knock_out(Real spot) const noexcept {
    return terms_.is_call ? spot >= terms_.B_out : spot <= terms_.B_out;
  }

  // 当期交割现金流。
  Real yield_cashflow(Real spot) const noexcept {
    if (terms_.is_call) {
      // 累购：S < K 交割 G 份；S >= K 交割 1 份。
      return std::max(Real{0}, spot - terms_.K) -
             terms_.G * std::max(Real{0}, terms_.K - spot);
    } else {
      // 累沽：S <= K 交割 1 份；S > K 交割 G 份。
      return std::max(Real{0}, terms_.K - spot) -
             terms_.G * std::max(Real{0}, spot - terms_.K);
    }
  }

  engine::StepResult<Real> on_observation(engine::EventFlag flag, Real,
                                          Real spot,
                                          EmptyState) const noexcept {

    const bool checks_out = engine::has_flag(flag, engine::EventFlag::KnockOut);
    const bool checks_yield = engine::has_flag(flag, engine::EventFlag::Yield);
    const bool knocked_out = checks_out && hit_knock_out(spot);

    if (!checks_yield) {
      // 仅敲出观察日：触障即终止，不产生当期交割现金流。
      return {.terminated = knocked_out};
    }

    if (knocked_out && !terms_.overlap_settle) {
      // 敲出与交割重合，敲出优先，不执行当期交割。
      return {.terminated = true};
    }

    // 正常交割，或者 overlap_settle=true 时敲出日仍执行交割。
    return {.cashflow = yield_cashflow(spot), .terminated = knocked_out};
  }

  Real on_maturity(Real spot, EmptyState state) const noexcept {
    // 到期日自动同时观察敲出和交割。
    const auto res =
        on_observation(engine::EventFlag::KnockOut | engine::EventFlag::Yield,
                       maturity(), spot, state);

    return res.cashflow;
  }
};

} // namespace volaris::products
