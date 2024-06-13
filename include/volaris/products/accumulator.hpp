#pragma once

#include "volaris/products/barrier_product.hpp"
#include <iterator>

namespace volaris::products {

/// 逐期结算型累计期权（累购 AQ / 累沽 DQ）。
/// 价格、执行价、障碍、网格与 volatility(t, S)
/// 使用统一价格单位（不要求归一化）。
template <std::floating_point Real = double>
class Accumulator : public BarrierProduct<Real> {
public:
  struct Terms {
    // 观察日以起息日为零点、按年计；到期日自动观察敲出与交割。
    // 锁定期内只交割不敲出时，将对应日期放入 time_yield 而不放入 time_out。
    std::vector<Real> time_out, time_yield;
    Real time_settle{};
    Real K{};           // 执行价
    Real B_out{};       // 敲出障碍（累购要求 K < B_out，累沽要求 B_out < K）
    Real G{2};          // 亏损侧杠杆倍数（盈利侧为 1，要求 G >= 0）
    bool is_call{true}; // true: 累购（向上敲出），false: 累沽（向下敲出）
    bool overlap_settle{true}; // 敲出与交割重合日触发敲出时，当日是否仍交割
  };

  /// valuation_time 与观察日使用同一起息日。volatility(t, S)
  /// 接收与网格同单位的标的现价。
  template <engine::Curve<Real> RateCurve, engine::Curve<Real> DivCurve,
            engine::LocalVol<Real> VolModel>
  Accumulator(Real valuation_time, const Terms &terms,
              typename engine::BarrierPDE<Real>::Grid grid,
              const RateCurve &rate, const DivCurve &dividend,
              const VolModel &volatility, std::vector<Real> extra_dates = {},
              bool store_surfaces = false) {
    const Real K = terms.K;
    const Real B_out = terms.B_out;
    const Real G = terms.G;
    const Real T = terms.time_settle;
    if (terms.is_call) {
      if (!(grid.min_spot < K && K < B_out && B_out < grid.max_spot))
        throw std::invalid_argument(
            "Call Accumulator requires min_spot < K < B_out < max_spot");
    } else {
      if (!(grid.min_spot < B_out && B_out < K && K < grid.max_spot))
        throw std::invalid_argument(
            "Put Accumulator requires min_spot < B_out < K < max_spot");
    }
    if (!(Real{0} <= valuation_time && valuation_time <= T &&
          std::isfinite(T)) ||
        !std::isfinite(G) || G < Real{0})
      throw std::invalid_argument("Invalid Accumulator terms");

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

} // namespace volaris::products
