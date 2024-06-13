#pragma once

#include "volaris/products/barrier_product.hpp"

namespace volaris::products {

/// 气囊。价格、执行价、障碍、网格与 volatility(t, S)
/// 使用统一价格单位（不要求归一化）。
template <std::floating_point Real = double>
class Airbag : public BarrierProduct<Real> {
public:
  struct Terms {
    // 观察日以起息日为零点、按年计；到期日自动观察敲入。
    std::vector<Real> time_in;
    Real time_settle{};
    Real K{};                       // 执行价 K > B_in
    Real B_in{};                    // 敲入价
    Real p_in{1};                   // 敲入后的下跌参与率
    Real p_call{1};                 // 未敲入的上涨参与率
    Real p_reset{1};                // 敲入后重置的上涨参与率
    bool already_knocked_in{false}; // 估值日观察前的历史敲入状态
  };

  /// valuation_time 与观察日使用同一起息日。volatility(t, S)
  /// 接收与网格同单位的标的现价。
  template <engine::Curve<Real> RateCurve, engine::Curve<Real> DivCurve,
            engine::LocalVol<Real> VolModel>
  Airbag(Real valuation_time, const Terms &terms,
         typename engine::BarrierPDE<Real>::Grid grid, const RateCurve &rate,
         const DivCurve &dividend, const VolModel &volatility,
         std::vector<Real> extra_dates = {}, bool store_surfaces = false) {
    const Real K = terms.K;
    const Real B_in = terms.B_in;
    const Real T = terms.time_settle;
    if (!(grid.min_spot < B_in && B_in < K && K < grid.max_spot))
      throw std::invalid_argument(
          "Airbag requires min_spot < B_in < K < max_spot");
    if (!(Real{0} <= valuation_time && valuation_time <= T &&
          std::isfinite(T)) ||
        !std::isfinite(terms.p_in) || !std::isfinite(terms.p_call) ||
        !std::isfinite(terms.p_reset))
      throw std::invalid_argument("Invalid Airbag terms");

    // 两条腿共用空间加密中心，以便逐点相加。
    grid.extra_centers.insert(grid.extra_centers.cend(), {B_in, K});
    const auto in_dates =
        this->normalize_schedule(terms.time_in, valuation_time, T);

    using PDE = engine::BarrierPDE<Real>;
    this->legs_.reserve(terms.already_knocked_in ? 1 : 2);
    const typename PDE::ContinuousBarrier no_continuous_barrier{};

    // 两条腿共用时间网格
    std::vector<Real> leg_dates = extra_dates;
    leg_dates.insert(leg_dates.cend(), in_dates.cbegin(), in_dates.cend());

    // 第一腿：已敲入状态（纯欧式组合）
    std::vector<typename PDE::Observation> observations0{
        {T,
         {{.upper_bound = K, .slope = terms.p_in, .intercept = -terms.p_in * K},
          {.slope = terms.p_reset, .intercept = -terms.p_reset * K}}}};
    this->legs_.emplace_back(valuation_time, std::move(observations0),
                             no_continuous_barrier, grid, rate, dividend,
                             volatility, leg_dates, store_surfaces);

    // 第二腿：未敲入补偿。历史已敲入时本腿价值恒为 0。
    if (!terms.already_knocked_in) {
      std::vector<typename PDE::Observation> observations1;
      observations1.reserve(in_dates.size() + 1);

      for (Real t : in_dates) {
        // 敲入日观察
        observations1.push_back(
            {t, {{.upper_bound = B_in, .intercept = 0}, {.continues = true}}});
      }

      // 到期
      observations1.push_back(
          {T,
           {{.upper_bound = B_in, .intercept = 0},
            {.upper_bound = K,
             .slope = -terms.p_in,
             .intercept = terms.p_in * K},
            {.slope = terms.p_call - terms.p_reset,
             .intercept = (terms.p_reset - terms.p_call) * K}}});
      this->legs_.emplace_back(
          valuation_time, std::move(observations1), no_continuous_barrier, grid,
          rate, dividend, volatility, std::move(leg_dates), store_surfaces);
    }

    this->accumulate_surfaces();
  }
};

} // namespace volaris::products
