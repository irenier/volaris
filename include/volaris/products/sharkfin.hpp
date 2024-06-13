#pragma once

#include "volaris/products/barrier_product.hpp"

namespace volaris::products {

/// 鲨鱼鳍期权（支持单边向上、单边向下及双边敲出，敲出时按存续时间支付年化票息）。
/// 价格、执行价、障碍、票息、网格与 volatility(t, S)
/// 使用统一价格单位（不要求归一化）。
template <std::floating_point Real = double>
class SharkFin : public BarrierProduct<Real> {
public:
  struct Terms {
    // 观察日以起息日为零点、按年计；到期日自动观察敲出与结算。
    // B_lower = -inf 时忽略看跌侧（K_lower / c_L / p_L）；
    // B_upper = +inf 时忽略看涨侧（K_upper / c_U / p_U）。
    std::vector<Real> time_out;
    Real time_settle{};
    Real B_lower{-std::numeric_limits<Real>::infinity()}; // 向下敲出障碍
    Real K_lower{};                                       // 执行价（看跌侧）
    Real K_upper{};                                       // 执行价（看涨侧）
    Real B_upper{std::numeric_limits<Real>::infinity()};  // 向上敲出障碍
    Real c_L{};  // 向下敲出年化票息（敲出时刻 t 支付 c_L * t）
    Real c_U{};  // 向上敲出年化票息（敲出时刻 t 支付 c_U * t）
    Real p_L{1}; // 向下参与率
    Real p_U{1}; // 向上参与率
  };

  /// valuation_time 与观察日使用同一起息日。volatility(t, S)
  /// 接收与网格同单位的标的现价。
  template <engine::Curve<Real> RateCurve, engine::Curve<Real> DivCurve,
            engine::LocalVol<Real> VolModel>
  SharkFin(Real valuation_time, const Terms &terms,
           typename engine::BarrierPDE<Real>::Grid grid, const RateCurve &rate,
           const DivCurve &dividend, const VolModel &volatility,
           std::vector<Real> extra_dates = {}, bool store_surfaces = false) {
    constexpr Real inf = std::numeric_limits<Real>::infinity();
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

    if (!(Real{0} <= valuation_time && valuation_time <= T &&
          std::isfinite(T)) ||
        (!has_lower_barrier && !has_upper_barrier) ||
        (!has_lower_barrier && B_lower != -inf) ||
        (!has_upper_barrier && B_upper != inf) ||
        (has_lower_barrier &&
         (!std::isfinite(p_L) || p_L < Real{0} || !std::isfinite(c_L))) ||
        (has_upper_barrier &&
         (!std::isfinite(p_U) || p_U < Real{0} || !std::isfinite(c_U))))
      throw std::invalid_argument("Invalid SharkFin terms");

    if ((has_lower_barrier &&
         !(grid.min_spot < B_lower && B_lower < grid.max_spot)) ||
        (has_upper_barrier &&
         !(grid.min_spot < B_upper && B_upper < grid.max_spot)) ||
        (has_lower_barrier && has_upper_barrier && !(B_lower < B_upper)))
      throw std::invalid_argument(
          "SharkFin requires min_spot < B_lower < B_upper < max_spot");

    if (has_put && (!(grid.min_spot < K_lower && K_lower < grid.max_spot) ||
                    (has_lower_barrier && !(B_lower < K_lower)) ||
                    (has_upper_barrier && !(K_lower < B_upper))))
      throw std::invalid_argument(
          "SharkFin requires B_lower < K_lower < B_upper inside grid");

    if (has_call && (!(grid.min_spot < K_upper && K_upper < grid.max_spot) ||
                     (has_lower_barrier && !(B_lower < K_upper)) ||
                     (has_upper_barrier && !(K_upper < B_upper))))
      throw std::invalid_argument(
          "SharkFin requires B_lower < K_upper < B_upper inside grid");

    if (has_put && has_call && !(K_lower <= K_upper))
      throw std::invalid_argument("SharkFin requires K_lower <= K_upper");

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

} // namespace volaris::products
