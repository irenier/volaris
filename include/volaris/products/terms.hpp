#pragma once

#include <cmath>
#include <concepts>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace volaris::products {

namespace detail {

template <std::floating_point Real>
inline void validate_observation_dates(std::span<const Real> dates,
                                       Real time_settle) {
  for (Real t : dates) {
    if (!(Real{0} <= t && t <= time_settle))
      throw std::invalid_argument("Observation outside contract term");
  }
}

template <std::floating_point Real>
inline void validate_valuation_time(Real valuation_time, Real time_settle) {
  if (!(Real{0} <= valuation_time && valuation_time <= time_settle))
    throw std::invalid_argument("valuation_time must lie in [0, time_settle]");
}

} // namespace detail

/// 经典雪球条款。价格、障碍和支付均按初始标的价格 S0 = 1 归一化。
template <std::floating_point Real = double> struct SnowBallTerms {
  // 观察日以起息日为零点、按年计；到期日自动观察敲入和敲出。
  std::vector<Real> time_in, time_out;
  Real time_settle{};
  Real B_in{}, B_out{};           // 经典雪球要求 B_in < 1 < B_out
  Real p_in{1};                   // 敲入后的下跌参与率
  Real c_out{}, c_div{};          // 年化敲出、到期红利票息
  Real margin{1};                 // 敲出或到期兑付的本金基数
  bool already_knocked_in{false}; // 估值日观察前的历史状态，合约尚未敲出

  void validate() const {
    if (!(Real{0} < B_in && B_in < Real{1} && Real{1} < B_out &&
          std::isfinite(B_out)))
      throw std::invalid_argument("SnowBall requires 0 < B_in < 1 < B_out");
    if (!(Real{0} <= time_settle && std::isfinite(time_settle)) ||
        !std::isfinite(p_in) || !std::isfinite(margin) ||
        !std::isfinite(c_out) || !std::isfinite(c_div))
      throw std::invalid_argument("Invalid SnowBall terms");
    detail::validate_observation_dates<Real>(time_in, time_settle);
    detail::validate_observation_dates<Real>(time_out, time_settle);
  }

  void validate(Real valuation_time) const {
    validate();
    detail::validate_valuation_time(valuation_time, time_settle);
  }
};

/// 经典凤凰条款。价格、障碍和支付均按初始标的价格 S0 = 1 归一化。
template <std::floating_point Real = double> struct PhoenixTerms {
  // 观察日以起息日为零点、按年计；到期日自动观察敲入、敲出与派息。
  // 锁定期内只派息不敲出时，将对应日期放入 time_yield 而不放入 time_out。
  std::vector<Real> time_in, time_out, time_yield;
  Real time_settle{};
  Real B_in{}, B_out{}; // 要求 B_in < 1 <= B_out
  Real B_yield{};       // 派息障碍（S >= B_yield 派息，要求 < 1；0 表示必派息）
  Real p_in{1};         // 敲入后的下跌参与率
  Real c{};             // 每期固定派息比例（非年化）
  Real margin{1};       // 敲出或到期兑付的本金基数
  bool already_knocked_in{false}; // 估值日观察前的历史状态，合约尚未敲出

  void validate() const {
    if (!(Real{0} < B_in && B_in < Real{1} && Real{1} <= B_out &&
          std::isfinite(B_out)))
      throw std::invalid_argument("Phoenix requires 0 < B_in < 1 <= B_out");
    if (!std::isfinite(B_yield) || B_yield < Real{0} || B_yield >= Real{1})
      throw std::invalid_argument("Phoenix requires 0 <= B_yield < 1");
    if (!(Real{0} <= time_settle && std::isfinite(time_settle)) ||
        !std::isfinite(p_in) || !std::isfinite(margin) || !std::isfinite(c))
      throw std::invalid_argument("Invalid Phoenix terms");
    detail::validate_observation_dates<Real>(time_in, time_settle);
    detail::validate_observation_dates<Real>(time_out, time_settle);
    detail::validate_observation_dates<Real>(time_yield, time_settle);
  }

  void validate(Real valuation_time) const {
    validate();
    detail::validate_valuation_time(valuation_time, time_settle);
  }
};

/// 鲨鱼鳍期权条款（支持单边向上、单边向下及双边敲出）。
template <std::floating_point Real = double> struct SharkFinTerms {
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

  void validate() const {
    constexpr Real inf = std::numeric_limits<Real>::infinity();
    const bool has_lower_barrier = std::isfinite(B_lower);
    const bool has_upper_barrier = std::isfinite(B_upper);
    const bool has_put = has_lower_barrier && (p_L > Real{0});
    const bool has_call = has_upper_barrier && (p_U > Real{0});

    if (!(Real{0} <= time_settle && std::isfinite(time_settle)) ||
        (!has_lower_barrier && !has_upper_barrier) ||
        (!has_lower_barrier && B_lower != -inf) ||
        (!has_upper_barrier && B_upper != inf) ||
        (has_lower_barrier &&
         (!std::isfinite(p_L) || p_L < Real{0} || !std::isfinite(c_L))) ||
        (has_upper_barrier &&
         (!std::isfinite(p_U) || p_U < Real{0} || !std::isfinite(c_U))))
      throw std::invalid_argument("Invalid SharkFin terms");

    if ((has_lower_barrier && !(Real{0} < B_lower)) ||
        (has_upper_barrier && !(Real{0} < B_upper)) ||
        (has_lower_barrier && has_upper_barrier && !(B_lower < B_upper)))
      throw std::invalid_argument("SharkFin requires 0 < B_lower < B_upper");

    if (has_put && (!(Real{0} < K_lower && std::isfinite(K_lower)) ||
                    (has_lower_barrier && !(B_lower < K_lower)) ||
                    (has_upper_barrier && !(K_lower < B_upper))))
      throw std::invalid_argument(
          "SharkFin requires B_lower < K_lower < B_upper");

    if (has_call && (!(Real{0} < K_upper && std::isfinite(K_upper)) ||
                     (has_lower_barrier && !(B_lower < K_upper)) ||
                     (has_upper_barrier && !(K_upper < B_upper))))
      throw std::invalid_argument(
          "SharkFin requires B_lower < K_upper < B_upper");

    if (has_put && has_call && !(K_lower <= K_upper))
      throw std::invalid_argument("SharkFin requires K_lower <= K_upper");

    detail::validate_observation_dates<Real>(time_out, time_settle);
  }

  void validate(Real valuation_time) const {
    validate();
    detail::validate_valuation_time(valuation_time, time_settle);
  }
};

/// 气囊条款。
template <std::floating_point Real = double> struct AirbagTerms {
  // 观察日以起息日为零点、按年计；到期日自动观察敲入。
  std::vector<Real> time_in;
  Real time_settle{};
  Real K{};                       // 执行价 K > B_in
  Real B_in{};                    // 敲入价
  Real p_in{1};                   // 敲入后的下跌参与率
  Real p_call{1};                 // 未敲入的上涨参与率
  Real p_reset{1};                // 敲入后重置的上涨参与率
  bool already_knocked_in{false}; // 估值日观察前的历史敲入状态

  void validate() const {
    if (!(Real{0} < B_in && B_in < K && std::isfinite(K)))
      throw std::invalid_argument("Airbag requires 0 < B_in < K");
    if (!(Real{0} <= time_settle && std::isfinite(time_settle)) ||
        !std::isfinite(p_in) || !std::isfinite(p_call) ||
        !std::isfinite(p_reset))
      throw std::invalid_argument("Invalid Airbag terms");
    detail::validate_observation_dates<Real>(time_in, time_settle);
  }

  void validate(Real valuation_time) const {
    validate();
    detail::validate_valuation_time(valuation_time, time_settle);
  }
};

/// 逐期结算型累计期权条款（累购 AQ / 累沽 DQ）。
template <std::floating_point Real = double> struct AccumulatorTerms {
  // 观察日以起息日为零点、按年计；到期日自动观察敲出与交割。
  // 锁定期内只交割不敲出时，将对应日期放入 time_yield 而不放入 time_out。
  std::vector<Real> time_out, time_yield;
  Real time_settle{};
  Real K{};           // 执行价
  Real B_out{};       // 敲出障碍（累购要求 K < B_out，累沽要求 B_out < K）
  Real G{2};          // 亏损侧杠杆倍数（盈利侧为 1，要求 G >= 0）
  bool is_call{true}; // true: 累购（向上敲出），false: 累沽（向下敲出）
  bool overlap_settle{true}; // 敲出与交割重合日触发敲出时，当日是否仍交割

  void validate() const {
    if (is_call) {
      if (!(Real{0} < K && K < B_out && std::isfinite(B_out)))
        throw std::invalid_argument("Call Accumulator requires 0 < K < B_out");
    } else {
      if (!(Real{0} < B_out && B_out < K && std::isfinite(K)))
        throw std::invalid_argument("Put Accumulator requires 0 < B_out < K");
    }
    if (!(Real{0} <= time_settle && std::isfinite(time_settle)) ||
        !std::isfinite(G) || G < Real{0})
      throw std::invalid_argument("Invalid Accumulator terms");
    detail::validate_observation_dates<Real>(time_out, time_settle);
    detail::validate_observation_dates<Real>(time_yield, time_settle);
  }

  void validate(Real valuation_time) const {
    validate();
    detail::validate_valuation_time(valuation_time, time_settle);
  }
};

/// 欧式香草期权条款。
template <std::floating_point Real = double> struct VanillaTerms {
  Real time_settle{}; // 到期日
  Real K{};           // 执行价
  bool is_call{true}; // true: 看涨，false: 看跌

  void validate() const {
    if (!(Real{0} < K && std::isfinite(K)))
      throw std::invalid_argument("Vanilla requires 0 < K");
    if (!(Real{0} <= time_settle && std::isfinite(time_settle)))
      throw std::invalid_argument("Invalid Vanilla terms");
  }

  void validate(Real valuation_time) const {
    validate();
    detail::validate_valuation_time(valuation_time, time_settle);
  }
};

/// 欧式香草期权组合腿。
template <std::floating_point Real = double> struct VanillaLeg {
  Real K{};           // 执行价
  bool is_call{true}; // true: 看涨，false: 看跌
  Real position{1};   // 持仓数量（正为多头，负为空头）
};

/// 欧式香草期权组合条款。
template <std::floating_point Real = double> struct VanillaPortfolioTerms {
  using Leg = VanillaLeg<Real>;

  Real time_settle{};         // 到期日
  Real underlying_position{}; // 标的资产头寸 n_S
  std::vector<Leg> legs;      // 欧式香草期权腿

  void validate() const {
    if (!(Real{0} <= time_settle && std::isfinite(time_settle)) ||
        !std::isfinite(underlying_position))
      throw std::invalid_argument("Invalid VanillaPortfolio terms");
    for (const auto &leg : legs) {
      if (!(Real{0} < leg.K && std::isfinite(leg.K)))
        throw std::invalid_argument(
            "VanillaPortfolio requires 0 < K for all legs");
      if (!std::isfinite(leg.position))
        throw std::invalid_argument("Invalid VanillaPortfolio leg position");
    }
  }

  void validate(Real valuation_time) const {
    validate();
    detail::validate_valuation_time(valuation_time, time_settle);
  }

  /// 价差（Spread）：eps * (C_{K_low} - C_{K_high})，要求 K_low < K_high。
  static VanillaPortfolioTerms spread(Real time_settle, Real K_low, Real K_high,
                                      bool is_call = true) {
    if (!(K_low < K_high))
      throw std::invalid_argument("Spread requires K_low < K_high");
    const Real eps = is_call ? Real{1} : Real{-1};
    return {.time_settle = time_settle,
            .legs = {{.K = K_low, .is_call = true, .position = eps},
                     {.K = K_high, .is_call = true, .position = -eps}}};
  }

  /// 蝶式（Butterfly）：eps * (C_{K_low} - 2 C_{K_mid} + C_{K_high})。
  static VanillaPortfolioTerms butterfly(Real time_settle, Real K_low,
                                         Real K_mid, Real K_high,
                                         bool is_call = true) {
    if (!(K_low < K_mid && K_mid < K_high))
      throw std::invalid_argument("Butterfly requires K_low < K_mid < K_high");
    const Real eps = is_call ? Real{1} : Real{-1};
    return {.time_settle = time_settle,
            .legs = {{.K = K_low, .is_call = true, .position = eps},
                     {.K = K_mid, .is_call = true, .position = -Real{2} * eps},
                     {.K = K_high, .is_call = true, .position = eps}}};
  }

  /// 宽跨式（Strangle，PriceLib 口径）：eps * (C_{K_low} + C_{K_high})。
  static VanillaPortfolioTerms strangle(Real time_settle, Real K_low,
                                        Real K_high, bool is_call = true) {
    if (!(K_low < K_high))
      throw std::invalid_argument("Strangle requires K_low < K_high");
    const Real eps = is_call ? Real{1} : Real{-1};
    return {.time_settle = time_settle,
            .legs = {{.K = K_low, .is_call = true, .position = eps},
                     {.K = K_high, .is_call = true, .position = eps}}};
  }

  /// 跨式（Straddle）：eps * (P_K + C_K)。
  static VanillaPortfolioTerms straddle(Real time_settle, Real K,
                                        bool is_call = true) {
    const Real eps = is_call ? Real{1} : Real{-1};
    return {.time_settle = time_settle,
            .legs = {{.K = K, .is_call = false, .position = eps},
                     {.K = K, .is_call = true, .position = eps}}};
  }

  /// 鹰式（Condor）：eps * (C_{K1} - C_{K2} - C_{K3} + C_{K4})。
  static VanillaPortfolioTerms condor(Real time_settle, Real K1, Real K2,
                                      Real K3, Real K4, bool is_call = true) {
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
  static VanillaPortfolioTerms discount_call(Real time_settle, Real K,
                                             Real participation, Real K_low) {
    if (!std::isfinite(participation))
      throw std::invalid_argument("Invalid DiscountCall participation");
    return {.time_settle = time_settle,
            .legs = {{.K = K_low, .is_call = true, .position = Real{1}},
                     {.K = K, .is_call = true, .position = -participation}}};
  }

  /// 折价看涨（默认低执行价 K_low = participation * K）。
  static VanillaPortfolioTerms discount_call(Real time_settle, Real K,
                                             Real participation) {
    return discount_call(time_settle, K, participation, participation * K);
  }

  /// 领式（Collar）：S_T + eps * (C_{K_low} - C_{K_high})。
  static VanillaPortfolioTerms collar(Real time_settle, Real K_low, Real K_high,
                                      bool is_call = true) {
    if (!(K_low < K_high))
      throw std::invalid_argument("Collar requires K_low < K_high");
    const Real eps = is_call ? Real{1} : Real{-1};
    return {.time_settle = time_settle,
            .underlying_position = Real{1},
            .legs = {{.K = K_low, .is_call = true, .position = eps},
                     {.K = K_high, .is_call = true, .position = -eps}}};
  }

  /// 风险反转（RiskReversal，PriceLib 口径）：eps * (C_{K_high} - C_{K_low})。
  static VanillaPortfolioTerms risk_reversal(Real time_settle, Real K_low,
                                             Real K_high, bool is_call = true) {
    if (!(K_low < K_high))
      throw std::invalid_argument("RiskReversal requires K_low < K_high");
    const Real eps = is_call ? Real{1} : Real{-1};
    return {.time_settle = time_settle,
            .legs = {{.K = K_high, .is_call = true, .position = eps},
                     {.K = K_low, .is_call = true, .position = -eps}}};
  }
};

} // namespace volaris::products
