#pragma once

#include "volaris/core/common.hpp"
#include "volaris/core/linalg.hpp"
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <mdspan>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace volaris::engine {

template <std::floating_point Real> class BarrierPDE {
public:
  using Curve = std::function<Real(Real)>;
  using LocalVol = std::function<Real(Real, Real)>;
  using SurfaceView =
      std::mdspan<const Real, std::extents<std::size_t, std::dynamic_extent,
                                           std::dynamic_extent>>;

  /// 单个离散观察日定义：触发条件为 S <= lower_barrier 或 S >= upper_barrier，
  /// 触发支付为 slope * S + intercept。缺失侧保持默认值 -inf / +inf
  struct Observation {
    Real time{};
    Real lower_barrier = -std::numeric_limits<Real>::infinity();
    Real lower_slope{};
    Real lower_intercept{};
    Real upper_barrier = std::numeric_limits<Real>::infinity();
    Real upper_slope{};
    Real upper_intercept{};
  };

  /// 连续观察障碍定义（在整个 [T_0, T_M] 存续期生效）：
  /// 触发条件为 S <= lower_barrier 或 S >= upper_barrier，
  /// 时刻 t 的触发支付为 slope * S + intercept(t)（intercept 为空表示 0）
  /// 若提供 intercept，则必须同时提供对应的导数函数 intercept_deriv（b'(t)）
  /// 若无连续观察障碍，传入默认构造的 ContinuousBarrier{} 即可
  struct ContinuousBarrier {
    Real lower_barrier = -std::numeric_limits<Real>::infinity();
    Real lower_slope{};
    Curve lower_intercept{};
    Curve lower_intercept_deriv{};
    Real upper_barrier = std::numeric_limits<Real>::infinity();
    Real upper_slope{};
    Curve upper_intercept{};
    Curve upper_intercept_deriv{};
  };

  struct Grid {
    Real min_spot{};         // 价格截断下界，满足 0 <= min_spot < max_spot
    Real max_spot{};         // 价格截断上界
    std::size_t intervals{}; // 空间区间数（>= 2），节点数为 intervals + 1
    Real center_width{};     // 障碍附近加密宽度 c > 0（与标的价格同单位）
    Real max_time_step{};    // 最大标准时间步长 Δt_max > 0（年）
    std::vector<Real> extra_centers{}; // 组合各分解项共用的额外价格加密中心
    std::vector<Real>
        pinned_spots{}; // 必须精确落点的共用价格节点（如连续障碍）
  };

  /// 离散观察与连续观察均为必选参数，支持任意自由组合：
  /// - 纯离散观察：continuous_barrier 传 ContinuousBarrier{}
  /// - 纯连续观察：observations 仅传到期日一项（可含到期折点）
  /// - 混合观察：同时传入离散观察日列表与连续障碍条款
  ///
  /// @param valuation_time     估值时刻 T_0（年）
  /// @param observations       按时间严格递增的离散观察日列表，最后一项为到期日
  /// T_M
  /// @param continuous_barrier 存续期内的连续观察障碍条款（必选）
  /// @param terminal_slope     到期未触发时的终值斜率 a_M
  /// @param terminal_intercept 到期未触发时的终值截距 b_M
  /// @param grid               空间与时间离散参数
  /// @param rate               无风险利率曲线 r(t)
  /// @param dividend           连续股息率曲线 q(t)
  /// @param volatility         局部波动率 σ(t, S)
  /// @param extra_dates        额外关键日期（如波动率期限节点），须位于 [T_0,
  /// T_M]
  BarrierPDE(Real valuation_time, std::vector<Observation> observations,
             ContinuousBarrier continuous_barrier, Real terminal_slope,
             Real terminal_intercept, Grid grid, Curve rate, Curve dividend,
             LocalVol volatility, std::vector<Real> extra_dates = {})
      : valuation_time_(valuation_time), observations_(std::move(observations)),
        terminal_slope_(terminal_slope),
        terminal_intercept_(terminal_intercept),
        cont_(std::move(continuous_barrier)),
        has_cont_lower_(std::isfinite(cont_.lower_barrier)),
        has_cont_upper_(std::isfinite(cont_.upper_barrier)) {
    validate_inputs(grid, rate, dividend, volatility, extra_dates);
    build_price_grid(grid);
    auto step_thetas =
        build_time_grid(std::move(extra_dates), grid.max_time_step);
    solve_pde(step_thetas, rate, dividend, volatility);
  }

  /// 查询估值时刻 T_0 对应标的现价的期权价值
  Real price(Real spot) const {
    check_spot_in_range(spot);
    if (has_cont_lower_ && spot <= cont_.lower_barrier)
      return cont_lower_payoff(valuation_time_, spot);
    if (has_cont_upper_ && spot >= cont_.upper_barrier)
      return cont_upper_payoff(valuation_time_, spot);

    // 若估值日是第一个观察日
    const auto &first = observations_.front();
    if (first.time == valuation_time_) {
      if (spot <= first.lower_barrier)
        return std::fma(spot, first.lower_slope, first.lower_intercept);
      if (spot >= first.upper_barrier)
        return std::fma(spot, first.upper_slope, first.upper_intercept);
      if (observations_.size() == 1)
        return std::fma(spot, terminal_slope_, terminal_intercept_);
    }
    // 否则进行插值
    return interpolate_t0_active(t0_price_, prices_, spot);
  }

  /// 查询估值时刻 T_0 对应标的现价的 Delta（∂V/∂S）
  Real delta(Real spot) const {
    check_spot_in_range(spot);
    if (has_cont_lower_ && spot <= cont_.lower_barrier)
      return cont_.lower_slope;
    if (has_cont_upper_ && spot >= cont_.upper_barrier)
      return cont_.upper_slope;

    // 若估值日是第一个观察日
    const auto &first = observations_.front();
    if (first.time == valuation_time_) {
      if (spot <= first.lower_barrier)
        return first.lower_slope;
      if (spot >= first.upper_barrier)
        return first.upper_slope;
      if (observations_.size() == 1)
        return terminal_slope_;
    }

    return interpolate_t0_active(t0_delta_, deltas_, spot);
  }

  /// 查询估值时刻 T_0 对应标的现价的 Gamma（∂²V/∂S²）
  Real gamma(Real spot) const {
    check_spot_in_range(spot);
    if (is_triggered_or_mature_at_t0(spot))
      return Real{0};
    return interpolate_t0_active(t0_gamma_, gammas_, spot);
  }

  /// 查询估值时刻 T_0 对应标的现价的 Theta（∂V/∂t，年化）
  /// 连续障碍触发及外侧死区返回时变支付的时间导数 b'(T_0)
  Real theta(Real spot) const {
    check_spot_in_range(spot);
    if (has_cont_lower_ && spot <= cont_.lower_barrier)
      return cont_.lower_intercept_deriv(valuation_time_);
    if (has_cont_upper_ && spot >= cont_.upper_barrier)
      return cont_.upper_intercept_deriv(valuation_time_);

    const auto &first = observations_.front();
    if (first.time == valuation_time_) {
      if (spot <= first.lower_barrier || spot >= first.upper_barrier ||
          observations_.size() == 1)
        return Real{0};
    }

    return interpolate_t0_active(t0_theta_, thetas_, spot);
  }

  /// 查询估值时刻 T_0 对应标的现价的 Vega（∂V/∂σ，平行平移）
  Real vega(Real spot) const {
    check_spot_in_range(spot);
    if (is_triggered_or_mature_at_t0(spot))
      return Real{0};
    return interpolate_t0_active(t0_vega_, vegas_, spot);
  }

  /// 全部时间节点（升序，从 T_0 到 T_M，含 Rannacher 半步节点）
  std::span<const Real> times() const noexcept { return times_; }

  /// 全部空间价格节点（升序，从 S_min 到 S_max）
  std::span<const Real> spots() const noexcept { return spots_; }

  /// 活动 PDE 求解区间的端点索引 [active_low, active_high]
  std::pair<std::size_t, std::size_t> active_indices() const noexcept {
    return {active_low_, active_high_};
  }

  /// 期权价格曲面，形状为 [times().size(), spots().size()]
  /// 连续障碍死区与离散观察日触发区为解析触发支付，存续区为光滑存续价值 V^+
  SurfaceView price_surface() const noexcept {
    return SurfaceView(prices_.data(), times_.size(), spots_.size());
  }

  /// Delta 曲面（∂V/∂S），形状为 [times().size(), spots().size()]
  /// 死区与离散触发区为对应支付斜率，连续障碍端点为存活区单侧极限
  SurfaceView delta_surface() const noexcept {
    return SurfaceView(deltas_.data(), times_.size(), spots_.size());
  }

  /// Gamma 曲面（∂²V/∂S²），形状为 [times().size(), spots().size()]
  /// 死区、离散触发区、到期日及线性外推边界为 0，连续障碍端点由 PDE 反解
  SurfaceView gamma_surface() const noexcept {
    return SurfaceView(gammas_.data(), times_.size(), spots_.size());
  }

  /// Theta 曲面（∂V/∂t，年化），形状为 [times().size(), spots().size()]
  /// 连续障碍端点与死区为 b'(t)，离散触发区与到期非连续障碍区为 0
  SurfaceView theta_surface() const noexcept {
    return SurfaceView(thetas_.data(), times_.size(), spots_.size());
  }

  /// Vega 曲面（∂V/∂σ，平行平移），形状为 [times().size(), spots().size()]
  /// 通过伴随非齐次 PDE 同步回推得到，连续/离散触发区与到期日为 0
  SurfaceView vega_surface() const noexcept {
    return SurfaceView(vegas_.data(), times_.size(), spots_.size());
  }

private:
  Real valuation_time_;
  std::vector<Observation> observations_;
  Real terminal_slope_;
  Real terminal_intercept_;
  ContinuousBarrier cont_;
  bool has_cont_lower_{false};
  bool has_cont_upper_{false};
  std::size_t active_low_{0};
  std::size_t active_high_{0};

  std::vector<Real> times_;  // 长度 Nt，升序：T_0 -> T_M
  std::vector<Real> spots_;  // 长度 Ns，升序：S_min -> S_max
  std::vector<Real> prices_; // 长度 Nt * Ns，行优先存储 V[ti, j]
  std::vector<Real> deltas_; // 长度 Nt * Ns，行优先存储 Δ[ti, j]
  std::vector<Real> gammas_; // 长度 Nt * Ns，行优先存储 Γ[ti, j]
  std::vector<Real> thetas_; // 长度 Nt * Ns，行优先存储 Θ[ti, j]
  std::vector<Real> vegas_;  // 长度 Nt * Ns，行优先存储 ν[ti, j]

  // 仅当 T_0 == T_1 < T_M 时保存活动区间 [active_low_, active_high_] 上的光滑
  // V^+ 及 Greeks
  std::vector<Real> t0_price_;
  std::vector<Real> t0_delta_;
  std::vector<Real> t0_gamma_;
  std::vector<Real> t0_theta_;
  std::vector<Real> t0_vega_;

  static Real linear_integral(Real u, Real v, Real slope, Real intercept) {
    return (v - u) * std::fma(std::midpoint(u, v), slope, intercept);
  }

  void check_spot_in_range(Real spot) const {
    if (!(spot >= spots_.front() && spot <= spots_.back()))
      throw std::out_of_range("Spot outside price grid");
  }

  // 判断标的现价是否在估值日 T_0 触发连续障碍
  // 或估值日恰好是第一个观察日时 T_0 = T_1 触发离散障碍
  bool is_triggered_or_mature_at_t0(Real spot) const {
    // 触发连续障碍
    if (has_cont_lower_ && spot <= cont_.lower_barrier)
      return true;
    if (has_cont_upper_ && spot >= cont_.upper_barrier)
      return true;

    // 触发离散障碍
    const auto &first = observations_.front();
    if (first.time == valuation_time_) {
      if (spot <= first.lower_barrier || spot >= first.upper_barrier ||
          observations_.size() == 1)
        return true;
    }
    return false;
  }

  Real cont_lower_payoff(Real t, Real s) const {
    return std::fma(s, cont_.lower_slope, cont_.lower_intercept(t));
  }

  Real cont_upper_payoff(Real t, Real s) const {
    return std::fma(s, cont_.upper_slope, cont_.upper_intercept(t));
  }

  Real interpolate_t0_active(const std::vector<Real> &t0_active_override,
                             const std::vector<Real> &surface_buf,
                             Real spot) const {
    const std::size_t m = active_high_ - active_low_ + 1;

    // 若 t0_active_override 非空，则用它进行插值
    // 否则使用 surface_buf 的第 0 行
    const std::span<const Real> slice =
        !t0_active_override.empty()
            ? std::span<const Real>(t0_active_override)
            : std::span<const Real>(surface_buf.data() + active_low_, m);

    auto begin = spots_.begin() + static_cast<std::ptrdiff_t>(active_low_);
    auto end = spots_.begin() + static_cast<std::ptrdiff_t>(active_high_ + 1);
    auto it = std::lower_bound(begin, end, spot);
    const auto k = static_cast<std::size_t>(it - begin);
    if (*it == spot)
      return slice[k];
    const std::size_t j = active_low_ + k;
    const Real weight = (spot - spots_[j - 1]) / (spots_[j] - spots_[j - 1]);
    return std::lerp(slice[k - 1], slice[k], weight);
  }

  void validate_inputs(const Grid &grid, const Curve &rate,
                       const Curve &dividend, const LocalVol &volatility,
                       const std::vector<Real> &extra_dates) {
    constexpr Real inf = std::numeric_limits<Real>::infinity();

    if (observations_.empty() || !std::isfinite(valuation_time_) ||
        !std::isfinite(terminal_slope_) ||
        !std::isfinite(terminal_intercept_) || !rate || !dividend ||
        !volatility ||
        !(grid.min_spot >= 0 && grid.max_spot > grid.min_spot &&
          std::isfinite(grid.max_spot) && grid.intervals >= 2 &&
          grid.intervals < std::numeric_limits<std::size_t>::max() &&
          grid.center_width > 0 && std::isfinite(grid.center_width) &&
          grid.max_time_step > 0 && std::isfinite(grid.max_time_step))) {
      throw std::invalid_argument("Invalid contract, grid, or market model");
    }

    if ((!has_cont_lower_ && cont_.lower_barrier != -inf) ||
        (!has_cont_upper_ && cont_.upper_barrier != inf) ||
        !(cont_.lower_barrier < cont_.upper_barrier) ||
        !std::isfinite(cont_.lower_slope) ||
        !std::isfinite(cont_.upper_slope) ||
        (has_cont_lower_ && cont_.lower_intercept &&
         !cont_.lower_intercept_deriv) ||
        (has_cont_upper_ && cont_.upper_intercept &&
         !cont_.upper_intercept_deriv)) {
      throw std::invalid_argument("Invalid continuous barrier specification");
    }

    // 为连续障碍缺省的截距函数与导数函数提供默认值 0
    constexpr auto zero_curve = [](Real) { return Real{0}; };
    if (!cont_.lower_intercept)
      cont_.lower_intercept = zero_curve;
    if (!cont_.lower_intercept_deriv)
      cont_.lower_intercept_deriv = zero_curve;
    if (!cont_.upper_intercept)
      cont_.upper_intercept = zero_curve;
    if (!cont_.upper_intercept_deriv)
      cont_.upper_intercept_deriv = zero_curve;

    if ((has_cont_lower_ && !(grid.min_spot < cont_.lower_barrier &&
                              cont_.lower_barrier < grid.max_spot)) ||
        (has_cont_upper_ && !(grid.min_spot < cont_.upper_barrier &&
                              cont_.upper_barrier < grid.max_spot))) {
      throw std::invalid_argument(
          "Continuous barrier must lie strictly inside grid");
    }

    for (std::size_t i = 0; i < observations_.size(); ++i) {
      const auto &o = observations_[i];
      if (!std::isfinite(o.time) || o.time < valuation_time_ ||
          (i > 0 && o.time <= observations_[i - 1].time))
        throw std::invalid_argument("Invalid observation dates");

      const bool has_lower = std::isfinite(o.lower_barrier);
      const bool has_upper = std::isfinite(o.upper_barrier);
      if ((!has_lower && o.lower_barrier != -inf) ||
          (!has_upper && o.upper_barrier != inf) ||
          !(o.lower_barrier < o.upper_barrier))
        throw std::invalid_argument("Invalid barrier levels");

      if ((has_lower && !(grid.min_spot < o.lower_barrier &&
                          o.lower_barrier < grid.max_spot)) ||
          (has_upper && !(grid.min_spot < o.upper_barrier &&
                          o.upper_barrier < grid.max_spot)))
        throw std::invalid_argument("Barrier must lie strictly inside grid");

      if (!std::isfinite(o.lower_slope) || !std::isfinite(o.lower_intercept) ||
          !std::isfinite(o.upper_slope) || !std::isfinite(o.upper_intercept))
        throw std::invalid_argument("Invalid barrier payoff coefficients");
    }

    const Real maturity = observations_.back().time;
    if ((has_cont_lower_ &&
         (!std::isfinite(
              cont_lower_payoff(valuation_time_, cont_.lower_barrier)) ||
          !std::isfinite(cont_lower_payoff(maturity, cont_.lower_barrier)) ||
          !std::isfinite(cont_.lower_intercept_deriv(valuation_time_)) ||
          !std::isfinite(cont_.lower_intercept_deriv(maturity)))) ||
        (has_cont_upper_ &&
         (!std::isfinite(
              cont_upper_payoff(valuation_time_, cont_.upper_barrier)) ||
          !std::isfinite(cont_upper_payoff(maturity, cont_.upper_barrier)) ||
          !std::isfinite(cont_.upper_intercept_deriv(valuation_time_)) ||
          !std::isfinite(cont_.upper_intercept_deriv(maturity))))) {
      throw std::invalid_argument("Invalid continuous barrier payoff");
    }

    for (Real t : extra_dates) {
      if (!(t >= valuation_time_ && t <= maturity))
        throw std::invalid_argument("Extra date outside [T_0, T_M]");
    }
  }

  /// 第 2 节：多中心分段 asinh 非均匀网格（确保连续障碍与 pinned_spots
  /// 精确落点）
  void build_price_grid(const Grid &grid) {
    // 1. 收集所有需要精确落点的节点 pins
    std::vector<Real> pins = grid.pinned_spots;
    for (Real s : pins) {
      if (!(grid.min_spot < s && s < grid.max_spot))
        throw std::invalid_argument(
            "Pinned spot must lie strictly inside grid");
    }
    if (has_cont_lower_)
      pins.push_back(cont_.lower_barrier);
    if (has_cont_upper_)
      pins.push_back(cont_.upper_barrier);
    std::sort(pins.begin(), pins.end());
    pins.erase(std::unique(pins.begin(), pins.end()), pins.end());

    // 2. 收集所有加密中心（含 extra_centers、pins 与离散障碍）
    std::vector<Real> centers = grid.extra_centers;
    for (Real s : centers) {
      if (!(grid.min_spot < s && s < grid.max_spot))
        throw std::invalid_argument(
            "Grid center must lie strictly inside grid");
    }
    centers.insert(centers.end(), pins.begin(), pins.end());
    for (const auto &o : observations_) {
      if (std::isfinite(o.lower_barrier))
        centers.push_back(o.lower_barrier);
      if (std::isfinite(o.upper_barrier))
        centers.push_back(o.upper_barrier);
    }
    std::sort(centers.begin(), centers.end());
    centers.erase(std::unique(centers.begin(), centers.end()), centers.end());

    // 3. 构造分段锚点 anchors = {min_spot, pins..., max_spot}
    std::vector<Real> anchors;
    anchors.reserve(pins.size() + 2);
    anchors.push_back(grid.min_spot);
    anchors.insert(anchors.end(), pins.begin(), pins.end());
    anchors.push_back(grid.max_spot);

    const std::size_t num_segs = anchors.size() - 1;
    if (grid.intervals < 2 * num_segs)
      throw std::invalid_argument(
          "Grid intervals must be at least 2 * (pinned_spots + 1)");

    auto F = [&](Real s) {
      if (centers.empty())
        return s;
      Real sum = 0;
      for (Real k : centers)
        sum += std::asinh((s - k) / grid.center_width);
      return sum;
    };
    auto dF = [&](Real s) {
      if (centers.empty())
        return Real{1};
      Real sum = 0;
      for (Real k : centers)
        sum += Real{1} / std::hypot(s - k, grid.center_width);
      return sum;
    };

    std::vector<Real> f_anchors(anchors.size());
    for (std::size_t p = 0; p < anchors.size(); ++p)
      f_anchors[p] = F(anchors[p]);

    // 4. 按 F 空间跨度比例分配各子段区间数（最大余数法，每段至少 2 区间）
    std::vector<std::size_t> seg_counts(num_segs, 2);
    if (num_segs == 1) {
      seg_counts[0] = grid.intervals;
    } else {
      const Real total_f = f_anchors.back() - f_anchors.front();
      std::vector<Real> exact(num_segs);
      std::size_t used = 0;
      for (std::size_t p = 0; p < num_segs; ++p) {
        exact[p] =
            Real(grid.intervals) * (f_anchors[p + 1] - f_anchors[p]) / total_f;
        seg_counts[p] = std::max<std::size_t>(
            2, static_cast<std::size_t>(std::floor(exact[p])));
        used += seg_counts[p];
      }
      while (used < grid.intervals) {
        std::size_t best = 0;
        Real best_rem = -std::numeric_limits<Real>::infinity();
        for (std::size_t p = 0; p < num_segs; ++p) {
          const Real rem = exact[p] - Real(seg_counts[p]);
          if (rem > best_rem) {
            best_rem = rem;
            best = p;
          }
        }
        ++seg_counts[best];
        ++used;
      }
      while (used > grid.intervals) {
        std::size_t best = num_segs;
        Real best_over = -std::numeric_limits<Real>::infinity();
        for (std::size_t p = 0; p < num_segs; ++p) {
          if (seg_counts[p] > 2) {
            const Real over = Real(seg_counts[p]) - exact[p];
            if (over > best_over) {
              best_over = over;
              best = p;
            }
          }
        }
        --seg_counts[best];
        --used;
      }
    }

    // 5. 逐段求解节点并定位连续障碍对应的精确索引 active_low_ / active_high_
    spots_.resize(grid.intervals + 1);
    active_low_ = 0;
    active_high_ = grid.intervals;

    constexpr int digits =
        static_cast<int>(0.6 * std::numeric_limits<Real>::digits);
    const Real tol =
        std::ldexp(Real{1}, -digits) * (grid.max_spot - grid.min_spot);

    std::size_t offset = 0;
    for (std::size_t p = 0; p < num_segs; ++p) {
      const Real seg_lo = anchors[p];
      const Real seg_hi = anchors[p + 1];
      const std::size_t cnt = seg_counts[p];

      spots_[offset] = seg_lo;
      if (has_cont_lower_ && seg_lo == cont_.lower_barrier)
        active_low_ = offset;
      if (has_cont_upper_ && seg_lo == cont_.upper_barrier)
        active_high_ = offset;

      if (centers.empty()) {
        for (std::size_t k = 1; k < cnt; ++k)
          spots_[offset + k] = std::lerp(seg_lo, seg_hi, Real(k) / Real(cnt));
      } else {
        for (std::size_t k = 1; k < cnt; ++k) {
          const Real target =
              std::lerp(f_anchors[p], f_anchors[p + 1], Real(k) / Real(cnt));
          spots_[offset + k] = core::newton_bisection(
              F, dF, target, seg_lo, seg_hi, spots_[offset + k - 1], tol);
        }
      }

      offset += cnt;
    }

    spots_.back() = anchors.back();
    if (has_cont_upper_ && anchors.back() == cont_.upper_barrier)
      active_high_ = grid.intervals;

    if (std::adjacent_find(spots_.begin(), spots_.end(),
                           std::greater_equal<Real>{}) != spots_.end())
      throw std::invalid_argument("Price grid collapsed at this precision");
  }

  /// 第 4 节：按升序构造时间网格 times_，并返回每段回推 [times_[i+1] ->
  /// times_[i]] 所使用的隐式权重 step_thetas[i]（Rannacher 半步取 1，CN 全步取
  /// 0.5）
  std::vector<Real> build_time_grid(std::vector<Real> dates,
                                    Real max_time_step) {
    dates.push_back(valuation_time_);
    for (const auto &o : observations_)
      dates.push_back(o.time);
    std::sort(dates.begin(), dates.end());
    dates.erase(std::unique(dates.begin(), dates.end()), dates.end());

    times_.clear();
    times_.push_back(dates.front());
    std::vector<Real> step_thetas;

    // 跳过与估值日重合的观察日（不需要在其左侧插入 Rannacher 半步）
    std::size_t obs_ptr = 0;
    while (obs_ptr < observations_.size() &&
           observations_[obs_ptr].time <= dates.front()) {
      ++obs_ptr;
    }

    for (std::size_t m = 0; m + 1 < dates.size(); ++m) {
      const Real t_start = dates[m];
      const Real t_end = dates[m + 1];
      const bool obs_at_end = obs_ptr < observations_.size() &&
                              observations_[obs_ptr].time == t_end;
      if (obs_at_end)
        ++obs_ptr;

      const Real raw_steps =
          std::max(Real{1}, std::ceil((t_end - t_start) / max_time_step));
      if (raw_steps >=
          static_cast<Real>(std::numeric_limits<std::size_t>::max()))
        throw std::length_error("Too many time steps");
      const auto steps = static_cast<std::size_t>(raw_steps);

      // 观察日右侧向左侧回推时，靠近 t_end 的最初 1~2 步替换为 Rannacher
      // 隐式半步
      const std::size_t ran_full =
          obs_at_end ? std::min<std::size_t>(steps, 2) : 0;
      const std::size_t cn_steps = steps - ran_full;

      for (std::size_t k = 1; k <= steps; ++k) {
        const Real t_prev = times_.back();
        const Real t_k = (k == steps)
                             ? t_end
                             : std::lerp(t_start, t_end, Real(k) / raw_steps);
        if (t_k <= t_prev)
          throw std::invalid_argument("Time grid collapsed at this precision");

        const bool implicit = k > cn_steps;

        // 若为隐式步，则多加半个隐式步
        if (implicit) {
          // 若两端之间没有可表示的中点，保留一个完整隐式步
          const Real mid = std::midpoint(t_prev, t_k);
          if (t_prev < mid && mid < t_k) {
            times_.push_back(mid);
            step_thetas.push_back(Real{1});
          }
        }

        times_.push_back(t_k);
        step_thetas.push_back(implicit ? Real{1} : Real{0.5});
      }
    }

    return step_thetas;
  }

  /// 第 3 节：活动切片上离散观察日与到期日的单元平均（Cell Averaging）
  void apply_observation(std::span<const Real> active_spots,
                         const Observation &obs, bool is_maturity,
                         std::span<const Real> prev,
                         std::span<Real> next) const {
    const std::size_t m = active_spots.size();

    auto interp_integral = [&](std::size_t k, Real u, Real v) {
      if (u == v)
        return Real{0};
      const Real w = (std::midpoint(u, v) - active_spots[k]) /
                     (active_spots[k + 1] - active_spots[k]);
      return (v - u) * std::lerp(prev[k], prev[k + 1], w);
    };

    for (std::size_t k = 0; k < m; ++k) {
      const Real s = active_spots[k];

      if (k > 0 && k + 1 < m) {
        const Real l = std::midpoint(active_spots[k - 1], s);
        const Real r = std::midpoint(s, active_spots[k + 1]);
        const bool crosses = (l < obs.lower_barrier && obs.lower_barrier < r) ||
                             (l < obs.upper_barrier && obs.upper_barrier < r);

        if (crosses) {
          const Real x = std::clamp(obs.lower_barrier, l, r);
          const Real y = std::clamp(obs.upper_barrier, l, r);
          Real area = 0;

          if (x > l)
            area += linear_integral(l, x, obs.lower_slope, obs.lower_intercept);
          if (y > x) {
            if (is_maturity) {
              area +=
                  linear_integral(x, y, terminal_slope_, terminal_intercept_);
            } else {
              const Real z = std::clamp(s, x, y);
              area += interp_integral(k - 1, x, z) + interp_integral(k, z, y);
            }
          }
          if (r > y)
            area += linear_integral(y, r, obs.upper_slope, obs.upper_intercept);

          next[k] = area / (r - l);
          continue;
        }
      }

      if (s <= obs.lower_barrier)
        next[k] = std::fma(s, obs.lower_slope, obs.lower_intercept);
      else if (s >= obs.upper_barrier)
        next[k] = std::fma(s, obs.upper_slope, obs.upper_intercept);
      else
        next[k] = is_maturity
                      ? std::fma(s, terminal_slope_, terminal_intercept_)
                      : prev[k];
    }
  }

  /// 对活动切片上的光滑解 v(t, ·) 计算 Delta、Gamma、Theta 以及 Vega PDE 源项
  /// 连续障碍端点采用存活区三点二阶单侧差分 Delta 与 PDE 反解
  /// Gamma，避免跨障碍污染
  void compute_smooth_greeks(Real t, std::span<const Real> active_spots,
                             std::span<const Real> v,
                             std::span<const Real> lower,
                             std::span<const Real> upper, std::span<Real> delta,
                             std::span<Real> gamma, std::span<Real> theta,
                             std::span<Real> vega_src, const Curve &rate,
                             const Curve &dividend,
                             const LocalVol &volatility) const {
    const std::size_t m = active_spots.size();
    const Real r = rate(t);
    const Real carry = r - dividend(t);

    for (std::size_t k = 0; k < m; ++k) {
      const Real s = active_spots[k];
      const Real mu = carry * s;

      if (k == 0) {
        if (has_cont_lower_) {
          const Real h1 = active_spots[1] - active_spots[0];
          const Real h2 = active_spots[2] - active_spots[1];
          const Real h12 = h1 + h2;
          const Real d = -((Real{2} * h1 + h2) / (h1 * h12)) * v[0] +
                         (h12 / (h1 * h2)) * v[1] - (h1 / (h2 * h12)) * v[2];
          const Real th = cont_.lower_intercept_deriv(t);
          const Real vs = volatility(t, s) * s;
          Real g = 0;
          if (vs > Real{0}) {
            g = Real{2} * (r * v[0] - th - mu * d) / (vs * vs);
          } else {
            g = (Real{2} / (h1 * h12)) * v[0] - (Real{2} / (h1 * h2)) * v[1] +
                (Real{2} / (h2 * h12)) * v[2];
          }
          delta[0] = d;
          gamma[0] = g;
          theta[0] = th;
          vega_src[0] = Real{0};
        } else {
          const Real d = (v[1] - v[0]) / (active_spots[1] - s);
          delta[0] = d;
          gamma[0] = Real{0};
          theta[0] = r * v[0] - mu * d;
          vega_src[0] = Real{0};
        }
      } else if (k == m - 1) {
        if (has_cont_upper_) {
          const Real h1 = active_spots[m - 1] - active_spots[m - 2];
          const Real h2 = active_spots[m - 2] - active_spots[m - 3];
          const Real h12 = h1 + h2;
          const Real d = (h1 / (h2 * h12)) * v[m - 3] -
                         (h12 / (h1 * h2)) * v[m - 2] +
                         ((Real{2} * h1 + h2) / (h1 * h12)) * v[m - 1];
          const Real th = cont_.upper_intercept_deriv(t);
          const Real vs = volatility(t, s) * s;
          Real g = 0;
          if (vs > Real{0}) {
            g = Real{2} * (r * v[m - 1] - th - mu * d) / (vs * vs);
          } else {
            g = (Real{2} / (h2 * h12)) * v[m - 3] -
                (Real{2} / (h1 * h2)) * v[m - 2] +
                (Real{2} / (h1 * h12)) * v[m - 1];
          }
          delta[m - 1] = d;
          gamma[m - 1] = g;
          theta[m - 1] = th;
          vega_src[m - 1] = Real{0};
        } else {
          const Real d = (v[m - 1] - v[m - 2]) / (s - active_spots[m - 2]);
          delta[m - 1] = d;
          gamma[m - 1] = Real{0};
          theta[m - 1] = r * v[m - 1] - mu * d;
          vega_src[m - 1] = Real{0};
        }
      } else {
        const Real hm = s - active_spots[k - 1];
        const Real hp = active_spots[k + 1] - s;
        const Real hsum = hm + hp;
        const Real d = (-hp / (hm * hsum)) * v[k - 1] +
                       ((hp - hm) / (hm * hp)) * v[k] +
                       (hm / (hp * hsum)) * v[k + 1];
        const Real g = (Real{2} / (hm * hsum)) * v[k - 1] -
                       (Real{2} / (hm * hp)) * v[k] +
                       (Real{2} / (hp * hsum)) * v[k + 1];
        const Real vol = volatility(t, s);
        const Real vs = vol * s;
        delta[k] = d;
        gamma[k] = g;
        // Theta = -M(t)V，复用价格回推的系数（含局部迎风切换）
        theta[k] = r * v[k] - lower[k - 1] * (v[k - 1] - v[k]) -
                   upper[k] * (v[k + 1] - v[k]);
        vega_src[k] = vs * s * g;
      }
    }
  }

  /// 仅计算活动切片上的 Vega PDE 源项 σ(t, S) S² Γ（CN 步缺失上层源项时兜底）
  void compute_vega_source(Real t, std::span<const Real> active_spots,
                           std::span<const Real> v, std::span<Real> vega_src,
                           const LocalVol &volatility) const {
    const std::size_t m = active_spots.size();
    vega_src.front() = Real{0};
    vega_src.back() = Real{0};
    for (std::size_t k = 1; k + 1 < m; ++k) {
      const Real s = active_spots[k];
      const Real hm = s - active_spots[k - 1];
      const Real hp = active_spots[k + 1] - s;
      const Real hsum = hm + hp;
      const Real g = (Real{2} / (hm * hsum)) * v[k - 1] -
                     (Real{2} / (hm * hp)) * v[k] +
                     (Real{2} / (hp * hsum)) * v[k + 1];
      vega_src[k] = volatility(t, s) * s * s * g;
    }
  }

  /// 第 2 节：组装活动切片上时刻 t 的三对角空间离散矩阵 M(t)
  /// 漂移占优导致非对角元变负时局部切换为一阶迎风差分以保持单调性
  void assemble(Real t, std::span<const Real> active_spots, const Curve &rate,
                const Curve &dividend, const LocalVol &volatility,
                std::span<Real> lower, std::span<Real> diag,
                std::span<Real> upper) const {
    const std::size_t m = active_spots.size();
    const Real r = rate(t);
    const Real carry = r - dividend(t);

    for (std::size_t k = 0; k < m; ++k) {
      const Real s = active_spots[k];
      const Real mu = carry * s;
      Real sub = 0;
      Real sup = 0;

      if (k == 0) {
        if (!has_cont_lower_)
          sup = mu / (active_spots[1] - s);
      } else if (k == m - 1) {
        if (!has_cont_upper_)
          sub = -mu / (s - active_spots[m - 2]);
      } else {
        const Real hm = s - active_spots[k - 1];
        const Real hp = active_spots[k + 1] - s;
        const Real hsum = active_spots[k + 1] - active_spots[k - 1];
        const Real vs = volatility(t, s) * s;
        const Real two_d = vs * vs; // 2 * D_k = (σ S)^2
        sub = (two_d - mu * hp) / (hm * hsum);
        sup = (two_d + mu * hm) / (hp * hsum);

        if (sub < Real{0}) {
          // mu > 0 且漂移占优：漂移项改用前向差分 μ(V_{k+1} - V_k) / h_+
          sub = two_d / (hm * hsum);
          sup = two_d / (hp * hsum) + mu / hp;
        } else if (sup < Real{0}) {
          // mu < 0 且漂移占优：漂移项改用后向差分 μ(V_k - V_{k-1}) / h_-
          sub = two_d / (hm * hsum) - mu / hm;
          sup = two_d / (hp * hsum);
        }
      }

      if (k > 0)
        lower[k - 1] = sub;
      if (k + 1 < m)
        upper[k] = sup;
      diag[k] = -sub - sup - r;
    }
  }

  /// 第 4 节：从 T_M 向 T_0 在活动切片上逐层回推，并填充全域价格与 Greek 曲面
  void solve_pde(const std::vector<Real> &step_thetas, const Curve &rate,
                 const Curve &dividend, const LocalVol &volatility) {
    const std::size_t nt = times_.size();
    const std::size_t ns = spots_.size();
    const std::size_t total = nt * ns;
    const std::size_t lo = active_low_;
    const std::size_t hi = active_high_;
    const std::size_t m = hi - lo + 1;
    const std::span<const Real> active_spots(spots_.data() + lo, m);

    prices_.assign(total, Real{0});
    deltas_.assign(total, Real{0});
    gammas_.assign(total, Real{0});
    thetas_.assign(total, Real{0});
    vegas_.assign(total, Real{0});

    auto row_of = [&](std::vector<Real> &buf, std::size_t ti) {
      return std::span<Real>(buf.data() + ti * ns, ns);
    };

    auto fill_dead_zones = [&](Real t, std::span<Real> p_row,
                               std::span<Real> d_row, std::span<Real> th_row) {
      // 死区 γ = ν = 0，已由 assign(total, 0) 初始化；
      // 连续障碍支付为 a * S + b(t)，死区 Theta = b'(t)
      if (has_cont_lower_) {
        const Real th_lo = cont_.lower_intercept_deriv(t);
        for (std::size_t j = 0; j < lo; ++j) {
          p_row[j] = cont_lower_payoff(t, spots_[j]);
          d_row[j] = cont_.lower_slope;
          th_row[j] = th_lo;
        }
      }
      if (has_cont_upper_) {
        const Real th_hi = cont_.upper_intercept_deriv(t);
        for (std::size_t j = hi + 1; j < ns; ++j) {
          p_row[j] = cont_upper_payoff(t, spots_[j]);
          d_row[j] = cont_.upper_slope;
          th_row[j] = th_hi;
        }
      }
    };

    // 1. 到期日 T_M（最后一行）：逐点记录终值与终值 Greeks
    std::size_t obs_idx = observations_.size() - 1;
    {
      const auto &mat_obs = observations_[obs_idx];
      const Real t_mat = times_[nt - 1];
      auto p_row = row_of(prices_, nt - 1);
      auto d_row = row_of(deltas_, nt - 1);
      auto th_row = row_of(thetas_, nt - 1);
      const Real th_lo =
          has_cont_lower_ ? cont_.lower_intercept_deriv(t_mat) : Real{0};
      const Real th_hi =
          has_cont_upper_ ? cont_.upper_intercept_deriv(t_mat) : Real{0};
      for (std::size_t j = 0; j < ns; ++j) {
        const Real s = spots_[j];
        if (has_cont_lower_ && j <= lo) {
          p_row[j] = cont_lower_payoff(t_mat, s);
          d_row[j] = cont_.lower_slope;
          th_row[j] = th_lo;
        } else if (has_cont_upper_ && j >= hi) {
          p_row[j] = cont_upper_payoff(t_mat, s);
          d_row[j] = cont_.upper_slope;
          th_row[j] = th_hi;
        } else if (s <= mat_obs.lower_barrier) {
          p_row[j] = std::fma(s, mat_obs.lower_slope, mat_obs.lower_intercept);
          d_row[j] = mat_obs.lower_slope;
        } else if (s >= mat_obs.upper_barrier) {
          p_row[j] = std::fma(s, mat_obs.upper_slope, mat_obs.upper_intercept);
          d_row[j] = mat_obs.upper_slope;
        } else {
          p_row[j] = std::fma(s, terminal_slope_, terminal_intercept_);
          d_row[j] = terminal_slope_;
        }
      }
    }
    if (nt == 1)
      return;

    // 活动切片上的 PDE 推进缓冲与三对角矩阵缓冲（时间循环内零堆分配）
    std::vector<Real> pde_curr(m), pde_next(m);
    std::vector<Real> vega_curr(m, Real{0}), vega_next(m);
    std::vector<Real> src_late(m, Real{0}), src_early(m, Real{0});
    std::vector<Real> m_late_l(m - 1), m_late_d(m), m_late_u(m - 1);
    std::vector<Real> m_early_l(m - 1), m_early_d(m), m_early_u(m - 1);
    std::vector<Real> lhs_l(m - 1), lhs_d(m), lhs_u(m - 1);
    bool has_late_matrix = false;
    bool has_late_source = false;

    // gtsv 会原位覆写三对角数组，每次求解前均从 m_early_* 重新构造 I + scale *
    // M^{n-1}， 并将连续障碍端点行置为 Dirichlet 单位行
    auto solve_lhs = [&](Real scale, std::vector<Real> &rhs, Real left_bc,
                         Real right_bc) {
      for (std::size_t k = 0; k + 1 < m; ++k) {
        lhs_l[k] = scale * m_early_l[k];
        lhs_u[k] = scale * m_early_u[k];
      }
      for (std::size_t k = 0; k < m; ++k)
        lhs_d[k] = Real{1} + scale * m_early_d[k];

      if (has_cont_lower_) {
        lhs_d[0] = Real{1};
        lhs_u[0] = Real{0};
        rhs[0] = left_bc;
      }
      if (has_cont_upper_) {
        lhs_l[m - 2] = Real{0};
        lhs_d[m - 1] = Real{1};
        rhs[m - 1] = right_bc;
      }

      if (core::gtsv<Real>(lhs_l, lhs_d, lhs_u, rhs) != 0)
        throw std::runtime_error("Tridiagonal solve failed");
    };

    // PDE 初值对到期跳跃做单元平均，并对连续障碍端点强制施加到期边界值
    apply_observation(active_spots, observations_[obs_idx], true, {}, pde_curr);
    if (has_cont_lower_)
      pde_curr.front() = cont_lower_payoff(times_.back(), active_spots.front());
    if (has_cont_upper_)
      pde_curr.back() = cont_upper_payoff(times_.back(), active_spots.back());

    // 2. 从 i = nt - 1 逐层回推至 i = 0
    for (std::size_t i = nt - 1; i > 0; --i) {
      const Real t_late = times_[i];
      const Real t_early = times_[i - 1];
      const Real dt = t_late - t_early;
      const Real theta = step_thetas[i - 1];

      assemble(t_early, active_spots, rate, dividend, volatility, m_early_l,
               m_early_d, m_early_u);

      // 2.1 构造价格方程右端项并在活动切片上求解 V(t_early^+, ·)
      if (theta == Real{1}) {
        std::copy(pde_curr.begin(), pde_curr.end(), pde_next.begin());
      } else {
        if (!has_late_matrix) {
          assemble(t_late, active_spots, rate, dividend, volatility, m_late_l,
                   m_late_d, m_late_u);
        }
        if (!has_late_source) {
          compute_vega_source(t_late, active_spots, pde_curr, src_late,
                              volatility);
        }

        const Real w_late = (Real{1} - theta) * dt;
        for (std::size_t k = 0; k < m; ++k) {
          Real mv = m_late_d[k] * pde_curr[k];
          if (k > 0)
            mv += m_late_l[k - 1] * pde_curr[k - 1];
          if (k + 1 < m)
            mv += m_late_u[k] * pde_curr[k + 1];
          pde_next[k] = pde_curr[k] + w_late * mv;
        }
      }

      const Real price_left_bc =
          has_cont_lower_ ? cont_lower_payoff(t_early, active_spots.front())
                          : Real{0};
      const Real price_right_bc =
          has_cont_upper_ ? cont_upper_payoff(t_early, active_spots.back())
                          : Real{0};

      solve_lhs(-theta * dt, pde_next, price_left_bc, price_right_bc);
      pde_curr.swap(pde_next);

      auto p_row = row_of(prices_, i - 1);
      auto d_row = row_of(deltas_, i - 1);
      auto g_row = row_of(gammas_, i - 1);
      auto th_row = row_of(thetas_, i - 1);
      auto v_row = row_of(vegas_, i - 1);

      // 填充连续障碍外侧死区（含 b'(t)）
      fill_dead_zones(t_early, p_row, d_row, th_row);

      auto d_active = d_row.subspan(lo, m);
      auto g_active = g_row.subspan(lo, m);
      auto th_active = th_row.subspan(lo, m);

      // 2.2 基于活动切片光滑解计算 Delta、Gamma、Theta 与本层 Vega 源项 f^{n-1}
      compute_smooth_greeks(t_early, active_spots, pde_curr, m_early_l,
                            m_early_u, d_active, g_active, th_active, src_early,
                            rate, dividend, volatility);

      // 2.3 构造 Vega 方程右端项并在活动切片上求解 ν(t_early^+, ·)
      if (theta == Real{1}) {
        for (std::size_t k = 0; k < m; ++k)
          vega_next[k] = vega_curr[k] + dt * src_early[k];
      } else {
        const Real w_late = (Real{1} - theta) * dt;
        const Real w_early = theta * dt;
        for (std::size_t k = 0; k < m; ++k) {
          Real m_vega = m_late_d[k] * vega_curr[k];
          if (k > 0)
            m_vega += m_late_l[k - 1] * vega_curr[k - 1];
          if (k + 1 < m)
            m_vega += m_late_u[k] * vega_curr[k + 1];
          vega_next[k] = vega_curr[k] + w_late * (m_vega + src_late[k]) +
                         w_early * src_early[k];
        }
      }

      solve_lhs(-theta * dt, vega_next, Real{0}, Real{0});
      vega_curr.swap(vega_next);

      // 两轮求解完成后滚动本步矩阵与源项至下一步 late 缓冲
      m_late_l.swap(m_early_l);
      m_late_d.swap(m_early_d);
      m_late_u.swap(m_early_u);
      has_late_matrix = true;
      src_late.swap(src_early);
      has_late_source = true;

      // 2.4 写入活动切片对外曲面；若 t_early 为中间离散观察日，截断并做单元平均
      if (obs_idx > 0 && t_early == observations_[obs_idx - 1].time) {
        --obs_idx;
        const auto &obs = observations_[obs_idx];

        if (i == 1) {
          t0_price_ = pde_curr;
          t0_delta_.assign(d_active.begin(), d_active.end());
          t0_gamma_.assign(g_active.begin(), g_active.end());
          t0_theta_.assign(th_active.begin(), th_active.end());
          t0_vega_ = vega_curr;
        }

        for (std::size_t k = 0; k < m; ++k) {
          const std::size_t j = lo + k;
          const Real s = active_spots[k];
          const bool is_cont_bnd =
              (has_cont_lower_ && k == 0) || (has_cont_upper_ && k == m - 1);

          if (is_cont_bnd) {
            p_row[j] = pde_curr[k];
            v_row[j] = Real{0};
          } else if (s <= obs.lower_barrier) {
            p_row[j] = std::fma(s, obs.lower_slope, obs.lower_intercept);
            d_row[j] = obs.lower_slope;
            g_row[j] = Real{0};
            th_row[j] = Real{0};
            v_row[j] = Real{0};
          } else if (s >= obs.upper_barrier) {
            p_row[j] = std::fma(s, obs.upper_slope, obs.upper_intercept);
            d_row[j] = obs.upper_slope;
            g_row[j] = Real{0};
            th_row[j] = Real{0};
            v_row[j] = Real{0};
          } else {
            p_row[j] = pde_curr[k];
            v_row[j] = vega_curr[k];
          }
        }

        if (i > 1) {
          apply_observation(active_spots, obs, false, pde_curr, pde_next);
          pde_curr.swap(pde_next);
          if (has_cont_lower_)
            pde_curr.front() = cont_lower_payoff(t_early, active_spots.front());
          if (has_cont_upper_)
            pde_curr.back() = cont_upper_payoff(t_early, active_spots.back());

          const Observation vega_obs{
              .time = obs.time,
              .lower_barrier = obs.lower_barrier,
              .upper_barrier = obs.upper_barrier,
          };
          apply_observation(active_spots, vega_obs, false, vega_curr,
                            vega_next);
          vega_curr.swap(vega_next);
          if (has_cont_lower_)
            vega_curr.front() = Real{0};
          if (has_cont_upper_)
            vega_curr.back() = Real{0};

          has_late_source = false;
        }
      } else {
        std::copy(pde_curr.begin(), pde_curr.end(),
                  p_row.begin() + static_cast<std::ptrdiff_t>(lo));
        std::copy(vega_curr.begin(), vega_curr.end(),
                  v_row.begin() + static_cast<std::ptrdiff_t>(lo));
      }
    }
  }
};

} // namespace volaris::engine
