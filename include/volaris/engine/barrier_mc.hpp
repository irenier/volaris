#pragma once

#include "volaris/core/common.hpp"
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace volaris::engine {

/// 离散观察事件标志位（uint8_t，最多支持 8 种独立事件）。
enum class EventFlag : std::uint8_t {
  None = 0,
  KnockIn = 1u << 0,
  KnockOut = 1u << 1,
  Yield = 1u << 2,
};

constexpr EventFlag operator|(EventFlag a, EventFlag b) noexcept {
  return static_cast<EventFlag>(std::to_underlying(a) | std::to_underlying(b));
}

constexpr EventFlag operator&(EventFlag a, EventFlag b) noexcept {
  return static_cast<EventFlag>(std::to_underlying(a) & std::to_underlying(b));
}

constexpr EventFlag &operator|=(EventFlag &a, EventFlag b) noexcept {
  return a = (a | b);
}

constexpr bool has_flag(EventFlag mask, EventFlag flag) noexcept {
  return (mask & flag) != EventFlag::None;
}

constexpr bool any_flag(EventFlag mask) noexcept {
  return mask != EventFlag::None;
}

/// 标准正态向量生成器概念（每条路径产出 dim 个独立 N(0, 1)）。
/// - make_chunk(dim, seed, chunk_id, chunk_begin)：定位本 chunk 的随机流起点
/// - state.fill(z_buf)：填满当前路径全部时间步的标准正态随机数 z_buf[0..dim-1]
template <typename Gen, typename Real>
concept NormalSequenceGenerator =
    std::floating_point<Real> &&
    requires(const Gen &gen, std::size_t dim, std::uint64_t seed,
             std::size_t chunk_id, std::size_t chunk_begin,
             std::span<Real> z_buf) {
      { gen.make_chunk(dim, seed, chunk_id, chunk_begin) };
      requires requires(decltype(gen.make_chunk(
          dim, seed, chunk_id, chunk_begin)) state) { state.fill(z_buf); };
    };

/// 默认伪随机标准正态生成器（基于 mt19937_64，按 chunk 独立派生种子）。
template <std::floating_point Real = double> struct Mt19937NormalGenerator {
  struct ChunkState {
    std::mt19937_64 rng;
    std::normal_distribution<Real> norm{Real{0}, Real{1}};

    void fill(std::span<Real> z_buf) {
      for (Real &z : z_buf)
        z = norm(rng);
    }
  };

  ChunkState make_chunk(std::size_t /*dim*/, std::uint64_t seed,
                        std::size_t chunk_id,
                        std::size_t /*chunk_begin*/) const {
    return ChunkState{
        std::mt19937_64(core::splitmix64(seed ^ core::splitmix64(chunk_id)))};
  }
};

template <std::floating_point Real = double> struct MCConfig {
  std::size_t n_paths = 100000;
  Real max_time_step =
      Real{1} / Real{252}; // 最大时间步长（年），> 0；+inf 表示仅按观察日步进
  std::uint64_t seed = 42;
  bool antithetic = true;        // 是否使用对偶变量降方差
  std::size_t chunk_size = 4096; // OpenMP 分块粒度
};

/// Monte Carlo 估值结果（均值与标准误）。
template <std::floating_point Real = double> struct MCResult {
  Real price{};
  Real std_error{};
};

template <std::floating_point Real = double> struct MCEvent {
  Real time{};
  EventFlag flag{EventFlag::None};
};

template <std::floating_point Real = double> struct StepResult {
  Real cashflow{};
  bool terminated{false};
};

/// 单步演化上下文，供连续障碍监测钩子 on_step 使用。
template <std::floating_point Real = double> struct StepContext {
  Real t_prev{};
  Real t_curr{};
  Real dt{};
  Real S_prev{};
  Real S_curr{};
  Real sigma{};
  Real df{}; // 步末贴现因子 exp(-∫_{T0}^{t_curr} r(s) ds)
};

/// 基于 C++23 deducing this 的静态多态 Monte Carlo 基类
// （同时支持离散观察与连续障碍）。 派生类需提供（须为 public，
// 或声明 MonteCarloBase<Real> 为友元）：
/// - Real maturity() const
/// - std::vector<MCEvent<Real>> events(Real valuation_time) const
/// - Real on_maturity(Real spot, const PathState &state) const
/// 按需覆盖（均为 const 成员函数）：
/// - PathState init_state() const
/// - StepResult<Real> on_observation(EventFlag flag, Real t, Real spot,
///                                   PathState &state) const
/// - StepResult<Real> on_step(const StepContext<Real> &ctx, PathState &state,
///                            std::mt19937_64 &rng) const
template <std::floating_point Real = double> class MonteCarloBase {
public:
  template <
      Curve<Real> RateCurve, Curve<Real> DivCurve, LocalVol<Real> VolModel,
      NormalSequenceGenerator<Real> Generator = Mt19937NormalGenerator<Real>>
  MCResult<Real> price(this const auto &self, Real valuation_time, Real spot,
                       const RateCurve &rate, const DivCurve &dividend,
                       const VolModel &volatility,
                       const MCConfig<Real> &cfg = {},
                       const Generator &generator = {}) {
    const Real maturity = self.maturity();
    if (!std::isfinite(valuation_time) || !std::isfinite(maturity) ||
        !(valuation_time <= maturity) || !std::isfinite(spot) ||
        !(spot >= Real{0}) || cfg.n_paths == 0 || cfg.chunk_size == 0 ||
        !(cfg.max_time_step > Real{0})) {
      throw std::invalid_argument("Invalid Monte Carlo inputs");
    }

    const auto schedule =
        build_schedule(valuation_time, maturity, self.events(valuation_time),
                       rate, dividend, cfg.max_time_step);
    return simulate(self, valuation_time, spot, schedule, volatility, cfg,
                    generator);
  }

protected:
  MonteCarloBase() = default;
  MonteCarloBase(const MonteCarloBase &) = default;
  MonteCarloBase &operator=(const MonteCarloBase &) = default;
  MonteCarloBase(MonteCarloBase &&) = default;
  MonteCarloBase &operator=(MonteCarloBase &&) = default;
  ~MonteCarloBase() = default;

  struct EmptyState {};
  EmptyState init_state() const noexcept { return {}; }

  /// 离散观察日默认空操作；按需覆盖，根据 flag 返回现金流与是否提前终止。
  template <typename State>
  StepResult<Real> on_observation(EventFlag /*flag*/, Real /*t*/, Real /*spot*/,
                                  State & /*state*/) const noexcept {
    return {};
  }

  /// 连续障碍监测默认空操作；仅离散观察的产品无需覆盖，编译期零开销。
  /// 估值日 T_0 处会以 dt = 0、S_prev = S_curr = spot
  /// 调用一次，用于检测初始即触障。
  template <typename State>
  StepResult<Real> on_step(const StepContext<Real> & /*ctx*/, State & /*state*/,
                           std::mt19937_64 & /*rng*/) const noexcept {
    return {};
  }

  /// Brownian Bridge 下障碍越障概率 P(min_{t in [t_prev, t_curr]} S_t <= B)。
  static Real lower_barrier_hit_prob(const StepContext<Real> &ctx,
                                     Real barrier) noexcept {
    if (ctx.S_prev <= barrier || ctx.S_curr <= barrier)
      return Real{1};
    if (!std::isfinite(barrier) || !(barrier > Real{0}) ||
        !(ctx.dt > Real{0}) || !(ctx.sigma > Real{0}))
      return Real{0};
    const Real a = std::log(ctx.S_prev / barrier);
    const Real b = std::log(ctx.S_curr / barrier);
    const Real var = ctx.sigma * ctx.sigma * ctx.dt;
    return std::exp(Real{-2} * a * b / var);
  }

  /// Brownian Bridge 上障碍越障概率 P(max_{t in [t_prev, t_curr]} S_t >= B)。
  static Real upper_barrier_hit_prob(const StepContext<Real> &ctx,
                                     Real barrier) noexcept {
    if (ctx.S_prev >= barrier || ctx.S_curr >= barrier)
      return Real{1};
    if (!std::isfinite(barrier) || !(ctx.S_prev > Real{0}) ||
        !(ctx.S_curr > Real{0}) || !(ctx.dt > Real{0}) ||
        !(ctx.sigma > Real{0}))
      return Real{0};
    const Real a = std::log(barrier / ctx.S_prev);
    const Real b = std::log(barrier / ctx.S_curr);
    const Real var = ctx.sigma * ctx.sigma * ctx.dt;
    return std::exp(Real{-2} * a * b / var);
  }

  /// 按 Brownian Bridge 概率采样当前步是否触及下障碍 S <= barrier。
  static bool hit_lower_barrier(const StepContext<Real> &ctx, Real barrier,
                                std::mt19937_64 &rng) {
    if (ctx.S_prev <= barrier || ctx.S_curr <= barrier)
      return true;
    const Real p = lower_barrier_hit_prob(ctx, barrier);
    if (!(p > Real{0}))
      return false;
    return std::uniform_real_distribution<Real>(Real{0}, Real{1})(rng) < p;
  }

  /// 按 Brownian Bridge 概率采样当前步是否触及上障碍 S >= barrier。
  static bool hit_upper_barrier(const StepContext<Real> &ctx, Real barrier,
                                std::mt19937_64 &rng) {
    if (ctx.S_prev >= barrier || ctx.S_curr >= barrier)
      return true;
    const Real p = upper_barrier_hit_prob(ctx, barrier);
    if (!(p > Real{0}))
      return false;
    return std::uniform_real_distribution<Real>(Real{0}, Real{1})(rng) < p;
  }

private:
  struct Step {
    Real t_prev{};
    Real t_curr{};
    Real dt{};
    Real sqrt_dt{};
    Real df{};         // exp(-∫_{T0}^{t_curr} r(s) ds)
    Real drift_base{}; // ∫_{t_prev}^{t_curr} (r(s) - q(s)) ds
    EventFlag flag{
        EventFlag::None}; // None 表示纯细分步或到期步，非 None 表示中间观察日
  };

  struct Schedule {
    std::vector<Step> steps;
    EventFlag t0_flag{EventFlag::None}; // 估值日恰好是观察日时的事件标志
  };

  template <Curve<Real> RateCurve, Curve<Real> DivCurve>
  static Schedule build_schedule(Real valuation_time, Real maturity,
                                 std::vector<MCEvent<Real>> events,
                                 const RateCurve &rate,
                                 const DivCurve &dividend, Real max_time_step) {
    Schedule sched{};
    if (valuation_time == maturity)
      return sched;

    // 过滤空事件及 [valuation_time, maturity) 外的事件并按时间排序；到期日由
    // on_maturity 单独处理。
    std::erase_if(events, [&](const auto &e) {
      if (!std::isfinite(e.time))
        throw std::invalid_argument("Invalid observation time");
      return !any_flag(e.flag) || e.time < valuation_time || e.time >= maturity;
    });
    std::sort(events.begin(), events.end(),
              [](const auto &a, const auto &b) { return a.time < b.time; });
    events.push_back({maturity, EventFlag::None});

    Real t_prev = valuation_time;
    Real r_integral = Real{0};

    for (const auto &ev : events) {
      const Real t_end = ev.time;
      // 合并估值日当天的事件标志位
      if (t_end == valuation_time) {
        sched.t0_flag |= ev.flag;
        continue;
      }

      // 合并同一观察日的事件标志位
      if (t_end == t_prev) {
        sched.steps.back().flag |= ev.flag;
        continue;
      }

      // 按 max_time_step 细分当前区间（扣除浮点舍入容差，避免整数倍多切一步）
      std::size_t sub_steps = 1;
      if (std::isfinite(max_time_step)) {
        const Real ratio = (t_end - t_prev) / max_time_step;
        if (!(ratio <
              static_cast<Real>(std::numeric_limits<std::size_t>::max())))
          throw std::length_error("Too many time steps");
        const Real scale_ratio =
            std::max(std::abs(t_prev), std::abs(t_end)) / max_time_step;
        const Real tol = std::min(
            Real{0.25}, Real{8} * std::numeric_limits<Real>::epsilon() *
                            std::max(Real{1}, scale_ratio));
        sub_steps =
            static_cast<std::size_t>(std::max(Real{1}, std::ceil(ratio - tol)));
      }

      const Real t_start = t_prev;

      for (std::size_t k = 1; k <= sub_steps; ++k) {
        const Real t_curr = (k == sub_steps)
                                ? t_end
                                : std::lerp(t_start, t_end,
                                            static_cast<Real>(k) /
                                                static_cast<Real>(sub_steps));
        if (!(t_curr > t_prev))
          throw std::invalid_argument("Time grid collapsed at this precision");
        const Real dt = t_curr - t_prev;
        const Real r_int = core::simpson_rule(rate, t_prev, t_curr);
        const Real q_int = core::simpson_rule(dividend, t_prev, t_curr);
        r_integral += r_int;

        sched.steps.push_back({
            .t_prev = t_prev,
            .t_curr = t_curr,
            .dt = dt,
            .sqrt_dt = std::sqrt(dt),
            .df = std::exp(-r_integral),
            .drift_base = r_int - q_int,
            .flag = (k == sub_steps) ? ev.flag : EventFlag::None,
        });
        t_prev = t_curr;
      }
    }

    return sched;
  }

  template <typename Self, LocalVol<Real> VolModel>
  static Real simulate_path(const Self &self, Real valuation_time, Real spot,
                            const Schedule &sched, const VolModel &vol,
                            std::span<const Real> z_buf, Real z_sign,
                            std::mt19937_64 &aux_rng) {
    auto state = self.init_state();
    Real S = spot;
    Real pv = Real{0};

    // 单步事件观察：贴现记录回调现金流，返回路径是否提前终止。
    auto observe = [&](const StepContext<Real> &ctx, EventFlag flag) {
      // 将回调产生的现金流按当前时刻贴现因子计入 pv
      auto book = [&](const auto &res) {
        if (res.cashflow != Real{0})
          pv += ctx.df * res.cashflow;
        return res.terminated;
      };

      // 同一时刻先检查连续障碍，未终止时再处理离散观察事件
      if (book(self.on_step(ctx, state, aux_rng)))
        return true;
      else
        return any_flag(flag) &&
               book(self.on_observation(flag, ctx.t_curr, ctx.S_curr, state));
    };

    // 处理估值日初始就触发连续障碍，或者恰好是离散观察日的情况
    if (observe({.t_prev = valuation_time,
                 .t_curr = valuation_time,
                 .S_prev = S,
                 .S_curr = S,
                 .df = Real{1}},
                sched.t0_flag))
      return pv;

    for (std::size_t k = 0; k < sched.steps.size(); ++k) {
      const auto &st = sched.steps[k];
      const Real z = z_sign * z_buf[k];
      const Real S_prev = S;
      // 对数空间左端点 Euler-Maruyama 演化
      const Real sigma = vol(st.t_prev, S_prev);
      const Real log_step = st.drift_base - Real{0.5} * sigma * sigma * st.dt +
                            sigma * st.sqrt_dt * z;
      S *= std::exp(log_step);

      if (observe({.t_prev = st.t_prev,
                   .t_curr = st.t_curr,
                   .dt = st.dt,
                   .S_prev = S_prev,
                   .S_curr = S,
                   .sigma = sigma,
                   .df = st.df},
                  st.flag))
        return pv;
    }

    // 路径未提前终止，结算到期收益并贴现
    const Real df_T = sched.steps.empty() ? Real{1} : sched.steps.back().df;
    pv += df_T * self.on_maturity(S, state);
    return pv;
  }

  /// Welford 在线统计量 + Chan 并行合并（数值稳定且支持按 chunk 确定性归约）。
  struct RunningStats {
    std::size_t count{0};
    Real mean{0};
    Real m2{0};

    void push(Real x) noexcept {
      ++count;
      const Real delta = x - mean;
      mean += delta / static_cast<Real>(count);
      m2 += delta * (x - mean);
    }

    void merge(const RunningStats &other) noexcept {
      if (other.count == 0)
        return;
      if (count == 0) {
        *this = other;
        return;
      }
      const std::size_t total = count + other.count;
      const Real n_a = static_cast<Real>(count);
      const Real n_b = static_cast<Real>(other.count);
      const Real n = static_cast<Real>(total);
      const Real delta = other.mean - mean;
      mean += delta * (n_b / n);
      m2 += other.m2 + delta * delta * (n_a * (n_b / n));
      count = total;
    }
  };

  template <typename Self, LocalVol<Real> VolModel,
            NormalSequenceGenerator<Real> Generator>
  static MCResult<Real> simulate(const Self &self, Real valuation_time,
                                 Real spot, const Schedule &sched,
                                 const VolModel &vol, const MCConfig<Real> &cfg,
                                 const Generator &generator) {
    const std::size_t dim = sched.steps.size();
    // 估值日即到期日：无需时间步演化，仅执行初始观察与到期结算
    if (dim == 0) {
      std::mt19937_64 aux_rng(core::splitmix64(cfg.seed));
      return {.price = simulate_path(self, valuation_time, spot, sched, vol, {},
                                     Real{1}, aux_rng),
              .std_error = Real{0}};
    }

    const std::size_t n_samples =
        cfg.antithetic ? (cfg.n_paths + 1) / 2 : cfg.n_paths;
    const std::size_t n_chunks =
        (n_samples + cfg.chunk_size - 1) / cfg.chunk_size;
    std::vector<RunningStats> chunk_stats(n_chunks);

#pragma omp parallel
    {
      std::vector<Real> z_buf(dim);

#pragma omp for schedule(dynamic)
      for (std::size_t c = 0; c < n_chunks; ++c) {
        const std::size_t begin = c * cfg.chunk_size;
        const std::size_t end = std::min(begin + cfg.chunk_size, n_samples);

        auto chunk_gen = generator.make_chunk(dim, cfg.seed, c, begin);
        // 供连续障碍 on_step 采样使用的独立辅助随机流（混入 wyhash
        // 常量与主随机流域分隔）。
        std::mt19937_64 aux_rng(core::splitmix64(
            cfg.seed ^ 0xa0761d6478bd642fULL ^ core::splitmix64(c)));

        RunningStats local{};
        for (std::size_t i = begin; i < end; ++i) {
          chunk_gen.fill(z_buf);
          Real sample = simulate_path(self, valuation_time, spot, sched, vol,
                                      z_buf, Real{1}, aux_rng);
          if (cfg.antithetic) {
            const Real anti = simulate_path(self, valuation_time, spot, sched,
                                            vol, z_buf, Real{-1}, aux_rng);
            sample = Real{0.5} * (sample + anti);
          }
          local.push(sample);
        }
        chunk_stats[c] = local;
      }
    }

    // 按块顺序归约，保证不同线程数和动态调度下结果逐位可复现。
    RunningStats total{};
    for (const auto &st : chunk_stats)
      total.merge(st);

    Real std_error = Real{0};
    if (total.count > 1) {
      const Real n = static_cast<Real>(total.count);
      const Real variance = std::max(Real{0}, total.m2) / (n - Real{1});
      std_error = std::sqrt(variance / n);
    }
    return {.price = total.mean, .std_error = std_error};
  }
};

} // namespace volaris::engine
