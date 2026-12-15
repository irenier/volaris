#include "test_analytic.hpp"
#include "test_framework.hpp"

#include "volaris/engine/barrier_mc.hpp"
#include "volaris/engine/barrier_pde.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace volaris::engine;

auto const_curve(double v) {
  return [v](double) { return v; };
}

auto const_vol(double v) {
  return [v](double, double) { return v; };
}

// Simple European option MC subclass for engine testing.
template <std::floating_point Real = double>
class SimpleEuropeanMC : public MonteCarloBase<Real> {
  friend class MonteCarloBase<Real>;

public:
  SimpleEuropeanMC(Real T, Real K, bool is_call,
                   std::vector<MCEvent<Real>> extra_events = {})
      : T_(T), K_(K), is_call_(is_call), events_(std::move(extra_events)) {}

private:
  using typename MonteCarloBase<Real>::EmptyState;
  Real T_;
  Real K_;
  bool is_call_;
  std::vector<MCEvent<Real>> events_;

  Real maturity() const noexcept { return T_; }
  std::vector<MCEvent<Real>> events(Real) const { return events_; }
  Real on_maturity(Real spot, EmptyState) const noexcept {
    return std::max(Real{0}, is_call_ ? spot - K_ : K_ - spot);
  }
};

// Test subclass exposing Brownian Bridge helper functions directly.
struct BridgeProbeMC : public MonteCarloBase<double> {
  friend class MonteCarloBase<double>;

  static double lower_prob(const StepContext<double> &ctx, double B) {
    return lower_barrier_hit_prob(ctx, B);
  }
  static double upper_prob(const StepContext<double> &ctx, double B) {
    return upper_barrier_hit_prob(ctx, B);
  }

private:
  double maturity() const noexcept { return 1.0; }
  std::vector<MCEvent<double>> events(double) const { return {}; }
  double on_maturity(double, EmptyState) const noexcept { return 0.0; }
};

// Custom continuous single-barrier knock-out with immediate rebate (using
// Brownian Bridge in on_step).
class ContinuousKnockOutMC : public MonteCarloBase<double> {
  friend class MonteCarloBase<double>;

public:
  ContinuousKnockOutMC(double T, double K, double H, double R, bool is_call,
                       bool is_down)
      : T_(T), K_(K), H_(H), R_(R), is_call_(is_call), is_down_(is_down) {}

private:
  double T_, K_, H_, R_;
  bool is_call_, is_down_;

  double maturity() const noexcept { return T_; }
  std::vector<MCEvent<double>> events(double) const { return {}; }

  StepResult<double> on_step(const StepContext<double> &ctx, EmptyState &,
                             std::mt19937_64 &rng) const {
    const bool hit = is_down_ ? hit_lower_barrier(ctx, H_, rng)
                              : hit_upper_barrier(ctx, H_, rng);
    if (hit)
      return {.cashflow = R_, .terminated = true};
    return {};
  }

  double on_maturity(double spot, EmptyState) const noexcept {
    return std::max(0.0, is_call_ ? spot - K_ : K_ - spot);
  }
};

// Deterministic coupon & flag-merging test contract.
class ScheduleProbeMC : public MonteCarloBase<double> {
  friend class MonteCarloBase<double>;

public:
  struct State {
    int observed_combined = 0;
    bool hit_t0 = false;
  };

  ScheduleProbeMC(double T, std::vector<MCEvent<double>> evs,
                  bool terminate_on_t0 = false)
      : T_(T), events_(std::move(evs)), terminate_on_t0_(terminate_on_t0) {}

private:
  double T_;
  std::vector<MCEvent<double>> events_;
  bool terminate_on_t0_;

  double maturity() const noexcept { return T_; }
  std::vector<MCEvent<double>> events(double) const { return events_; }
  State init_state() const noexcept { return {}; }

  StepResult<double> on_observation(EventFlag flag, double t, double,
                                    State &st) const noexcept {
    if (t == 0.25 && has_flag(flag, EventFlag::Yield)) {
      st.hit_t0 = true;
      return {.cashflow = 3.0, .terminated = terminate_on_t0_};
    }
    if (has_flag(flag, EventFlag::KnockIn) &&
        has_flag(flag, EventFlag::KnockOut) &&
        has_flag(flag, EventFlag::Yield)) {
      ++st.observed_combined;
      return {.cashflow = 7.0, .terminated = false};
    }
    if (has_flag(flag, EventFlag::Yield)) {
      return {.cashflow = 2.0, .terminated = false};
    }
    return {};
  }

  double on_maturity(double, const State &st) const noexcept {
    return 10.0 + 100.0 * static_cast<double>(st.observed_combined) +
           (st.hit_t0 ? 1.0 : 0.0);
  }
};

// Custom hybrid contract: continuous double knock-out with time-varying
// rebate + intermediate discrete coupon. Used to cross-check PDE vs MC engines!
class HybridDoubleBarrierMC : public MonteCarloBase<double> {
  friend class MonteCarloBase<double>;

public:
  HybridDoubleBarrierMC(double T, double K, double B_lo, double B_hi,
                        double t_coupon, double coupon, double r_lo_0,
                        double r_lo_1, double r_hi_0, double r_hi_1)
      : T_(T), K_(K), B_lo_(B_lo), B_hi_(B_hi), t_coupon_(t_coupon),
        coupon_(coupon), r_lo_0_(r_lo_0), r_lo_1_(r_lo_1), r_hi_0_(r_hi_0),
        r_hi_1_(r_hi_1) {}

private:
  double T_, K_, B_lo_, B_hi_, t_coupon_, coupon_;
  double r_lo_0_, r_lo_1_, r_hi_0_, r_hi_1_;

  double maturity() const noexcept { return T_; }
  std::vector<MCEvent<double>> events(double) const {
    return {{t_coupon_, EventFlag::Yield}};
  }

  StepResult<double> on_step(const StepContext<double> &ctx, EmptyState &,
                             std::mt19937_64 &rng) const {
    if (hit_lower_barrier(ctx, B_lo_, rng))
      return {.cashflow = r_lo_0_ + r_lo_1_ * ctx.t_curr, .terminated = true};
    if (hit_upper_barrier(ctx, B_hi_, rng))
      return {.cashflow = r_hi_0_ + r_hi_1_ * ctx.t_curr, .terminated = true};
    return {};
  }

  StepResult<double> on_observation(EventFlag flag, double, double spot,
                                    EmptyState &) const noexcept {
    if (has_flag(flag, EventFlag::Yield) && spot >= K_)
      return {.cashflow = coupon_, .terminated = false};
    return {};
  }

  double on_maturity(double spot, EmptyState) const noexcept {
    return std::max(0.0, spot - K_);
  }
};

// Custom NormalSequenceGenerator that always yields zero shocks
// (deterministic).
struct ZeroNormalGenerator {
  struct State {
    void fill(std::span<double> z_buf) const noexcept {
      std::fill(z_buf.begin(), z_buf.end(), 0.0);
    }
  };
  State make_chunk(std::size_t, std::uint64_t, std::size_t,
                   std::size_t) const noexcept {
    return {};
  }
};

TEST_CASE("MC/InputValidation") {
  const SimpleEuropeanMC<double> call(1.0, 100.0, true);
  const auto r = const_curve(0.03);
  const auto q = const_curve(0.01);
  const auto vol = const_vol(0.2);

  CHECK_THROWS_AS(call.price(1.5, 100.0, r, q, vol), std::invalid_argument);
  CHECK_THROWS_AS(
      call.price(std::numeric_limits<double>::quiet_NaN(), 100.0, r, q, vol),
      std::invalid_argument);
  CHECK_THROWS_AS(call.price(0.0, -1.0, r, q, vol), std::invalid_argument);
  CHECK_THROWS_AS(
      call.price(0.0, std::numeric_limits<double>::infinity(), r, q, vol),
      std::invalid_argument);

  CHECK_THROWS_AS(
      call.price(0.0, 100.0, r, q, vol, MCConfig<double>{.n_paths = 0}),
      std::invalid_argument);
  CHECK_THROWS_AS(
      call.price(0.0, 100.0, r, q, vol, MCConfig<double>{.chunk_size = 0}),
      std::invalid_argument);
  CHECK_THROWS_AS(
      call.price(0.0, 100.0, r, q, vol, MCConfig<double>{.max_time_step = 0.0}),
      std::invalid_argument);
  CHECK_THROWS_AS(call.price(0.0, 100.0, r, q, vol,
                             MCConfig<double>{.max_time_step = -0.01}),
                  std::invalid_argument);

  const SimpleEuropeanMC<double> bad_ev(
      1.0, 100.0, true,
      {{std::numeric_limits<double>::quiet_NaN(), EventFlag::Yield}});
  CHECK_THROWS_AS(bad_ev.price(0.0, 100.0, r, q, vol), std::invalid_argument);
}

TEST_CASE("MC/DeterminismAntitheticAndSEConvergence") {
  const double K = 100.0, T = 1.0, r = 0.04, q = 0.015, sigma = 0.25;
  const SimpleEuropeanMC<double> call(T, K, true);
  const auto ref =
      volaris::test::analytic::bs_european(100.0, K, r, q, sigma, T, true);

  // Bit-identical reproducibility with same seed and chunk_size
  const MCConfig<double> cfg1{.n_paths = 80000,
                              .max_time_step =
                                  std::numeric_limits<double>::infinity(),
                              .seed = 2026,
                              .antithetic = true,
                              .chunk_size = 2048};
  const auto res_a = call.price(0.0, 100.0, const_curve(r), const_curve(q),
                                const_vol(sigma), cfg1);
  const auto res_b = call.price(0.0, 100.0, const_curve(r), const_curve(q),
                                const_vol(sigma), cfg1);
  CHECK(res_a.price == res_b.price);
  CHECK(res_a.std_error == res_b.std_error);
  CHECK_NEAR(res_a.price, ref.price, 4.0 * res_a.std_error);

  // Antithetic variates reduce SE strictly vs plain MC for same total paths
  const MCConfig<double> cfg_plain{.n_paths = 80000,
                                   .max_time_step =
                                       std::numeric_limits<double>::infinity(),
                                   .seed = 2026,
                                   .antithetic = false,
                                   .chunk_size = 2048};
  const auto res_plain = call.price(0.0, 100.0, const_curve(r), const_curve(q),
                                    const_vol(sigma), cfg_plain);
  CHECK_NEAR(res_plain.price, ref.price, 4.0 * res_plain.std_error);
  // For an ATM call, Corr(C(Z), C(-Z)) ≈ -0.4 -> SE ratio ≈ sqrt(1 + rho) ≈
  // 0.77
  CHECK(res_a.std_error < 0.85 * res_plain.std_error);

  // For an ITM call (S=120, K=100), payoff is nearly linear -> stronger
  // variance reduction
  const auto res_itm_a = call.price(0.0, 120.0, const_curve(r), const_curve(q),
                                    const_vol(sigma), cfg1);
  const auto res_itm_p = call.price(0.0, 120.0, const_curve(r), const_curve(q),
                                    const_vol(sigma), cfg_plain);
  CHECK(res_itm_a.std_error < 0.60 * res_itm_p.std_error);

  // SE scales as 1 / sqrt(N): 4x paths -> ~2x smaller SE
  const MCConfig<double> cfg_4x{.n_paths = 320000,
                                .max_time_step =
                                    std::numeric_limits<double>::infinity(),
                                .seed = 999,
                                .antithetic = true,
                                .chunk_size = 4096};
  const auto res_4x = call.price(0.0, 100.0, const_curve(r), const_curve(q),
                                 const_vol(sigma), cfg_4x);
  const double ratio = res_a.std_error / res_4x.std_error;
  CHECK(ratio > 1.85 && ratio < 2.15);
}

TEST_CASE("MC/AnalyticBlackScholesTimeDependentAndEdgeCases") {
  // 1. Time-dependent r(t), q(t), sigma(t) vs exact integrated BS
  const double K = 100.0, T = 1.0;
  const auto r_fn = [](double t) { return 0.02 + 0.04 * t; }; // avg 0.04
  const auto q_fn = [](double t) { return 0.01 + 0.02 * t; }; // avg 0.02
  const auto vol_fn = [](double t, double) { return 0.15 + 0.15 * t; };
  const double sigma_eff = std::sqrt(0.0525);

  const SimpleEuropeanMC<double> call(T, K, true);
  const SimpleEuropeanMC<double> put(T, K, false);
  const MCConfig<double> cfg{
      .n_paths = 160000, .max_time_step = 1.0 / 200.0, .seed = 12345};

  for (double S : {85.0, 100.0, 120.0}) {
    const auto c_ref = volaris::test::analytic::bs_european(S, K, 0.04, 0.02,
                                                            sigma_eff, T, true);
    const auto p_ref = volaris::test::analytic::bs_european(
        S, K, 0.04, 0.02, sigma_eff, T, false);
    const auto c_mc = call.price(0.0, S, r_fn, q_fn, vol_fn, cfg);
    const auto p_mc = put.price(0.0, S, r_fn, q_fn, vol_fn, cfg);
    CHECK_NEAR(c_mc.price, c_ref.price, 0.02 + 4.0 * c_mc.std_error);
    CHECK_NEAR(p_mc.price, p_ref.price, 0.02 + 4.0 * p_mc.std_error);
  }

  // 2. Spot = 0 edge case: Put pays K * exp(-∫ r dt), Call pays 0, SE == 0
  const auto p_zero = put.price(0.0, 0.0, r_fn, q_fn, vol_fn,
                                MCConfig<double>{.n_paths = 1000});
  const auto c_zero = call.price(0.0, 0.0, r_fn, q_fn, vol_fn,
                                 MCConfig<double>{.n_paths = 1000});
  CHECK_NEAR(p_zero.price, K * std::exp(-0.04), 1e-12);
  CHECK_NEAR(p_zero.std_error, 0.0, 1e-12);
  CHECK_NEAR(c_zero.price, 0.0, 1e-12);
  CHECK_NEAR(c_zero.std_error, 0.0, 1e-12);

  // 3. valuation_time == maturity: deterministic payoff, SE == 0
  const auto c_mat = call.price(T, 112.5, r_fn, q_fn, vol_fn);
  const auto p_mat = put.price(T, 87.5, r_fn, q_fn, vol_fn);
  CHECK_NEAR(c_mat.price, 12.5, 1e-12);
  CHECK_NEAR(c_mat.std_error, 0.0, 1e-12);
  CHECK_NEAR(p_mat.price, 12.5, 1e-12);
  CHECK_NEAR(p_mat.std_error, 0.0, 1e-12);
}

TEST_CASE("MC/DiscreteScheduleMergingFilteringAndDiscounting") {
  // Test:
  // - event at 0.1 < valuation_time (0.25) is ignored
  // - event at 0.25 == valuation_time triggers t0_flag (undiscounted cashflow
  // 3)
  // - three separate events at t = 0.5 merge flags -> KnockIn|KnockOut|Yield
  //   -> cashflow 7 and observed_combined == 1
  // - event at t = 0.75 (Yield) -> cashflow 2
  // - event at t = 1.0 (maturity) is NOT run as intermediate step (only
  //   on_maturity runs)
  const double T0 = 0.25;
  const double T = 1.0;
  const auto r_fn = [](double t) {
    return 0.02 + 0.04 * t;
  }; // ∫_a^b r = 0.02(b-a)+0.02(b^2-a^2)
  auto df = [&](double t) {
    const double integral = 0.02 * (t - T0) + 0.02 * (t * t - T0 * T0);
    return std::exp(-integral);
  };

  const std::vector<MCEvent<double>> evs{
      {0.10, EventFlag::Yield},   // before T0 -> filtered
      {0.25, EventFlag::Yield},   // at T0 -> t0_flag, cashflow 3, hit_t0 = true
      {0.50, EventFlag::KnockIn}, // merged at 0.50
      {0.50, EventFlag::KnockOut}, // merged at 0.50
      {0.50, EventFlag::Yield},    // merged at 0.50 -> cashflow 7, combined=1
      {0.75, EventFlag::Yield},    // cashflow 2
      {1.00, EventFlag::Yield},    // at maturity -> filtered from intermediate
      {0.60, EventFlag::None},     // empty flag -> filtered
  };

  // Non-terminating at T0
  const ScheduleProbeMC probe(T, evs, false);
  const auto res =
      probe.price(T0, 100.0, r_fn, const_curve(0.0), const_vol(0.2),
                  MCConfig<double>{.n_paths = 2000, .max_time_step = 0.1});
  const double expected =
      3.0 * df(0.25) + 7.0 * df(0.50) + 2.0 * df(0.75) + 111.0 * df(1.00);
  CHECK_NEAR(res.price, expected, 1e-11);
  CHECK_NEAR(res.std_error, 0.0, 1e-12);

  // Terminating at T0: stops immediately after paying 3.0 with df = 1
  const ScheduleProbeMC probe_term(T, evs, true);
  const auto res_term =
      probe_term.price(T0, 100.0, r_fn, const_curve(0.0), const_vol(0.2),
                       MCConfig<double>{.n_paths = 1000});
  CHECK_NEAR(res_term.price, 3.0, 1e-12);
  CHECK_NEAR(res_term.std_error, 0.0, 1e-12);
}

TEST_CASE("MC/BrownianBridgeHelpersAndContinuousBarrierAnalytic") {
  // 1. Direct unit checks of Brownian Bridge formulas
  const StepContext<double> ctx{.t_prev = 0.0,
                                .t_curr = 0.01,
                                .dt = 0.01,
                                .S_prev = 100.0,
                                .S_curr = 102.0,
                                .sigma = 0.25,
                                .df = 1.0};
  const double expected_lo =
      std::exp(-2.0 * std::log(100.0 / 95.0) * std::log(102.0 / 95.0) /
               (0.25 * 0.25 * 0.01));
  const double expected_hi =
      std::exp(-2.0 * std::log(108.0 / 100.0) * std::log(108.0 / 102.0) /
               (0.25 * 0.25 * 0.01));
  CHECK_NEAR(BridgeProbeMC::lower_prob(ctx, 95.0), expected_lo, 1e-14);
  CHECK_NEAR(BridgeProbeMC::upper_prob(ctx, 108.0), expected_hi, 1e-14);

  // Already breached -> probability 1
  CHECK_NEAR(BridgeProbeMC::lower_prob(ctx, 100.0), 1.0, 0.0);
  CHECK_NEAR(BridgeProbeMC::upper_prob(ctx, 102.0), 1.0, 0.0);

  // Zero dt or zero sigma or infinite barrier -> probability 0 when not
  // breached
  StepContext<double> zero_dt = ctx;
  zero_dt.dt = 0.0;
  CHECK_NEAR(BridgeProbeMC::lower_prob(zero_dt, 95.0), 0.0, 0.0);
  CHECK_NEAR(BridgeProbeMC::upper_prob(zero_dt, 108.0), 0.0, 0.0);
  CHECK_NEAR(
      BridgeProbeMC::lower_prob(ctx, -std::numeric_limits<double>::infinity()),
      0.0, 0.0);
  CHECK_NEAR(
      BridgeProbeMC::upper_prob(ctx, std::numeric_limits<double>::infinity()),
      0.0, 0.0);

  // 2. Continuous Down-and-Out Call with rebate R = 4.0 vs Reiner-Rubinstein
  const double K = 100.0, H_lo = 85.0, R = 4.0, T = 1.0;
  const double r = 0.05, q = 0.02, sigma = 0.25;
  const ContinuousKnockOutMC doc(T, K, H_lo, R, true, true);
  const MCConfig<double> cfg{
      .n_paths = 160000, .max_time_step = 1.0 / 252.0, .seed = 777};

  // Immediate breach at T0 -> returns rebate with SE = 0
  const auto res_hit = doc.price(0.0, 85.0, const_curve(r), const_curve(q),
                                 const_vol(sigma), cfg);
  CHECK_NEAR(res_hit.price, R, 1e-12);
  CHECK_NEAR(res_hit.std_error, 0.0, 1e-12);

  for (double S : {92.0, 100.0, 115.0}) {
    const double ref = volaris::test::analytic::continuous_knock_out(
        S, K, H_lo, R, r, q, sigma, T, true, true);
    const auto res = doc.price(0.0, S, const_curve(r), const_curve(q),
                               const_vol(sigma), cfg);
    CHECK_NEAR(res.price, ref, 0.05 + 4.0 * res.std_error);
  }

  // 3. Continuous Up-and-Out Put with zero rebate vs Reiner-Rubinstein
  const ContinuousKnockOutMC uop(T, K, 120.0, 0.0, false, false);
  for (double S : {85.0, 100.0, 112.0}) {
    const double ref = volaris::test::analytic::continuous_knock_out(
        S, K, 120.0, 0.0, r, q, sigma, T, false, false);
    const auto res = uop.price(0.0, S, const_curve(r), const_curve(q),
                               const_vol(sigma), cfg);
    CHECK_NEAR(res.price, ref, 0.05 + 4.0 * res.std_error);
  }
}

TEST_CASE("MC/CustomNormalSequenceGenerator") {
  // With z_buf identically 0, every path follows S_T = S_0 *
  // exp((r-q-0.5*sig^2)*T)
  const double S0 = 100.0, K = 90.0, T = 1.0, r = 0.05, q = 0.01, sigma = 0.20;
  const SimpleEuropeanMC<double> call(T, K, true);
  const auto res =
      call.price(0.0, S0, const_curve(r), const_curve(q), const_vol(sigma),
                 MCConfig<double>{.n_paths = 200, .max_time_step = 0.1},
                 ZeroNormalGenerator{});
  const double S_T = S0 * std::exp((r - q - 0.5 * sigma * sigma) * T);
  const double expected = std::exp(-r * T) * std::max(0.0, S_T - K);
  CHECK_NEAR(res.price, expected, 1e-12);
  CHECK_NEAR(res.std_error, 0.0, 1e-12);
}

TEST_CASE("MC/CrossCheckEnginesOnHybridContinuousDiscreteContract") {
  // Independent engine-level cross-check between BarrierPDE and MonteCarloBase
  // on a hybrid contract: continuous double knock-out with time-varying
  // rebates + intermediate discrete coupon + local volatility.
  const double T = 1.0, K = 100.0, B_lo = 80.0, B_hi = 130.0;
  const double t_coupon = 0.5, coupon = 3.5;
  const double r_lo_0 = 2.0, r_lo_1 = 3.0;
  const double r_hi_0 = 4.0, r_hi_1 = 2.0;

  const auto r_fn = [](double t) { return 0.03 + 0.01 * t; };
  const auto q_fn = [](double) { return 0.01; };
  const auto local_vol = [](double, double S) {
    const double s_clamped = std::clamp(S, 50.0, 200.0);
    return 0.22 * std::pow(100.0 / s_clamped, 0.25);
  };

  using PDE = BarrierPDE<double>;
  const PDE::Grid grid{.min_spot = 0.0,
                       .max_spot = 220.0,
                       .intervals = 500,
                       .center_width = 6.0,
                       .max_time_step = 1.0 / 250.0};
  const std::vector<PDE::Observation> obs{
      {t_coupon,
       {{.upper_bound = K, .include_upper = false, .continues = true},
        {.continues = true, .intercept = coupon}}},
      {T, {{.upper_bound = K}, {.slope = 1.0, .intercept = -K}}}};
  const PDE::ContinuousBarrier cb{
      .lower_barrier = B_lo,
      .lower_slope = 0.0,
      .lower_intercept = [=](double t) { return r_lo_0 + r_lo_1 * t; },
      .lower_intercept_deriv = [=](double) { return r_lo_1; },
      .upper_barrier = B_hi,
      .upper_slope = 0.0,
      .upper_intercept = [=](double t) { return r_hi_0 + r_hi_1 * t; },
      .upper_intercept_deriv = [=](double) { return r_hi_1; },
  };
  const PDE pde(0.0, obs, cb, grid, r_fn, q_fn, local_vol);

  const HybridDoubleBarrierMC mc(T, K, B_lo, B_hi, t_coupon, coupon, r_lo_0,
                                 r_lo_1, r_hi_0, r_hi_1);
  const MCConfig<double> cfg{
      .n_paths = 160000, .max_time_step = 1.0 / 300.0, .seed = 2026};

  for (double S : {88.0, 100.0, 115.0, 123.0}) {
    const auto mc_res = mc.price(0.0, S, r_fn, q_fn, local_vol, cfg);
    CHECK_PDE_MC(pde.price(S), mc_res, 0.08, 4.0, 0.06,
                 "HybridDoubleBarrier S=" + std::to_string(S));
  }
}

TEST_CASE("MC/FloatPrecisionSupport") {
  const SimpleEuropeanMC<float> call(1.0f, 100.0f, true);
  const auto res = call.price(
      0.0f, 100.0f, [](float) { return 0.03f; }, [](float) { return 0.01f; },
      [](float, float) { return 0.2f; },
      MCConfig<float>{.n_paths = 80000,
                      .max_time_step = std::numeric_limits<float>::infinity(),
                      .seed = 42});
  const auto ref = volaris::test::analytic::bs_european(100.0, 100.0, 0.03,
                                                        0.01, 0.2, 1.0, true);
  CHECK_NEAR(res.price, ref.price, 0.05 + 4.0 * res.std_error);
}

} // namespace

int main(int argc, char **argv) {
  return volaris::test::run_all_tests("MonteCarloBase Engine Tests", argc,
                                      argv);
}
