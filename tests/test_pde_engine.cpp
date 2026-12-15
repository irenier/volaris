#include "test_analytic.hpp"
#include "test_framework.hpp"

#include "volaris/engine/barrier_pde.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using PDE = volaris::engine::BarrierPDE<double>;
using Segment = PDE::Segment;
using Observation = PDE::Observation;
using ContBarrier = PDE::ContinuousBarrier;
using Grid = PDE::Grid;

auto const_curve(double v) {
  return [v](double) { return v; };
}

auto const_vol(double v) {
  return [v](double, double) { return v; };
}

std::vector<Observation> call_maturity_obs(double T, double K) {
  return {{T, {{.upper_bound = K}, {.slope = 1.0, .intercept = -K}}}};
}

std::vector<Observation> put_maturity_obs(double T, double K) {
  return {{T, {{.upper_bound = K, .slope = -1.0, .intercept = K}, {}}}};
}

TEST_CASE("PDE/InputValidation") {
  const Grid valid_grid{.min_spot = 0.0,
                        .max_spot = 200.0,
                        .intervals = 100,
                        .center_width = 5.0,
                        .max_time_step = 0.05};
  const auto r = const_curve(0.03);
  const auto q = const_curve(0.01);
  const auto vol = const_vol(0.2);

  // Empty observations
  CHECK_THROWS_AS(PDE(0.0, {}, ContBarrier{}, valid_grid, r, q, vol),
                  std::invalid_argument);

  // Non-finite valuation_time
  CHECK_THROWS_AS(PDE(std::numeric_limits<double>::quiet_NaN(),
                      call_maturity_obs(1.0, 100.0), ContBarrier{}, valid_grid,
                      r, q, vol),
                  std::invalid_argument);

  // Null std::function callables
  std::function<double(double)> null_curve;
  std::function<double(double, double)> null_vol;
  CHECK_THROWS_AS(PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{},
                      valid_grid, null_curve, q, vol),
                  std::invalid_argument);
  CHECK_THROWS_AS(PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{},
                      valid_grid, r, null_curve, vol),
                  std::invalid_argument);
  CHECK_THROWS_AS(PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{},
                      valid_grid, r, q, null_vol),
                  std::invalid_argument);

  // Invalid grid parameters
  {
    auto g = valid_grid;
    g.min_spot = -1.0;
    CHECK_THROWS_AS(
        PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{}, g, r, q, vol),
        std::invalid_argument);
  }
  {
    auto g = valid_grid;
    g.max_spot = g.min_spot;
    CHECK_THROWS_AS(
        PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{}, g, r, q, vol),
        std::invalid_argument);
  }
  {
    auto g = valid_grid;
    g.intervals = 1;
    CHECK_THROWS_AS(
        PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{}, g, r, q, vol),
        std::invalid_argument);
  }
  {
    auto g = valid_grid;
    g.center_width = 0.0;
    CHECK_THROWS_AS(
        PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{}, g, r, q, vol),
        std::invalid_argument);
  }
  {
    auto g = valid_grid;
    g.max_time_step = -0.01;
    CHECK_THROWS_AS(
        PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{}, g, r, q, vol),
        std::invalid_argument);
  }

  // Invalid continuous barrier: lower >= upper, outside grid, unpaired deriv
  CHECK_THROWS_AS(
      PDE(0.0, call_maturity_obs(1.0, 100.0),
          ContBarrier{.lower_barrier = 120.0, .upper_barrier = 100.0},
          valid_grid, r, q, vol),
      std::invalid_argument);
  CHECK_THROWS_AS(PDE(0.0, call_maturity_obs(1.0, 100.0),
                      ContBarrier{.lower_barrier = 0.0}, valid_grid, r, q, vol),
                  std::invalid_argument);
  CHECK_THROWS_AS(PDE(0.0, call_maturity_obs(1.0, 100.0),
                      ContBarrier{.upper_barrier = 200.0}, valid_grid, r, q,
                      vol),
                  std::invalid_argument);
  CHECK_THROWS_AS(
      PDE(0.0, call_maturity_obs(1.0, 100.0),
          ContBarrier{.lower_barrier = 80.0,
                      .lower_intercept = [](double) { return 1.0; }},
          valid_grid, r, q, vol),
      std::invalid_argument);
  CHECK_THROWS_AS(
      PDE(0.0, call_maturity_obs(1.0, 100.0),
          ContBarrier{.upper_barrier = 130.0,
                      .upper_intercept_deriv = [](double) { return 0.0; }},
          valid_grid, r, q, vol),
      std::invalid_argument);

  // Invalid observation dates and segments
  CHECK_THROWS_AS(PDE(0.5, call_maturity_obs(0.25, 100.0), ContBarrier{},
                      valid_grid, r, q, vol),
                  std::invalid_argument);
  CHECK_THROWS_AS(PDE(0.0,
                      {{0.5, {{.continues = true}}}, {0.5, {{.slope = 1.0}}}},
                      ContBarrier{}, valid_grid, r, q, vol),
                  std::invalid_argument);
  CHECK_THROWS_AS(PDE(0.0, {{1.0, {}}}, ContBarrier{}, valid_grid, r, q, vol),
                  std::invalid_argument);
  CHECK_THROWS_AS(PDE(0.0, {{1.0, {{.upper_bound = 100.0}}}}, ContBarrier{},
                      valid_grid, r, q, vol),
                  std::invalid_argument);
  CHECK_THROWS_AS(PDE(0.0, {{1.0, {{.upper_bound = 250.0}, {}}}}, ContBarrier{},
                      valid_grid, r, q, vol),
                  std::invalid_argument);
  CHECK_THROWS_AS(
      PDE(0.0, {{1.0, {{.upper_bound = 100.0}, {.upper_bound = 90.0}, {}}}},
          ContBarrier{}, valid_grid, r, q, vol),
      std::invalid_argument);
  CHECK_THROWS_AS(PDE(0.0, {{1.0, {{.continues = true}}}}, ContBarrier{},
                      valid_grid, r, q, vol),
                  std::invalid_argument);

  // Invalid extra_dates / pinned_spots / extra_centers / too few intervals
  CHECK_THROWS_AS(PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{},
                      valid_grid, r, q, vol, {1.5}),
                  std::invalid_argument);
  {
    auto g = valid_grid;
    g.pinned_spots = {0.0};
    CHECK_THROWS_AS(
        PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{}, g, r, q, vol),
        std::invalid_argument);
  }
  {
    auto g = valid_grid;
    g.extra_centers = {200.0};
    CHECK_THROWS_AS(
        PDE(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{}, g, r, q, vol),
        std::invalid_argument);
  }
  {
    // 2 continuous barriers -> 3 anchor subsegments -> needs intervals >= 6
    auto g = valid_grid;
    g.intervals = 5;
    CHECK_THROWS_AS(
        PDE(0.0, call_maturity_obs(1.0, 100.0),
            ContBarrier{.lower_barrier = 80.0, .upper_barrier = 120.0}, g, r, q,
            vol),
        std::invalid_argument);
  }

  // Spot query out of grid range
  const PDE pde(0.0, call_maturity_obs(1.0, 100.0), ContBarrier{}, valid_grid,
                r, q, vol);
  CHECK_THROWS_AS(pde.price(-0.01), std::out_of_range);
  CHECK_THROWS_AS(pde.delta(200.01), std::out_of_range);
  CHECK_THROWS_AS(pde.gamma(std::numeric_limits<double>::quiet_NaN()),
                  std::out_of_range);
  CHECK_THROWS_AS(pde.theta(-1.0), std::out_of_range);
  CHECK_THROWS_AS(pde.vega(300.0), std::out_of_range);
}

TEST_CASE("PDE/PriceGridAndTimeGridStructure") {
  const double B_lo = 80.0;
  const double B_hi = 130.0;
  const double pin = 105.0;
  const Grid grid{.min_spot = 0.0,
                  .max_spot = 250.0,
                  .intervals = 200,
                  .center_width = 4.0,
                  .max_time_step = 0.1,
                  .extra_centers = {100.0},
                  .pinned_spots = {pin}};

  const std::vector<Observation> obs{
      {0.5, {{.upper_bound = 110.0, .continues = true}, {.intercept = 10.0}}},
      {1.0, {{.upper_bound = 100.0}, {.slope = 1.0, .intercept = -100.0}}}};
  const ContBarrier cb{.lower_barrier = B_lo, .upper_barrier = B_hi};
  const PDE pde(0.0, obs, cb, grid, const_curve(0.03), const_curve(0.01),
                const_vol(0.2), {0.25});

  const auto spots = pde.spots();
  REQUIRE(spots.size() == grid.intervals + 1);
  CHECK_NEAR(spots.front(), 0.0, 0.0);
  CHECK_NEAR(spots.back(), 250.0, 0.0);

  // Strictly increasing
  for (std::size_t i = 1; i < spots.size(); ++i)
    CHECK(spots[i] > spots[i - 1]);

  // Continuous barriers and pinned spots land on exact grid nodes
  const auto [lo_idx, hi_idx] = pde.active_indices();
  CHECK(lo_idx > 0);
  CHECK(hi_idx < spots.size() - 1);
  CHECK(hi_idx - lo_idx >= 2);
  CHECK_NEAR(spots[lo_idx], B_lo, 0.0);
  CHECK_NEAR(spots[hi_idx], B_hi, 0.0);
  CHECK(std::binary_search(spots.begin(), spots.end(), pin));

  // Clustering: step size near center (100) must be much smaller than near 240
  auto step_near = [&](double target) {
    auto it = std::lower_bound(spots.begin(), spots.end(), target);
    const std::size_t idx = std::clamp<std::size_t>(
        static_cast<std::size_t>(it - spots.begin()), 1, spots.size() - 1);
    return spots[idx] - spots[idx - 1];
  };
  CHECK(step_near(100.0) < 0.35 * step_near(240.0));

  // Time grid: contains all critical dates (0.0, 0.25, 0.5, 1.0) and Rannacher
  // half-steps to the left of each critical date.
  const auto times = pde.times();
  CHECK_NEAR(times.front(), 0.0, 0.0);
  CHECK_NEAR(times.back(), 1.0, 0.0);
  for (std::size_t i = 1; i < times.size(); ++i)
    CHECK(times[i] > times[i - 1]);

  for (double crit : {0.0, 0.25, 0.5, 1.0}) {
    auto it = std::find_if(times.begin(), times.end(), [crit](double t) {
      return std::abs(t - crit) < 1e-13;
    });
    CHECK(it != times.end());
  }
  // Between 0.5 and 1.0 with dt_max=0.1 -> 5 std steps: 3 CN + 2*2 Rannacher =
  // 7 substeps; between 0.0..0.25 (ceil(2.5)=3 -> 1 CN + 4 half = 5); 0.25..0.5
  // -> 5. Total steps = 17, total nodes = 18.
  CHECK(times.size() == 18);

  // Empty centers (single segment maturity, no barriers/pins) -> uniform grid
  const Grid uniform_grid{.min_spot = 10.0,
                          .max_spot = 110.0,
                          .intervals = 20,
                          .center_width = 5.0,
                          .max_time_step = 0.25};
  const PDE uniform_pde(0.0, {{1.0, {{.slope = 1.0, .intercept = -50.0}}}},
                        ContBarrier{}, uniform_grid, const_curve(0.03),
                        const_curve(0.0), const_vol(0.2));
  const auto uspots = uniform_pde.spots();
  for (std::size_t i = 0; i < uspots.size(); ++i)
    CHECK_NEAR(uspots[i], 10.0 + 5.0 * static_cast<double>(i), 1e-12);
}

TEST_CASE("PDE/EuropeanBlackScholesPriceAndAllGreeks") {
  const double K = 100.0;
  const double T = 1.25;
  const double r = 0.045;
  const double q = 0.02;
  const double sigma = 0.25;

  const Grid grid{.min_spot = 0.0,
                  .max_spot = 400.0,
                  .intervals = 600,
                  .center_width = 12.0,
                  .max_time_step = 1.0 / 200.0};

  const PDE call_pde(0.0, call_maturity_obs(T, K), ContBarrier{}, grid,
                     const_curve(r), const_curve(q), const_vol(sigma));
  const PDE put_pde(0.0, put_maturity_obs(T, K), ContBarrier{}, grid,
                    const_curve(r), const_curve(q), const_vol(sigma));

  for (double S : {70.0, 90.0, 100.0, 110.0, 140.0}) {
    const auto c_ref =
        volaris::test::analytic::bs_european(S, K, r, q, sigma, T, true);
    const auto p_ref =
        volaris::test::analytic::bs_european(S, K, r, q, sigma, T, false);

    CHECK_NEAR(call_pde.price(S), c_ref.price, 2e-3);
    CHECK_NEAR(call_pde.delta(S), c_ref.delta, 5e-4);
    CHECK_NEAR(call_pde.gamma(S), c_ref.gamma, 5e-4);
    CHECK_NEAR(call_pde.theta(S), c_ref.theta, 5e-3);
    CHECK_NEAR(call_pde.vega(S), c_ref.vega, 2e-2);

    CHECK_NEAR(put_pde.price(S), p_ref.price, 2e-3);
    CHECK_NEAR(put_pde.delta(S), p_ref.delta, 5e-4);
    CHECK_NEAR(put_pde.gamma(S), p_ref.gamma, 5e-4);
    CHECK_NEAR(put_pde.theta(S), p_ref.theta, 5e-3);
    CHECK_NEAR(put_pde.vega(S), p_ref.vega, 2e-2);

    // Put-Call Parity
    const double parity_rhs = S * std::exp(-q * T) - K * std::exp(-r * T);
    CHECK_NEAR(call_pde.price(S) - put_pde.price(S), parity_rhs, 5e-4);
  }
}

TEST_CASE("PDE/LinearPayoffAndFarFieldBoundary") {
  // Exact reproduction of linear payoff V(T, S) = a*S + b under d^2V/dS^2 = 0
  // far-field boundary conditions.
  const double T = 1.5;
  const double r = 0.05;
  const double q = 0.02;
  const double sigma = 0.30;
  const double a = 2.5;
  const double b = -180.0;

  const Grid grid{.min_spot = 0.0,
                  .max_spot = 300.0,
                  .intervals = 200,
                  .center_width = 10.0,
                  .max_time_step = 1.0 / 200.0};
  const PDE pde(0.0, {{T, {{.slope = a, .intercept = b}}}}, ContBarrier{}, grid,
                const_curve(r), const_curve(q), const_vol(sigma));

  const double df_q = std::exp(-q * T);
  const double df_r = std::exp(-r * T);
  for (double S : {0.0, 50.0, 100.0, 200.0, 300.0}) {
    const double expected_p = a * S * df_q + b * df_r;
    const double expected_d = a * df_q;
    const double expected_th = a * q * S * df_q + b * r * df_r;
    CHECK_NEAR(pde.price(S), expected_p, 1e-4);
    CHECK_NEAR(pde.delta(S), expected_d, 1e-5);
    CHECK_NEAR(pde.gamma(S), 0.0, 1e-9);
    CHECK_NEAR(pde.theta(S), expected_th, 1e-3);
    CHECK_NEAR(pde.vega(S), 0.0, 1e-9);
  }
}

TEST_CASE("PDE/LocalUpwindingAdvectionDominated") {
  // Very low volatility -> drift-dominated (both mu > 0 and mu < 0).
  // Upwinding guarantees M-matrix monotonicity and no spurious oscillations.
  const double K = 100.0;
  const double T = 1.0;
  const double sigma = 1e-4;
  const Grid grid{.min_spot = 0.0,
                  .max_spot = 250.0,
                  .intervals = 250,
                  .center_width = 10.0,
                  .max_time_step = 1.0 / 200.0};

  // Positive drift: r = 0.08, q = 0.0 -> carry = +0.08
  {
    const double r = 0.08, q = 0.0;
    const PDE pde(0.0, call_maturity_obs(T, K), ContBarrier{}, grid,
                  const_curve(r), const_curve(q), const_vol(sigma));
    const double df_r = std::exp(-r * T);
    CHECK_NEAR(pde.price(130.0), 130.0 - K * df_r, 5e-2);
    CHECK_NEAR(pde.price(60.0), 0.0, 1e-3);
    // Monotonicity in S
    double prev = pde.price(10.0);
    for (double S = 20.0; S <= 200.0; S += 10.0) {
      const double cur = pde.price(S);
      CHECK(cur >= prev - 1e-10);
      prev = cur;
    }
  }

  // Negative drift: r = 0.01, q = 0.09 -> carry = -0.08
  {
    const double r = 0.01, q = 0.09;
    const PDE pde(0.0, put_maturity_obs(T, K), ContBarrier{}, grid,
                  const_curve(r), const_curve(q), const_vol(sigma));
    const double df_r = std::exp(-r * T);
    const double df_q = std::exp(-q * T);
    CHECK_NEAR(pde.price(60.0), K * df_r - 60.0 * df_q, 5e-2);
    CHECK_NEAR(pde.price(150.0), 0.0, 1e-3);
    // Monotonically non-increasing Put price in S
    double prev = pde.price(10.0);
    for (double S = 20.0; S <= 200.0; S += 10.0) {
      const double cur = pde.price(S);
      CHECK(cur <= prev + 1e-10);
      prev = cur;
    }
  }
}

TEST_CASE("PDE/CellAveragingDigitalAndRedundantSegments") {
  // Cash-or-Nothing digital call has a jump discontinuity at K.
  // Cell averaging removes sawtooth oscillations and achieves high accuracy.
  const double K = 100.0;
  const double T = 0.75;
  const double r = 0.03;
  const double q = 0.01;
  const double sigma = 0.22;

  const std::vector<Observation> digital_obs{
      {T, {{.upper_bound = K, .intercept = 0.0}, {.intercept = 1.0}}}};

  const auto run_digital = [&](std::size_t intervals, double dt) {
    const Grid g{.min_spot = 0.0,
                 .max_spot = 300.0,
                 .intervals = intervals,
                 .center_width = 8.0,
                 .max_time_step = dt};
    return PDE(0.0, digital_obs, ContBarrier{}, g, const_curve(r),
               const_curve(q), const_vol(sigma));
  };

  const PDE coarse = run_digital(100, 1.0 / 50.0);
  const PDE medium = run_digital(250, 1.0 / 120.0);
  const PDE fine = run_digital(500, 1.0 / 250.0);

  const double ref_atm =
      volaris::test::analytic::bs_digital_cash(K, K, r, q, sigma, T, true);
  const double err_coarse = std::abs(coarse.price(K) - ref_atm);
  const double err_fine = std::abs(fine.price(K) - ref_atm);
  CHECK(err_fine < err_coarse);
  CHECK(err_fine < 5e-4);

  for (double S : {80.0, 95.0, 100.0, 105.0, 125.0}) {
    const double ref =
        volaris::test::analytic::bs_digital_cash(S, K, r, q, sigma, T, true);
    CHECK_NEAR(fine.price(S), ref, 1e-3);
  }
  CHECK(std::abs(medium.price(K) - ref_atm) < 2e-3);

  // Redundant split segment (identical coefficients across breakpoint) should
  // give the exact same result as unsplit segment (no midpoint bias).
  const Grid g{.min_spot = 0.0,
               .max_spot = 250.0,
               .intervals = 200,
               .center_width = 10.0,
               .max_time_step = 1.0 / 100.0};
  const std::vector<Observation> obs_clean{
      {0.5, {{.continues = true, .intercept = 2.0}}},
      {1.0, {{.upper_bound = 100.0}, {.slope = 1.0, .intercept = -100.0}}}};
  const std::vector<Observation> obs_redundant{
      {0.5,
       {{.upper_bound = 95.0, .continues = true, .intercept = 2.0},
        {.continues = true, .intercept = 2.0}}},
      {1.0, {{.upper_bound = 100.0}, {.slope = 1.0, .intercept = -100.0}}}};
  const PDE p_clean(0.0, obs_clean, ContBarrier{}, g, const_curve(r),
                    const_curve(q), const_vol(sigma));
  const PDE p_red(0.0, obs_redundant, ContBarrier{}, g, const_curve(r),
                  const_curve(q), const_vol(sigma));
  for (double S : {80.0, 95.0, 100.0, 120.0})
    CHECK_NEAR(p_clean.price(S), p_red.price(S), 1e-12);
}

TEST_CASE("PDE/TimeDependentCurvesAnalyticMatch") {
  // For time-only r(t), q(t), sigma(t), Black-Scholes holds exactly with:
  //   r_eff = (1/T) ∫ r(t) dt
  //   q_eff = (1/T) ∫ q(t) dt
  //   sigma_eff = sqrt((1/T) ∫ sigma(t)^2 dt)
  const double K = 100.0;
  const double T = 1.0;

  // r(t) = 0.02 + 0.04*t -> integral = 0.04
  const auto r_fn = [](double t) { return 0.02 + 0.04 * t; };
  // q(t) = 0.01 + 0.02*t -> integral = 0.02
  const auto q_fn = [](double t) { return 0.01 + 0.02 * t; };
  // sigma(t) = 0.15 + 0.15*t -> ∫(0.15+0.15t)^2 dt = [ (0.15+0.15t)^3 / 0.45
  // ]_0^1
  //          = (0.3^3 - 0.15^3)/0.45 = 0.0525 -> sigma_eff = sqrt(0.0525)
  const auto vol_fn = [](double t, double) { return 0.15 + 0.15 * t; };

  const double r_eff = 0.04;
  const double q_eff = 0.02;
  const double sigma_eff = std::sqrt(0.0525);

  const Grid grid{.min_spot = 0.0,
                  .max_spot = 350.0,
                  .intervals = 500,
                  .center_width = 10.0,
                  .max_time_step = 1.0 / 300.0};
  const PDE pde(0.0, call_maturity_obs(T, K), ContBarrier{}, grid, r_fn, q_fn,
                vol_fn);

  for (double S : {80.0, 100.0, 120.0}) {
    const auto ref = volaris::test::analytic::bs_european(S, K, r_eff, q_eff,
                                                          sigma_eff, T, true);
    CHECK_NEAR(pde.price(S), ref.price, 5e-3);
    CHECK_NEAR(pde.delta(S), ref.delta, 1e-3);
    CHECK_NEAR(pde.gamma(S), ref.gamma, 1e-3);
  }
}

TEST_CASE("PDE/ContinuousBarriersAnalyticAndRebate") {
  const double K = 100.0;
  const double T = 1.0;
  const double r = 0.05;
  const double q = 0.02;
  const double sigma = 0.25;

  const Grid grid{.min_spot = 0.0,
                  .max_spot = 350.0,
                  .intervals = 600,
                  .center_width = 8.0,
                  .max_time_step = 1.0 / 250.0};

  // 1. Down-and-Out Call (H = 85 < K = 100) with constant rebate R = 4.0
  {
    const double H = 85.0;
    const double R = 4.0;
    const ContBarrier cb{
        .lower_barrier = H,
        .lower_slope = 0.0,
        .lower_intercept = [R](double) { return R; },
        .lower_intercept_deriv = [](double) { return 0.0; },
    };
    const PDE pde(0.0, call_maturity_obs(T, K), cb, grid, const_curve(r),
                  const_curve(q), const_vol(sigma));

    // Dead zone & exact barrier
    CHECK_NEAR(pde.price(70.0), R, 1e-12);
    CHECK_NEAR(pde.price(H), R, 1e-12);
    CHECK_NEAR(pde.delta(H), 0.0, 1e-12);
    CHECK_NEAR(pde.gamma(H), 0.0, 1e-12);
    CHECK_NEAR(pde.theta(H), 0.0, 1e-12);
    CHECK_NEAR(pde.vega(H), 0.0, 1e-12);

    for (double S : {88.0, 95.0, 100.0, 115.0, 140.0}) {
      const double ref = volaris::test::analytic::continuous_knock_out(
          S, K, H, R, r, q, sigma, T, true, true);
      CHECK_NEAR(pde.price(S), ref, 1.5e-2);
    }
  }

  // 2. Up-and-Out Put (H = 120 > K = 100) with zero rebate
  {
    const double H = 120.0;
    const ContBarrier cb{.upper_barrier = H};
    const PDE pde(0.0, put_maturity_obs(T, K), cb, grid, const_curve(r),
                  const_curve(q), const_vol(sigma));
    CHECK_NEAR(pde.price(H), 0.0, 1e-12);
    CHECK_NEAR(pde.price(150.0), 0.0, 1e-12);

    for (double S : {75.0, 90.0, 100.0, 110.0, 117.0}) {
      const double ref = volaris::test::analytic::continuous_knock_out(
          S, K, H, 0.0, r, q, sigma, T, false, false);
      CHECK_NEAR(pde.price(S), ref, 1.5e-2);
    }
  }

  // 3. Up-and-Out Call (H = 130 > K = 100) with rebate R = 2.5
  {
    const double H = 130.0;
    const double R = 2.5;
    const ContBarrier cb{
        .upper_barrier = H,
        .upper_slope = 0.0,
        .upper_intercept = [R](double) { return R; },
        .upper_intercept_deriv = [](double) { return 0.0; },
    };
    const PDE pde(0.0, call_maturity_obs(T, K), cb, grid, const_curve(r),
                  const_curve(q), const_vol(sigma));
    for (double S : {85.0, 100.0, 115.0, 125.0}) {
      const double ref = volaris::test::analytic::continuous_knock_out(
          S, K, H, R, r, q, sigma, T, true, false);
      CHECK_NEAR(pde.price(S), ref, 1.5e-2);
    }
  }
}

TEST_CASE("PDE/GreeksAgainstFiniteDifferenceOnTimeVaryingContinuousBarrier") {
  // Double continuous barrier with time-varying rebate b(t) = c0 + c1*t and
  // non-zero slope a, plus an intermediate discrete coupon observation.
  // Verify Delta, Gamma, Theta, Vega against central finite-difference bumps
  // and verify the Black-Scholes PDE residual in the interior.
  const double T = 1.0;
  const double r = 0.04;
  const double q = 0.015;
  const double sigma = 0.24;

  const Grid grid{.min_spot = 0.0,
                  .max_spot = 250.0,
                  .intervals = 500,
                  .center_width = 6.0,
                  .max_time_step = 1.0 / 250.0};

  const std::vector<Observation> obs{
      {0.5,
       {{.upper_bound = 100.0, .continues = true, .intercept = 1.0},
        {.continues = true, .intercept = 3.0}}},
      {T, {{.upper_bound = 100.0}, {.slope = 1.0, .intercept = -100.0}}}};

  const ContBarrier cb{
      .lower_barrier = 80.0,
      .lower_slope = 0.05,
      .lower_intercept = [](double t) { return 2.0 + 3.0 * t; },
      .lower_intercept_deriv = [](double) { return 3.0; },
      .upper_barrier = 135.0,
      .upper_slope = 0.0,
      .upper_intercept = [](double t) { return 5.0 + 4.0 * t; },
      .upper_intercept_deriv = [](double) { return 4.0; },
  };

  const double t0 = 0.1;
  const PDE base(t0, obs, cb, grid, const_curve(r), const_curve(q),
                 const_vol(sigma), {}, true);

  // Dead zone analytical Greeks (including b'(t) for Theta!)
  CHECK_NEAR(base.price(75.0), 0.05 * 75.0 + 2.0 + 3.0 * t0, 1e-12);
  CHECK_NEAR(base.delta(75.0), 0.05, 1e-12);
  CHECK_NEAR(base.gamma(75.0), 0.0, 1e-12);
  CHECK_NEAR(base.theta(75.0), 3.0, 1e-12);
  CHECK_NEAR(base.vega(75.0), 0.0, 1e-12);

  CHECK_NEAR(base.price(135.0), 5.0 + 4.0 * t0, 1e-12);
  CHECK_NEAR(base.delta(135.0), 0.0, 1e-12);
  CHECK_NEAR(base.theta(135.0), 4.0, 1e-12);
  CHECK_NEAR(base.vega(135.0), 0.0, 1e-12);

  // Bump sigma for FD Vega, bump t0 for FD Theta
  const double dsig = 1e-4;
  const PDE vol_up(t0, obs, cb, grid, const_curve(r), const_curve(q),
                   const_vol(sigma + dsig));
  const PDE vol_dn(t0, obs, cb, grid, const_curve(r), const_curve(q),
                   const_vol(sigma - dsig));

  const double dt_bump = 1e-4;
  const PDE t_up(t0 + dt_bump, obs, cb, grid, const_curve(r), const_curve(q),
                 const_vol(sigma));
  const PDE t_dn(t0 - dt_bump, obs, cb, grid, const_curve(r), const_curve(q),
                 const_vol(sigma));

  const double dS_delta = 0.1;
  const double dS_gamma = 1.0; // larger than local grid spacing so linear
                               // interpolation does not flatten 2nd diff
  for (double S : {86.0, 100.0, 115.0, 128.0}) {
    const double fd_delta =
        (base.price(S + dS_delta) - base.price(S - dS_delta)) /
        (2.0 * dS_delta);
    const double fd_gamma = (base.price(S + dS_gamma) - 2.0 * base.price(S) +
                             base.price(S - dS_gamma)) /
                            (dS_gamma * dS_gamma);
    const double fd_vega = (vol_up.price(S) - vol_dn.price(S)) / (2.0 * dsig);
    const double fd_theta = (t_up.price(S) - t_dn.price(S)) / (2.0 * dt_bump);

    CHECK_NEAR(base.delta(S), fd_delta, 5e-3);
    CHECK_NEAR(base.gamma(S), fd_gamma, 5e-3);
    CHECK_NEAR(base.vega(S), fd_vega, 3e-2);
    CHECK_NEAR(base.theta(S), fd_theta, 5e-2);

    // Check PDE residual: Θ + (r-q)S Δ + 0.5 σ² S² Γ - r V == 0
    const double res = base.theta(S) + (r - q) * S * base.delta(S) +
                       0.5 * sigma * sigma * S * S * base.gamma(S) -
                       r * base.price(S);
    CHECK_NEAR(res, 0.0, 2e-2);
  }
}

TEST_CASE("PDE/ValuationOnObservationDayAndSurfaceConsistency") {
  // Verify README Section 5 valuation-day semantics:
  // 1) store_surfaces = false vs true must return identical scalar queries
  // 2) T_0 == T_1 (first discrete observation): continuation vs settlement
  //    segments, include_upper open vs closed boundary
  // 3) T_0 == T_M (single time layer)
  const Grid grid{.min_spot = 0.0,
                  .max_spot = 200.0,
                  .intervals = 200,
                  .center_width = 5.0,
                  .max_time_step = 1.0 / 100.0};
  const auto r = const_curve(0.03);
  const auto q = const_curve(0.01);
  const auto vol = const_vol(0.2);

  const std::vector<Observation> obs{
      {0.0,
       {{.upper_bound = 80.0,
         .include_upper = true,
         .continues = false,
         .slope = 0.0,
         .intercept = 5.0},
        {.upper_bound = 120.0,
         .include_upper = false,
         .continues = true,
         .slope = 0.1,
         .intercept = 2.0},
        {.continues = false, .slope = 0.0, .intercept = 15.0}}},
      {1.0, {{.upper_bound = 100.0}, {.slope = 1.0, .intercept = -100.0}}}};

  const ContBarrier cb{
      .lower_barrier = 60.0,
      .lower_slope = 0.0,
      .lower_intercept = [](double t) { return 1.0 + 2.0 * t; },
      .lower_intercept_deriv = [](double) { return 2.0; }};

  const PDE pde_nosurf(0.0, obs, cb, grid, r, q, vol, {}, false);
  const PDE pde_surf(0.0, obs, cb, grid, r, q, vol, {}, true);

  CHECK(!pde_nosurf.has_surfaces());
  CHECK(pde_nosurf.price_surface().empty());
  CHECK(pde_surf.has_surfaces());
  CHECK(pde_surf.price_surface().extent(0) == pde_surf.times().size());
  CHECK(pde_surf.price_surface().extent(1) == pde_surf.spots().size());

  // Exact boundary checks at T_0 = 0.0:
  // S = 60 -> continuous lower barrier takes precedence
  CHECK_NEAR(pde_nosurf.price(60.0), 1.0, 1e-12);
  CHECK_NEAR(pde_nosurf.theta(60.0), 2.0, 1e-12);
  // S = 80 -> include_upper = true -> settlement segment pays 5.0
  CHECK_NEAR(pde_nosurf.price(80.0), 5.0, 1e-12);
  CHECK_NEAR(pde_nosurf.delta(80.0), 0.0, 1e-12);
  CHECK_NEAR(pde_nosurf.gamma(80.0), 0.0, 1e-12);
  CHECK_NEAR(pde_nosurf.theta(80.0), 0.0, 1e-12);
  CHECK_NEAR(pde_nosurf.vega(80.0), 0.0, 1e-12);
  // S = 120 -> include_upper = false on middle segment -> upper settlement
  // pays 15.0
  CHECK_NEAR(pde_nosurf.price(120.0), 15.0, 1e-12);
  CHECK_NEAR(pde_nosurf.vega(120.0), 0.0, 1e-12);

  // Continuation segment: scalar query adds cashflow (0.1*S + 2.0) to V^+ and
  // 0.1 to Delta^+; store_surfaces=true and false must match identically!
  for (double S : {50.0, 60.0, 75.0, 80.0, 85.0, 100.0, 119.5, 120.0, 150.0}) {
    CHECK_NEAR(pde_nosurf.price(S), pde_surf.price(S), 1e-12);
    CHECK_NEAR(pde_nosurf.delta(S), pde_surf.delta(S), 1e-12);
    CHECK_NEAR(pde_nosurf.gamma(S), pde_surf.gamma(S), 1e-12);
    CHECK_NEAR(pde_nosurf.theta(S), pde_surf.theta(S), 1e-12);
    CHECK_NEAR(pde_nosurf.vega(S), pde_surf.vega(S), 1e-12);
  }

  // Also check surface values at grid nodes at t = T_0 match scalar queries
  // (except continuous barrier boundary where surface stores one-sided
  // Delta/Gamma)
  const auto spots = pde_surf.spots();
  const auto p_surf = pde_surf.price_surface();
  const auto v_surf = pde_surf.vega_surface();
  for (std::size_t j = 0; j < spots.size(); ++j) {
    CHECK_NEAR((p_surf[0, j]), pde_surf.price(spots[j]), 1e-12);
    CHECK_NEAR((v_surf[0, j]), pde_surf.vega(spots[j]), 1e-12);
  }

  // Single time layer: T_0 == T_M (both store_surfaces = true and false)
  const PDE mat_pde(1.0, call_maturity_obs(1.0, 100.0), cb, grid, r, q, vol, {},
                    true);
  const PDE mat_pde_nosurf(1.0, call_maturity_obs(1.0, 100.0), cb, grid, r, q,
                           vol, {}, false);
  CHECK(mat_pde.times().size() == 1);
  CHECK_NEAR(mat_pde.price(55.0), 3.0, 1e-12); // cont lower barrier 1 + 2*1
  CHECK_NEAR(mat_pde.theta(55.0), 2.0, 1e-12);
  CHECK_NEAR(mat_pde.price(90.0), 0.0, 1e-12);
  CHECK_NEAR(mat_pde.price(125.0), 25.0, 1e-12);
  CHECK_NEAR(mat_pde.delta(125.0), 1.0, 1e-12);
  CHECK_NEAR(mat_pde.gamma(125.0), 0.0, 1e-12);
  CHECK_NEAR(mat_pde.vega(125.0), 0.0, 1e-12);
  for (double S : {55.0, 60.0, 90.0, 100.0, 125.0}) {
    CHECK_NEAR(mat_pde_nosurf.price(S), mat_pde.price(S), 1e-12);
    CHECK_NEAR(mat_pde_nosurf.delta(S), mat_pde.delta(S), 1e-12);
    CHECK_NEAR(mat_pde_nosurf.gamma(S), mat_pde.gamma(S), 1e-12);
    CHECK_NEAR(mat_pde_nosurf.theta(S), mat_pde.theta(S), 1e-12);
    CHECK_NEAR(mat_pde_nosurf.vega(S), mat_pde.vega(S), 1e-12);
  }
}

TEST_CASE("PDE/FloatPrecisionSupport") {
  using PDEF = volaris::engine::BarrierPDE<float>;
  const PDEF::Grid grid{.min_spot = 0.0f,
                        .max_spot = 300.0f,
                        .intervals = 250,
                        .center_width = 10.0f,
                        .max_time_step = 1.0f / 100.0f};
  const std::vector<PDEF::Observation> obs{
      {1.0f, {{.upper_bound = 100.0f}, {.slope = 1.0f, .intercept = -100.0f}}}};
  const PDEF pde(
      0.0f, obs, PDEF::ContinuousBarrier{}, grid, [](float) { return 0.03f; },
      [](float) { return 0.01f; }, [](float, float) { return 0.2f; });

  const auto ref = volaris::test::analytic::bs_european(100.0, 100.0, 0.03,
                                                        0.01, 0.2, 1.0, true);
  CHECK_NEAR(pde.price(100.0f), ref.price, 2e-2);
  CHECK_NEAR(pde.delta(100.0f), ref.delta, 5e-3);
  CHECK_NEAR(pde.vega(100.0f), ref.vega, 2e-1);
}

} // namespace

int main(int argc, char **argv) {
  return volaris::test::run_all_tests("BarrierPDE Engine Tests", argc, argv);
}
