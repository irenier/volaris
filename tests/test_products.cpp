#include "test_analytic.hpp"
#include "test_framework.hpp"

#include "volaris/volaris.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if __has_include(<hdf5_hl.h>)
#include <hdf5_hl.h>
#endif

namespace {

using namespace volaris::engine;
using namespace volaris::products;

constexpr double inf = std::numeric_limits<double>::infinity();

auto const_curve(double v) {
  return [v](double) { return v; };
}

auto const_vol(double v) {
  return [v](double, double) { return v; };
}

// Smooth bounded local volatility with negative skew around reference S_ref.
auto skew_local_vol(double base_vol, double S_ref) {
  return [base_vol, S_ref](double t, double S) {
    const double s_eff = std::clamp<double>(S, 0.4 * S_ref, 2.5 * S_ref);
    return base_vol * (1.0 + 0.1 * t) * std::pow(S_ref / s_eff, 0.25);
  };
}

// Generate evenly spaced dates strictly inside (0, T): k*T/n for k = 1..n-1.
std::vector<double> make_schedule(double T, std::size_t n) {
  std::vector<double> dates;
  if (n > 1) {
    dates.reserve(n - 1);
    for (std::size_t k = 1; k < n; ++k)
      dates.push_back(T * static_cast<double>(k) / static_cast<double>(n));
  }
  return dates;
}

// ============================================================================
// 1. Vanilla & VanillaPortfolio
// ============================================================================

TEST_CASE("Product/Vanilla_PDE_MC_Analytic") {
  const double K = 105.0, T = 1.0, r = 0.04, q = 0.015, sigma = 0.22;
  const BarrierPDE<double>::Grid grid{.min_spot = 0.0,
                                      .max_spot = 350.0,
                                      .intervals = 500,
                                      .center_width = 10.0,
                                      .max_time_step = 1.0 / 150.0};
  const MCConfig<double> mc_cfg{
      .n_paths = 160000, .max_time_step = inf, .seed = 101};

  for (bool is_call : {true, false}) {
    const VanillaTerms<double> terms{
        .time_settle = T, .K = K, .is_call = is_call};
    const Vanilla<double> pde(0.0, terms, grid, const_curve(r), const_curve(q),
                              const_vol(sigma));
    const VanillaMC<double> mc(terms);

    for (double S : {80.0, 100.0, 105.0, 125.0}) {
      const auto ref =
          volaris::test::analytic::bs_european(S, K, r, q, sigma, T, is_call);
      const auto mc_res = mc.price(0.0, S, const_curve(r), const_curve(q),
                                   const_vol(sigma), mc_cfg);
      CHECK_NEAR(pde.price(S), ref.price, 3e-3);
      CHECK_NEAR(pde.delta(S), ref.delta, 1e-3);
      CHECK_NEAR(pde.gamma(S), ref.gamma, 1e-3);
      CHECK_NEAR(pde.vega(S), ref.vega, 3e-2);
      CHECK_PDE_MC(pde.price(S), mc_res, 0.01, 4.0, 0.08,
                   (is_call ? "VanillaCall S=" : "VanillaPut S=") +
                       std::to_string(S));
    }

    // Closed-form helper functions (q = 0)
    const double bs_helper =
        is_call ? european_call_price<double>(100.0, K, r, sigma, T)
                : european_put_price<double>(100.0, K, r, sigma, T);
    const auto ref_q0 = volaris::test::analytic::bs_european<double>(
        100.0, K, r, 0.0, sigma, T, is_call);
    CHECK_NEAR(bs_helper, ref_q0.price, 1e-12);
  }

  // Local vol + time-dependent curves: PDE vs MC cross-check
  const auto r_fn = [](double t) { return 0.02 + 0.03 * t; };
  const auto q_fn = [](double t) { return 0.01 + 0.01 * t; };
  const auto lvol = skew_local_vol(0.22, 100.0);
  const VanillaTerms<double> put_terms{
      .time_settle = T, .K = K, .is_call = false};
  const Vanilla<double> lv_pde(0.0, put_terms, grid, r_fn, q_fn, lvol);
  const VanillaMC<double> lv_mc(put_terms);
  const MCConfig<double> lv_cfg{
      .n_paths = 160000, .max_time_step = 1.0 / 200.0, .seed = 102};
  for (double S : {85.0, 105.0, 125.0}) {
    const auto mc_res = lv_mc.price(0.0, S, r_fn, q_fn, lvol, lv_cfg);
    CHECK_PDE_MC(lv_pde.price(S), mc_res, 0.03, 4.0, 0.06,
                 "VanillaPut LocalVol S=" + std::to_string(S));
  }

  // Maturity valuation & validation
  const Vanilla<double> mat_pde(T, put_terms, grid, r_fn, q_fn, lvol);
  const auto mat_mc = lv_mc.price(T, 92.0, r_fn, q_fn, lvol, lv_cfg);
  CHECK_NEAR(mat_pde.price(92.0), 13.0, 1e-12);
  CHECK_NEAR(mat_mc.price, 13.0, 1e-12);
  CHECK_THROWS_AS(
      (VanillaTerms<double>{.time_settle = 1.0, .K = 0.0}.validate()),
      std::invalid_argument);
  CHECK_THROWS_AS(
      Vanilla<double>(0.0, VanillaTerms<double>{.time_settle = 1.0, .K = 400.0},
                      grid, r_fn, q_fn, lvol),
      std::invalid_argument);
}

TEST_CASE("Product/VanillaPortfolio_FactoriesAndCustom_PDE_MC") {
  const double T = 1.0, r = 0.035, q = 0.01, sigma = 0.24;
  const BarrierPDE<double>::Grid grid{.min_spot = 0.0,
                                      .max_spot = 350.0,
                                      .intervals = 500,
                                      .center_width = 10.0,
                                      .max_time_step = 1.0 / 150.0};
  const MCConfig<double> mc_cfg{
      .n_paths = 150000, .max_time_step = inf, .seed = 201};

  struct NamedStrategy {
    std::string name;
    VanillaPortfolioTerms<double> terms;
  };
  const std::vector<NamedStrategy> strategies{
      {"spread_call",
       VanillaPortfolioTerms<double>::spread(T, 90.0, 115.0, true)},
      {"spread_put_dir",
       VanillaPortfolioTerms<double>::spread(T, 90.0, 115.0, false)},
      {"butterfly",
       VanillaPortfolioTerms<double>::butterfly(T, 85.0, 100.0, 115.0, true)},
      {"strangle_pricelib",
       VanillaPortfolioTerms<double>::strangle(T, 90.0, 110.0, true)},
      {"straddle", VanillaPortfolioTerms<double>::straddle(T, 100.0, true)},
      {"condor", VanillaPortfolioTerms<double>::condor(T, 80.0, 95.0, 105.0,
                                                       120.0, true)},
      {"discount_call_default",
       VanillaPortfolioTerms<double>::discount_call(T, 100.0, 0.8)},
      {"discount_call_explicit",
       VanillaPortfolioTerms<double>::discount_call(T, 110.0, 0.6, 85.0)},
      {"collar", VanillaPortfolioTerms<double>::collar(T, 90.0, 115.0, true)},
      {"risk_reversal_pricelib",
       VanillaPortfolioTerms<double>::risk_reversal(T, 90.0, 110.0, true)},
      {"custom_unsorted_dup",
       VanillaPortfolioTerms<double>{
           .time_settle = T,
           .underlying_position = 0.5,
           .legs = {{.K = 110.0, .is_call = true, .position = -1.5},
                    {.K = 90.0, .is_call = false, .position = 2.0},
                    {.K = 100.0, .is_call = true, .position = 1.0},
                    {.K = 100.0, .is_call = false, .position = -0.5},
                    {.K = 90.0, .is_call = true, .position = 0.75}}}},
  };

  for (const auto &st : strategies) {
    const VanillaPortfolio<double> pde(0.0, st.terms, grid, const_curve(r),
                                       const_curve(q), const_vol(sigma));
    const VanillaPortfolioMC<double> mc(st.terms);
    for (double S : {92.0, 105.0}) {
      // Exact analytic linear combination
      double analytic_val = st.terms.underlying_position * S * std::exp(-q * T);
      for (const auto &leg : st.terms.legs) {
        analytic_val +=
            leg.position * volaris::test::analytic::bs_european(
                               S, leg.K, r, q, sigma, T, leg.is_call)
                               .price;
      }
      const auto mc_res = mc.price(0.0, S, const_curve(r), const_curve(q),
                                   const_vol(sigma), mc_cfg);
      CHECK_NEAR(pde.price(S), analytic_val, 5e-3);
      CHECK_PDE_MC(pde.price(S), mc_res, 0.02, 4.0, 0.12,
                   st.name + " S=" + std::to_string(S));
    }
  }

  // Local vol cross-check on custom multi-leg portfolio
  const auto lvol = skew_local_vol(0.24, 100.0);
  const auto &custom = strategies.back().terms;
  const VanillaPortfolio<double> lv_pde(0.0, custom, grid, const_curve(r),
                                        const_curve(q), lvol);
  const VanillaPortfolioMC<double> lv_mc(custom);
  const auto lv_res = lv_mc.price(
      0.0, 100.0, const_curve(r), const_curve(q), lvol,
      MCConfig<double>{
          .n_paths = 150000, .max_time_step = 1.0 / 200.0, .seed = 202});
  CHECK_PDE_MC(lv_pde.price(100.0), lv_res, 0.04, 4.0, 0.12,
               "Portfolio custom local vol");

  // Factory validation errors
  CHECK_THROWS_AS(VanillaPortfolioTerms<double>::spread(T, 110.0, 90.0),
                  std::invalid_argument);
  CHECK_THROWS_AS(
      VanillaPortfolioTerms<double>::butterfly(T, 100.0, 95.0, 110.0),
      std::invalid_argument);
  CHECK_THROWS_AS(
      VanillaPortfolioTerms<double>::condor(T, 80.0, 95.0, 90.0, 120.0),
      std::invalid_argument);
}

// ============================================================================
// 2. SharkFin
// ============================================================================

TEST_CASE("Product/SharkFin_UnilateralAndDouble_PDE_MC") {
  const double T = 1.0;
  const auto r_fn = [](double t) { return 0.03 + 0.01 * t; };
  const auto q_fn = [](double) { return 0.005; };
  const auto obs_dates = make_schedule(T, 12); // monthly knock-out

  const BarrierPDE<double>::Grid grid{.min_spot = 0.0,
                                      .max_spot = 250.0,
                                      .intervals = 500,
                                      .center_width = 4.0,
                                      .max_time_step = 1.0 / 180.0};
  const MCConfig<double> mc_cfg{
      .n_paths = 200000, .max_time_step = 1.0 / 240.0, .seed = 301};

  // 1. Unilateral Upward SharkFin
  {
    const SharkFinTerms<double> terms{.time_out = obs_dates,
                                      .time_settle = T,
                                      .B_lower = -inf,
                                      .K_upper = 100.0,
                                      .B_upper = 116.0,
                                      .c_U = 4.0,
                                      .p_U = 1.1};
    const SharkFin<double> pde(0.0, terms, grid, r_fn, q_fn, const_vol(0.20));
    const SharkFinMC<double> mc(terms);
    for (double S : {90.0, 100.0, 110.0, 115.0}) {
      const auto mc_res = mc.price(0.0, S, r_fn, q_fn, const_vol(0.20), mc_cfg);
      CHECK_PDE_MC(pde.price(S), mc_res, 0.04, 4.0, 0.04,
                   "SharkFin Up S=" + std::to_string(S));
    }
  }

  // 2. Unilateral Downward SharkFin
  {
    const SharkFinTerms<double> terms{.time_out = obs_dates,
                                      .time_settle = T,
                                      .B_lower = 84.0,
                                      .K_lower = 100.0,
                                      .B_upper = inf,
                                      .c_L = 3.5,
                                      .p_L = 0.9};
    const SharkFin<double> pde(0.0, terms, grid, r_fn, q_fn, const_vol(0.20));
    const SharkFinMC<double> mc(terms);
    for (double S : {86.0, 95.0, 100.0, 110.0}) {
      const auto mc_res = mc.price(0.0, S, r_fn, q_fn, const_vol(0.20), mc_cfg);
      CHECK_PDE_MC(pde.price(S), mc_res, 0.04, 4.0, 0.04,
                   "SharkFin Down S=" + std::to_string(S));
    }
  }

  // 3. Double SharkFin with local volatility, K_lower < K_upper
  {
    const auto lvol = skew_local_vol(0.18, 100.0);
    const SharkFinTerms<double> terms{.time_out = obs_dates,
                                      .time_settle = T,
                                      .B_lower = 84.0,
                                      .K_lower = 96.0,
                                      .K_upper = 104.0,
                                      .B_upper = 118.0,
                                      .c_L = 2.5,
                                      .c_U = 5.0,
                                      .p_L = 1.0,
                                      .p_U = 1.2};
    const SharkFin<double> pde(0.0, terms, grid, r_fn, q_fn, lvol);
    const SharkFinMC<double> mc(terms);
    for (double S : {88.0, 96.0, 100.0, 108.0, 114.0}) {
      const auto mc_res = mc.price(0.0, S, r_fn, q_fn, lvol, mc_cfg);
      CHECK_PDE_MC(pde.price(S), mc_res, 0.04, 4.0, 0.04,
                   "SharkFin Double LV S=" + std::to_string(S));
    }
  }

  // 4. Double SharkFin with K_lower == K_upper and zero participation p_L = 0
  // (lower barrier still active, no put participation)
  {
    const SharkFinTerms<double> terms{.time_out = {}, // maturity-only auto-obs
                                      .time_settle = T,
                                      .B_lower = 85.0,
                                      .K_lower = 0.0, // ignored when p_L == 0
                                      .K_upper = 100.0,
                                      .B_upper = 120.0,
                                      .c_L = 2.0,
                                      .c_U = 4.0,
                                      .p_L = 0.0,
                                      .p_U = 1.0};
    const SharkFin<double> pde(0.0, terms, grid, r_fn, q_fn, const_vol(0.20));
    const SharkFinMC<double> mc(terms);
    for (double S : {85.0, 100.0, 115.0}) {
      const auto mc_res = mc.price(0.0, S, r_fn, q_fn, const_vol(0.20), mc_cfg);
      CHECK_PDE_MC(pde.price(S), mc_res, 0.04, 4.0, 0.04,
                   "SharkFin p_L=0 MatOnly S=" + std::to_string(S));
    }
  }
}

TEST_CASE("Product/SharkFin_MidTermBoundaryAndValidation") {
  const double T = 1.0;
  const SharkFinTerms<double> terms{.time_out = {0.25, 0.5, 0.75},
                                    .time_settle = T,
                                    .B_lower = 85.0,
                                    .K_lower = 95.0,
                                    .K_upper = 105.0,
                                    .B_upper = 115.0,
                                    .c_L = 3.0,
                                    .c_U = 6.0,
                                    .p_L = 1.0,
                                    .p_U = 1.0};
  const BarrierPDE<double>::Grid grid{.min_spot = 0.0,
                                      .max_spot = 220.0,
                                      .intervals = 300,
                                      .center_width = 4.0,
                                      .max_time_step = 1.0 / 150.0};
  const auto r = const_curve(0.03);
  const auto q = const_curve(0.01);
  const auto vol = const_vol(0.2);

  // Valuation on observation day t0 = 0.5: historical 0.25 trimmed;
  // S <= 85 pays c_L * 0.5 = 1.5; S >= 115 pays c_U * 0.5 = 3.0 immediately!
  const SharkFin<double> pde(0.5, terms, grid, r, q, vol);
  const SharkFinMC<double> mc(terms);
  const MCConfig<double> cfg{
      .n_paths = 160000, .max_time_step = 1.0 / 200.0, .seed = 302};

  CHECK_NEAR(pde.price(85.0), 1.5, 1e-12);
  CHECK_NEAR(mc.price(0.5, 85.0, r, q, vol, cfg).price, 1.5, 1e-12);
  CHECK_NEAR(pde.price(115.0), 3.0, 1e-12);
  CHECK_NEAR(mc.price(0.5, 115.0, r, q, vol, cfg).price, 3.0, 1e-12);

  const auto mid_mc = mc.price(0.5, 100.0, r, q, vol, cfg);
  CHECK_PDE_MC(pde.price(100.0), mid_mc, 0.04, 4.0, 0.04,
               "SharkFin MidTerm S=100");

  // Validation errors
  CHECK_THROWS_AS(
      (SharkFinTerms<double>{.time_out = {}, .time_settle = 1.0}.validate()),
      std::invalid_argument); // neither barrier finite
  CHECK_THROWS_AS((SharkFinTerms<double>{.time_out = {},
                                         .time_settle = 1.0,
                                         .B_lower = 110.0,
                                         .K_lower = 100.0,
                                         .B_upper = 105.0}
                       .validate()),
                  std::invalid_argument);
  CHECK_THROWS_AS((SharkFinTerms<double>{.time_out = {},
                                         .time_settle = 1.0,
                                         .B_lower = 85.0,
                                         .K_lower = 105.0,
                                         .K_upper = 95.0,
                                         .B_upper = 115.0}
                       .validate()),
                  std::invalid_argument);
}

// ============================================================================
// 3. Airbag
// ============================================================================

TEST_CASE("Product/Airbag_PDE_MC_AndAlreadyKnockedIn") {
  const double T = 1.0, K = 100.0, B_in = 82.0;
  const double r = 0.035, q = 0.01;
  const auto in_dates = make_schedule(T, 24); // biweekly knock-in
  const BarrierPDE<double>::Grid grid{.min_spot = 0.0,
                                      .max_spot = 300.0,
                                      .intervals = 500,
                                      .center_width = 5.0,
                                      .max_time_step = 1.0 / 180.0};
  const MCConfig<double> mc_cfg{
      .n_paths = 200000, .max_time_step = 1.0 / 240.0, .seed = 401};

  // 1. Asymmetric participations with local volatility
  {
    const auto lvol = skew_local_vol(0.22, 100.0);
    const AirbagTerms<double> terms{.time_in = in_dates,
                                    .time_settle = T,
                                    .K = K,
                                    .B_in = B_in,
                                    .p_in = 1.4,
                                    .p_call = 1.2,
                                    .p_reset = 0.75,
                                    .already_knocked_in = false};
    const Airbag<double> pde(0.0, terms, grid, const_curve(r), const_curve(q),
                             lvol, {}, true);
    const AirbagMC<double> mc(terms);

    for (double S : {75.0, 82.0, 92.0, 100.0, 115.0}) {
      const auto mc_res =
          mc.price(0.0, S, const_curve(r), const_curve(q), lvol, mc_cfg);
      CHECK_PDE_MC(pde.price(S), mc_res, 0.06, 4.0, 0.08,
                   "Airbag Asymmetric LV S=" + std::to_string(S));
    }

    // Verify 2-leg surface accumulation matches scalar price at t0 grid nodes
    const auto spots = pde.spots();
    const auto surf = pde.price_surface();
    REQUIRE(!surf.empty());
    for (std::size_t j = 0; j < spots.size(); j += 50)
      CHECK_NEAR((surf[0, j]), pde.price(spots[j]), 1e-12);
  }

  // 2. already_knocked_in = true collapses to European p_reset * C_K - p_in *
  // P_K
  {
    const double sigma = 0.24;
    const AirbagTerms<double> terms{.time_in = in_dates,
                                    .time_settle = T,
                                    .K = K,
                                    .B_in = B_in,
                                    .p_in = 1.3,
                                    .p_call = 1.2,
                                    .p_reset = 0.8,
                                    .already_knocked_in = true};
    const Airbag<double> pde(0.0, terms, grid, const_curve(r), const_curve(q),
                             const_vol(sigma));
    const AirbagMC<double> mc(terms);

    for (double S : {78.0, 100.0, 120.0}) {
      const double ref =
          0.8 * volaris::test::analytic::bs_european(S, K, r, q, sigma, T, true)
                    .price -
          1.3 *
              volaris::test::analytic::bs_european(S, K, r, q, sigma, T, false)
                  .price;
      const auto mc_res = mc.price(0.0, S, const_curve(r), const_curve(q),
                                   const_vol(sigma), mc_cfg);
      CHECK_NEAR(pde.price(S), ref, 1e-2);
      CHECK_PDE_MC(pde.price(S), mc_res, 0.03, 4.0, 0.08,
                   "Airbag AlreadyKI S=" + std::to_string(S));
    }
  }

  // 3. Valuation on a KI observation day (t0 = 0.5): S <= B_in triggers KI
  // immediately, matching already_knocked_in = true in both PDE and MC.
  {
    const AirbagTerms<double> fresh{.time_in = {0.25, 0.5, 0.75},
                                    .time_settle = T,
                                    .K = K,
                                    .B_in = B_in,
                                    .p_in = 1.0,
                                    .p_call = 1.2,
                                    .p_reset = 0.8,
                                    .already_knocked_in = false};
    auto ki_terms = fresh;
    ki_terms.already_knocked_in = true;

    const Airbag<double> pde_fresh(0.5, fresh, grid, const_curve(r),
                                   const_curve(q), const_vol(0.22));
    const Airbag<double> pde_ki(0.5, ki_terms, grid, const_curve(r),
                                const_curve(q), const_vol(0.22));
    const AirbagMC<double> mc_fresh(fresh);
    const AirbagMC<double> mc_ki(ki_terms);

    CHECK_NEAR(pde_fresh.price(82.0), pde_ki.price(82.0), 1e-10);
    CHECK_NEAR(pde_fresh.price(75.0), pde_ki.price(75.0), 1e-10);
    const auto mc_f_82 = mc_fresh.price(
        0.5, 82.0, const_curve(r), const_curve(q), const_vol(0.22), mc_cfg);
    const auto mc_k_82 = mc_ki.price(0.5, 82.0, const_curve(r), const_curve(q),
                                     const_vol(0.22), mc_cfg);
    CHECK_NEAR(mc_f_82.price, mc_k_82.price, 1e-12);
    CHECK_PDE_MC(pde_fresh.price(82.0), mc_f_82, 0.04, 4.0, 0.08,
                 "Airbag MidTerm KI-on-T0");

    // Empty time_in (maturity-only KI observation)
    auto mat_only = fresh;
    mat_only.time_in.clear();
    const Airbag<double> pde_mo(0.0, mat_only, grid, const_curve(r),
                                const_curve(q), const_vol(0.22));
    const AirbagMC<double> mc_mo(mat_only);
    const auto mc_mo_res = mc_mo.price(0.0, 95.0, const_curve(r),
                                       const_curve(q), const_vol(0.22), mc_cfg);
    CHECK_PDE_MC(pde_mo.price(95.0), mc_mo_res, 0.04, 4.0, 0.08,
                 "Airbag MaturityOnlyKI");
  }

  // Validation
  CHECK_THROWS_AS(
      (AirbagTerms<double>{
          .time_in = {}, .time_settle = 1.0, .K = 80.0, .B_in = 90.0}
           .validate()),
      std::invalid_argument);
}

// ============================================================================
// 4. SnowBall
// ============================================================================

TEST_CASE("Product/SnowBall_PDE_MC_GreeksAndMidTerm") {
  const double T = 1.0;
  // Daily-ish (60) KI, monthly (12) KO
  const auto in_dates = make_schedule(T, 60);
  const auto out_dates = make_schedule(T, 12);

  const BarrierPDE<double>::Grid grid{.min_spot = 0.0,
                                      .max_spot = 2.5,
                                      .intervals = 600,
                                      .center_width = 0.02,
                                      .max_time_step = 1.0 / 240.0};
  const MCConfig<double> mc_cfg{
      .n_paths = 200000, .max_time_step = 1.0 / 240.0, .seed = 501};

  // 1. Classic SnowBall with c_out != c_div, p_in != 1, margin != 1, local vol
  {
    const auto r_fn = [](double t) { return 0.025 + 0.01 * t; };
    const auto q_fn = [](double) { return 0.005; };
    const auto lvol = skew_local_vol(0.16, 1.0);

    const SnowBallTerms<double> terms{.time_in = in_dates,
                                      .time_out = out_dates,
                                      .time_settle = T,
                                      .B_in = 0.85,
                                      .B_out = 1.03,
                                      .p_in = 1.15,
                                      .c_out = 0.18,
                                      .c_div = 0.14,
                                      .margin = 1.05,
                                      .already_knocked_in = false};
    const SnowBall<double> pde(0.0, terms, grid, r_fn, q_fn, lvol, {}, true);
    const SnowBallMC<double> mc(terms);

    for (double S : {0.78, 0.85, 0.93, 1.00, 1.03, 1.08}) {
      const auto mc_res = mc.price(0.0, S, r_fn, q_fn, lvol, mc_cfg);
      CHECK_PDE_MC(pde.price(S), mc_res, 1.5e-3, 4.0, 1.5e-3,
                   "SnowBall LV S=" + std::to_string(S));
    }

    // 2-leg surface consistency
    const auto spots = pde.spots();
    const auto p_surf = pde.price_surface();
    REQUIRE(!p_surf.empty());
    for (std::size_t j = 0; j < spots.size(); j += 60)
      CHECK_NEAR((p_surf[0, j]), pde.price(spots[j]), 1e-12);

    // 2-leg Greeks vs central finite differences
    const double dS_d = 1e-3;
    const double dS_g = 5e-3; // spans several grid nodes so linear interp does
                              // not flatten 2nd diff
    const double dsig = 1e-4;
    const SnowBall<double> pde_vu(
        0.0, terms, grid, r_fn, q_fn,
        [&](double t, double S) { return lvol(t, S) + dsig; });
    const SnowBall<double> pde_vd(
        0.0, terms, grid, r_fn, q_fn,
        [&](double t, double S) { return lvol(t, S) - dsig; });
    for (double S : {0.90, 0.98}) {
      const double fd_d =
          (pde.price(S + dS_d) - pde.price(S - dS_d)) / (2.0 * dS_d);
      const double fd_g =
          (pde.price(S + dS_g) - 2.0 * pde.price(S) + pde.price(S - dS_g)) /
          (dS_g * dS_g);
      const double fd_v = (pde_vu.price(S) - pde_vd.price(S)) / (2.0 * dsig);
      CHECK_NEAR(pde.delta(S), fd_d, 2e-2);
      CHECK_NEAR(pde.gamma(S), fd_g, 5e-1);
      CHECK_NEAR(pde.vega(S), fd_v, 2e-2);
    }
  }

  // 2. already_knocked_in = true (1-leg PDE vs MC)
  {
    const SnowBallTerms<double> terms{.time_in = in_dates,
                                      .time_out = out_dates,
                                      .time_settle = T,
                                      .B_in = 0.85,
                                      .B_out = 1.03,
                                      .p_in = 1.0,
                                      .c_out = 0.20,
                                      .c_div = 0.20,
                                      .margin = 1.0,
                                      .already_knocked_in = true};
    const SnowBall<double> pde(0.0, terms, grid, const_curve(0.03),
                               const_curve(0.0), const_vol(0.15));
    const SnowBallMC<double> mc(terms);
    for (double S : {0.80, 0.95, 1.02}) {
      const auto mc_res = mc.price(0.0, S, const_curve(0.03), const_curve(0.0),
                                   const_vol(0.15), mc_cfg);
      CHECK_PDE_MC(pde.price(S), mc_res, 1e-3, 4.0, 1.5e-3,
                   "SnowBall AlreadyKI S=" + std::to_string(S));
    }
  }

  // 3. Mid-term valuation on KO+KI date (t0 = 0.5) & at maturity (t0 = T)
  {
    const SnowBallTerms<double> terms{.time_in = {0.25, 0.5, 0.75},
                                      .time_out = {0.5, 0.75},
                                      .time_settle = T,
                                      .B_in = 0.85,
                                      .B_out = 1.03,
                                      .p_in = 1.2,
                                      .c_out = 0.20,
                                      .c_div = 0.16,
                                      .margin = 1.0,
                                      .already_knocked_in = false};
    auto ki_terms = terms;
    ki_terms.already_knocked_in = true;

    const auto r = const_curve(0.03);
    const auto q = const_curve(0.0);
    const auto vol = const_vol(0.16);
    const SnowBall<double> pde(0.5, terms, grid, r, q, vol);
    const SnowBall<double> pde_ki(0.5, ki_terms, grid, r, q, vol);
    const SnowBallMC<double> mc(terms);

    // On KO date t0=0.5: S >= 1.03 pays margin + c_out * 0.5 = 1.10 immediately
    CHECK_NEAR(pde.price(1.03), 1.10, 1e-12);
    CHECK_NEAR(mc.price(0.5, 1.03, r, q, vol, mc_cfg).price, 1.10, 1e-12);
    // On KI date t0=0.5: S <= 0.85 matches already_knocked_in = true
    CHECK_NEAR(pde.price(0.85), pde_ki.price(0.85), 1e-10);
    CHECK_PDE_MC(pde.price(0.95), mc.price(0.5, 0.95, r, q, vol, mc_cfg), 1e-3,
                 4.0, 1.5e-3, "SnowBall MidTerm S=0.95");

    // At maturity t0 = T: check all 4 regions for fresh vs already_knocked_in
    const SnowBall<double> mat_fresh(T, terms, grid, r, q, vol);
    const SnowBall<double> mat_ki(T, ki_terms, grid, r, q, vol);
    const SnowBallMC<double> mc_ki(ki_terms);
    for (double S : {0.80, 0.90, 1.01, 1.05}) {
      CHECK_NEAR(mat_fresh.price(S), mc.price(T, S, r, q, vol, mc_cfg).price,
                 1e-12);
      CHECK_NEAR(mat_ki.price(S), mc_ki.price(T, S, r, q, vol, mc_cfg).price,
                 1e-12);
    }
    // Verify exact formula values at maturity:
    CHECK_NEAR(mat_fresh.price(0.80), 1.0 - 1.2 * 0.20, 1e-12); // KI at T
    CHECK_NEAR(mat_fresh.price(0.90), 1.0 + 0.16, 1e-12);       // No KI, div
    CHECK_NEAR(mat_ki.price(0.90), 1.0 - 1.2 * 0.10, 1e-12);    // Already KI
    CHECK_NEAR(mat_ki.price(1.01), 1.0, 1e-12);           // Already KI, >1
    CHECK_NEAR(mat_fresh.price(1.05), 1.0 + 0.20, 1e-12); // KO at T
  }

  // Validation
  CHECK_THROWS_AS((SnowBallTerms<double>{.time_in = {},
                                         .time_out = {},
                                         .time_settle = 1.0,
                                         .B_in = 0.85,
                                         .B_out = 1.0}
                       .validate()),
                  std::invalid_argument);
  CHECK_THROWS_AS((SnowBallTerms<double>{.time_in = {1.2},
                                         .time_out = {},
                                         .time_settle = 1.0,
                                         .B_in = 0.85,
                                         .B_out = 1.05}
                       .validate()),
                  std::invalid_argument);
}

// ============================================================================
// 5. Phoenix
// ============================================================================

TEST_CASE("Product/Phoenix_LockupFCNAndMidTerm_PDE_MC") {
  const double T = 1.0;
  const auto in_dates = make_schedule(T, 48);
  const auto yield_dates = make_schedule(T, 12); // months 1..11 (+ maturity 12)
  // Lock-up period: KO only starts from month 3
  std::vector<double> out_dates(yield_dates.begin() + 2, yield_dates.end());

  const BarrierPDE<double>::Grid grid{.min_spot = 0.0,
                                      .max_spot = 2.5,
                                      .intervals = 600,
                                      .center_width = 0.02,
                                      .max_time_step = 1.0 / 240.0};
  const MCConfig<double> mc_cfg{
      .n_paths = 200000, .max_time_step = 1.0 / 240.0, .seed = 601};

  // 1. Classic Phoenix with lock-up, B_yield > B_in, local vol
  {
    const auto r_fn = [](double t) { return 0.03 + 0.01 * t; };
    const auto q_fn = [](double) { return 0.005; };
    const auto lvol = skew_local_vol(0.18, 1.0);

    const PhoenixTerms<double> terms{.time_in = in_dates,
                                     .time_out = out_dates,
                                     .time_yield = yield_dates,
                                     .time_settle = T,
                                     .B_in = 0.78,
                                     .B_out = 1.03,
                                     .B_yield = 0.85,
                                     .p_in = 1.1,
                                     .c = 0.015,
                                     .margin = 1.0,
                                     .already_knocked_in = false};
    const Phoenix<double> pde(0.0, terms, grid, r_fn, q_fn, lvol);
    const PhoenixMC<double> mc(terms);

    for (double S : {0.75, 0.82, 0.90, 1.00, 1.05}) {
      const auto mc_res = mc.price(0.0, S, r_fn, q_fn, lvol, mc_cfg);
      CHECK_PDE_MC(pde.price(S), mc_res, 1.5e-3, 4.0, 1.5e-3,
                   "Phoenix Classic LV S=" + std::to_string(S));
    }
  }

  // 2. B_yield < B_in & already_knocked_in = true
  {
    const PhoenixTerms<double> terms{.time_in = in_dates,
                                     .time_out = out_dates,
                                     .time_yield = yield_dates,
                                     .time_settle = T,
                                     .B_in = 0.82,
                                     .B_out = 1.02,
                                     .B_yield = 0.72,
                                     .p_in = 1.0,
                                     .c = 0.012,
                                     .margin = 1.0,
                                     .already_knocked_in = true};
    const Phoenix<double> pde(0.0, terms, grid, const_curve(0.03),
                              const_curve(0.0), const_vol(0.17));
    const PhoenixMC<double> mc(terms);
    for (double S : {0.75, 0.92, 1.00}) {
      const auto mc_res = mc.price(0.0, S, const_curve(0.03), const_curve(0.0),
                                   const_vol(0.17), mc_cfg);
      CHECK_PDE_MC(pde.price(S), mc_res, 1.5e-3, 4.0, 1.5e-3,
                   "Phoenix B_yield<B_in AlreadyKI S=" + std::to_string(S));
    }
  }

  // 3. FCN-like: B_yield = 0 (unconditional coupon), empty time_in, B_out = 1.0
  {
    const PhoenixTerms<double> terms{.time_in = {},
                                     .time_out = out_dates,
                                     .time_yield = yield_dates,
                                     .time_settle = T,
                                     .B_in = 0.80,
                                     .B_out = 1.00,
                                     .B_yield = 0.0,
                                     .p_in = 1.0,
                                     .c = 0.01,
                                     .margin = 1.0,
                                     .already_knocked_in = false};
    const Phoenix<double> pde(0.0, terms, grid, const_curve(0.03),
                              const_curve(0.01), const_vol(0.20));
    const PhoenixMC<double> mc(terms);
    for (double S : {0.80, 0.92, 1.00, 1.05}) {
      const auto mc_res = mc.price(0.0, S, const_curve(0.03), const_curve(0.01),
                                   const_vol(0.20), mc_cfg);
      CHECK_PDE_MC(pde.price(S), mc_res, 1.5e-3, 4.0, 1.5e-3,
                   "Phoenix FCN-like S=" + std::to_string(S));
    }
  }

  // 4. Mid-term observation-day semantics:
  //    t = 0.25 yield-only, t = 0.50 KO-only, t = 0.75 overlap KO+yield
  {
    const PhoenixTerms<double> terms{.time_in = {0.25, 0.5, 0.75},
                                     .time_out = {0.5, 0.75},
                                     .time_yield = {0.25, 0.75},
                                     .time_settle = T,
                                     .B_in = 0.80,
                                     .B_out = 1.03,
                                     .B_yield = 0.85,
                                     .p_in = 1.0,
                                     .c = 0.02,
                                     .margin = 1.0};
    const auto r = const_curve(0.03);
    const auto q = const_curve(0.0);
    const auto vol = const_vol(0.18);
    const PhoenixMC<double> mc(terms);

    // At t0 = 0.50 (KO-only): S = 1.03 pays margin = 1.0 (no coupon!)
    const Phoenix<double> pde_ko(0.5, terms, grid, r, q, vol);
    CHECK_NEAR(pde_ko.price(1.03), 1.0, 1e-12);
    CHECK_NEAR(mc.price(0.5, 1.03, r, q, vol, mc_cfg).price, 1.0, 1e-12);

    // At t0 = 0.75 (overlap KO+yield): S = 1.03 pays margin + c = 1.02
    const Phoenix<double> pde_ov(0.75, terms, grid, r, q, vol);
    CHECK_NEAR(pde_ov.price(1.03), 1.02, 1e-12);
    CHECK_NEAR(mc.price(0.75, 1.03, r, q, vol, mc_cfg).price, 1.02, 1e-12);

    // At t0 = 0.25 (yield-only): S = 0.85 satisfies S >= B_yield -> receives c
    // (closed interval convention documented in docs/products.md!)
    const Phoenix<double> pde_y(0.25, terms, grid, r, q, vol);
    const auto mc_y = mc.price(0.25, 0.85, r, q, vol, mc_cfg);
    CHECK_PDE_MC(pde_y.price(0.85), mc_y, 1.5e-3, 4.0, 1.5e-3,
                 "Phoenix YieldClosedBoundary S=B_yield");
  }

  // Validation
  CHECK_THROWS_AS((PhoenixTerms<double>{.time_in = {},
                                        .time_out = {},
                                        .time_yield = {},
                                        .time_settle = 1.0,
                                        .B_in = 0.8,
                                        .B_out = 1.05,
                                        .B_yield = 1.0}
                       .validate()),
                  std::invalid_argument);
  CHECK_THROWS_AS((PhoenixTerms<double>{.time_in = {},
                                        .time_out = {},
                                        .time_yield = {},
                                        .time_settle = 1.0,
                                        .B_in = 0.8,
                                        .B_out = 0.99,
                                        .B_yield = 0.5}
                       .validate()),
                  std::invalid_argument);
}

// ============================================================================
// 6. Accumulator (AQ & DQ)
// ============================================================================

TEST_CASE("Product/Accumulator_AQ_DQ_OverlapAndLinearLimit_PDE_MC") {
  const double T = 1.0;
  const auto yield_dates = make_schedule(T, 12);
  // Lock-up on first 2 delivery dates, plus an extra KO-only date at 0.5/12*7
  std::vector<double> out_dates(yield_dates.begin() + 2, yield_dates.end());
  out_dates.push_back(0.29); // KO-only observation date

  const BarrierPDE<double>::Grid grid{.min_spot = 0.0,
                                      .max_spot = 280.0,
                                      .intervals = 500,
                                      .center_width = 5.0,
                                      .max_time_step = 1.0 / 240.0};
  const MCConfig<double> mc_cfg{
      .n_paths = 200000, .max_time_step = 1.0 / 240.0, .seed = 701};
  const auto r_fn = [](double t) { return 0.03 + 0.01 * t; };
  const auto q_fn = [](double) { return 0.01; };
  const auto lvol = skew_local_vol(0.20, 100.0);

  // 1. Call Accumulator (AQ): overlap_settle = true and false
  for (bool overlap : {true, false}) {
    const AccumulatorTerms<double> terms{.time_out = out_dates,
                                         .time_yield = yield_dates,
                                         .time_settle = T,
                                         .K = 95.0,
                                         .B_out = 112.0,
                                         .G = 2.0,
                                         .is_call = true,
                                         .overlap_settle = overlap};
    const Accumulator<double> pde(0.0, terms, grid, r_fn, q_fn, lvol);
    const AccumulatorMC<double> mc(terms);
    for (double S : {88.0, 95.0, 103.0, 110.0}) {
      const auto mc_res = mc.price(0.0, S, r_fn, q_fn, lvol, mc_cfg);
      CHECK_PDE_MC(
          pde.price(S), mc_res, 0.25, 4.0, 0.35,
          std::string(overlap ? "AQ overlap=true S=" : "AQ overlap=false S=") +
              std::to_string(S));
    }
  }

  // 2. Put Accumulator (DQ): overlap_settle = true and false
  for (bool overlap : {true, false}) {
    const AccumulatorTerms<double> terms{.time_out = out_dates,
                                         .time_yield = yield_dates,
                                         .time_settle = T,
                                         .K = 105.0,
                                         .B_out = 88.0,
                                         .G = 2.5,
                                         .is_call = false,
                                         .overlap_settle = overlap};
    const Accumulator<double> pde(0.0, terms, grid, r_fn, q_fn, lvol);
    const AccumulatorMC<double> mc(terms);
    for (double S : {90.0, 98.0, 105.0, 112.0}) {
      const auto mc_res = mc.price(0.0, S, r_fn, q_fn, lvol, mc_cfg);
      CHECK_PDE_MC(
          pde.price(S), mc_res, 0.25, 4.0, 0.50,
          std::string(overlap ? "DQ overlap=true S=" : "DQ overlap=false S=") +
              std::to_string(S));
    }
  }

  // 3. Exact analytical forward-sum limit:
  //    AQ with G = 1, empty time_out, overlap_settle = true -> linear payoff
  //    (S - K) at every delivery date t_i (including T).
  {
    const double r = 0.04, q = 0.015, K = 96.0;
    const AccumulatorTerms<double> terms{.time_out = {},
                                         .time_yield = yield_dates,
                                         .time_settle = T,
                                         .K = K,
                                         .B_out = 120.0,
                                         .G = 1.0,
                                         .is_call = true,
                                         .overlap_settle = true};
    const Accumulator<double> pde(0.0, terms, grid, const_curve(r),
                                  const_curve(q), const_vol(0.22));
    const AccumulatorMC<double> mc(terms);
    for (double S : {90.0, 100.0, 115.0}) {
      double expected = S * std::exp(-q * T) - K * std::exp(-r * T);
      for (double t : yield_dates)
        expected += S * std::exp(-q * t) - K * std::exp(-r * t);
      const auto mc_res = mc.price(0.0, S, const_curve(r), const_curve(q),
                                   const_vol(0.22), mc_cfg);
      CHECK_NEAR(pde.price(S), expected, 5e-3);
      CHECK_PDE_MC(pde.price(S), mc_res, 0.05, 4.0, 0.30,
                   "AQ LinearForwardLimit S=" + std::to_string(S));
    }
  }

  // 4. Mid-term overlap boundary check (t0 = 0.5 on overlap date at S = B_out)
  {
    const AccumulatorTerms<double> terms_settle{.time_out = {0.5},
                                                .time_yield = {0.5},
                                                .time_settle = T,
                                                .K = 95.0,
                                                .B_out = 110.0,
                                                .G = 2.0,
                                                .is_call = true,
                                                .overlap_settle = true};
    auto terms_nosettle = terms_settle;
    terms_nosettle.overlap_settle = false;

    const auto r = const_curve(0.03);
    const auto q = const_curve(0.0);
    const auto vol = const_vol(0.2);
    const Accumulator<double> pde_s(0.5, terms_settle, grid, r, q, vol);
    const Accumulator<double> pde_n(0.5, terms_nosettle, grid, r, q, vol);
    const AccumulatorMC<double> mc_s(terms_settle);
    const AccumulatorMC<double> mc_n(terms_nosettle);

    // At S = 110: overlap_settle=true pays 110 - 95 = 15; false pays 0
    CHECK_NEAR(pde_s.price(110.0), 15.0, 1e-12);
    CHECK_NEAR(mc_s.price(0.5, 110.0, r, q, vol, mc_cfg).price, 15.0, 1e-12);
    CHECK_NEAR(pde_n.price(110.0), 0.0, 1e-12);
    CHECK_NEAR(mc_n.price(0.5, 110.0, r, q, vol, mc_cfg).price, 0.0, 1e-12);

    // Maturity t0 = T
    const Accumulator<double> mat_s(T, terms_settle, grid, r, q, vol);
    const Accumulator<double> mat_n(T, terms_nosettle, grid, r, q, vol);
    CHECK_NEAR(mat_s.price(90.0), -10.0, 1e-12); // G*(90-95) = -10
    CHECK_NEAR(mat_s.price(112.0), 17.0, 1e-12);
    CHECK_NEAR(mat_n.price(112.0), 0.0, 1e-12);
  }

  // Validation
  CHECK_THROWS_AS((AccumulatorTerms<double>{.time_out = {},
                                            .time_yield = {},
                                            .time_settle = 1.0,
                                            .K = 110.0,
                                            .B_out = 100.0,
                                            .is_call = true}
                       .validate()),
                  std::invalid_argument);
  CHECK_THROWS_AS((AccumulatorTerms<double>{.time_out = {},
                                            .time_yield = {},
                                            .time_settle = 1.0,
                                            .K = 90.0,
                                            .B_out = 100.0,
                                            .is_call = false}
                       .validate()),
                  std::invalid_argument);
  CHECK_THROWS_AS((AccumulatorTerms<double>{.time_out = {},
                                            .time_yield = {},
                                            .time_settle = 1.0,
                                            .K = 95.0,
                                            .B_out = 110.0,
                                            .G = -1.0,
                                            .is_call = true}
                       .validate()),
                  std::invalid_argument);
}

#if __has_include(<hdf5_hl.h>)
TEST_CASE("Product/BarrierProduct_SaveSurfacesHDF5") {
  const VanillaTerms<double> terms{
      .time_settle = 0.5, .K = 100.0, .is_call = true};
  const BarrierPDE<double>::Grid grid{.min_spot = 0.0,
                                      .max_spot = 200.0,
                                      .intervals = 50,
                                      .center_width = 10.0,
                                      .max_time_step = 0.1};
  const auto r = const_curve(0.03);
  const auto q = const_curve(0.0);
  const auto vol = const_vol(0.2);

  const auto tmp_path =
      std::filesystem::temp_directory_path() / "volaris_test_surfaces.h5";
  std::filesystem::remove(tmp_path);

  const Vanilla<double> no_surf(0.0, terms, grid, r, q, vol, {}, false);
  CHECK_THROWS_AS(no_surf.save_surfaces(tmp_path), std::logic_error);

  const Vanilla<double> with_surf(0.0, terms, grid, r, q, vol, {}, true);
  with_surf.save_surfaces(tmp_path);
  REQUIRE(std::filesystem::exists(tmp_path));

  hid_t file = H5Fopen(tmp_path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  REQUIRE(file >= 0);
  for (const char *ds :
       {"times", "spots", "price", "delta", "gamma", "theta", "vega"}) {
    CHECK(H5LTfind_dataset(file, ds) == 1);
  }
  int rank = 0;
  hsize_t dims[2]{};
  H5T_class_t cls{};
  size_t type_size = 0;
  REQUIRE(H5LTget_dataset_ndims(file, "price", &rank) >= 0);
  CHECK(rank == 2);
  REQUIRE(H5LTget_dataset_info(file, "price", dims, &cls, &type_size) >= 0);
  CHECK(dims[0] == with_surf.times().size());
  CHECK(dims[1] == with_surf.spots().size());

  std::vector<double> price_buf(dims[0] * dims[1]);
  REQUIRE(H5LTread_dataset_double(file, "price", price_buf.data()) >= 0);
  CHECK_NEAR(price_buf[25], (with_surf.price_surface()[0, 25]), 1e-15);

  H5Fclose(file);
  std::filesystem::remove(tmp_path);
}
#endif

} // namespace

int main(int argc, char **argv) {
  return volaris::test::run_all_tests("Volaris Product Tests (PDE vs MC)", argc,
                                      argv);
}
