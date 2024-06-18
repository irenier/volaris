#include "volaris/products/vanilla.hpp"
#include <chrono>
#include <print>
#include <string>

int main(int argc, char **argv) {
  using Vanilla = volaris::products::Vanilla<double>;
  using VanillaMC = volaris::products::VanillaMC<double>;

  if (argc > 2) {
    std::println(stderr, "Usage: {} [output.h5]", argv[0]);
    return 1;
  }

  constexpr double valuation_time = 0.0;
  constexpr double T = 1.0;
  constexpr double K = 1.0;
  constexpr double r = 0.03;
  constexpr double q = 0.0;
  constexpr double sigma = 0.13;

  const Vanilla::Terms term_call{.time_settle = T, .K = K, .is_call = true};
  const Vanilla::Terms term_put{.time_settle = T, .K = K, .is_call = false};

  const Vanilla::Grid grid{
      .min_spot = 0.0,
      .max_spot = 2.0,
      .intervals = 10000,
      .center_width = 1e-2,
      .max_time_step = 1.0 / 1000.0,
  };

  const bool save_h5 = (argc == 2);
  const auto rate = [](double) { return r; };
  const auto dividend = [](double) { return q; };
  const auto volatility = [](double, double) { return sigma; };

  const auto t0 = std::chrono::steady_clock::now();
  const Vanilla call(valuation_time, term_call, grid, rate, dividend,
                     volatility, {}, save_h5);
  const Vanilla put(valuation_time, term_put, grid, rate, dividend, volatility);
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();

  const double df_r = std::exp(-r * T);
  const double df_q = std::exp(-q * T);

  constexpr std::array sample_spots{0.75, 0.80, 0.85, 0.90, 0.95,
                                    1.00, 1.05, 1.10, 1.15, 1.25};
  const VanillaMC call_mc(term_call);
  const VanillaMC put_mc(term_put);
  const volaris::engine::MCConfig<double> mc_cfg{.n_paths = 200000};
  std::array<volaris::engine::MCResult<double>, sample_spots.size()>
      call_mc_results, put_mc_results;

  const auto mc_t0 = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < sample_spots.size(); ++i) {
    const double s = sample_spots[i];
    call_mc_results[i] =
        call_mc.price(valuation_time, s, rate, dividend, volatility, mc_cfg);
    put_mc_results[i] =
        put_mc.price(valuation_time, s, rate, dividend, volatility, mc_cfg);
  }
  const double mc_elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - mc_t0)
          .count();

  std::println("Vanilla PDE  (K = {:.2f}, T = {:.2f}, r = {:.2f}%, sigma = "
               "{:.2f}%, grid: {} x {}, elapsed: {:.2f} s)",
               K, T, r * 100.0, sigma * 100.0, call.times().size(),
               call.spots().size(), elapsed);
  std::println("Vanilla MC   (paths per price: {}, {} spots, Call and Put, "
               "elapsed: {:.2f} s)",
               mc_cfg.n_paths, sample_spots.size(), mc_elapsed);

  const std::string sep_greek(136, '-');
  const auto print_prices = [&](const char *name, const Vanilla &option,
                                const auto &mc_results, auto exact_price) {
    std::println("\n[{}] PDE, MC and Analytical", name);
    std::println("{}", sep_greek);
    std::println("{:>6} {:>13} {:>13} {:>13} {:>11} {:>11} {:>11} {:>12} "
                 "{:>12} {:>12} {:>12}",
                 "Spot", "PDE Price", "MC Price", "Exact Price", "MC SE",
                 "MC-Exact", "|PDE-Exact|", "Delta", "Gamma", "Theta/yr", "Vega");
    std::println("{}", sep_greek);
    for (std::size_t i = 0; i < sample_spots.size(); ++i) {
      const double s = sample_spots[i];
      const double pde = option.price(s);
      const auto [mc, mc_se] = mc_results[i];
      const double exact = exact_price(s, K, r, sigma, T);
      std::println("{:>6.2f} {:>13.6e} {:>13.6e} {:>13.6e} {:>11.3e} "
                   "{:>+11.3e} {:>11.3e} {:>12.5e} {:>12.5e} {:>12.5e} "
                   "{:>12.5e}",
                   s, pde, mc, exact, mc_se, mc - exact, std::abs(pde - exact),
                   option.delta(s), option.gamma(s), option.theta(s),
                   option.vega(s));
    }
    std::println("{}", sep_greek);
  };
  print_prices("Call", call, call_mc_results,
               volaris::products::european_call_price<double>);
  print_prices("Put", put, put_mc_results,
               volaris::products::european_put_price<double>);

  const std::string sep_parity(94, '-');
  std::println("\n[Put-Call Parity] C - P = S * exp(-q*T) - K * exp(-r*T)");
  std::println("{}", sep_parity);
  std::println("{:>6} {:>13} {:>13} {:>11} {:>11} {:>11} {:>11} {:>11}", "Spot",
               "C - P", "S-Ke^{-rT}", "|PriceErr|", "|DeltaErr|", "|GammaErr|",
               "|ThetaErr|", "|VegaErr|");
  std::println("{}", sep_parity);
  for (double s : sample_spots) {
    const double lhs = call.price(s) - put.price(s);
    const double rhs = s * df_q - K * df_r;
    const double delta_err = std::abs((call.delta(s) - put.delta(s)) - df_q);
    const double gamma_err = std::abs(call.gamma(s) - put.gamma(s));
    const double theta_rhs = q * s * df_q - r * K * df_r;
    const double theta_err =
        std::abs((call.theta(s) - put.theta(s)) - theta_rhs);
    const double vega_err = std::abs(call.vega(s) - put.vega(s));
    std::println(
        "{:>6.2f} {:>13.6e} {:>13.6e} {:>11.3e} {:>11.3e} {:>11.3e} {:>11.3e} "
        "{:>11.3e}",
        s, lhs, rhs, std::abs(lhs - rhs), delta_err, gamma_err, theta_err,
        vega_err);
  }
  std::println("{}", sep_parity);

  // Full-grid accuracy and parity summary
  double max_call_err = 0.0;
  double max_put_err = 0.0;
  double max_parity_err = 0.0;
  double max_delta_parity_err = 0.0;
  double max_gamma_parity_err = 0.0;
  double max_theta_parity_err = 0.0;
  double max_vega_parity_err = 0.0;

  for (double s : call.spots()) {
    const double c_pde = call.price(s);
    const double p_pde = put.price(s);
    const double rhs = s * df_q - K * df_r;
    max_parity_err = std::max(max_parity_err, std::abs((c_pde - p_pde) - rhs));
    max_delta_parity_err = std::max(
        max_delta_parity_err, std::abs((call.delta(s) - put.delta(s)) - df_q));
    max_gamma_parity_err =
        std::max(max_gamma_parity_err, std::abs(call.gamma(s) - put.gamma(s)));
    const double theta_rhs = q * s * df_q - r * K * df_r;
    max_theta_parity_err =
        std::max(max_theta_parity_err,
                 std::abs((call.theta(s) - put.theta(s)) - theta_rhs));
    max_vega_parity_err =
        std::max(max_vega_parity_err, std::abs(call.vega(s) - put.vega(s)));

    if (s > 0.0) {
      const double c_exact =
          volaris::products::european_call_price(s, K, r, sigma, T);
      const double p_exact =
          volaris::products::european_put_price(s, K, r, sigma, T);
      max_call_err = std::max(max_call_err, std::abs(c_pde - c_exact));
      max_put_err = std::max(max_put_err, std::abs(p_pde - p_exact));
    }
  }

  std::println("\n[Summary over all {} grid spots]", call.spots().size());
  std::println("  Max |Call_PDE - Call_Exact| (S > 0) : {:.3e}", max_call_err);
  std::println("  Max |Put_PDE  - Put_Exact|  (S > 0) : {:.3e}", max_put_err);
  std::println("  Max Put-Call Parity |Price Err|     : {:.3e}",
               max_parity_err);
  std::println("  Max Put-Call Parity |Delta Err|     : {:.3e}",
               max_delta_parity_err);
  std::println("  Max Put-Call Parity |Gamma Err|     : {:.3e}",
               max_gamma_parity_err);
  std::println("  Max Put-Call Parity |Theta Err|     : {:.3e}",
               max_theta_parity_err);
  std::println("  Max Put-Call Parity |Vega  Err|     : {:.3e}",
               max_vega_parity_err);

#if __has_include(<hdf5_hl.h>)
  if (save_h5) {
    try {
      call.save_surfaces(argv[1]);
      std::println("\nSaved Call surfaces -> {}", argv[1]);
    } catch (const std::exception &e) {
      std::println(stderr, "Failed to save surfaces: {}", e.what());
      return 1;
    }
  }
#else
  (void)argv;
#endif
  return 0;
}
