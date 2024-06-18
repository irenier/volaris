#include "volaris/products/accumulator.hpp"
#include <chrono>
#include <print>
#include <string>

int main(int argc, char **argv) {
  using Accumulator = volaris::products::Accumulator<double>;
  using AccumulatorMC = volaris::products::AccumulatorMC<double>;

  if (argc > 2) {
    std::println(stderr, "Usage: {} [output.h5]", argv[0]);
    return 1;
  }

  constexpr std::size_t total_months = 2;
  constexpr std::size_t total_days = 21 * total_months;

  Accumulator::Terms terms{
      .time_out = {},
      .time_yield = {},
      .time_settle = static_cast<double>(total_months) / 12,
      .K = 0.96,
      .B_out = 1.03,
      .G = 2.0,
      .is_call = true,
      .overlap_settle = true,
  };
  for (std::size_t d = 1; d < total_days; ++d) {
    const double t = terms.time_settle * static_cast<double>(d) / total_days;
    terms.time_yield.push_back(t);
    terms.time_out.push_back(t);
  }

  const Accumulator::Grid grid{
      .min_spot = 0.0,
      .max_spot = 2.0,
      .intervals = 10000,
      .center_width = 1e-2,
      .max_time_step = 1.0 / 50000.0,
  };

  constexpr double valuation_time = 0.0;
  const auto rate = [](double) { return 0.03; };
  const auto dividend = [](double) { return 0.0; };
  const auto volatility = [](double, double) { return 0.20; };

  const bool save_h5 = (argc == 2);
  const auto t0 = std::chrono::steady_clock::now();
  const Accumulator accumulator(valuation_time, terms, grid, rate, dividend,
                                volatility, {}, save_h5);
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();

  const AccumulatorMC mc(terms);
  const volaris::engine::MCConfig<double> mc_cfg{.n_paths = 200000};

  const auto mc_t0 = std::chrono::steady_clock::now();
  constexpr double spots[] = {0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15};
  std::vector<volaris::engine::MCResult<double>> mc_results;
  mc_results.reserve(std::size(spots));
  for (double s : spots) {
    mc_results.push_back(
        mc.price(valuation_time, s, rate, dividend, volatility, mc_cfg));
  }
  const double mc_elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - mc_t0)
          .count();

  const std::string sep(112, '-');
  std::println("Accumulator PDE  (grid: {} x {}, elapsed: {:.2f} s)",
               accumulator.times().size(), accumulator.spots().size(), elapsed);
  std::println("Accumulator MC   (paths: {}, {} spots, elapsed: {:.2f} s)",
               mc_cfg.n_paths, std::size(spots), mc_elapsed);
  std::println("{}", sep);
  std::println("{:>6} {:>12} {:>12} {:>10} {:>11} {:>12} {:>12} {:>12} {:>12}",
               "Spot", "PDE Price", "MC Price", "MC SE", "Diff", "Delta",
               "Gamma", "Theta/yr", "Vega");
  std::println("{}", sep);
  for (std::size_t i = 0; i < std::size(spots); ++i) {
    const double s = spots[i];
    const double p_pde = accumulator.price(s);
    const auto [p_mc, se_mc] = mc_results[i];
    std::println("{:>6.2f} {:>12.4e} {:>12.4e} {:>10.2e} {:>+11.2e} {:>12.4e} "
                 "{:>12.4e} {:>12.4e} {:>12.4e}",
                 s, p_pde, p_mc, se_mc, p_pde - p_mc, accumulator.delta(s),
                 accumulator.gamma(s), accumulator.theta(s),
                 accumulator.vega(s));
  }
  std::println("{}", sep);

#if __has_include(<hdf5_hl.h>)
  if (save_h5) {
    try {
      accumulator.save_surfaces(argv[1]);
      std::println("Saved surfaces -> {}", argv[1]);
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
