#include "volaris/volaris.hpp"
#include <chrono>
#include <print>
#include <string>

int main(int argc, char **argv) {
  using Airbag = volaris::products::Airbag<double>;

  if (argc > 2) {
    std::println(stderr, "Usage: {} [output.h5]", argv[0]);
    return 1;
  }

  constexpr std::size_t months = 12;
  constexpr std::size_t days_per_month = 21;
  constexpr std::size_t months_protected =
      3; // 前三个月是锁定期内,只派息不观察敲出
  constexpr std::size_t total_days = months * days_per_month;

  Airbag::Terms terms{
      .time_in = {},
      .time_settle = 1.0,
      .K = 1.0,
      .B_in = 0.75,
  };
  for (std::size_t d = 1; d < total_days; ++d) {
    const double t = terms.time_settle * static_cast<double>(d) / total_days;
    terms.time_in.push_back(t);
  }

  const Airbag::Grid grid{
      .min_spot = 0.0,
      .max_spot = 2.0,
      .intervals = 10000,
      .center_width = 1e-2,
      .max_time_step = 1.0 / 1000.0,
  };

  const bool save_h5 = (argc == 2);
  const auto t0 = std::chrono::steady_clock::now();
  const Airbag airbag(
      0.0, terms, grid, [](double) { return 0.03; }, [](double) { return 0.0; },
      [](double, double) { return 0.13; }, {}, save_h5);
  const double elapsed = std::chrono::duration<double, std::nano>(
                             std::chrono::steady_clock::now() - t0)
                             .count();

  const std::string sep(68, '-');
  std::println("Airbag PDE  (grid: {} x {}, elapsed: {:.2f} s)",
               airbag.times().size(), airbag.spots().size(), elapsed / 1e9);
  std::println("{}", sep);
  std::println("{:>6} {:>13} {:>13} {:>13} {:>13} {:>11}", "Spot", "Price",
               "Delta", "Gamma", "Theta/yr", "Vega");
  std::println("{}", sep);
  for (double s :
       {0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20}) {
    std::println("{:>6.2f} {:>13.4e} {:>13.4e} {:>13.4e} {:>13.4e} {:>13.4e}",
                 s, airbag.price(s), airbag.delta(s), airbag.gamma(s),
                 airbag.theta(s), airbag.vega(s));
  }
  std::println("{}", sep);

#if __has_include(<hdf5_hl.h>)
  if (save_h5) {
    try {
      airbag.save_surfaces(argv[1]);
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
