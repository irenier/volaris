#pragma once

#include "volaris/engine/barrier_mc.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <print>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace volaris::test {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase> &registry() {
  static std::vector<TestCase> tests;
  return tests;
}

inline int &current_failures() {
  static int failures = 0;
  return failures;
}

struct Registrar {
  Registrar(std::string name, std::function<void()> fn) {
    registry().push_back({std::move(name), std::move(fn)});
  }
};

struct RequireAbort : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline void record_failure(std::string_view file, int line,
                           std::string_view msg, bool abort_case = false) {
  ++current_failures();
  std::println(stderr, "  [FAIL] {}:{} - {}", file, line, msg);
  if (abort_case)
    throw RequireAbort("REQUIRE failed");
}

template <typename A, typename B, typename Tol>
inline void check_near(A actual, B expected, Tol tol, std::string_view expr_a,
                       std::string_view expr_e, std::string_view file, int line,
                       bool abort_case = false) {
  const double a = static_cast<double>(actual);
  const double e = static_cast<double>(expected);
  const double t = static_cast<double>(tol);
  const double diff = std::abs(a - e);
  if (!(std::isfinite(a) && std::isfinite(e) && diff <= t)) {
    std::ostringstream oss;
    oss << expr_a << " (" << a << ") != " << expr_e << " (" << e
        << "), |diff|=" << diff << " > tol=" << t;
    record_failure(file, line, oss.str(), abort_case);
  }
}

template <typename Real>
inline void
check_pde_mc(Real pde_val, const volaris::engine::MCResult<Real> &mc_res,
             double pde_tol, double z_sigma, double max_se,
             std::string_view label, std::string_view file, int line) {
  const double p = static_cast<double>(pde_val);
  const double m = static_cast<double>(mc_res.price);
  const double se = static_cast<double>(mc_res.std_error);
  const double diff = std::abs(p - m);
  const double bound = pde_tol + z_sigma * se;
  if (!(std::isfinite(p) && std::isfinite(m) && std::isfinite(se) &&
        se <= max_se && diff <= bound)) {
    std::ostringstream oss;
    oss << label << ": PDE=" << p << ", MC=" << m << " +/- " << se
        << ", |diff|=" << diff << ", bound=" << bound << " (max_se=" << max_se
        << ")";
    record_failure(file, line, oss.str(), false);
  }
}

inline int run_all_tests(std::string_view suite_name, int argc, char **argv) {
  const std::string_view filter = (argc >= 2) ? std::string_view(argv[1]) : "";
  std::size_t passed = 0;
  std::size_t failed = 0;
  std::size_t skipped = 0;

  const auto suite_t0 = std::chrono::steady_clock::now();
  std::println("=== Running {} ({} test cases) ===", suite_name,
               registry().size());

  for (const auto &tc : registry()) {
    if (!filter.empty() && tc.name.find(filter) == std::string::npos) {
      ++skipped;
      continue;
    }
    current_failures() = 0;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      tc.fn();
    } catch (const RequireAbort &) {
      // Failure already recorded.
    } catch (const std::exception &ex) {
      ++current_failures();
      std::println(stderr, "  [EXCEPTION] {}: {}", tc.name, ex.what());
    } catch (...) {
      ++current_failures();
      std::println(stderr, "  [EXCEPTION] {}: unknown exception", tc.name);
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    if (current_failures() == 0) {
      ++passed;
      std::println("  [PASS] {} ({:.1f} ms)", tc.name, ms);
    } else {
      ++failed;
      std::println(stderr, "  [FAIL] {} ({} assertion(s) failed, {:.1f} ms)",
                   tc.name, current_failures(), ms);
    }
  }

  const double total_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - suite_t0)
          .count();
  std::println(
      "=== {} Summary: {} passed, {} failed, {} skipped ({:.2f} s) ===",
      suite_name, passed, failed, skipped, total_s);
  return failed == 0 ? 0 : 1;
}

} // namespace volaris::test

#define VOLARIS_TEST_CONCAT_IMPL(a, b) a##b
#define VOLARIS_TEST_CONCAT(a, b) VOLARIS_TEST_CONCAT_IMPL(a, b)

#define TEST_CASE(name_str)                                                    \
  static void VOLARIS_TEST_CONCAT(volaris_test_fn_, __LINE__)();               \
  static const ::volaris::test::Registrar VOLARIS_TEST_CONCAT(                 \
      volaris_test_reg_,                                                       \
      __LINE__)(name_str, VOLARIS_TEST_CONCAT(volaris_test_fn_, __LINE__));    \
  static void VOLARIS_TEST_CONCAT(volaris_test_fn_, __LINE__)()

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      ::volaris::test::record_failure(__FILE__, __LINE__, #cond, false);       \
    }                                                                          \
  } while (false)

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      ::volaris::test::record_failure(__FILE__, __LINE__, #cond, true);        \
    }                                                                          \
  } while (false)

#define CHECK_NEAR(actual, expected, tol)                                      \
  ::volaris::test::check_near((actual), (expected), (tol), #actual, #expected, \
                              __FILE__, __LINE__, false)

#define REQUIRE_NEAR(actual, expected, tol)                                    \
  ::volaris::test::check_near((actual), (expected), (tol), #actual, #expected, \
                              __FILE__, __LINE__, true)

#define CHECK_PDE_MC(pde_val, mc_res, pde_tol, z_sigma, max_se, label)         \
  ::volaris::test::check_pde_mc((pde_val), (mc_res), (pde_tol), (z_sigma),     \
                                (max_se), (label), __FILE__, __LINE__)

#define CHECK_THROWS_AS(expr, ExcType)                                         \
  do {                                                                         \
    bool caught_expected = false;                                              \
    try {                                                                      \
      (void)(expr);                                                            \
    } catch (const ExcType &) {                                                \
      caught_expected = true;                                                  \
    } catch (const std::exception &ex) {                                       \
      ::volaris::test::record_failure(                                         \
          __FILE__, __LINE__,                                                  \
          std::string("Expected " #ExcType " for `" #expr                      \
                      "`, caught different exception: ") +                     \
              ex.what(),                                                       \
          false);                                                              \
      caught_expected = true;                                                  \
    } catch (...) {                                                            \
      ::volaris::test::record_failure(__FILE__, __LINE__,                      \
                                      "Expected " #ExcType " for `" #expr      \
                                      "`, caught unknown exception",           \
                                      false);                                  \
      caught_expected = true;                                                  \
    }                                                                          \
    if (!caught_expected) {                                                    \
      ::volaris::test::record_failure(__FILE__, __LINE__,                      \
                                      "Expected " #ExcType " for `" #expr      \
                                      "`, but nothing was thrown",             \
                                      false);                                  \
    }                                                                          \
  } while (false)
