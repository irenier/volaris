#include "volaris/core/linalg.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(VOLARIS_USE_MKL)
#include <mkl_lapack.h>
#include <mkl_lapacke.h>
#else
#include <lapacke.h>
#endif

namespace {

template <typename T> inline void do_not_optimize(T const &value) {
#if defined(__clang__) || defined(__GNUC__)
  asm volatile("" : : "r,m"(value) : "memory");
#else
  volatile T const *sink = &value;
  (void)sink;
#endif
}

template <typename Real> struct LapackeTraits;

template <> struct LapackeTraits<double> {
  static constexpr std::string_view type_name = "double";
  static constexpr std::string_view gttrf_name = "LAPACKE_dgttrf";
  static constexpr std::string_view gttrs_name = "LAPACKE_dgttrs";

  static lapack_int gttrf(lapack_int n, double *dl, double *d, double *du,
                          double *du2, lapack_int *ipiv) {
    return LAPACKE_dgttrf(n, dl, d, du, du2, ipiv);
  }

  static lapack_int gttrf_work(lapack_int n, double *dl, double *d, double *du,
                               double *du2, lapack_int *ipiv) {
    return LAPACKE_dgttrf_work(n, dl, d, du, du2, ipiv);
  }

  static lapack_int gttrs(lapack_int n, const double *dl, const double *d,
                          const double *du, const double *du2,
                          const lapack_int *ipiv, double *b) {
    return LAPACKE_dgttrs(LAPACK_COL_MAJOR, 'N', n, 1, dl, d, du, du2, ipiv, b,
                          n);
  }

  static lapack_int gttrs_work(lapack_int n, const double *dl, const double *d,
                               const double *du, const double *du2,
                               const lapack_int *ipiv, double *b) {
    return LAPACKE_dgttrs_work(LAPACK_COL_MAJOR, 'N', n, 1, dl, d, du, du2,
                               ipiv, b, n);
  }
#if defined(VOLARIS_USE_MKL)
  static constexpr std::string_view backend_name = "Intel oneMKL";
  static constexpr std::string_view dttrfb_name = "ddttrfb";
  static constexpr std::string_view dttrsb_name = "ddttrsb";

  static lapack_int dttrfb(lapack_int n, double *dl, double *d,
                           const double *du) {
    MKL_INT mn = n;
    MKL_INT info = 0;
    ddttrfb(&mn, dl, d, du, &info);
    return info;
  }

  static lapack_int dttrsb(lapack_int n, const double *dl, const double *d,
                           const double *du, double *b) {
    const char trans = 'N';
    MKL_INT mn = n;
    MKL_INT nrhs = 1;
    MKL_INT info = 0;
    ddttrsb(&trans, &mn, &nrhs, dl, d, du, b, &mn, &info);
    return info;
  }
#else
  static constexpr std::string_view backend_name = "System LAPACKE";
#endif
};

template <> struct LapackeTraits<float> {
  static constexpr std::string_view type_name = "float";
  static constexpr std::string_view gttrf_name = "LAPACKE_sgttrf";
  static constexpr std::string_view gttrs_name = "LAPACKE_sgttrs";

  static lapack_int gttrf(lapack_int n, float *dl, float *d, float *du,
                          float *du2, lapack_int *ipiv) {
    return LAPACKE_sgttrf(n, dl, d, du, du2, ipiv);
  }

  static lapack_int gttrf_work(lapack_int n, float *dl, float *d, float *du,
                               float *du2, lapack_int *ipiv) {
    return LAPACKE_sgttrf_work(n, dl, d, du, du2, ipiv);
  }

  static lapack_int gttrs(lapack_int n, const float *dl, const float *d,
                          const float *du, const float *du2,
                          const lapack_int *ipiv, float *b) {
    return LAPACKE_sgttrs(LAPACK_COL_MAJOR, 'N', n, 1, dl, d, du, du2, ipiv, b,
                          n);
  }

  static lapack_int gttrs_work(lapack_int n, const float *dl, const float *d,
                               const float *du, const float *du2,
                               const lapack_int *ipiv, float *b) {
    return LAPACKE_sgttrs_work(LAPACK_COL_MAJOR, 'N', n, 1, dl, d, du, du2,
                               ipiv, b, n);
  }

#if defined(VOLARIS_USE_MKL)
  static constexpr std::string_view backend_name = "Intel oneMKL";
  static constexpr std::string_view dttrfb_name = "sdttrfb";
  static constexpr std::string_view dttrsb_name = "sdttrsb";

  static lapack_int dttrfb(lapack_int n, float *dl, float *d, const float *du) {
    MKL_INT mn = n;
    MKL_INT info = 0;
    sdttrfb(&mn, dl, d, du, &info);
    return info;
  }

  static lapack_int dttrsb(lapack_int n, const float *dl, const float *d,
                           const float *du, float *b) {
    const char trans = 'N';
    MKL_INT mn = n;
    MKL_INT nrhs = 1;
    MKL_INT info = 0;
    sdttrsb(&trans, &mn, &nrhs, dl, d, du, b, &mn, &info);
    return info;
  }
#else
  static constexpr std::string_view backend_name = "System LAPACKE";
#endif
};

enum class MatrixKind {
  DiagDominant,
  Pivoting,
};

template <typename Real> struct TridiagonalProblem {
  std::vector<Real> dl;
  std::vector<Real> d;
  std::vector<Real> du;
  std::vector<Real> b;
};

template <typename Real>
TridiagonalProblem<Real> make_problem(std::size_t n, MatrixKind kind,
                                      std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  TridiagonalProblem<Real> prob;
  prob.dl.resize(n > 1 ? n - 1 : 0);
  prob.d.resize(n);
  prob.du.resize(n > 1 ? n - 1 : 0);
  prob.b.resize(n);

  std::uniform_real_distribution<double> rhs_dist(-1.0, 1.0);
  for (std::size_t i = 0; i < n; ++i)
    prob.b[i] = static_cast<Real>(rhs_dist(rng));

  if (kind == MatrixKind::DiagDominant) {
    // 严格行/列对角占优（类似 PDE 隐式格式三对角矩阵，数学上保证全程无行交换）
    std::uniform_real_distribution<double> off_dist(0.2, 1.2);
    std::uniform_real_distribution<double> margin_dist(0.5, 1.5);
    for (std::size_t i = 0; i + 1 < n; ++i) {
      prob.dl[i] = static_cast<Real>(-off_dist(rng));
      prob.du[i] = static_cast<Real>(-off_dist(rng));
    }
    for (std::size_t i = 0; i < n; ++i) {
      const double row_off =
          ((i > 0) ? std::abs(static_cast<double>(prob.dl[i - 1])) : 0.0) +
          ((i + 1 < n) ? std::abs(static_cast<double>(prob.du[i])) : 0.0);
      const double col_off =
          ((i > 0) ? std::abs(static_cast<double>(prob.du[i - 1])) : 0.0) +
          ((i + 1 < n) ? std::abs(static_cast<double>(prob.dl[i])) : 0.0);
      prob.d[i] =
          static_cast<Real>(std::max(row_off, col_off) + margin_dist(rng));
    }
  } else {
    // 成对交换占优块：约 50% 行触发部分主元行交换并产生 du2 填充，且条件数 O(1)
    std::uniform_real_distribution<double> big_dist(4.0, 5.0);
    std::uniform_real_distribution<double> small_dist(0.15, 0.45);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    auto rand_sign = [&]() { return sign_dist(rng) ? 1.0 : -1.0; };

    for (std::size_t i = 0; i < n; ++i)
      prob.d[i] = static_cast<Real>(rand_sign() * small_dist(rng));
    for (std::size_t i = 0; i + 1 < n; ++i) {
      prob.dl[i] = static_cast<Real>(rand_sign() * small_dist(rng));
      prob.du[i] = static_cast<Real>(rand_sign() * small_dist(rng));
    }

    for (std::size_t i = 0; i + 1 < n; i += 2) {
      prob.dl[i] = static_cast<Real>(rand_sign() * big_dist(rng));
      prob.du[i] = static_cast<Real>(rand_sign() * big_dist(rng));
    }
    if (n % 2 == 1) {
      prob.d[n - 1] = static_cast<Real>(rand_sign() * big_dist(rng));
    }
  }

  return prob;
}

template <typename Real>
double max_rel_diff(std::span<const Real> a, std::span<const Real> b) {
  double max_err = 0.0;
  double max_ref = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    max_err = std::max(max_err, std::abs(static_cast<double>(a[i]) -
                                         static_cast<double>(b[i])));
    max_ref = std::max(max_ref, std::abs(static_cast<double>(b[i])));
  }
  return max_err / std::max(1.0, max_ref);
}

template <typename Real>
double compute_residual(const TridiagonalProblem<Real> &prob,
                        std::type_identity_t<std::span<const Real>> x) {
  const std::size_t n = prob.d.size();
  double max_res = 0.0;
  double max_b = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    double ax = static_cast<double>(prob.d[i]) * static_cast<double>(x[i]);
    if (i > 0)
      ax += static_cast<double>(prob.dl[i - 1]) * static_cast<double>(x[i - 1]);
    if (i + 1 < n)
      ax += static_cast<double>(prob.du[i]) * static_cast<double>(x[i + 1]);
    const double bi = static_cast<double>(prob.b[i]);
    max_res = std::max(max_res, std::abs(ax - bi));
    max_b = std::max(max_b, std::abs(bi));
  }
  return max_res / std::max(1.0, max_b);
}

/// 重复测量一个批次函数（支持在计时外执行 prepare 以重置原地修改的缓冲）。
/// 返回单次调用的中位耗时（微秒）。
template <typename PrepareFn, typename RunBatchFn>
double benchmark_us(std::size_t batch_size, std::size_t samples,
                    double target_sample_ms, PrepareFn &&prepare,
                    RunBatchFn &&run_batch) {
  using Clock = std::chrono::steady_clock;

  // 预热并估算单批次耗时
  prepare();
  const auto w0 = Clock::now();
  run_batch();
  const auto w1 = Clock::now();
  double one_batch_ns =
      std::chrono::duration<double, std::nano>(w1 - w0).count();

  // 确保充分预热（至少 2ms）
  const double warmup_target_ns = 2e6;
  double warmup_elapsed = one_batch_ns;
  std::size_t warmup_batches = 1;
  while (warmup_elapsed < warmup_target_ns && warmup_batches < 10000) {
    prepare();
    const auto t0 = Clock::now();
    run_batch();
    const auto t1 = Clock::now();
    warmup_elapsed += std::chrono::duration<double, std::nano>(t1 - t0).count();
    ++warmup_batches;
  }
  one_batch_ns =
      std::max(1.0, warmup_elapsed / static_cast<double>(warmup_batches));

  const double target_sample_ns = target_sample_ms * 1e6;
  const std::size_t batches_per_sample = std::max<std::size_t>(
      1, static_cast<std::size_t>(std::ceil(target_sample_ns / one_batch_ns)));

  std::vector<double> sample_us(samples);
  for (std::size_t s = 0; s < samples; ++s) {
    double total_ns = 0.0;
    for (std::size_t r = 0; r < batches_per_sample; ++r) {
      prepare();
      const auto t0 = Clock::now();
      run_batch();
      const auto t1 = Clock::now();
      total_ns += std::chrono::duration<double, std::nano>(t1 - t0).count();
    }
    const double calls = static_cast<double>(batches_per_sample) *
                         static_cast<double>(batch_size);
    sample_us[s] = (total_ns / calls) / 1e3;
  }

  std::sort(sample_us.begin(), sample_us.end());
  return sample_us[samples / 2];
}

struct CaseResult {
  std::size_t n = 0;
  double volaris_fact_us = 0.0;
  double lapacke_fact_us = 0.0;
  double lapacke_fact_work_us = 0.0;
  double mkl_dt_fact_us = 0.0;
  double volaris_solve_us = 0.0;
  double lapacke_solve_us = 0.0;
  double lapacke_solve_work_us = 0.0;
  double mkl_dt_solve_us = 0.0;
  double max_rel_diff = 0.0;
  double volaris_res = 0.0;
  double lapacke_res = 0.0;
};

template <typename Real>
CaseResult run_case(std::size_t n, MatrixKind kind, std::size_t samples,
                    double target_sample_ms, bool &all_ok) {
  using Traits = LapackeTraits<Real>;
  const auto prob = make_problem<Real>(
      n, kind,
      20260401ULL + n * 131ULL + (kind == MatrixKind::Pivoting ? 7ULL : 0ULL));
  const lapack_int ln = static_cast<lapack_int>(n);

  // 1. 数值正确性校验
  volaris::core::TridiagonalLU<Real> lu;
  const int v_finfo = lu.factorize(prob.dl, prob.d, prob.du);
  std::vector<Real> x_volaris = prob.b;
  const int v_sinfo = lu.solve(x_volaris);

  std::vector<Real> lap_dl = prob.dl;
  std::vector<Real> lap_d = prob.d;
  std::vector<Real> lap_du = prob.du;
  std::vector<Real> lap_du2(n > 2 ? n - 2 : 1, Real{0});
  std::vector<lapack_int> lap_ipiv(n, 0);
  const lapack_int l_finfo =
      Traits::gttrf(ln, lap_dl.data(), lap_d.data(), lap_du.data(),
                    lap_du2.data(), lap_ipiv.data());
  std::vector<Real> x_lapacke = prob.b;
  const lapack_int l_sinfo =
      Traits::gttrs(ln, lap_dl.data(), lap_d.data(), lap_du.data(),
                    lap_du2.data(), lap_ipiv.data(), x_lapacke.data());

  const double rel_diff = max_rel_diff<Real>(x_volaris, x_lapacke);
  const double v_res = compute_residual(prob, x_volaris);
  const double l_res = compute_residual(prob, x_lapacke);
  const double tol =
      static_cast<double>(std::numeric_limits<Real>::epsilon()) * 1e4;

  std::size_t swap_count = 0;
  for (std::size_t i = 0; i + 1 < n; ++i) {
    if (lap_ipiv[i] != static_cast<lapack_int>(i + 1))
      ++swap_count;
  }
  const bool regime_ok = (kind == MatrixKind::DiagDominant)
                             ? (swap_count == 0)
                             : (n <= 1 || swap_count > 0);

  if (v_finfo != 0 || v_sinfo != 0 || l_finfo != 0 || l_sinfo != 0 ||
      rel_diff > tol || v_res > tol || l_res > tol || !regime_ok) {
    std::println(stderr,
                 "[FAIL] type={} kind={} n={} v_info=({},{}) l_info=({},{}) "
                 "swaps={} rel_diff={:.3e} v_res={:.3e} l_res={:.3e}",
                 Traits::type_name,
                 kind == MatrixKind::DiagDominant ? "DiagDominant" : "Pivoting",
                 n, v_finfo, v_sinfo, l_finfo, l_sinfo, swap_count, rel_diff,
                 v_res, l_res);
    all_ok = false;
  }

  // 2. 选择驻留 L1/L2 缓存的批次大小以降低小规模矩阵的计时器开销
  constexpr std::size_t target_cache_bytes = 32 * 1024;
  const std::size_t fact_bytes = std::max<std::size_t>(1, 3 * n * sizeof(Real));
  const std::size_t fact_batch =
      std::clamp<std::size_t>(target_cache_bytes / fact_bytes, 1, 32);

  const std::size_t solve_bytes = std::max<std::size_t>(1, n * sizeof(Real));
  const std::size_t solve_batch =
      std::clamp<std::size_t>(target_cache_bytes / solve_bytes, 1, 64);

  // 3. 分解基准测试
  // volaris::core::TridiagonalLU::factorize（内部复制输入数组）
  const double volaris_fact_us = benchmark_us(
      fact_batch, samples, target_sample_ms, []() {},
      [&]() {
        for (std::size_t b = 0; b < fact_batch; ++b) {
          const int info = lu.factorize(prob.dl, prob.d, prob.du);
          do_not_optimize(info);
        }
      });

  // LAPACKE_*gttrf 与 LAPACKE_*gttrf_work（原地分解；在计时外复位输入副本）
  std::vector<std::vector<Real>> batch_dl(fact_batch, prob.dl);
  std::vector<std::vector<Real>> batch_d(fact_batch, prob.d);
  std::vector<std::vector<Real>> batch_du(fact_batch, prob.du);
  std::vector<Real> work_du2(n > 2 ? n - 2 : 1, Real{0});
  std::vector<lapack_int> work_ipiv(n, 0);

  auto reset_fact_batch = [&]() {
    for (std::size_t b = 0; b < fact_batch; ++b) {
      std::memcpy(batch_dl[b].data(), prob.dl.data(),
                  prob.dl.size() * sizeof(Real));
      std::memcpy(batch_d[b].data(), prob.d.data(),
                  prob.d.size() * sizeof(Real));
      std::memcpy(batch_du[b].data(), prob.du.data(),
                  prob.du.size() * sizeof(Real));
    }
  };

  const double lapacke_fact_us = benchmark_us(
      fact_batch, samples, target_sample_ms, reset_fact_batch, [&]() {
        for (std::size_t b = 0; b < fact_batch; ++b) {
          const lapack_int info = Traits::gttrf(
              ln, batch_dl[b].data(), batch_d[b].data(), batch_du[b].data(),
              work_du2.data(), work_ipiv.data());
          do_not_optimize(info);
        }
      });

  const double lapacke_fact_work_us = benchmark_us(
      fact_batch, samples, target_sample_ms, reset_fact_batch, [&]() {
        for (std::size_t b = 0; b < fact_batch; ++b) {
          const lapack_int info = Traits::gttrf_work(
              ln, batch_dl[b].data(), batch_d[b].data(), batch_du[b].data(),
              work_du2.data(), work_ipiv.data());
          do_not_optimize(info);
        }
      });

  // 4. 求解基准测试（均在计时外复位右端项副本，仅计入 solve / gttrs 本体）
  std::vector<std::vector<Real>> batch_b(solve_batch, prob.b);
  auto reset_solve_batch = [&]() {
    for (std::size_t b = 0; b < solve_batch; ++b) {
      std::memcpy(batch_b[b].data(), prob.b.data(),
                  prob.b.size() * sizeof(Real));
    }
  };

  const double volaris_solve_us = benchmark_us(
      solve_batch, samples, target_sample_ms, reset_solve_batch, [&]() {
        for (std::size_t b = 0; b < solve_batch; ++b) {
          const int info = lu.solve(batch_b[b]);
          do_not_optimize(info);
          do_not_optimize(batch_b[b].data());
        }
      });

  const double lapacke_solve_us = benchmark_us(
      solve_batch, samples, target_sample_ms, reset_solve_batch, [&]() {
        for (std::size_t b = 0; b < solve_batch; ++b) {
          const lapack_int info =
              Traits::gttrs(ln, lap_dl.data(), lap_d.data(), lap_du.data(),
                            lap_du2.data(), lap_ipiv.data(), batch_b[b].data());
          do_not_optimize(info);
          do_not_optimize(batch_b[b].data());
        }
      });

  const double lapacke_solve_work_us = benchmark_us(
      solve_batch, samples, target_sample_ms, reset_solve_batch, [&]() {
        for (std::size_t b = 0; b < solve_batch; ++b) {
          const lapack_int info = Traits::gttrs_work(
              ln, lap_dl.data(), lap_d.data(), lap_du.data(), lap_du2.data(),
              lap_ipiv.data(), batch_b[b].data());
          do_not_optimize(info);
          do_not_optimize(batch_b[b].data());
        }
      });

  double mkl_dt_fact_us = 0.0;
  double mkl_dt_solve_us = 0.0;
#if defined(VOLARIS_USE_MKL)
  if (kind == MatrixKind::DiagDominant) {
    std::vector<Real> dt_dl = prob.dl;
    std::vector<Real> dt_d = prob.d;
    const lapack_int dt_finfo =
        Traits::dttrfb(ln, dt_dl.data(), dt_d.data(), prob.du.data());
    std::vector<Real> x_dt = prob.b;
    const lapack_int dt_sinfo = Traits::dttrsb(ln, dt_dl.data(), dt_d.data(),
                                               prob.du.data(), x_dt.data());
    const double dt_diff = max_rel_diff<Real>(x_volaris, x_dt);
    const double dt_res = compute_residual(prob, x_dt);
    if (dt_finfo != 0 || dt_sinfo != 0 || dt_diff > tol || dt_res > tol) {
      std::println(stderr,
                   "[FAIL] type={} MKL {} n={} info=({},{}) rel_diff={:.3e} "
                   "res={:.3e}",
                   Traits::type_name, Traits::dttrfb_name, n, dt_finfo,
                   dt_sinfo, dt_diff, dt_res);
      all_ok = false;
    }

    auto reset_dt_batch = [&]() {
      for (std::size_t b = 0; b < fact_batch; ++b) {
        std::memcpy(batch_dl[b].data(), prob.dl.data(),
                    prob.dl.size() * sizeof(Real));
        std::memcpy(batch_d[b].data(), prob.d.data(),
                    prob.d.size() * sizeof(Real));
      }
    };

    mkl_dt_fact_us = benchmark_us(
        fact_batch, samples, target_sample_ms, reset_dt_batch, [&]() {
          for (std::size_t b = 0; b < fact_batch; ++b) {
            const lapack_int info = Traits::dttrfb(
                ln, batch_dl[b].data(), batch_d[b].data(), prob.du.data());
            do_not_optimize(info);
          }
        });

    mkl_dt_solve_us = benchmark_us(
        solve_batch, samples, target_sample_ms, reset_solve_batch, [&]() {
          for (std::size_t b = 0; b < solve_batch; ++b) {
            const lapack_int info =
                Traits::dttrsb(ln, dt_dl.data(), dt_d.data(), prob.du.data(),
                               batch_b[b].data());
            do_not_optimize(info);
            do_not_optimize(batch_b[b].data());
          }
        });
  }
#endif

  return CaseResult{
      .n = n,
      .volaris_fact_us = volaris_fact_us,
      .lapacke_fact_us = lapacke_fact_us,
      .lapacke_fact_work_us = lapacke_fact_work_us,
      .mkl_dt_fact_us = mkl_dt_fact_us,
      .volaris_solve_us = volaris_solve_us,
      .lapacke_solve_us = lapacke_solve_us,
      .lapacke_solve_work_us = lapacke_solve_work_us,
      .mkl_dt_solve_us = mkl_dt_solve_us,
      .max_rel_diff = rel_diff,
      .volaris_res = v_res,
      .lapacke_res = l_res,
  };
}

template <typename Real>
void run_suite(MatrixKind kind, std::span<const std::size_t> sizes,
               std::size_t samples, double target_sample_ms, bool &all_ok) {
  using Traits = LapackeTraits<Real>;
  const std::string_view kind_label =
      (kind == MatrixKind::DiagDominant)
          ? "Diagonally Dominant (No Pivoting)"
          : "Pivoting (~50% Row Swaps + du2 Fill-in)";

  std::vector<CaseResult> results;
  results.reserve(sizes.size());
  for (std::size_t n : sizes) {
    results.push_back(
        run_case<Real>(n, kind, samples, target_sample_ms, all_ok));
  }

  const std::string sep(92, '-');
  std::println("\n=== TridiagonalLU<{}> vs {} | {} ===", Traits::type_name,
               Traits::backend_name, kind_label);

#if defined(VOLARIS_USE_MKL)
  if (kind == MatrixKind::DiagDominant) {
    const std::string sep_mkl(118, '-');
    std::println("\n[Factorize] TridiagonalLU::factorize vs {} / {}_work / {}",
                 Traits::gttrf_name, Traits::gttrf_name, Traits::dttrfb_name);
    std::println("{}", sep_mkl);
    std::println("{:>8} {:>13} {:>13} {:>14} {:>13} {:>12} {:>11} {:>12}", "N",
                 "volaris (us)", "MKL_gt (us)", "MKL_gt_w (us)", "MKL_dt (us)",
                 "vs gt", "vs gt_w", "vs dt");
    std::println("{}", sep_mkl);
    for (const auto &r : results) {
      std::println("{:>8} {:>13.3f} {:>13.3f} {:>14.3f} {:>13.3f} {:>11.2f}x "
                   "{:>10.2f}x {:>11.2f}x",
                   r.n, r.volaris_fact_us, r.lapacke_fact_us,
                   r.lapacke_fact_work_us, r.mkl_dt_fact_us,
                   r.lapacke_fact_us / r.volaris_fact_us,
                   r.lapacke_fact_work_us / r.volaris_fact_us,
                   r.mkl_dt_fact_us / r.volaris_fact_us);
    }
    std::println("{}", sep_mkl);

    std::println("\n[Solve] TridiagonalLU::solve vs {} / {}_work / {}",
                 Traits::gttrs_name, Traits::gttrs_name, Traits::dttrsb_name);
    std::println("{}", sep_mkl);
    std::println(
        "{:>8} {:>13} {:>13} {:>14} {:>13} {:>12} {:>11} {:>12} {:>10}", "N",
        "volaris (us)", "MKL_gt (us)", "MKL_gt_w (us)", "MKL_dt (us)", "vs gt",
        "vs gt_w", "vs dt", "RelDiff");
    std::println("{}", sep_mkl);
    for (const auto &r : results) {
      std::println("{:>8} {:>13.3f} {:>13.3f} {:>14.3f} {:>13.3f} {:>11.2f}x "
                   "{:>10.2f}x {:>11.2f}x {:>10.2e}",
                   r.n, r.volaris_solve_us, r.lapacke_solve_us,
                   r.lapacke_solve_work_us, r.mkl_dt_solve_us,
                   r.lapacke_solve_us / r.volaris_solve_us,
                   r.lapacke_solve_work_us / r.volaris_solve_us,
                   r.mkl_dt_solve_us / r.volaris_solve_us, r.max_rel_diff);
    }
    std::println("{}", sep_mkl);
    return;
  }
#endif

  std::println("\n[Factorize] TridiagonalLU::factorize vs {} / {}_work",
               Traits::gttrf_name, Traits::gttrf_name);
  std::println("{}", sep);
  std::println("{:>8} {:>14} {:>14} {:>16} {:>14} {:>14}", "N", "volaris (us)",
               "LAPACKE (us)", "LAPACKE_w (us)", "vs LAPACKE", "vs _work");
  std::println("{}", sep);
  for (const auto &r : results) {
    std::println("{:>8} {:>14.3f} {:>14.3f} {:>16.3f} {:>13.2f}x {:>13.2f}x",
                 r.n, r.volaris_fact_us, r.lapacke_fact_us,
                 r.lapacke_fact_work_us, r.lapacke_fact_us / r.volaris_fact_us,
                 r.lapacke_fact_work_us / r.volaris_fact_us);
  }
  std::println("{}", sep);

  std::println("\n[Solve] TridiagonalLU::solve vs {} / {}_work",
               Traits::gttrs_name, Traits::gttrs_name);
  std::println("{}", sep);
  std::println("{:>8} {:>14} {:>14} {:>16} {:>14} {:>14} {:>11}", "N",
               "volaris (us)", "LAPACKE (us)", "LAPACKE_w (us)", "vs LAPACKE",
               "vs _work", "RelDiff");
  std::println("{}", sep);
  for (const auto &r : results) {
    std::println(
        "{:>8} {:>14.3f} {:>14.3f} {:>16.3f} {:>13.2f}x {:>13.2f}x {:>11.2e}",
        r.n, r.volaris_solve_us, r.lapacke_solve_us, r.lapacke_solve_work_us,
        r.lapacke_solve_us / r.volaris_solve_us,
        r.lapacke_solve_work_us / r.volaris_solve_us, r.max_rel_diff);
  }
  std::println("{}", sep);
}

} // namespace

int main(int argc, char **argv) {
  bool diag_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--diag-only")
      diag_only = true;
  }

  constexpr std::array<std::size_t, 7> sizes = {100,   500,   1000,  5000,
                                                10000, 50000, 100000};
  constexpr std::size_t samples = 7;
  constexpr double target_sample_ms = 3.0;

  // 短暂预热以促使 CPU 睿频稳定，避免首个测试用例受冷启动降频影响
  {
    const auto warm_prob =
        make_problem<double>(1000, MatrixKind::DiagDominant, 1);
    volaris::core::TridiagonalLU<double> warm_lu;
    std::vector<double> warm_b = warm_prob.b;
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
               .count() < 50.0) {
      const int info =
          warm_lu.factorize(warm_prob.dl, warm_prob.d, warm_prob.du);
      do_not_optimize(info);
      warm_b = warm_prob.b;
      const int sinfo = warm_lu.solve(warm_b);
      do_not_optimize(sinfo);
    }
  }

  std::println("volaris::core::TridiagonalLU vs {} Benchmark",
               LapackeTraits<double>::backend_name);
  std::println("Notes:");
  std::println(
      "  - Metric: median time per call in microseconds (lower is faster)");
  std::println("  - Speedup (>1.00x means volaris is faster than reference)");
  std::println("  - *_w denotes LAPACKE_*_work (skips LAPACKE NaN checks)");
#if defined(VOLARIS_USE_MKL)
  std::println("  - MKL_dt denotes MKL diagonally-dominant *dttrfb / *dttrsb");
#endif
  std::println("  - TridiagonalLU::factorize copies const inputs internally; "
               "reference factorize is timed in-place (copy excluded)");
  std::println("  - Both solve and reference solve are timed in-place (RHS "
               "reset excluded)");

  bool all_ok = true;
  run_suite<double>(MatrixKind::DiagDominant, sizes, samples, target_sample_ms,
                    all_ok);
  if (!diag_only) {
    run_suite<double>(MatrixKind::Pivoting, sizes, samples, target_sample_ms,
                      all_ok);
  }
  run_suite<float>(MatrixKind::DiagDominant, sizes, samples, target_sample_ms,
                   all_ok);
  if (!diag_only) {
    run_suite<float>(MatrixKind::Pivoting, sizes, samples, target_sample_ms,
                     all_ok);
  }

  if (!all_ok) {
    std::println(stderr, "\nAccuracy verification FAILED.");
    return 1;
  }

  std::println("\nAll numerical accuracy checks passed.");
  return 0;
}
