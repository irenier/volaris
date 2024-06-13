#pragma once

#include "volaris/engine/barrier_pde.hpp"

#if __has_include(<hdf5_hl.h>)
#include <filesystem>
#include <hdf5_hl.h>
#endif

namespace volaris::products {

/// 基于多腿 BarrierPDE 组合的期权产品基类。
/// 负责各腿曲面叠加及估值、Greeks、网格查询接口。
template <std::floating_point Real = double> class BarrierProduct {
protected:
  using PDE = engine::BarrierPDE<Real>;
  std::vector<PDE> legs_;

public:
  using Grid = typename PDE::Grid;
  Real price(Real spot) const {
    return sum_legs([spot](const auto &leg) { return leg.price(spot); });
  }

  Real delta(Real spot) const {
    return sum_legs([spot](const auto &leg) { return leg.delta(spot); });
  }

  Real gamma(Real spot) const {
    return sum_legs([spot](const auto &leg) { return leg.gamma(spot); });
  }

  Real theta(Real spot) const {
    return sum_legs([spot](const auto &leg) { return leg.theta(spot); });
  }

  Real vega(Real spot) const {
    return sum_legs([spot](const auto &leg) { return leg.vega(spot); });
  }

  std::span<const Real> times() const noexcept { return legs_.front().times(); }
  std::span<const Real> spots() const noexcept { return legs_.front().spots(); }
  std::pair<std::size_t, std::size_t> active_indices() const noexcept {
    return legs_.front().active_indices();
  }

  engine::SurfaceView<Real> price_surface() const noexcept {
    return surface(&PDE::price_surface, prices_);
  }
  engine::SurfaceView<Real> delta_surface() const noexcept {
    return surface(&PDE::delta_surface, deltas_);
  }
  engine::SurfaceView<Real> gamma_surface() const noexcept {
    return surface(&PDE::gamma_surface, gammas_);
  }
  engine::SurfaceView<Real> theta_surface() const noexcept {
    return surface(&PDE::theta_surface, thetas_);
  }
  engine::SurfaceView<Real> vega_surface() const noexcept {
    return surface(&PDE::vega_surface, vegas_);
  }

#if __has_include(<hdf5_hl.h>)
  /// 将时间/价格网格与价格、Greeks 曲面写入 HDF5 文件。
  void save_surfaces(const std::filesystem::path &path) const {
    if (legs_.empty() || !legs_.front().has_surfaces())
      throw std::logic_error(
          "Surfaces were not stored (construct with store_surfaces = true)");
    hid_t file = H5Fcreate(path.string().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT,
                           H5P_DEFAULT);
    if (file < 0)
      throw std::runtime_error("Cannot create " + path.string());

    const hid_t type = std::same_as<Real, float>    ? H5T_NATIVE_FLOAT
                       : std::same_as<Real, double> ? H5T_NATIVE_DOUBLE
                                                    : H5T_NATIVE_LDOUBLE;
    auto write = [&](const char *name, auto view) {
      hsize_t dims[2]{};
      int rank = 1;
      const Real *data = nullptr;
      if constexpr (requires { view.data_handle(); }) {
        rank = 2;
        dims[0] = view.extent(0);
        dims[1] = view.extent(1);
        data = view.data_handle();
      } else {
        dims[0] = view.size();
        data = view.data();
      }
      if (H5LTmake_dataset(file, name, rank, dims, type, data) < 0) {
        H5Fclose(file);
        throw std::runtime_error(std::string("Cannot write dataset ") + name);
      }
    };
    write("times", times());
    write("spots", spots());
    write("price", price_surface());
    write("delta", delta_surface());
    write("gamma", gamma_surface());
    write("theta", theta_surface());
    write("vega", vega_surface());
    H5Fclose(file);
  }
#endif

protected:
  BarrierProduct() = default;
  ~BarrierProduct() = default;
  BarrierProduct(const BarrierProduct &) = default;
  BarrierProduct &operator=(const BarrierProduct &) = default;
  BarrierProduct(BarrierProduct &&) noexcept = default;
  BarrierProduct &operator=(BarrierProduct &&) noexcept = default;

  /// 校验并规范化观察日列表：检查 [0, maturity]，排序去重，
  /// 剔除早于 valuation_time 的日期，并移除到期日（由到期分段单独处理）。
  static std::vector<Real> normalize_schedule(std::vector<Real> dates,
                                              Real valuation_time,
                                              Real maturity) {
    for (Real t : dates)
      if (!(Real{0} <= t && t <= maturity))
        throw std::invalid_argument("Observation outside contract term");
    std::sort(dates.begin(), dates.end());
    dates.erase(std::unique(dates.begin(), dates.end()), dates.end());
    dates.erase(dates.cbegin(),
                std::lower_bound(dates.cbegin(), dates.cend(), valuation_time));
    if (!dates.empty() && dates.back() == maturity)
      dates.pop_back();
    return dates;
  }

  /// 在全部腿求解完成后叠加各腿价格与 Greeks 曲面。
  void accumulate_surfaces() {
    if (legs_.empty())
      throw std::logic_error("BarrierProduct has no legs");
    if (!legs_.front().has_surfaces() || legs_.size() == 1)
      return;
    const auto size = legs_.front().price_surface().size();
    prices_.assign(size, Real{0});
    deltas_.assign(size, Real{0});
    gammas_.assign(size, Real{0});
    thetas_.assign(size, Real{0});
    vegas_.assign(size, Real{0});
    for (const auto &leg : legs_) {
      for (std::size_t i = 0; i < size; ++i) {
        prices_[i] += leg.price_surface().data_handle()[i];
        deltas_[i] += leg.delta_surface().data_handle()[i];
        gammas_[i] += leg.gamma_surface().data_handle()[i];
        thetas_[i] += leg.theta_surface().data_handle()[i];
        vegas_[i] += leg.vega_surface().data_handle()[i];
      }
    }
  }

private:
  std::vector<Real> prices_, deltas_, gammas_, thetas_, vegas_;

  engine::SurfaceView<Real>
  surface(auto leg_surface, const std::vector<Real> &sum) const noexcept {
    if (legs_.empty())
      return {};
    if (sum.empty())
      return (legs_.front().*leg_surface)();
    return engine::SurfaceView<Real>(sum.data(), times().size(),
                                     spots().size());
  }

  template <typename Fn> Real sum_legs(Fn &&fn) const {
    Real total = 0;
    for (const auto &leg : legs_)
      total += fn(leg);
    return total;
  }
};

} // namespace volaris::products
