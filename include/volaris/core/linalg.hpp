#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace volaris::core {
template <typename Real = double> class TridiagonalLU {
public:
  /// 对 N x N 三对角矩阵执行带部分主元的 LU 分解
  /// 对应 LAPACK *gttrf。
  ///
  /// 返回值:
  ///   0: 分解成功
  ///  -1: dl 长度不足
  ///  -2: 矩阵阶数超过 int 的表示范围
  ///  -3: du 长度不足
  ///  >0: U 的第 info 个对角元素为零（矩阵奇异）
  ///
  /// 参数检查失败时，保留上一次分解结果。
  /// 若分解过程中抛出异常，则将对象标记为无效。
  int factorize(std::span<const Real> dl, std::span<const Real> d,
                std::span<const Real> du) {
    const std::size_t n = d.size();

    // 参数检查
    if (n > 1 && dl.size() < n - 1)
      return -1;

    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      return -2;
    }

    if (n > 1 && du.size() < n - 1)
      return -3;

    // 在修改内部状态之前标记为无效。
    // 若后续内存分配抛出异常，solve() 将拒绝求解。
    info_ = -4;
    n_ = n;
    any_swapped_ = false;

    // 空矩阵
    if (n == 0) {
      dl_.clear();
      d_.clear();
      du_.clear();
      du2_.clear();
      swapped_.clear();

      info_ = 0;
      return info_;
    }

    // 初始化分解数组（swapped_ 与 du2_ 仅在首次发生行交换时按需初始化）
    d_.assign(d.begin(), d.end());

    if (n > 1) {
      dl_.assign(dl.begin(), dl.begin() + static_cast<std::ptrdiff_t>(n - 1));
      du_.assign(du.begin(), du.begin() + static_cast<std::ptrdiff_t>(n - 1));
    } else {
      dl_.clear();
      du_.clear();
    }

    auto ensure_pivot_buffers = [&]() {
      if (!any_swapped_) {
        swapped_.assign(n - 1, 0);
        du2_.assign(n > 2 ? n - 2 : 0, Real{0});
        any_swapped_ = true;
      }
    };

    // 主消元循环: i = 0 .. n - 3
    for (std::size_t i = 0; i + 2 < n; ++i) {
      if (std::abs(d_[i]) >= std::abs(dl_[i])) {
        // 无需交换相邻行
        if (d_[i] != Real{0}) {
          const Real fact = dl_[i] / d_[i];

          dl_[i] = fact;
          d_[i + 1] -= fact * du_[i];
        }
      } else {
        // 交换第 i 行与第 i + 1 行并执行消元
        ensure_pivot_buffers();
        const Real fact = d_[i] / dl_[i];

        d_[i] = dl_[i];
        dl_[i] = fact;

        const Real temp = du_[i];

        du_[i] = d_[i + 1];
        d_[i + 1] = temp - fact * d_[i + 1];

        du2_[i] = du_[i + 1];
        du_[i + 1] = -fact * du_[i + 1];

        swapped_[i] = 1;
      }
    }

    // 收尾处理: i = n - 2
    if (n > 1) {
      const std::size_t i = n - 2;

      if (std::abs(d_[i]) >= std::abs(dl_[i])) {
        // 无需交换相邻行
        if (d_[i] != Real{0}) {
          const Real fact = dl_[i] / d_[i];

          dl_[i] = fact;
          d_[i + 1] -= fact * du_[i];
        }
      } else {
        // 交换最后两行并执行消元
        ensure_pivot_buffers();
        const Real fact = d_[i] / dl_[i];

        d_[i] = dl_[i];
        dl_[i] = fact;

        const Real temp = du_[i];

        du_[i] = d_[i + 1];
        d_[i + 1] = temp - fact * d_[i + 1];

        swapped_[i] = 1;
      }
    }

    // 检查 U 的对角元素是否存在精确零值。
    // 与 LAPACK *gttrf 一致，返回第一个零主元的位置。
    info_ = 0;

    for (std::size_t i = 0; i < n; ++i) {
      if (d_[i] == Real{0}) {
        info_ = static_cast<int>(i + 1);
        return info_;
      }
    }

    // 确认非奇异后原地预存主元倒数，将除法从每次 solve() 提前到 factorize()。
    // 无行交换时顺带将 du_[i] 归一化为 du_[i] / d_[i]，使回代关键路径缩至单条
    // FMA。
    for (std::size_t i = 0; i < n; ++i)
      d_[i] = Real{1} / d_[i];
    if (!any_swapped_) {
      for (std::size_t i = 0; i + 1 < n; ++i)
        du_[i] *= d_[i];
    }

    return 0;
  }

  /// 求解单右端项方程组 A * x = b，结果原地写回 b。
  /// 对应 LAPACK *gttrs 的非转置、单右端项情形。
  ///
  /// 返回值:
  ///   0: 求解成功
  ///  -1: b 长度不足
  ///  -4: 分解未完成或内部状态无效
  ///  >0: U 的第 info 个对角元素为零（矩阵奇异）
  ///
  /// 返回非零值时，不修改 b。
  int solve(std::span<Real> b) const {
    // 拒绝使用奇异矩阵或未完成的分解结果
    if (info_ != 0)
      return info_;

    if (b.size() < n_)
      return -1;
    if (n_ == 0)
      return 0;

    if (!any_swapped_) {
      // 无行交换时仅需双对角前代和回代（d_ 已存倒数，du_ 已按 d_ 归一化）。
      Real prev = b[0];
      for (std::size_t i = 0; i + 1 < n_; ++i) {
        prev = std::fma(-dl_[i], prev, b[i + 1]);
        b[i + 1] = prev;
      }

      Real next = b[n_ - 1] * d_[n_ - 1];
      b[n_ - 1] = next;
      for (std::size_t i = n_ - 1; i > 0;) {
        --i;
        next = std::fma(-du_[i], next, b[i] * d_[i]);
        b[i] = next;
      }
      return 0;
    }

    // 前向求解: L * y = b
    // L 为置换矩阵与单位下双对角矩阵的乘积。
    // 逐步执行相邻行交换及前向消元。
    for (std::size_t i = 0; i + 1 < n_; ++i) {
      if (!swapped_[i]) {
        b[i + 1] -= dl_[i] * b[i];
      } else {
        const Real temp = b[i];

        b[i] = b[i + 1];
        b[i + 1] = temp - dl_[i] * b[i];
      }
    }

    // 后向回代: U * x = y（d_ 已存储主元倒数）
    b[n_ - 1] *= d_[n_ - 1];

    if (n_ > 1) {
      b[n_ - 2] = std::fma(-du_[n_ - 2], b[n_ - 1], b[n_ - 2]) * d_[n_ - 2];
    }

    if (n_ > 2) {
      for (std::size_t i = n_ - 2; i > 0;) {
        --i;

        b[i] = (b[i] - du_[i] * b[i + 1] - du2_[i] * b[i + 2]) * d_[i];
      }
    }

    return 0;
  }

  /// 返回矩阵阶数
  [[nodiscard]] std::size_t size() const noexcept { return n_; }

  /// 返回当前分解状态
  ///  0: 分解成功或有效空矩阵
  /// -4: 分解未完成或内部状态无效
  /// >0: 第 info 个对角元素为零
  [[nodiscard]] int info() const noexcept { return info_; }

  /// 判断当前分解是否存在精确零主元
  [[nodiscard]] bool is_singular() const noexcept { return info_ > 0; }

private:
  std::size_t n_ = 0;
  int info_ = 0;
  bool any_swapped_ = false;

  std::vector<Real> dl_;
  std::vector<Real> d_;
  std::vector<Real> du_;
  std::vector<Real> du2_;
  std::vector<std::uint8_t> swapped_;
};
} // namespace volaris::core
