#pragma once

#include <cmath>
#include <span>

namespace volaris::core {

template <typename T>
int gtsv(std::span<T> dl, std::span<T> d, std::span<T> du, std::span<T> b) {

  const std::size_t n = d.size();
  if (n > 1 && dl.size() < n - 1)
    return -1;
  if (n > 1 && du.size() < n - 1)
    return -3;
  if (b.size() < n)
    return -4;

  if (n == 0)
    return 0;

  // 前向消元（带部分主元选择）
  for (std::size_t i = 0; i + 2 < n; ++i) {
    if (std::abs(d[i]) >= std::abs(dl[i])) {
      // 无需行交换
      if (d[i] != T{0}) {
        const T fact = dl[i] / d[i];
        d[i + 1] -= fact * du[i];
        b[i + 1] -= fact * b[i];
      } else {
        return static_cast<int>(i + 1);
      }
      dl[i] = T{0};
    } else {
      // 交换第 i 行与第 i + 1 行
      const T fact = d[i] / dl[i];
      d[i] = dl[i];
      const T temp = d[i + 1];
      d[i + 1] = du[i] - fact * temp;
      dl[i] = du[i + 1];
      du[i + 1] = -fact * dl[i];
      du[i] = temp;

      const T temp_b = b[i];
      b[i] = b[i + 1];
      b[i + 1] = temp_b - fact * b[i + 1];
    }
  }

  if (n > 1) {
    const std::size_t i = n - 2;
    if (std::abs(d[i]) >= std::abs(dl[i])) {
      if (d[i] != T{0}) {
        const T fact = dl[i] / d[i];
        d[i + 1] -= fact * du[i];
        b[i + 1] -= fact * b[i];
      } else {
        return static_cast<int>(i + 1);
      }
    } else {
      const T fact = d[i] / dl[i];
      d[i] = dl[i];
      const T temp = d[i + 1];
      d[i + 1] = du[i] - fact * temp;
      du[i] = temp;

      const T temp_b = b[i];
      b[i] = b[i + 1];
      b[i + 1] = temp_b - fact * b[i + 1];
    }
  }

  if (d[n - 1] == T{0})
    return static_cast<int>(n);

  // 回代求解 U * x = b'
  b[n - 1] /= d[n - 1];
  if (n > 1) {
    b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2];
    for (std::size_t i = n - 2; i-- > 0;) {
      b[i] = (b[i] - du[i] * b[i + 1] - dl[i] * b[i + 2]) / d[i];
    }
  }

  return 0;
}
} // namespace volaris::core