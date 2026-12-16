# Volaris

Volaris 是一个基于 **C++23** 的 Header-only 障碍与结构化期权定价框架，提供口径完全一致的 **PDE 有限差分引擎**与 **Monte Carlo 路径模拟引擎**，支持从欧式香草到双障碍雪球、凤凰等复杂路径依赖产品的定价与全套希腊字母（ $\Delta, \Gamma, \Theta, \nu$ ）求解。

> 各产品条款数学定义与 PDE 拆解方式见 [`docs/products.md`](docs/products.md)。

## 核心优势

* **突破常系数 BS 限制**：原生支持时变无风险利率 $r(t)$、连续股息率 $q(t)$ 以及任意**局部波动率 $\sigma(t, S)$**。
* **统一障碍建模能力**：同一套 [`BarrierPDE`](include/volaris/engine/barrier_pde.hpp) 引擎无缝涵盖纯离散观察、纯连续观察及任意混合障碍，通过多腿分解支持雪球、凤凰、安全气囊、鲨鱼鳍、累计期权等结构化产品。
* **针对障碍奇异性的高精度数值设计**：综合采用多中心 `asinh` 非均匀加密网格、连续障碍精确落点、**离散观察日单元平均 (Cell Averaging)** 与 **Rannacher 启动**，有效消除障碍断点落在网格之间引发的精度退化与高频振荡。
* **一次求解，产出全价格区间与 Greeks**：单次 PDE 回推即可同步得到整个价格网格（及可选全时空 HDF5 曲面）的 Price, $\Delta$, $\Gamma$, $\Theta$, $\nu$，其中 Vega 通过耦合敏感度 PDE 复用同一三对角 LU 分解直接求得，无需额外重算或波动率扰动差分。
* **高效率与高稳定性**：基于局部迎风切换保障离散单调性，配合带部分主元的 $O(m)$ 三对角 LU 求解器（[`TridiagonalLU`](include/volaris/core/linalg.hpp)），在百万级时空网格上仍可在亚秒级完成求解。
* **PDE + MC 双引擎交叉验证**：每个产品均基于统一条款结构（[`terms.hpp`](include/volaris/products/terms.hpp)）提供 PDE 与 Monte Carlo（OpenMP 并行 + 对偶变量降方差 + 连续障碍 Brownian Bridge 修正）两套实现，便于相互校验。

## 内置产品

| 产品 | PDE 类 | MC 类 | 结构特征 |
| :--- | :--- | :--- | :--- |
| 欧式香草 / 多腿组合 | `Vanilla` / `VanillaPortfolio` | `VanillaMC` / `VanillaPortfolioMC` | 单腿香草及任意多腿线性组合（内置价差、蝶式、跨式等 8 种策略） |
| 鲨鱼鳍 | `SharkFin` | `SharkFinMC` | 单边向上、单边向下及双边敲出结构 |
| 安全气囊 | `Airbag` | `AirbagMC` | 离散敲入观察 + 上涨参与 / 敲入后缓冲保护 |
| 经典雪球 | `SnowBall` | `SnowBallMC` | 离散敲入（通常日观察）+ 离散敲出（通常月观察）双障碍自动赎回 |
| 凤凰 | `Phoenix` | `PhoenixMC` | 敲入、敲出与定期条件派息观察 |
| 累计期权 | `Accumulator` | `AccumulatorMC` | 敲出终止 + 定期双倍/单倍建仓交割 |

## PDE 数值方法概览

在相邻关键日期之间且尚未触发连续障碍的存续区域内，期权价值 $V(t, S)$ 满足局部波动率 Black–Scholes PDE：

$$
\frac{\partial V}{\partial t} + [r(t)-q(t)]S\frac{\partial V}{\partial S} + \frac{1}{2}\sigma^2(t,S)S^2\frac{\partial^2 V}{\partial S^2} - r(t)V = 0.
$$

为兼顾障碍点附近的精度与全局效率，[`BarrierPDE`](include/volaris/engine/barrier_pde.hpp) 采用以下核心设计：

1. **非均匀加密与单调空间离散**：通过多中心分段 `asinh` 映射在障碍点与行权价附近自适应加密，同时保证连续障碍与指定锚点（`pinned_spots`）精确落在网格节点上；内部节点默认采用非均匀中心差分，在低波动率或强漂移区域局部自动切换为一阶迎风格式，确保矩阵单调性。
2. **观察日单元平均（Cell Averaging）**：对于离散观察日和到期日落在网格节点之间的断点，在对应控制单元 $[L_k, R_k]$ 上对现金流与存续价值做精确分段积分（Vega 施加相同积分权重），**避免奇点错位导致的二阶精度退化与振荡**。
3. **Rannacher 时间推进与 LU 复用**：在每个关键观察日左侧先执行隐式欧拉半步（Rannacher 启动）平滑跳跃与折点，再以 Crank–Nicolson 格式二阶回推；每步仅对三对角矩阵执行一次带部分主元的 $O(m)$ LU 分解，价格方程与 Vega 敏感度方程共用同一组分解因子。
4. **光滑解 Greeks 与耦合敏感度 PDE 求解 Vega**： $\Delta, \Gamma, \Theta$ 直接由当前层光滑解计算；连续障碍端点采用存活区三点二阶单侧差分求 $\Delta$，并由定价 PDE 反解 $\Gamma$，防止跨障碍污染。

### 耦合敏感度 PDE 求解 Vega

将定价 PDE 对局部波动率平行平移 $\sigma(t, S) \mapsto \sigma(t, S) + \varepsilon$ 求导，可得与定价方程**共享同一微分算子**的非齐次敏感度 PDE（ $\nu = \partial V / \partial \sigma$ ）：

$$
\frac{\partial \nu}{\partial t} + [r(t)-q(t)]S\frac{\partial \nu}{\partial S} + \frac{1}{2}\sigma^2(t,S)S^2\frac{\partial^2 \nu}{\partial S^2} - r(t)\nu + \sigma(t,S)S^2\frac{\partial^2 V}{\partial S^2} = 0.
$$

其到期终值与连续障碍/离散结算区均为齐次条件 $\nu = 0$，远场截断边界满足 $\partial_{SS}\nu = 0$；离散观察日跨状态切换处对 $\nu$ 施加与价格一致的单元平均权重。由于源项 $\sigma S^2 \Gamma$ 可直接复用当层求得的 $\Gamma$，且左端矩阵与价格方程完全相同，每个时间步只需复用已分解的三对角 LU 因子同步回推，既避免传统“扰动波动率重算整张 PDE”带来的双倍开销，又消除了有限差分步长选取误差。

## 雪球期权示例

以 [`src/snowball_price.cpp`](src/snowball_price.cpp) 中的经典 1 年期雪球为例（标的价格按 $S_0 = 1$ 归一化）：

* **合约条款**：期限 $T = 1$ 年（252 个交易日），日观察敲入（ $B_{\text{in}} = 0.85$ ）、月观察敲出（ $B_{\text{out}} = 1.03$，共 12 期），敲出票息与红利票息均为 $20\%$，敲入参与率 $1.0$，本金基数 `margin = 1.0`。
* **市场参数**： $r = 3\%$, $q = 0\%$, $\sigma = 13\%$。
* **PDE 拆解**：[`SnowBall`](include/volaris/products/snowball.hpp) 自动将雪球拆分为两条共享加密中心与时间节点的独立 `BarrierPDE` 腿（第一腿对应“已敲入/本金+敲出票息”，第二腿对应“未敲入补偿”），回推后逐点叠加。

### 实测结果对比

运行 `./build/snowball_price` 的实测对比如下：

* **SnowBall PDE**：网格 `1513 × 10001`（双腿同步回推），总耗时 **`0.35 s`** —— 一次产出全部 **10,001 个标的价格节点**的 Price, $\Delta$, $\Gamma$, $\Theta$, $\nu$。
* **SnowBall MC**：每个点位 `200,000` 条路径（OpenMP 多线程 + 对偶变量），仅计算下表 **8 个点位的标量价格**耗时 **`0.21 s`**（不含 Greeks）。

| Spot | PDE Price | MC Price | MC SE | Diff (PDE - MC) | Delta | Gamma | Theta/yr | Vega |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.75 | `7.5163e-01` | `7.5163e-01` | `5.41e-05` | `+2.28e-06` | `1.0428e+00` | `8.8970e-01` | `-5.1432e-03` | `6.7583e-02` |
| 0.80 | `8.0510e-01` | `8.0507e-01` | `7.74e-05` | `+2.47e-05` | `1.0993e+00` | `1.2741e+00` | `-9.1200e-03` | `1.2482e-01` |
| **0.85** | `8.6661e-01` | `8.6680e-01` | `1.20e-04` | `-1.90e-04` | `1.9118e+00` | `5.4458e+01` | `-3.5523e-01` | `3.0788e-02` |
| 0.90 | `9.6306e-01` | `9.6285e-01` | `1.92e-04` | `+2.08e-04` | `1.6233e+00` | `-1.5757e+01` | `9.2913e-02` | `-1.0870e+00` |
| 0.95 | `1.0226e+00` | `1.0223e+00` | `3.12e-04` | `+2.56e-04` | `7.3174e-01` | `-1.8884e+01` | `1.5383e-01` | `-1.3993e+00` |
| 1.00 | `1.0367e+00` | `1.0366e+00` | `2.22e-04` | `+6.83e-05` | `-1.1177e-01` | `-1.2046e+01` | `1.3624e-01` | `-9.1964e-01` |
| **1.03** | `1.0295e+00` | `1.0300e+00` | `1.53e-04` | `-4.51e-04` | `-3.1157e-01` | `-1.1821e+00` | `5.1110e-02` | `-4.3586e-01` |
| 1.08 | `1.0172e+00` | `1.0172e+00` | `6.30e-05` | `-4.95e-05` | `-1.3550e-01` | `4.5418e+00` | `-9.8579e-03` | `-1.0881e-02` |

**对比要点**：

1. **精度高度一致**：所有点位（含敲入线 `0.85` 与敲出线 `1.03`）的 PDE 与 MC 价差在 $2.3 \times 10^{-6}$ 至 $4.5 \times 10^{-4}$ 之间，均落在约 $1\text{–}3$ 倍 MC 标准误范围内。
2. **全曲线批量估值优势**：MC 需要对每个标的价格独立重跑模拟，若需把标准误压缩到 $10^{-5}$ 量级，路径数需放大百倍（耗时呈平方增长）；PDE 一次求解即可覆盖全价格区间任意点位的实时查询与风险场景压力测试。
3. **障碍附近 Greeks 稳定性**：在敲入障碍 `0.85` 附近， $\Gamma$ 出现陡峭正峰（ $\approx 54.46$ ）并在 `0.90` 附近迅速反转为负 $\Gamma$（ $\approx -15.76$ ）。PDE 借助非均匀加密、单元平均与 Rannacher 启动可直接输出光滑、无噪声的 $\Delta/\Gamma/\Theta/\nu$；而 MC 若用有限差分估计此类二阶敏感度，既需多倍路径重算，又在障碍附近极易受统计噪声放大影响。

### 价格曲面与估值日 Greeks 可视化

开启曲面存储并导出 HDF5 后，可使用 [`julia/plot_surfaces.jl`](julia/plot_surfaces.jl) 绘制全价格区间与障碍局部区域的 3D 曲面及估值日 Greeks 切片：

![SnowBall 价格曲面](julia/figures/snowball/price_surface.svg)

![SnowBall 估值日 Greeks 切片](julia/figures/snowball/greeks_valuation.svg)

<details>
<summary>展开查看 SnowBall 全时空 Delta / Gamma / Theta / Vega 曲面</summary>

![SnowBall Delta 曲面](julia/figures/snowball/delta_surface.svg)

![SnowBall Gamma 曲面](julia/figures/snowball/gamma_surface.svg)

![SnowBall Theta 曲面](julia/figures/snowball/theta_surface.svg)

![SnowBall Vega 曲面](julia/figures/snowball/vega_surface.svg)

</details>

## 快速开始

### 依赖

* 支持 **C++23** 的编译器（GCC / Clang / MSVC）与 CMake ≥ 3.20
* 可选：**OpenMP**（加速 Monte Carlo 多线程模拟）、**HDF5**（导出全时空价格与 Greeks 曲面）、**LAPACKE / oneMKL**（运行三对角线性求解器性能基准）

### 构建与运行

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 运行雪球 PDE vs MC 示例（可选传入 .h5 路径导出全时空曲面）
./build/snowball_price
./build/snowball_price snowball.h5

# 运行单元测试
ctest --test-dir build --output-on-failure
```
