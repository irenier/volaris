# Volaris 产品数学定义与实现说明

> **范围与依据**
>
> 本文档依据 [`include/volaris/products/`](../include/volaris/products/) 下的产品条款与定价实现整理，逐项给出各产品的数学定义、现金流口径、边界不等号约定、参数约束以及 PDE 分解方式。
>
> * PDE 数值求解方法详见 [`README.md`](../README.md)、[`README_full.md`](README_full.md) 与 [`barrier_pde.hpp`](../include/volaris/engine/barrier_pde.hpp)；
> * Monte Carlo 路径模拟引擎详见 [`barrier_mc.hpp`](../include/volaris/engine/barrier_mc.hpp)。
> * 所有公式均以当前源码实现为准，不以市场同名产品的其他惯例替代源码口径。

## 0. 统一符号、时间与估值口径

### 0.1 标的、基本函数与贴现因子

* 标的价格过程：$\{S_t\}_{t \in [0, T]}$，估值时刻为 $T_0$，到期日为 $T = \texttt{time\_settle}$。
* 正部函数与示性函数：$(x)^+ = \max(x, 0)$，$\mathbf{1}_A$ 为事件 $A$ 的示性函数。
* 欧式看涨、看跌单位收益：
  $$
  C_K(S_T) = (S_T - K)^+, \qquad P_K(S_T) = (K - S_T)^+.
  $$
* 方向符号：$\varepsilon = +1$ 表示看涨（`is_call = true`），$\varepsilon = -1$ 表示看跌（`is_call = false`）。
* 无风险利率曲线 $r(t)$ 下的贴现因子：
  $$
  D(T_0, t) = \exp\!\left(-\int_{T_0}^{t} r(u)\,du\right).
  $$

### 0.2 时间零点、观察日集合与到期日自动观察

* **统一时间零点**：所有观察日、到期日 $T$ 与估值时刻 $T_0$ 均以**起息日 $t = 0$** 为零点、按年计。参数校验要求 $0 \le T_0 \le T$，且所有传入的观察日均位于 $[0, T]$ 内。
* **估值日裁剪与历史状态**：早于估值时刻 $T_0$ 的历史观察日自动剔除；估值日当天 $t = T_0$ 若存在观察日，会在估值时生效。含敲入机制的产品（`Airbag`、`SnowBall`、`Phoenix`）通过 `already_knocked_in` 传入 $T_0$ 观察前的历史敲入状态，且默认合约在 $T_0$ 观察前尚未敲出。
* **到期日自动观察**：对所有带观察事件的障碍类产品，**到期日 $T$ 会自动纳入所有适用事件的观察**（无论用户是否将 $T$ 显式放入观察日数组）。记传入的敲入、敲出、派息/交割观察日集合分别为 $\mathcal T_{\mathrm{KI}}, \mathcal T_{\mathrm{KO}}, \mathcal T_{\mathrm{pay}}$，则在估值期 $[T_0, T]$ 内实际生效的观察日集合为：
  $$
  \widetilde{\mathcal T}_{\bullet} = \bigl(\mathcal T_{\bullet} \cap [T_0, T]\bigr) \cup \{T\}.
  $$
  （其中 `normalize_schedule` 对 PDE 中间观察日执行排序、去重、剔除 $< T_0$ 日期并剥离 $T$，到期日由专门的到期分段统一处理；MC 引擎在 `on_maturity` 中显式触发到期观察。）
* **观察方式**：当前 [`include/volaris/products/`](../include/volaris/products/) 中所有障碍与结构化产品均采用**离散观察**。

### 0.3 价格单位与归一化口径

Volaris 将产品按价格单位分为两类：

* **按期初价 $S_0 = 1$ 归一化**：`SnowBall`、`Phoenix`。标的价格、障碍价、本金基数 `margin`、票息、空间网格及局部波动率函数 `volatility(t, S)` 均按 $S_0 = 1$ 归一化表示。
* **统一价格单位（不要求归一化）**：`Vanilla`、`VanillaPortfolio`、`SharkFin`、`Airbag`、`Accumulator`。标的价格、执行价、障碍价、返还/票息金额、空间网格及 `volatility(t, S)` 保持同一价格单位即可。

### 0.4 多期现金流估值与双引擎架构

若合约在多个时点 $\{t_i\} \subseteq [T_0, T]$ 产生现金流 $C_i$，其在估值时刻 $T_0$ 的公平价值按各自**实际支付日**贴现后取风险中性期望：

$$
V_{T_0} = \mathbb E^{\mathbb Q}\!\left[\sum_i D(T_0, t_i)\, C_i \;\middle|\; \mathcal F_{T_0}\right].
$$

每个产品均提供条款结构（[`terms.hpp`](../include/volaris/products/terms.hpp)）以及两套口径完全一致的定价类：

* **PDE 定价类**（继承自 [`BarrierProduct`](../include/volaris/products/barrier_product.hpp)）：将路径依赖产品拆分为 1 条或 2 条 [`BarrierPDE`](../include/volaris/engine/barrier_pde.hpp) 腿。多腿产品在各腿间共享空间加密中心（`extra_centers`）与关键时间节点（`extra_dates`），从而在相同网格上逐点叠加价格与全套希腊字母（$\Delta, \Gamma, \Theta, \nu$），并支持 `save_surfaces` 导出 HDF5 曲面。
* **Monte Carlo 定价类**（继承自 [`MonteCarloBase`](../include/volaris/engine/barrier_mc.hpp)，通过 C++23 deducing `this` 实现静态多态）：在对数空间采用左端点 Euler–Maruyama 步进、Simpson 积分贴现与对偶变量降方差，输出估值均值与标准误。

## 1. 欧式香草期权与香草组合

源码：[`vanilla.hpp`](../include/volaris/products/vanilla.hpp)、[`terms.hpp`](../include/volaris/products/terms.hpp)。

### 1.1 欧式香草期权（`Vanilla` / `VanillaMC`）

**条款参数**（`VanillaTerms`）：到期日 $T \ge 0$、执行价 $K > 0$、看涨/看跌标志 `is_call`（$\varepsilon \in \{+1, -1\}$）。PDE 要求空间网格满足 $S_{\min} < K < S_{\max}$。

到期收益为：

$$
\boxed{
\Phi_{\mathrm{Vanilla}}(S_T) = [\varepsilon(S_T - K)]^+ =
\begin{cases}
(S_T - K)^+, & \texttt{is\_call} = \texttt{true}, \\
(K - S_T)^+, & \texttt{is\_call} = \texttt{false}.
\end{cases}
}
$$

* **PDE 实现**：单腿 `BarrierPDE`，仅含到期日两段分段线性终值。
* **解析辅助函数**：[`vanilla.hpp`](../include/volaris/products/vanilla.hpp) 另提供常利率、零股息、常波动率下的 Black–Scholes 闭式解 `european_call_price(S, K, r, Sigma, T)` 与 `european_put_price(S, K, r, Sigma, T)`。

### 1.2 欧式香草期权组合（`VanillaPortfolio` / `VanillaPortfolioMC`）

**条款参数**（`VanillaPortfolioTerms`）：共同到期日 $T \ge 0$、标的资产头寸 $n_S = \texttt{underlying\_position}$、若干欧式香草期权腿 $\{(K_j, \varepsilon_j, n_j)\}_{j=1}^m$（`VanillaLeg`，要求 $K_j > 0$，持仓数量 $n_j$ 正为多头、负为空头）。PDE 要求所有腿的执行价均满足 $S_{\min} < K_j < S_{\max}$。

到期收益为各腿线性组合：

$$
\boxed{
\Phi_{\mathrm{Portfolio}}(S_T) = n_S S_T + \sum_{j=1}^{m} n_j \bigl[\varepsilon_j (S_T - K_j)\bigr]^+.
}
$$

**PDE 单次合并求解**：将全部腿按执行价升序排列，在 $S \le \min_j K_j$ 处初始化斜率 $a = n_S - \sum_{\varepsilon_j=-1} n_j$、截距 $b = \sum_{\varepsilon_j=-1} n_j K_j$；每跨过一个执行价 $k$（无论看涨或看跌腿），斜率增加 $n_j$、截距减少 $n_j k$。由此将任意多腿组合合并为**单条分段线性终值**，经**单腿 `BarrierPDE`** 一次求解完成。

#### 内置组合策略工厂

`VanillaPortfolioTerms` 提供 8 个遵循 PriceLib 口径的静态构造方法（$\varepsilon = +1$ 对应 `is_call = true`，$\varepsilon = -1$ 对应 `is_call = false`）：

| 工厂方法 | 参数约束 | 组合到期收益 $\Phi(S_T)$ | 口径说明 |
| :--- | :--- | :--- | :--- |
| `spread(T, K_low, K_high, is_call)` | $K_L < K_U$ | $\varepsilon(C_{K_L} - C_{K_U})$ | 两腿均为 Call，由 $\varepsilon$ 翻转方向 |
| `butterfly(T, K_low, K_mid, K_high, is_call)` | $K_L < K_M < K_U$ | $\varepsilon(C_{K_L} - 2 C_{K_M} + C_{K_U})$ | 三腿均为 Call |
| `strangle(T, K_low, K_high, is_call)` | $K_L < K_U$ | $\varepsilon(C_{K_L} + C_{K_U})$ | **PriceLib 口径**：两腿均为 Call（非 Put + Call） |
| `straddle(T, K, is_call)` | $K > 0$ | $\varepsilon(P_K + C_K)$ | 同执行价一 Put 一 Call |
| `condor(T, K1, K2, K3, K4, is_call)` | $K_1 < K_2 < K_3 < K_4$ | $\varepsilon(C_{K_1} - C_{K_2} - C_{K_3} + C_{K_4})$ | 四腿均为 Call |
| `discount_call(T, K, alpha[, K_low])` | $K_L, K > 0$ | $C_{K_L} - \alpha C_K$ | 省略 $K_L$ 时默认 $K_L = \alpha K$（需 $\alpha > 0$） |
| `collar(T, K_low, K_high, is_call)` | $K_L < K_U$ | $S_T + \varepsilon(C_{K_L} - C_{K_U})$ | 标的头寸固定为 $+1$ |
| `risk_reversal(T, K_low, K_high, is_call)` | $K_L < K_U$ | $\varepsilon(C_{K_U} - C_{K_L})$ | **PriceLib 口径**：两腿均为 Call |

## 2. 鲨鱼鳍期权（`SharkFin` / `SharkFinMC`）

源码：[`sharkfin.hpp`](../include/volaris/products/sharkfin.hpp)、[`terms.hpp`](../include/volaris/products/terms.hpp)。

### 2.1 条款参数与形态

`SharkFinTerms` 统一支持**单边向上**、**单边向下**与**双边敲出**三种鲨鱼鳍结构，价格与票息使用统一价格单位（不含额外本金项）：

| 参数 | 含义 | 约束条件 |
| :--- | :--- | :--- |
| `time_out` ($\mathcal T_{\mathrm{KO}}$) | 离散敲出观察日 | $\subseteq [0, T]$；到期日 $T$ 自动观察 |
| `B_lower`, `B_upper` ($B_L, B_U$) | 向下/向上敲出障碍 | 默认 $-\infty / +\infty$，至少一侧有限；有限时 $0 < B_L < B_U$ |
| `K_lower`, `K_upper` ($K_L, K_U$) | 看跌/看涨侧执行价 | 对应侧存在且参与率 $>0$ 时须满足 $B_L < K_L, K_U < B_U$；双侧均有参与率时 $K_L \le K_U$ |
| `p_L`, `p_U` | 向下/向上参与率 | 对应侧障碍有限时 $\ge 0$（默认 $1$）；取 $0$ 时该侧参与收益消失但敲出障碍仍有效 |
| `c_L`, `c_U` | 向下/向上**年化**敲出票息 | 有限实数；对应侧障碍无穷时忽略 |

PDE 要求所有有限障碍与生效执行价严格位于 $(S_{\min}, S_{\max})$ 内。

### 2.2 触发规则与现金流公式

在有效敲出观察日集合 $\widetilde{\mathcal T}_{\mathrm{KO}} = (\mathcal T_{\mathrm{KO}} \cap [T_0, T]) \cup \{T\}$ 上，定义首次触及下、上障碍的时点（未触及则取 $+\infty$）：

$$
\tau_L = \inf\{t \in \widetilde{\mathcal T}_{\mathrm{KO}} : S_t \le B_L\}, \qquad
\tau_U = \inf\{t \in \widetilde{\mathcal T}_{\mathrm{KO}} : S_t \ge B_U\},
$$

并记首次敲出时点 $\tau = \tau_L \wedge \tau_U$。

* **触发敲出（$\tau \le T$）**：在敲出观察日 $\tau$ **立即终止并按起息以来的存续时间支付年化票息**：
  $$
  \boxed{
  C_{\mathrm{KO}}(\tau) =
  \begin{cases}
  c_L \cdot \tau, & \tau = \tau_L \quad (S_\tau \le B_L), \\
  c_U \cdot \tau, & \tau = \tau_U \quad (S_\tau \ge B_U).
  \end{cases}
  }
  $$
* **全程未敲出（$\tau = +\infty$）**：在到期日 $T$ 支付未敲出收益：
  $$
  \boxed{
  \Phi_{\mathrm{SharkFin}}(S_T) =
  \mathbf{1}_{\{B_L > -\infty\}}\, p_L (K_L - S_T)^+
  + \mathbf{1}_{\{B_U < +\infty\}}\, p_U (S_T - K_U)^+.
  }
  $$

**估值公式**：

$$
V_{T_0} = \mathbb E^{\mathbb Q}\!\left[
  D(T_0, \tau_L)\, c_L \tau_L\,\mathbf{1}_{\{\tau_L < \tau_U\}}
  + D(T_0, \tau_U)\, c_U \tau_U\,\mathbf{1}_{\{\tau_U < \tau_L\}}
  + D(T_0, T)\, \Phi_{\mathrm{SharkFin}}(S_T)\,\mathbf{1}_{\{\tau = \infty\}}
  \;\middle|\; \mathcal F_{T_0}
\right].
$$

> **口径提示**：Volaris 的 `SharkFin` 是纯期权结构（无本金项），且敲出票息按 $c_L \tau$ 或 $c_U \tau$ 于**敲出当期**支付并贴现，而非固定金额到期支付。

### 2.3 PDE 建模

`SharkFin` 无路径记忆状态，直接由**单腿 `BarrierPDE`** 求解：

* 中间观察日 $t \in \mathcal T_{\mathrm{KO}} \cap [T_0, T)$：$S \le B_L$ 结算为 $c_L t$，$B_L < S < B_U$ 存续，$S \ge B_U$ 结算为 $c_U t$。
* 到期日 $T$：$S \le B_L$ 结算为 $c_L T$，$S \ge B_U$ 结算为 $c_U T$，区间 $(B_L, B_U)$ 内按 $K_L, K_U$ 拆分为分段线性终值 $p_L(K_L - S)^+ + p_U(S - K_U)^+$。

## 3. 安全气囊（`Airbag` / `AirbagMC`）

源码：[`airbag.hpp`](../include/volaris/products/airbag.hpp)、[`terms.hpp`](../include/volaris/products/terms.hpp)。

### 3.1 条款参数

`AirbagTerms` 采用统一价格单位（不要求归一化，且不含本金项，与 PriceLib `Airbag` 口径一致）：

| 参数 | 含义 | 约束条件 |
| :--- | :--- | :--- |
| `time_in` ($\mathcal T_{\mathrm{KI}}$) | 离散敲入观察日 | $\subseteq [0, T]$；到期日 $T$ 自动观察敲入 |
| `K`, `B_in` ($K, B_{\mathrm{in}}$) | 执行价、向下敲入障碍 | $0 < B_{\mathrm{in}} < K < +\infty$（PDE 要求 $S_{\min} < B_{\mathrm{in}} < K < S_{\max}$） |
| `p_call` | 未敲入时的上涨参与率 | 有限实数（默认 $1$） |
| `p_reset` | 敲入后重置的上涨参与率 | 有限实数（默认 $1$） |
| `p_in` | 敲入后的下跌参与率 | 有限实数（默认 $1$） |
| `already_knocked_in` | 估值日观察前的历史敲入状态 | 布尔值（默认 `false`） |

### 3.2 敲入事件与到期收益公式

定义敲入示性变量（$\widetilde{\mathcal T}_{\mathrm{KI}} = (\mathcal T_{\mathrm{KI}} \cap [T_0, T]) \cup \{T\}$）：

$$
I_{\mathrm{KI}} =
\begin{cases}
1, & \texttt{already\_knocked\_in} = \texttt{true} \ \text{或}\ \exists\, t \in \widetilde{\mathcal T}_{\mathrm{KI}}\ \text{使}\ S_t \le B_{\mathrm{in}}, \\
0, & \text{否则}.
\end{cases}
$$

所有现金流均在到期日 $T$ 一次性结算：

$$
\boxed{
\Phi_{\mathrm{Airbag}}(S_T) =
(1 - I_{\mathrm{KI}})\, p_{\mathrm{call}}(S_T - K)^+
+ I_{\mathrm{KI}} \Bigl[p_{\mathrm{reset}}(S_T - K)^+ - p_{\mathrm{in}}(K - S_T)^+\Bigr].
}
$$

估值公式为 $V_{T_0} = D(T_0, T)\,\mathbb E^{\mathbb Q}\bigl[\Phi_{\mathrm{Airbag}}(S_T) \mid \mathcal F_{T_0}\bigr]$。

### 3.3 PDE 双腿分解

`Airbag` 利用线性叠加原理拆分为 $V = V_{\mathrm{KI}} + (V_{\mathrm{NoKI}} - V_{\mathrm{KI}})$ 两条 `BarrierPDE` 腿（当 `already_knocked_in = true` 时，补偿腿恒为 $0$，仅求解第一腿）：

1. **第一腿（已敲入状态 $V_0$，纯欧式组合，无中间障碍）**：
   $$
   V_0(T, S) =
   \begin{cases}
   p_{\mathrm{in}}(S - K), & S \le K, \\
   p_{\mathrm{reset}}(S - K), & S > K.
   \end{cases}
   $$
2. **第二腿（未敲入补偿 $V_1 = V_{\mathrm{NoKI}} - V_{\mathrm{KI}}$）**：
   * 中间敲入观察日 $t \in \mathcal T_{\mathrm{KI}} \cap [T_0, T)$：$S \le B_{\mathrm{in}}$ 归零结算，$S > B_{\mathrm{in}}$ 存续；
   * 到期日 $T$：
     $$
     V_1(T, S) =
     \begin{cases}
     0, & S \le B_{\mathrm{in}}, \\
     p_{\mathrm{in}}(K - S), & B_{\mathrm{in}} < S \le K, \\
     (p_{\mathrm{call}} - p_{\mathrm{reset}})(S - K), & S > K.
     \end{cases}
     $$

两条腿共享加密中心 $\{B_{\mathrm{in}}, K\}$ 并将全部敲入日加入公共关键日期 `extra_dates`，确保空间与时间网格完全一致以便逐点叠加。

## 4. 经典雪球（`SnowBall` / `SnowBallMC`）

源码：[`snowball.hpp`](../include/volaris/products/snowball.hpp)、[`terms.hpp`](../include/volaris/products/terms.hpp)。

### 4.1 条款参数与归一化口径

`SnowBallTerms` 的价格、障碍与支付均按**初始标的价格 $S_0 = 1$ 归一化**：

| 参数 | 含义 | 约束条件 |
| :--- | :--- | :--- |
| `time_in`, `time_out` ($\mathcal T_{\mathrm{KI}}, \mathcal T_{\mathrm{KO}}$) | 敲入/敲出观察日 | $\subseteq [0, T]$；到期日 $T$ 自动观察敲入和敲出 |
| `B_in`, `B_out` ($B_{\mathrm{in}}, B_{\mathrm{out}}$) | 敲入价、敲出价 | $0 < B_{\mathrm{in}} < 1 < B_{\mathrm{out}} < +\infty$（PDE 要求 $S_{\min} < B_{\mathrm{in}} < 1 < B_{\mathrm{out}} < S_{\max}$） |
| `p_in` | 敲入后的下跌参与率 | 有限实数（默认 $1$） |
| `c_out`, `c_div` | **年化**敲出票息、**年化**红利票息 | 有限实数 |
| `margin` ($M$) | 敲出或到期兑付的本金基数 | 有限实数（默认 $1$） |
| `already_knocked_in` | 估值日观察前的历史敲入状态 | 布尔值（默认 `false`），假设合约尚未敲出 |

### 4.2 敲出、敲入事件与现金流公式

在有效观察日集合 $\widetilde{\mathcal T}_{\mathrm{KO}} = (\mathcal T_{\mathrm{KO}} \cap [T_0, T]) \cup \{T\}$ 与 $\widetilde{\mathcal T}_{\mathrm{KI}} = (\mathcal T_{\mathrm{KI}} \cap [T_0, T]) \cup \{T\}$ 上，定义首次敲出时点（未敲出取 $+\infty$）：

$$
\tau_{\mathrm{KO}} = \inf\{t \in \widetilde{\mathcal T}_{\mathrm{KO}} : S_t \ge B_{\mathrm{out}}\},
$$

以及截至终止（不含敲出之后的日期）的敲入事件：

$$
I_{\mathrm{KI}} =
\begin{cases}
1, & \texttt{already\_knocked\_in} = \texttt{true} \ \text{或}\ \exists\, t \in \widetilde{\mathcal T}_{\mathrm{KI}},\; t \le \tau_{\mathrm{KO}} \ \text{使}\ S_t \le B_{\mathrm{in}}, \\
0, & \text{否则}.
\end{cases}
$$

因 $B_{\mathrm{in}} < 1 < B_{\mathrm{out}}$，同一观察日（含到期日 $T$）上敲出与敲入互斥。票息均自起息日 $t = 0$ 起按年计息，兑付在**实际终止时点**发生：

* **触发敲出（$\tau_{\mathrm{KO}} \le T$，含到期日满足 $S_T \ge B_{\mathrm{out}}$）**：于时刻 $\tau_{\mathrm{KO}}$ 支付
  $$
  \boxed{C_{\mathrm{KO}}(\tau_{\mathrm{KO}}) = M + c_{\mathrm{out}} \cdot \tau_{\mathrm{KO}}.}
  $$
* **未敲出持有到期（$\tau_{\mathrm{KO}} = +\infty$，即 $S_T < B_{\mathrm{out}}$）**：于到期日 $T$ 支付
  $$
  \boxed{
  \Phi_{\mathrm{SnowBall}, T}(S_T) =
  \begin{cases}
  M - p_{\mathrm{in}}(1 - S_T)^+, & I_{\mathrm{KI}} = 1 \quad (\text{曾敲入}), \\
  M + c_{\mathrm{div}} \cdot T,   & I_{\mathrm{KI}} = 0 \quad (\text{未敲入}).
  \end{cases}
  }
  $$

**估值公式**：

$$
V_{T_0} = \mathbb E^{\mathbb Q}\!\left[
  D(T_0, \tau_{\mathrm{KO}})(M + c_{\mathrm{out}}\tau_{\mathrm{KO}})\,\mathbf{1}_{\{\tau_{\mathrm{KO}} \le T\}}
  + D(T_0, T)\,\Phi_{\mathrm{SnowBall}, T}(S_T)\,\mathbf{1}_{\{\tau_{\mathrm{KO}} = \infty\}}
  \;\middle|\; \mathcal F_{T_0}
\right].
$$

### 4.3 PDE 双腿分解

`SnowBall` 分解为两条 `BarrierPDE` 腿（`already_knocked_in = true` 时仅求解第一腿）：

1. **第一腿（已敲入状态 $V_0$：本金、敲入损失与敲出票息）**：
   * 中间敲出日 $t \in \mathcal T_{\mathrm{KO}} \cap [T_0, T)$：$S < B_{\mathrm{out}}$ 存续，$S \ge B_{\mathrm{out}}$ 结算为 $M + c_{\mathrm{out}} t$；
   * 到期日 $T$：
     $$
     V_0(T, S) =
     \begin{cases}
     M - p_{\mathrm{in}}(1 - S), & S \le 1, \\
     M,                          & 1 < S < B_{\mathrm{out}}, \\
     M + c_{\mathrm{out}} T,     & S \ge B_{\mathrm{out}}.
     \end{cases}
     $$
2. **第二腿（未敲入补偿 $V_1 = V_{\mathrm{NoKI}} - V_{\mathrm{KI}}$）**：
   * 中间观察日 $t \in (\mathcal T_{\mathrm{KI}} \cup \mathcal T_{\mathrm{KO}}) \cap [T_0, T)$：若 $t \in \mathcal T_{\mathrm{KI}}$ 则 $S \le B_{\mathrm{in}}$ 归零，若 $t \in \mathcal T_{\mathrm{KO}}$ 则 $S \ge B_{\mathrm{out}}$ 归零，其余存续；
   * 到期日 $T$：
     $$
     V_1(T, S) =
     \begin{cases}
     0,                                   & S \le B_{\mathrm{in}}, \\
     c_{\mathrm{div}} T + p_{\mathrm{in}}(1 - S), & B_{\mathrm{in}} < S \le 1, \\
     c_{\mathrm{div}} T,                  & 1 < S < B_{\mathrm{out}}, \\
     0,                                   & S \ge B_{\mathrm{out}}.
     \end{cases}
     $$

两条腿共享加密中心 $\{B_{\mathrm{in}}, 1, B_{\mathrm{out}}\}$，第一腿将敲入观察日纳入 `extra_dates` 以保持时间网格一致。

## 5. 经典凤凰（`Phoenix` / `PhoenixMC`）

源码：[`phoenix.hpp`](../include/volaris/products/phoenix.hpp)、[`terms.hpp`](../include/volaris/products/terms.hpp)。

### 5.1 条款参数与配置能力

`PhoenixTerms` 按**初始标的价格 $S_0 = 1$ 归一化**，采用**非记忆逐期派息**：

| 参数 | 含义 | 约束条件 |
| :--- | :--- | :--- |
| `time_in`, `time_out`, `time_yield` | 敲入/敲出/派息观察日 | 均 $\subseteq [0, T]$；到期日 $T$ 自动观察三类事件 |
| `B_in`, `B_out` ($B_{\mathrm{in}}, B_{\mathrm{out}}$) | 敲入价、敲出价 | $0 < B_{\mathrm{in}} < 1 \le B_{\mathrm{out}} < +\infty$ |
| `B_yield` ($B_{\mathrm{yield}}$) | 派息障碍 | $0 \le B_{\mathrm{yield}} < 1$；取 $0$ 表示无条件必派息；与 $B_{\mathrm{in}}$ 无强制大小关系 |
| `p_in` | 敲入后的下跌参与率 | 有限实数（默认 $1$） |
| `c` | **每期固定派息比例（非年化）** | 有限实数 |
| `margin` ($M$) | 本金基数 | 有限实数（默认 $1$） |
| `already_knocked_in` | 估值日观察前的历史敲入状态 | 布尔值（默认 `false`），假设尚未敲出 |

PDE 要求 $S_{\min} < B_{\mathrm{in}} < 1 \le B_{\mathrm{out}} < S_{\max}$，且 $B_{\mathrm{yield}} > 0$ 时满足 $S_{\min} < B_{\mathrm{yield}}$。

* **锁定期配置**：若前期只观察派息、不观察敲出，只需将对应日期放入 `time_yield` 而不放入 `time_out`。
* **与 FCN / DCN 的关系**：将 `time_in` 置空（仅到期日观察敲入）并令 $B_{\mathrm{yield}} = 0$（固定必派息）或 $B_{\mathrm{yield}} > 0$（条件派息），即可表达标准平值敲入损失（$K_U = 1, K_L = 0$）的 FCN / DCN 结构（注意 PriceLib 的 FCN/DCN 默认 $K_U = B_{\mathrm{in}}$，与此处 $K_U = 1$ 不同）。

### 5.2 敲出、敲入与逐期派息公式

定义首次敲出时点 $\tau_{\mathrm{KO}} = \inf\{t \in \widetilde{\mathcal T}_{\mathrm{KO}} : S_t \ge B_{\mathrm{out}}\}$ 与敲入事件 $I_{\mathrm{KI}}$（定义同第 4.2 节，敲入条件为 $S_t \le B_{\mathrm{in}}$）。

* **逐期派息现金流**：对每个有效派息日 $u \in \widetilde{\mathcal T}_{\mathrm{pay}} = (\mathcal T_{\mathrm{pay}} \cap [T_0, T]) \cup \{T\}$，若合约尚未在 $u$ 之前敲出，则在时刻 $u$ 支付：
  $$
  \boxed{
  C_{\mathrm{pay}}(u) = c\,\mathbf{1}_{\{S_u \ge B_{\mathrm{yield}}\}}\,\mathbf{1}_{\{u \le \tau_{\mathrm{KO}}\}}.
  }
  $$
  > **与 PriceLib 的不等号差异**：Volaris 中凤凰派息判断为闭区间 **$S_u \ge B_{\mathrm{yield}}$**（而非 PriceLib 的严格大于 $>$）。当 $B_{\mathrm{yield}} = 0$ 且标的为非负价格时，每期均满足派息条件。
  >
  > 若某日同时属于敲出日与派息日（含到期日 $T$），由于 $B_{\mathrm{yield}} < 1 \le B_{\mathrm{out}}$，触发敲出（$S_u \ge B_{\mathrm{out}}$）时必同时满足派息条件，当期合计兑付 $M + c$ 后合约终止；若该日仅属于敲出日而不属于派息日，敲出仅兑付 $M$。

* **本金兑付**：于终止时点 $t_{\mathrm{red}} = \tau_{\mathrm{KO}} \wedge T$ 支付：
  $$
  \boxed{
  P_{\mathrm{red}} =
  \begin{cases}
  M, & \tau_{\mathrm{KO}} \le T \quad (\text{敲出}), \\
  M - I_{\mathrm{KI}}\, p_{\mathrm{in}}(1 - S_T)^+, & \tau_{\mathrm{KO}} = +\infty \quad (\text{未敲出到期}).
  \end{cases}
  }
  $$
  因 $B_{\mathrm{out}} \ge 1$，当到期日触发敲出（$S_T \ge B_{\mathrm{out}}$）时必有 $(1 - S_T)^+ = 0$，两分支在 $S_T \ge B_{\mathrm{out}}$ 上自然一致。

**估值公式**：

$$
V_{T_0} = \mathbb E^{\mathbb Q}\!\left[
  \sum_{u \in \widetilde{\mathcal T}_{\mathrm{pay}}} D(T_0, u)\, C_{\mathrm{pay}}(u)
  + D(T_0, \tau_{\mathrm{KO}} \wedge T)\, P_{\mathrm{red}}
  \;\middle|\; \mathcal F_{T_0}
\right].
$$

### 5.3 PDE 双腿分解

由于每期派息仅取决于标的价格是否达到 $B_{\mathrm{yield}}$，与历史敲入状态完全无关，因而在差值腿 $V_{\mathrm{NoKI}} - V_{\mathrm{KI}}$ 中**派息现金流完全抵消**：

1. **第一腿（已敲入状态 $V_0$：本金、敲入损失、每期派息与敲出）**：
   * 中间观察日 $t \in (\mathcal T_{\mathrm{KO}} \cup \mathcal T_{\mathrm{pay}}) \cap [T_0, T)$：
     * 敲出与派息重合日：$S < B_{\mathrm{yield}}$ 存续；$B_{\mathrm{yield}} \le S < B_{\mathrm{out}}$ 存续并叠加现金流 $c$；$S \ge B_{\mathrm{out}}$ 结算为 $M + c$；
     * 仅派息日（如锁定期）：$S < B_{\mathrm{yield}}$ 存续；$S \ge B_{\mathrm{yield}}$ 存续并叠加现金流 $c$；
     * 仅敲出日：$S < B_{\mathrm{out}}$ 存续；$S \ge B_{\mathrm{out}}$ 结算为 $M$。
   * 到期日 $T$：$V_0(T, S) = M - p_{\mathrm{in}}(1 - S)^+ + c\,\mathbf{1}_{\{S \ge B_{\mathrm{yield}}\}}$。
2. **第二腿（未敲入补偿 $V_1 = V_{\mathrm{NoKI}} - V_{\mathrm{KI}}$，`already_knocked_in = true` 时省略）**：
   * 中间观察日 $t \in (\mathcal T_{\mathrm{KI}} \cup \mathcal T_{\mathrm{KO}}) \cap [T_0, T)$：触及 $S \le B_{\mathrm{in}}$（敲入日）或 $S \ge B_{\mathrm{out}}$（敲出日）归零，其余存续；
   * 到期日 $T$：
     $$
     V_1(T, S) =
     \begin{cases}
     0,                 & S \le B_{\mathrm{in}}, \\
     p_{\mathrm{in}}(1 - S), & B_{\mathrm{in}} < S \le 1, \\
     0,                 & S > 1.
     \end{cases}
     $$

两条腿共享加密中心 $\{B_{\mathrm{in}}, 1, B_{\mathrm{out}}\}$（若 $B_{\mathrm{yield}} > 0$ 则一并加入 $B_{\mathrm{yield}}$），且第一腿并入 `in_dates`、第二腿并入 `yield_dates` 以保持时间网格完全对齐。

## 6. 逐期结算型累计期权（`Accumulator` / `AccumulatorMC`）

源码：[`accumulator.hpp`](../include/volaris/products/accumulator.hpp)、[`terms.hpp`](../include/volaris/products/terms.hpp)。

### 6.1 条款参数

`AccumulatorTerms` 实现**逐期结算型**累计期权，涵盖累购（AQ）与累沽（DQ），采用统一价格单位（不要求归一化）：

| 参数 | 含义 | 约束条件 |
| :--- | :--- | :--- |
| `time_out`, `time_yield` ($\mathcal T_{\mathrm{KO}}, \mathcal T_{\mathrm{pay}}$) | 敲出观察日、交割观察日 | $\subseteq [0, T]$；到期日 $T$ 自动观察敲出与交割 |
| `is_call` | 方向标志 | `true`：累购 AQ（向上敲出）；`false`：累沽 DQ（向下敲出） |
| `K`, `B_out` ($K, B_{\mathrm{out}}$) | 执行价、敲出障碍 | 累购要求 $0 < K < B_{\mathrm{out}}$；累沽要求 $0 < B_{\mathrm{out}} < K$ |
| `G` | 亏损侧杠杆倍数 | $G \ge 0$（默认 $2$；盈利侧交割份数固定为 $1$） |
| `overlap_settle` | 重合日敲出时是否仍交割 | 布尔值（默认 `true`） |

PDE 要求网格满足 $S_{\min} < K < B_{\mathrm{out}} < S_{\max}$（累购）或 $S_{\min} < B_{\mathrm{out}} < K < S_{\max}$（累沽）。锁定期/保证期（只交割不观察敲出）只需将对应日期放入 `time_yield` 而不放入 `time_out`。

### 6.2 交割现金流与敲出顺序约定

定义首次敲出时点 $\tau_{\mathrm{KO}}$（未敲出取 $+\infty$）：

$$
\tau_{\mathrm{KO}} =
\begin{cases}
\inf\{t \in \widetilde{\mathcal T}_{\mathrm{KO}} : S_t \ge B_{\mathrm{out}}\}, & \text{累购 AQ（}\texttt{is\_call} = \texttt{true}\text{）}, \\
\inf\{t \in \widetilde{\mathcal T}_{\mathrm{KO}} : S_t \le B_{\mathrm{out}}\}, & \text{累沽 DQ（}\texttt{is\_call} = \texttt{false}\text{）}.
\end{cases}
$$

在每个有效交割日，单期按执行价 $K$ 交割的盯市现金流 $\pi(S)$ 为：

* **累购（AQ）**（$S \ge K$ 交割 $1$ 份，$S < K$ 交割 $G$ 份）：
  $$
  \boxed{
  \pi_{\mathrm{AQ}}(S) = (S - K)^+ - G(K - S)^+ =
  \begin{cases}
  G(S - K), & S < K, \\
  S - K,    & S \ge K.
  \end{cases}
  }
  $$
* **累沽（DQ）**（$S \le K$ 交割 $1$ 份，$S > K$ 交割 $G$ 份）：
  $$
  \boxed{
  \pi_{\mathrm{DQ}}(S) = (K - S)^+ - G(S - K)^+ =
  \begin{cases}
  K - S,    & S \le K, \\
  G(K - S), & S > K.
  \end{cases}
  }
  $$

**重合日（含到期日 $T$）交割顺序**：

* `overlap_settle = true`：敲出与交割重合日触发敲出时，**当日仍完成交割**，之后合约终止（交割条件为 $t_i \le \tau_{\mathrm{KO}}$）；
* `overlap_settle = false`：敲出优先于交割，**敲出当日不交割**，直接以 $0$ 终止（交割条件为 $t_i < \tau_{\mathrm{KO}}$）。
* 仅敲出观察日（$t \in \mathcal T_{\mathrm{KO}} \setminus \mathcal T_{\mathrm{pay}}$）：触发敲出即以 $0$ 终止，不产生当期交割现金流。

**估值公式**：

$$
\boxed{
V_{T_0} = \mathbb E^{\mathbb Q}\!\left[
  \sum_{t_i \in \widetilde{\mathcal T}_{\mathrm{pay}}}
  D(T_0, t_i)\,\mathbf{1}_{\{t_i \prec \tau_{\mathrm{KO}}\}}\,\pi(S_{t_i})
  \;\middle|\; \mathcal F_{T_0}
\right],
\qquad
\prec\;=
\begin{cases}
\le, & \texttt{overlap\_settle} = \texttt{true}, \\
<,   & \texttt{overlap\_settle} = \texttt{false}.
\end{cases}
}
$$

### 6.3 与累计数量统一结算型的区别及 PDE 建模

> **重要区别**：与 PriceLib 中“先累计交割数量 $Q$、再于敲出或到期日按统一结算价 $Q(S_\tau - K)$ 结算”的口径不同，Volaris 的 `Accumulator` 为**逐期结算型**——每个交割日独立结算并折现当期盯市损益 $\pi(S_{t_i})$。

由于不存在历史累计数量这一路径状态变量，该结构具有完全的马尔可夫性，可直接通过**单腿 `BarrierPDE`** 求解：

* 仅交割日：全部价格区间 `continues = true`，分别叠加线性现金流 $\pi(S)$；
* 仅敲出日：未敲出区间 `continues = true`，敲出区间结算为 $0$；
* 敲出与交割重合日：未敲出区间 `continues = true` 并叠加 $\pi(S)$，敲出区间按 `overlap_settle` 结算为 $\pi(S)$（`true`）或 $0$（`false`）；
* 到期日 $T$：所有分段终止，按 `overlap_settle` 决定敲出区间结算为 $\pi(S)$ 还是 $0$。

## 7. 产品总表与实现边界

### 7.1 产品清单与口径总览

| 产品 | 条款 / PDE / MC 类 | 价格单位 | PDE 腿数 | 票息 / 现金流口径 | 关键不等号约定 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| 欧式香草 | `VanillaTerms` / `Vanilla` / `VanillaMC` | 统一单位 | 1 | 到期一次性支付 | 看涨 $(S_T-K)^+$，看跌 $(K-S_T)^+$ |
| 香草组合 | `VanillaPortfolioTerms` / `VanillaPortfolio` / `VanillaPortfolioMC` | 统一单位 | 1 | 到期一次性支付（多腿合并） | 同上；内置策略按 PriceLib 口径 |
| 鲨鱼鳍 | `SharkFinTerms` / `SharkFin` / `SharkFinMC` | 统一单位（无本金） | 1 | 敲出**当期**付年化 $c_L \tau$ 或 $c_U \tau$ | 下敲出 $S \le B_L$，上敲出 $S \ge B_U$ |
| 安全气囊 | `AirbagTerms` / `Airbag` / `AirbagMC` | 统一单位（无本金） | 2（已敲入时 1） | 到期一次性支付 | 敲入 $S \le B_{\mathrm{in}}$ |
| 经典雪球 | `SnowBallTerms` / `SnowBall` / `SnowBallMC` | $S_0 = 1$ 归一化 | 2（已敲入时 1） | 敲出**当期**付 $M + c_{\mathrm{out}}\tau$（年化）；到期红利 $c_{\mathrm{div}}T$（年化） | 敲入 $S \le B_{\mathrm{in}}$，敲出 $S \ge B_{\mathrm{out}}$ |
| 经典凤凰 | `PhoenixTerms` / `Phoenix` / `PhoenixMC` | $S_0 = 1$ 归一化 | 2（已敲入时 1） | 每期**当期**付固定票息 $c$（**非年化**、非记忆）；终止付本金 | 敲入 $S \le B_{\mathrm{in}}$，敲出 $S \ge B_{\mathrm{out}}$，派息 $S \ge B_{\mathrm{yield}}$ |
| 累购 / 累沽 | `AccumulatorTerms` / `Accumulator` / `AccumulatorMC` | 统一单位 | 1 | 每期交割日**当期**结算 $\pi(S_{t_i})$ | AQ：敲出 $S \ge B_{\mathrm{out}}$，加倍 $S < K$；DQ：敲出 $S \le B_{\mathrm{out}}$，加倍 $S > K$ |

### 7.2 使用时须注意的实现边界

1. **严格区分归一化与非归一化产品**：`SnowBall` 与 `Phoenix` 强制按 $S_0 = 1$ 归一化（校验条件包含 $B_{\mathrm{in}} < 1 < B_{\mathrm{out}}$ 或 $B_{\mathrm{in}} < 1 \le B_{\mathrm{out}}$）；其余产品不要求归一化，但网格、条款参数与局部波动率模型必须使用一致的价格单位。
2. **到期日自动观察**：所有障碍产品的到期日 $T$ 均自动触发其对应的敲入、敲出、派息或交割观察，无需也不应依赖用户手动补齐 $T$；若合同条款要求到期日不观察某类事件，当前产品类不能直接套用。
3. **票息单位不可混用**：`SharkFin` 的 `c_L`/`c_U` 与 `SnowBall` 的 `c_out`/`c_div` 均为**年化**比例（计息期自起息日 $t = 0$ 算起）；`Phoenix` 的 `c` 为**每期固定比例（非年化）**。
4. **无本金项的产品**：`SharkFin` 与 `Airbag` 均为纯期权收益结构，不包含额外本金项；`SnowBall` 与 `Phoenix` 包含可配置本金基数 `margin`（默认 $1$）。
5. **与 PriceLib 的三处显式口径差异**：
   * `Phoenix` 派息条件为 $S \ge B_{\mathrm{yield}}$（非严格大于 $>$），且敲入损失起算价固定为 $1$；
   * `SharkFin` 敲出支付为按存续时间计息的 $c_L \tau$ / $c_U \tau$（敲出当期支付），而非固定绝对金额；
   * `Accumulator` 为逐期盯市结算型，而非累计数量后到期/敲出统一结算型。
6. **存续期中途估值的历史前提**：设置 $T_0 > 0$ 时，`SnowBall`、`Phoenix`、`Airbag` 通过 `already_knocked_in` 传递历史敲入状态，且默认合约在 $T_0$ 观察前尚未敲出；已提前敲出或历史已结算的现金流不在 $V_{T_0}$ 中重复计入。
