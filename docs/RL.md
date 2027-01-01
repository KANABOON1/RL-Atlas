# Reinforcement Learning

> **基础建模** (用 MDP 描述序列决策) $\to$ **模仿学习** (从专家示范学习策略) $\to$ **价值方法** (用 $Q$ 选择动作) $\to$ **策略梯度** (用回报调整动作概率) $\to$ **Actor-Critic** (用价值估计指导策略更新) $\to$ **高级策略梯度** (用旧数据安全更新策略) $\to$ **LLM RL** (用组内对比与参考 KL 优化语言模型)。

---

## 1. RL Basics

强化学习研究**序列决策**。与单步预测不同，智能体的动作既决定即时奖励，也会改变未来访问的状态分布；因此评价策略必须着眼于整条轨迹的长期**期望回报**。

### 1.1 Supervised Learning vs. Reinforcement Learning

监督学习（SL）在模仿已有标签，上限往往受限于数据质量；强化学习直接优化回报，有机会通过试错发现超越示范的策略。

若把两者的目标都写成数学期望，核心差异落在一个位置上——**参数 $\theta$ 作用在哪里**。把期望看作加权平均：SL（含 SFT）在固定数据分布下调节每条样本的**损失值**；RL 则在固定奖励规则下调节每条轨迹的**采样权重**。

| 维度 | 监督学习（SL） | 强化学习（RL） |
| --- | --- | --- |
| 目标 | 最小化期望预测损失 | 最大化期望回报 |
| 公式 | $\min_\theta \mathbb E_{(x,y)\sim\mathcal D}[\mathcal L(f_\theta(x),y)]$ | $\max_\theta \mathbb E_{\tau\sim p_\theta}[\mathcal R(\tau)]$ |
| 固定项 | 训练数据分布 $\mathcal D$ | 轨迹回报规则 $\mathcal R(\tau)$ |
| 随 $\theta$ 变化 | 预测 $f_\theta(x)$ 及其损失 | 策略 $\pi_\theta$ 诱导的轨迹分布 $p_\theta$ |

#### The Bitter Lesson

将“人类如何思考”的假设直接写成规则，短期往往见效快，长期却容易遇上天花板。随着算力增长，胜出的通常是**能把算力直接转化为性能提升的通用方法**，核心只有两类：

- **学习（Learning）**：在训练时投入算力，从经验中提炼可复用的策略或价值函数；
- **搜索（Search）**：在决策时投入算力，为当前问题前瞻择优，如 Best-of-N 和蒙特卡洛树搜索（MCTS）。

强化学习之所以能随算力扩展，正是因为它天然结合了“学习”与“搜索”。

### 1.2 Markov Decision Process

**马尔可夫决策过程（MDP）**用六元组 $(\mathcal S, \mathcal A, p_0, P, r, \gamma)$ 刻画交互：状态空间 $\mathcal S$、动作空间 $\mathcal A$、初始分布 $p_0$、转移模型 $P$、奖励函数 $r$ 与折扣因子 $\gamma$。

从 $s_0 \sim p_0$ 出发，智能体与环境循环交互：智能体按策略采样 $a_t \sim \pi_\theta(\cdot\mid s_t)$；环境返回奖励 $r_t$（条件期望记为 $r(s,a)=\mathbb E[r_t\mid s_t=s,a_t=a]$）并转移到 $s_{t+1} \sim P(\cdot\mid s_t,a_t)$。

MDP 的核心是**马尔可夫性**——当前状态已充分概括全部相关历史，给定 $(s_t, a_t)$ 后，过去不再提供额外预测信息：

$$
P(s_{t+1}\mid s_{0:t},a_{0:t}) = P(s_{t+1}\mid s_t,a_t).
$$

#### 部分可观测环境（POMDP）与状态重构

现实任务往往只能拿到带噪声或不完整的局部观测 $o_t \in \mathcal O$，这就是 **POMDP**（额外引入观测空间 $\mathcal O$ 与观测模型 $Z$）。底层状态仍按 $P$ 演化（横向），智能体只看到由 $Z$ 生成的观测（纵向）：

$$
\begin{array}{ccccccccc}
\cdots & \longrightarrow & s_{t-1} &
\xrightarrow{\quad a_{t-1}\quad} & s_t &
\xrightarrow{\quad a_t\quad} & s_{t+1} & \longrightarrow & \cdots \\
&& \downarrow && \downarrow && \downarrow \\
&& o_{t-1} && o_t && o_{t+1}
\end{array}
$$

此时智能体只能依据历史 $h_t = (o_0, a_0, r_0, \ldots, o_t)$ 决策：

$$
o_t \sim Z(\cdot\mid s_t), \qquad
a_t \sim \pi_\theta(\cdot\mid h_t), \qquad
s_{t+1} \sim P(\cdot\mid s_t,a_t).
$$

**真实状态满足马尔可夫性，观测却未必**：$p(o_{t+1}\mid o_{0:t},a_{0:t}) \neq p(o_{t+1}\mid o_t,a_t)$。

> **示例｜同一位置，两种方向**
>
> 小车真实状态为 $s_t=(x_t,v_t)$，相机每秒只记录位置 $o_t=x_t$。历史 $-1\to 0$ 与 $1\to 0$ 的当前观测均为 $0$，但匀速行驶时下一秒位置分别是 $1$ 和 $-1$。

因此需要从历史 $h_t$ 重构状态表示。理论上只有**精确信念状态** $b_t$ 严格恢复马尔可夫性，实践则常在完备性与开销之间折中：

| 状态表示 | 策略依据 | 小车示例 |
| --- | --- | --- |
| 历史窗口 | 最近几步的观测与动作 | 用相邻两帧位置差估计速度 |
| 信念状态 | 真实状态的后验 $b_t=p(s_t\mid h_t)$ | 推断小车向左行驶的概率 |
| 网络隐状态 | 序列模型学出的表示 $z_t$ | 用循环网络跟踪运动方向 |

### 1.3 Objective & State Distribution

回到完全可观测 MDP，记 $\pi=\pi_\theta$，简写 $r_t=r(s_t,a_t)$。长度为 $H$ 的轨迹 $\tau=(s_0,a_0,\ldots,s_H)$ 的分布由初始分布、策略和环境共同决定：

$$
p_\theta(\tau) = p_0(s_0)\prod_{t=0}^{H-1}\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t).
$$

> **核心直觉**：在 RL 中，策略会通过状态转移塑造自身未来面对的状态分布 $p_t^\pi$。这种“策略决定数据分布”的闭环耦合，既是 RL 难优化的根源，也是其区别于 SL 的本质。

离散情形下，第 $t$ 步状态分布 $p_t^\pi$ 向前递推为：

$$
p_{t+1}^\pi(s') = \sum_s p_t^\pi(s)\sum_a \pi(a\mid s)P(s'\mid s,a).
$$

从参数到优化目标的因果链如下：

$$
\theta \longrightarrow \pi_\theta
\xrightarrow{\;p_0,\,P\;} p_\theta(\tau)
\longrightarrow p_t^{\pi_\theta}(s)\,\pi_\theta(a\mid s)
\xrightarrow{\;r,\,\gamma\;} J(\theta).
$$

定义从第 $t$ 步开始的折扣**回报** $G_t$（令 $G_H=0$），它具有天然的一步递推结构：

$$
G_t = \sum_{k=t}^{H-1}\gamma^{k-t}r_k = r_t + \gamma G_{t+1}.
$$

策略目标 $J(\theta)$ 是整条轨迹回报 $\mathcal R(\tau)=G_0$ 的期望。利用期望线性性，既可按轨迹汇总后再平均，也可按每个时间步的状态分布求期望再相加：

$$
\begin{aligned}
J(\theta) &= \mathbb E_{\tau\sim p_\theta}[G_0] \\
&= \mathbb E_{\tau\sim p_\theta}\!\left[\sum_{t=0}^{H-1}\gamma^t r(s_t,a_t)\right] \\
&= \sum_{t=0}^{H-1}\gamma^t \mathbb E_{s\sim p_t^\pi,\,a\sim\pi(\cdot\mid s)}[r(s,a)].
\end{aligned}
$$

不同任务对应的长期回报刻画如下：

| 概念 | 核心公式 | 直观含义 | 典型场景 |
| --- | --- | --- | --- |
| 有限时域回报 | $J_H(\pi)=\mathbb E_\pi\!\left[\sum_{t=0}^{H-1}\gamma^t r_t\right]$ | 仅累计前 $H$ 步；$\gamma=1$ 时等权 | **LLM**：最多生成 $H$ 个 token，遇 EOS 提前结束 |
| 无限时域折扣回报 | $J_\gamma(\pi)=\mathbb E_\pi\!\left[\sum_{t=0}^{\infty}\gamma^t r_t\right]$ | $0\le\gamma<1$，越远的奖励权重越小 | **推荐系统**：持续交互，更看重近期反馈 |
| 稳态分布 | $d^\pi(s')=\sum_s d^\pi(s)P^\pi(s,s')$ | 一步转移后分布不变；遍历时对应长期时间占比 | **排队系统**：固定调度下队列为空的长期占比 |

### 1.4 Value Function & Bellman Equation

每次决策都重新推演整条未来轨迹代价太高。**价值函数**将“未来的全部期望回报”压缩为单个标量，把长程规划转化为局部比较。下面考虑无限时域折扣回报 $G_t=\sum_{k=0}^\infty \gamma^k r_{t+k}$（$0\le\gamma<1$）：

| 概念 | 含义 | 定义 |
| --- | --- | --- |
| 状态价值 $V^\pi(s)$ | 从 $s$ 出发按 $\pi$ 行动的期望回报 | $V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s]$ |
| 动作价值 $Q^\pi(s,a)$ | 在 $s$ 执行 $a$ 后按 $\pi$ 行动的期望回报 | $Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s_t=s,a_t=a]$ |
| 优势函数 $A^\pi(s,a)$ | 动作 $a$ 相对该状态平均水平的超额价值 | $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ |

显然 $V^\pi(s)=\mathbb E_{a\sim\pi(\cdot\mid s)}[Q^\pi(s,a)]$。优势函数剥离了状态本身的基准价值，只度量动作的相对好坏。

对 $G_t = r_t + \gamma G_{t+1}$ 取条件期望，便得到刻画局部自洽的 **Bellman 方程**——按 $\pi$ 求期望用于**策略评估**，对动作取最大值则刻画**最优价值**：

$$
\begin{aligned}
V^\pi(s) &= \mathbb E_{a\sim\pi(\cdot\mid s)}\!\left[r(s,a)+\gamma\mathbb E_{s'\sim P(\cdot\mid s,a)}V^\pi(s')\right], \\
V^*(s) &= \max_a \left[r(s,a)+\gamma\mathbb E_{s'\sim P(\cdot\mid s,a)}V^*(s')\right].
\end{aligned}
$$

在有限状态空间中，当 $0\le\gamma<1$ 时，固定平稳策略 $\pi$ 的期望方程是可逆线性方程组，存在唯一解析解：

$$
\boxed{V^\pi = (I - \gamma P^\pi)^{-1} r^\pi}
$$

其中 $r^\pi$ 与 $P^\pi$ 分别为策略 $\pi$ 下的期望奖励向量和状态转移矩阵。但大状态空间下矩阵求逆代价高昂（且 $P$ 常未知），这直接引出了第 3 章的迭代与采样算法。

---

## 2. Imitation Learning

当奖励难以设计或探索代价过高时，**模仿学习**选择直接从专家示范中学习策略。但序列决策中，**离线预测准确不等于在线能完成任务**：一次微小失误就会把智能体带入示范未覆盖的状态，诱发**分布偏移（Distribution Shift）**。整章技术本质上都在两条路上应对它——通过交互**扩大状态覆盖**（DAgger），或通过更强的模型设计**降低偏差、刻画复杂行为**（历史、多峰分布、动作分块）。

### 2.1 Behavior Cloning

**行为克隆（BC）**把策略学习化归为监督学习：在专家数据集 $\mathcal D_E$ 上做最大似然估计（即最小化负对数似然）：

$$
\mathcal L_{\mathrm{BC}}(\theta) = -\mathbb E_{(s,a)\sim\mathcal D_E}\!\left[\log\pi_\theta(a\mid s)\right].
$$

离散动作对应交叉熵；连续动作若采用固定方差的各向同性高斯策略，负对数似然等价于均方误差（MSE）。

> **与 LLM 的联系**：**SFT 本质上就是逐 token 的行为克隆**——状态为前缀 $(x, y_{<t})$，动作为下一个 token $y_t$：
>
> $$
> \mathcal L_{\mathrm{SFT}}(\theta) = -\mathbb E_{(x,y)\sim\mathcal D_E}\!\left[\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{<t})\right].
> $$

### 2.2 Distribution Shift & DAgger

分布偏移源于训练与部署时状态来源的错位。记专家策略为 $\pi_E$、学生策略为 $\pi_\theta$：

| 场景 | 训练时输入 | 执行时输入 |
| --- | --- | --- |
| 行为克隆（BC） | 专家状态 $s_t\sim p_t^{\pi_E}$ | 学生状态 $s_t\sim p_t^{\pi_\theta}$ |
| LLM 自回归生成 | 示范前缀 $(x, y_{<t})$（Teacher Forcing） | 自身生成前缀 $(x, \hat y_{<t})$ |

自回归生成中的这种错位称为 **Exposure Bias**：推理一旦出错，后续预测都会建立在错误前提上，形成**误差累积**。若专家确定且学生在专家分布上的单步错误率至多为 $\epsilon$，长度为 $H$ 的轨迹期望累计错误上界为 $O(H^2\epsilon)$——一个 $H$ 来自每步的犯错机会，另一个 $H$ 来自一次错误可能拖累后续所有步数。

#### DAgger（Dataset Aggregation）

多采沿车道中心行驶的专家示范，依然教不会车辆偏离后如何回正。**DAgger** 反转了采集流程：**由学生决定访问哪些状态，再由专家提供纠偏标签。** 第 $i$ 轮运行当前策略 $\pi_i$ 采集状态，加入专家标注后用相同 BC 损失重训 $\pi_{i+1}$：

$$
s_t \sim p_t^{\pi_i}, \qquad
a_t^E \sim \pi_E(\cdot\mid s_t), \qquad
\mathcal D_{i+1} = \mathcal D_i \cup \{(s_t, a_t^E)\}_t.
$$

由于逐帧标注成本高，工程中常采用**专家接管**变体：专家全程监控，仅在必要时接管控制并将接管动作作为标签。但**何时接管本身会改变采集到的状态分布**——若专家在车辆刚偏离时就急于接管，数据里仍会缺少严重偏离后的救回示范。

### 2.3 Non-Markovian Behavior & Causal Confusion

人类专家常依赖多帧记忆判断速度，单看当前帧 $o_t$ 会让专家行为显得非马尔可夫。为此可将历史观测和动作纳入策略输入：

$$
\pi_\theta(a_t\mid o_t) \longrightarrow \pi_\theta(a_t\mid o_{\le t}, a_{<t}).
$$

但历史是把双刃剑：**补足信息的同时，也可能诱发因果混淆（Causal Confusion）**。专家相邻动作高度相关，模型只需照抄上一步动作 $a_{t-1}$ 就能压低训练损失，却忽略了真正决定转向的路况。

> **直觉示例｜闭环部署时的误差放大**
>
> 训练时上一步动作来自专家，部署时来自模型自己。若模型误向左转导致偏左，继续照抄上一步动作只会让偏离越来越严重。

### 2.4 Multimodal Behavior & Flow Matching

即便观测充分，同一场景仍可能存在多个合理动作。例如绕树时向左、向右各占一半，转向量 $a$ 在 $-1$ 与 $+1$ 处呈双峰分布（图 A）。

直接用 MSE 回归等价于拟合**固定方差的单峰高斯**（图 B），最优解落在条件均值处：

$$
f^*(o) = \arg\min_m \mathbb E\!\left[\|a-m\|^2\mid o\right] = \mathbb E[a\mid o].
$$

**多峰分布的均值常落在低概率的危险区**：左右都能安全绕过，均值 $0$ 却让车直行撞树。

![专家动作呈双峰分布，单峰高斯的均值落在两峰之间。离散化可以保留两个峰，Flow Matching 则沿速度场将正态噪声变换为双峰分布。](figures/multimodal-actions.png)

保留多峰结构主要有两条路线：

1. **动作离散化与逐维自回归（图 C）**：把连续动作划分为 $K$ 档，用交叉熵预测各档概率，采样时取对应区间（如中点）。$d$ 维动作若联合枚举需 $K^d$ 类，改用类似 LLM 的**逐维自回归分解**，既把复杂度降至线性，又保留维度间依赖：

$$
\pi_\theta(b_1,\ldots,b_d\mid o) = \prod_{i=1}^{d}\pi_\theta(b_i\mid o, b_{<i}).
$$

2. **Flow Matching（图 D）**：直接在连续空间学习速度场，把易采样的标准正态分布逐步变换为多峰动作分布。

- **训练**：采样噪声 $\xi \sim \mathcal N(0,I)$ 与时间 $u \sim \mathcal U[0,1]$，在 $\xi$ 与专家动作（或动作块）$A$ 间做线性插值，用 MSE 拟合速度 $A-\xi$（其理论最优解为局部条件平均速度 $v^*(x_u,u,o)=\mathbb E[A-\xi\mid x_u,u,o]$）：

$$
\begin{aligned}
x_u &= (1-u)\xi + uA, \qquad \frac{dx_u}{du} = A - \xi, \\
\mathcal L_{\mathrm{FM}}(\theta) &= \mathbb E\!\left[\|v_\theta(x_u, u, o) - (A-\xi)\|^2\right].
\end{aligned}
$$

- **采样**：固定观测 $o$，从 $X_0 \sim \mathcal N(0,I)$ 出发沿速度场积分到 $u=1$，结果等于起点加累计位移：

$$
\begin{aligned}
\frac{dX_u}{du} &= v_\theta(X_u, u, o), \\
X_1 &= X_0 + \int_0^1 v_\theta(X_u, u, o)\,du.
\end{aligned}
$$

实际常以**欧拉法**将 $[0,1]$ 等分为 $N$ 步（$u_k=k/N$）近似积分：

$$
X_{u_{k+1}} \approx X_{u_k} + \frac{1}{N}v_\theta(X_{u_k}, u_k, o).
$$

例如 $N=10$ 时沿 $X_0\to X_{0.1}\to\cdots\to X_1$ 更新。增大 $N$ 可减小数值误差，但代价是更多次前向推理。

### 2.5 Action Chunking

即使学会了双峰分布，逐帧重采样仍可能让策略在左右绕行间反复横跳。**动作分块**联合预测未来 $K$ 步动作，既提升时间一致性，又缩短有效决策步数以缓和误差累积：

$$
A_t = (a_t, \ldots, a_{t+K-1}) \sim \pi_\theta(\cdot\mid o_t).
$$

| 参数 | 含义 | 增大后的影响 |
| --- | --- | --- |
| 预测长度 $K$ | 一次生成多少步动作 | 协调更长程的连贯动作 |
| 执行长度 $m \le K$ | 执行几步后按新观测重规划 | 减少推理次数，但遇扰动时纠偏变慢 |

> **工程启示**：**预测长度与反馈频率可以解耦。** 例如 Push-T 中取 $K=8, m=2$，一次规划 8 步保证意图连贯，仅执行前 2 步便重规划，第 3 步即可响应扰动。

---

## 3. Value-based Methods

模仿学习受限于专家水平，**基于价值的方法**则直接从奖励中学习：一旦学到最优动作价值 $Q^*$，贪心选择即可导出最优策略：

$$
a^*(s) \in \arg\max_a Q^*(s,a).
$$

本章沿一条清晰的演进脉络展开：**已知模型（DP）$\to$ 未知模型改用采样（MC/TD）$\to$ 无模型控制与旧数据复用（SARSA/Q-learning）$\to$ 神经网络逼近（DQN/Double DQN）$\to$ 连续动作（DDPG）**。

### 3.1 Dynamic Programming

当转移模型 $P$ 与奖励 $r$ 已知时，给定状态价值 $V$ 即可通过一步前瞻算出动作价值：

$$
Q_V(s,a) = r(s,a) + \gamma\sum_{s'} P(s'\mid s,a)V(s').
$$

**策略迭代**交替做完整评估与贪心改进；**价值迭代**直接用最大动作价值更新 $V$，省去对中间策略的完整评估：

| 操作 | 更新规则 | 效果 |
| --- | --- | --- |
| 策略评估 | $V(s) \leftarrow \sum_a \pi(a\mid s)Q_V(s,a)$ | 固定 $\pi$ 迭代收敛到 $V^\pi$ |
| 策略改进 | $\pi'(s) \in \arg\max_a Q_{V^\pi}(s,a)$ | 得到不劣于原策略的新策略 |
| 价值迭代 | $V_{k+1}(s) = \max_a Q_{V_k}(s,a)$ | 评估改进合一，逐步逼近 $V^*$ |

### 3.2 Monte Carlo & Temporal Difference

模型未知时，只能通过采样轨迹构造目标 $y_t$，以学习率 $\alpha$ 迭代修正估计：

$$
V(s_t) \leftarrow V(s_t) + \alpha\big[y_t - V(s_t)\big].
$$

不同方法的核心区别在于构造目标 $y_t$ 时对**偏差与方差**的权衡：

| 方法 | 目标 $y_t$ | 特点 |
| --- | --- | --- |
| MC | $G_t$ | 等回合结束；无偏，但方差通常较大 |
| TD(0) | $r_t + \gamma V(s_{t+1})$ | 走一步即可更新；方差较小，但有偏 |

用现有估计构造新目标的做法称为**自举（Bootstrapping）**。**$n$ 步 TD** 在两者之间平滑过渡——先累积 $n$ 步真实奖励，再以价值估计补全剩余回报：

$$
y_t^{(n)} = \sum_{i=0}^{n-1}\gamma^i r_{t+i} + \gamma^n V(s_{t+n}).
$$

$n=1$ 即 TD(0)；若在 $n$ 步内提前终止，则退化为完整 MC 回报。

### 3.3 SARSA & Q-learning

无模型控制无法借 $P$ 前瞻，因此必须直接学习 $Q(s,a)$。对转移 $(s,a,r,s')$（若 $s'$ 为终止状态，后续价值为 $0$），定义 **TD 误差** $\delta = y - Q(s,a)$ 并更新 $Q(s,a) \leftarrow Q(s,a) + \alpha\delta$。算法差异在于**下一动作的取法**：

| 方法 | 目标 $y$ | 下一动作来源 |
| --- | --- | --- |
| SARSA | $r + \gamma Q(s', a')$ | 行为策略实际选出的 $a'$ |
| Q-learning | $r + \gamma \max_b Q(s', b)$ | 贪心选取当前估值最高的动作 |

$n$ 步 SARSA 则是累积 $n$ 步折扣奖励后，用实际执行的 $a_{t+n}$ 对应的 $Q(s_{t+n},a_{t+n})$ 自举。

#### On-policy 与 Off-policy

区分采集数据的**行为策略**（如 $\epsilon$-greedy：以 $\epsilon$ 随机探索，其余贪心）与待评估的**目标策略**：

- **SARSA（On-policy）** 评估当前行为策略本身，估值包含后续探索风险；
- **Q-learning（Off-policy）** 用探索策略采样，按贪心策略构造目标，直接学习 $Q^*$。

> **核心直觉｜为什么 Q-learning 能复用旧数据？**
>
> 给定 $(s,a)$，环境返回 $(r,s')$ 的规律与当初用哪个策略选中 $a$ 无关。因此旧转移可用最新 $Q$ 重算目标——前提是数据仍充分覆盖相关的状态与动作。

### 3.4 Deep Q-learning

大状态空间下用神经网络 $Q_\phi(s,a)$ 替代查表。**拟合 Q 迭代（FQI）**将 Bellman 更新写成回归：每轮用旧 $Q$ 算目标，再拟合新 $Q$。

#### 神经网络为何容易不稳定？

表格 Q-learning 的期望更新对应 **Bellman 最优算子** $\mathcal T^*$；当 $0\le\gamma<1$ 时，它在 $L_\infty$ 范数下严格**收缩**，确保收敛到不动点 $Q^*$：

$$
\begin{aligned}
(\mathcal T^* Q)(s,a) &= \mathbb E\!\left[r + \gamma\max_b Q(s',b)\mid s,a\right], \\
\|\mathcal T^* Q_1 - \mathcal T^* Q_2\|_\infty &\le \gamma\|Q_1 - Q_2\|_\infty.
\end{aligned}
$$

换成神经网络后，**即使样本均方误差下降，全局最大误差仍可能扩大**。当**函数逼近、自举、离策略学习**同时出现（**Deadly Triad**），误差可能自我放大导致发散。

#### DQN 的稳定化设计

DQN 从经验回放池 $\mathcal D$ 随机采样，在线网络 $Q_\phi$ 负责预测，慢更新的目标网络 $Q_{\bar\phi}$ 提供后续价值（仅在任务真正终止时 $d=1$，否则 $d=0$）：

$$
\begin{aligned}
y_{\mathrm{DQN}} &= r + \gamma(1-d)\max_b Q_{\bar\phi}(s',b), \\
\mathcal L(\phi) &= \mathbb E_{\mathcal D}\!\left[(Q_\phi(s,a) - y_{\mathrm{DQN}})^2\right].
\end{aligned}
$$

| 机制 | 动机 | 做法 |
| --- | --- | --- |
| 经验回放 | 相邻转移高度相关 | 随机抽取并复用历史样本 |
| 目标网络 | 回归目标随参数剧烈漂移 | 用更新较慢的 $Q_{\bar\phi}$ 计算目标 |
| 半梯度更新 | 目标自身含价值估计 | 固定 $y_{\mathrm{DQN}}$，梯度仅过 $Q_\phi(s,a)$ |

目标网络可定期**硬更新** $\bar\phi \leftarrow \phi$，或每步做 **Polyak 平均** $\bar\phi \leftarrow (1-\tau)\bar\phi + \tau\phi$（$\tau$ 较小）。固定环境交互步数时，提高每步梯度更新次数（**UTD**）能更充分复用数据，但也会增加算力开销与过拟合风险。

### 3.5 Double DQN

对带噪声的估计取 $\max$ 会引入系统性的**最大化偏差**：

$$
\mathbb E\!\left[\max_a \hat Q_a\right] \ge \max_a \mathbb E[\hat Q_a].
$$

**用同一组带噪估计既选动作又打分，带正向误差的动作更容易被选中**，高估随自举不断放大。**Double DQN** 将两步解耦——**在线网络选动作，目标网络估值**：

$$
\begin{aligned}
a_{\mathrm{sel}} &= \arg\max_b Q_\phi(s',b), \\
y_{\mathrm{Double}} &= r + \gamma(1-d)Q_{\bar\phi}(s', a_{\mathrm{sel}}).
\end{aligned}
$$

> **数值对比｜同一条转移的四个目标值**
>
> 设 $r=1, \gamma=0.9$，下一状态未终止；在线网络对 $(a_1, a_2)$ 估值为 $(4, 3)$，目标网络为 $(1, 5)$，行为策略实际选了 $a_2$：

| 方法 | 下一动作选择 | 估值来源 | 目标 $y$ |
| --- | --- | --- | --- |
| SARSA | 实际选出的 $a_2$ | 在线网络 | $1 + 0.9 \times 3 = 3.7$ |
| Q-learning | 在线网络选 $a_1$ | 在线网络 | $1 + 0.9 \times 4 = 4.6$ |
| DQN | 目标网络选 $a_2$ | 目标网络 | $1 + 0.9 \times 5 = 5.5$ |
| Double DQN | 在线网络选 $a_1$ | 目标网络 | $1 + 0.9 \times 1 = 1.9$ |

### 3.6 Continuous Action Spaces & DDPG

Q-learning 无论决策还是算目标都依赖 $\arg\max_a Q(s,a)$，在**连续动作空间**中无法枚举。主流解法有两条：

- **随机搜索**：采样一批候选动作取 $Q_\phi$ 最高者；无需对动作求导，但高维空间极难采到好动作。
- **DDPG**：以学代搜，训练确定性策略 $\mu_\theta(s)$ 直接输出近似最大化 $Q_\phi$ 的动作：

$$
\mu_\theta(s) \approx \arg\max_a Q_\phi(s,a).
$$

这自然过渡到 **Actor-Critic** 架构：Critic 用双目标网络构造 TD 目标 $y$，Actor 则最大化在线 Critic 对自身动作的评分 $J(\theta)$：

$$
\begin{aligned}
y &= r + \gamma(1-d)Q_{\bar\phi}\big(s', \mu_{\bar\theta}(s')\big), \\
J(\theta) &= \mathbb E_{s\sim\mathcal D}\!\left[Q_\phi\big(s, \mu_\theta(s)\big)\right].
\end{aligned}
$$

更新 Actor 时固定 Critic 参数；**Critic 对动作的梯度 $\nabla_a Q_\phi(s,a)$** 指明了提升回报的局部方向，经 $a=\mu_\theta(s)$ 反向传回 Actor 参数 $\theta$。

---

## 4. Policy-based Methods

### 4.1 Policy Gradient & REINFORCE

记 $g_t=\nabla_\theta\log\pi_\theta(a_t\mid s_t)$。把 BC 和 REINFORCE 都写成梯度上升的形式, 就能直接比较**动作由谁采样, 梯度乘什么权重**。

$$
\begin{array}{l}
\displaystyle \text{BC}\quad
-\nabla_\theta\mathcal L_{\mathrm{BC}}(\theta)
=\mathbb E_{(s_t,a_t)\sim\mathcal D_E}[g_t] \\[10pt]
\displaystyle \text{REINFORCE}\quad
\nabla_\theta J(\theta)
=\mathbb E_{\tau\sim p_\theta}\!\left[\sum_{t=0}^{H-1}\gamma^t g_t G_t\right] \\[16pt]
\displaystyle \text{REINFORCE + Baseline}\quad
\nabla_\theta J(\theta)
=\mathbb E_{\tau\sim p_\theta}\!\left[\sum_{t=0}^{H-1}\gamma^t g_t\big(G_t-b_t(s_t)\big)\right].
\end{array}
$$

BC 提高专家示范动作的概率。REINFORCE 用回报 $G_t$ 给自己采样的动作加权。减去基线后, **即使回报为正, 只要低于基线, 这个样本也会推动策略降低该动作的概率。**

### 4.2 Log-Derivative Trick & Reward-to-Go

假设初始分布和环境动力学固定, 奖励也不显含 $\theta$。利用 $\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta$ 可得

$$
\begin{array}{l}
\displaystyle \nabla_\theta J(\theta)
=\mathbb E_{\tau\sim p_\theta}\!\left[G_0\nabla_\theta\log p_\theta(\tau)\right] \\[5pt]
\displaystyle =\mathbb E_{\tau\sim p_\theta}\!\left[\sum_{t=0}^{H-1}g_t G_0\right].
\end{array}
$$

轨迹概率取对数后, 只有策略项对梯度有贡献。**即使环境不可微, 只要能采样并计算动作的对数概率梯度, 就能估计策略梯度。**

#### Score Function 的零均值性质

固定状态 $s_t$, **只对当前策略采样的动作 $a_t$ 取期望**。由于动作概率之和恒为 1, score 的条件均值为 0。

$$
\begin{array}{l}
\displaystyle \mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t)}
\!\left[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right]=\mathbb E[g_t\mid s_t] \\[6pt]
\displaystyle
=\sum_a\pi_\theta(a\mid s_t)\nabla_\theta\log\pi_\theta(a\mid s_t)
=\nabla_\theta\sum_a\pi_\theta(a\mid s_t)=0.
\end{array}
$$

给定 $s_t$ 后, $b_t(s_t)$ 是常数, 故 $\mathbb E[g_t b_t(s_t)\mid s_t]=b_t(s_t)\mathbb E[g_t\mid s_t]=0$。**因此减去状态基线不改变期望梯度。**

#### 因果性与 Reward-to-Go

记 $h_t=(s_0,a_0,r_0,\ldots,s_t)$ 为采样 $a_t$ 前的历史。马尔可夫策略只根据当前状态选择动作, 因此

$$
\pi_\theta(\cdot\mid h_t)=\pi_\theta(\cdot\mid s_t)
\quad\Longrightarrow\quad
\mathbb E[g_t\mid h_t]=\mathbb E[g_t\mid s_t]=0.
$$

**当前动作无法影响过去的奖励。** 当 $k<t$ 时, 给定 $h_t$ 后 $r_k$ 已知, 所以 $\mathbb E[g_t r_k]=\mathbb E[r_k\,\mathbb E[g_t\mid h_t]]=0$。第 $t$ 步只需保留从当前开始的回报 $G_t=\sum_{k=t}^{H-1}\gamma^{k-t}r_k$。

$$
\begin{array}{l}
\displaystyle \mathbb E[g_t G_0]
=\sum_{k=t}^{H-1}\gamma^k\mathbb E[g_t r_k]
=\gamma^t\mathbb E[g_t G_t], \\[15pt]
\displaystyle \boxed{\nabla_\theta J(\theta)=
\mathbb E_{\tau\sim p_\theta}\!\left[\sum_{t=0}^{H-1}\gamma^t g_t\big(G_t-b_t(s_t)\big)\right]}.
\end{array}
$$

#### 为什么有些策略梯度公式里没有 $\gamma^t$?

- **外层给决策加权。** 实践中常用 $1$ 代替 $\gamma^t$, 让不同时间步的决策等权。
- **内层给奖励加权。** 计算 $G_t$ 时仍用 $\gamma^{k-t}$ 折扣第 $k$ 步的奖励。

当 $\gamma<1$ 时, 各步等权通常会使原折扣目标的梯度估计有偏, 但是工程上一般这么采用。

---

## 5. Actor-Critic

REINFORCE 要等到回合结束才知道 $G_t$, 而且同一个动作可能因为后续决策不同而得到截然不同的回报。**Actor** 用策略 $\pi_\theta$ 选择动作, **Critic** 用价值函数估计后续回报。两者结合, 走一步就能评价刚才的动作。

### 5.1 TD Residual & Bootstrapping

记 $\hat V_t=\hat V_\phi(s_t,t)$。把 3.2 中的回报估计减去当前状态的基线, 就得到三种优势估计。它们的区别是**走多少步后, 开始用 Critic 预测剩余回报**。

| 方法 | 优势估计 $\hat A_t$ | 自举位置 |
| --- | --- | --- |
| MC | $G_t-\hat V_t$ | 无, 采样到终止 |
| One-step TD | $\delta_t=r_t+\gamma\hat V_{t+1}-\hat V_t$ | 下一步 |
| $n$-step TD | $\sum_{i=0}^{n-1}\gamma^i r_{t+i}+\gamma^n\hat V_{t+n}-\hat V_t$ | 第 $t+n$ 步 |

一步 TD 中, 同一条转移可以同时训练两个网络。

- **Critic** 把 $y_t=r_t+\gamma\hat V_{t+1}$ 当作固定目标, 最小化 $(\hat V_t-y_t)^2$。
- **Actor** 把 TD 残差 $\delta_t=y_t-\hat V_t$ 当作固定权重, 沿 $g_t\delta_t$ 更新 (外层折扣见 4.2)。

### 5.2 Generalized Advantage Estimation

**GAE 对同一时刻 $t$ 的不同步长优势估计做加权平均。**

$\hat A_t^{(n)}$ 是 $A_t^\pi(s_t,a_t)$ 的 **$n$ 步估计**。从 $t$ 起累积 $n$ 步折扣奖励, 用 $\hat V_{t+n}$ 自举, 再减去基线 $\hat V_t$。

$$
\hat A_t^{(n)}
=\sum_{i=0}^{n-1}\gamma^i r_{t+i}+\gamma^n\hat V_{t+n}-\hat V_t
=\sum_{i=0}^{n-1}\gamma^i\delta_{t+i}.
$$

取 $0\le\lambda<1$, 给 $n$ 步估计分配权重 $(1-\lambda)\lambda^{n-1}$。将 $\hat A_t^{(n)}$ 展开为 TD 残差之和, 再交换求和顺序。

$$
\begin{array}{l}
\displaystyle \hat A_t^{\mathrm{GAE}}
=(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}\hat A_t^{(n)} \\[14pt]
\displaystyle =(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}
\sum_{\ell=0}^{n-1}\gamma^\ell\delta_{t+\ell} \\[14pt]
\displaystyle =\sum_{\ell=0}^{\infty}\gamma^\ell\delta_{t+\ell}
\left[(1-\lambda)\sum_{n=\ell+1}^{\infty}\lambda^{n-1}\right] \\[14pt]
\displaystyle =\sum_{\ell=0}^{\infty}(\gamma\lambda)^\ell\delta_{t+\ell}.
\end{array}
$$

方括号内的权重之和为 $\lambda^\ell$。将最后一行的首项 $\delta_t$ 单独取出, 即可得到递推式。这说明我们可以用倒数的方式在 $O(H)$ 复杂度之内就可以算出一条长度为 $H$ 的轨迹上的每一步的 GAE 优势函数。

$$
\boxed{\hat A_t^{\mathrm{GAE}}=\delta_t+\gamma\lambda\hat A_{t+1}^{\mathrm{GAE}}}
$$

**$\gamma$ 决定未来奖励有多重要, $\lambda$ 决定估计优势时往后看多远。** 对完整终止的轨迹, 取 $\hat V_H=\hat A_H^{\mathrm{GAE}}=0$, 从末尾向前递推。

下表假设按当前策略采样, 并在估计梯度时固定 Critic。 $\lambda$ 实际在做偏差与方差的平衡。

| $\lambda$ | 优势估计 | 对策略梯度的影响 |
| --- | --- | --- |
| $0$ | $\delta_t$ | 一步 TD, 方差通常较低, 自举可能引入偏差 |
| $1$ | $G_t-\hat V_t$ | MC 减基线, 自举误差全部抵消, 梯度无偏但方差通常较高 |

### 5.3 Off-policy Actor-Critic

回放池 $\mathcal D$ 中的转移 $(s,a,r,s')$ 由历史旧策略采集, 若仍沿用 5.1 中的 **$V(s)$**, 两处更新都会受阻:
- **Critic**: $r$ 和 $s'$ 是由旧动作 $a$ 触发的, 直接用 $r+\gamma\hat V(s')$ 拟合, 学到的是旧策略而非当前策略 $\pi_\theta$ 的价值;
- **Actor**: 没有显式对动作打分的函数, 只能借助旧转移里的 $(a,r,s')$ 算优势, 无法脱离旧动作 $a$。

把 Critic 从 $V(s)$ 换成 **$Q(s,a)$** 即可同时解决这两个问题: 因为动作 $a$ 被显式作为输入固定了下来, 给定 $(s,a)$ 后, 环境返回 $(r,s')$ 只取决于物理动力学, **与当初由哪个策略选中 $a$ 无关**; 凡是需要体现当前策略 $\pi_\theta$ 的动作, 都能直接用 $\pi_\theta$ 现场重采样, 从而免去重要性采样:

| 更新对象 | 从回放池取什么 | 当前策略重采样 | 更新目标 (无需重要性采样) |
| --- | --- | --- | --- |
| Critic | $(s,a,r,s')$ | $a'\sim\pi_\theta(\cdot\mid s')$ | 非终止时用 $y=r+\gamma\hat Q(s',a')$ 拟合 $\hat Q(s,a)$ |
| Actor | 仅取状态 $s$ (丢弃旧动作 $a$) | $\tilde a\sim\pi_\theta(\cdot\mid s)$ | 用 $\hat Q(s,\tilde a)$ 评价新动作 (沿策略梯度, 或如 DDPG/SAC 直接经重参数化反传 $\nabla_{\tilde a}\hat Q$) |

> **动作分布对齐了, 状态分布仍有差异。** 换成 $Q$ 并重采样解决了动作上的 off-policy 偏差, 但回放池中的状态 $s$ 仍来自旧策略分布: 好比用新模型在旧模型生成的前缀上重采下一个 token, 新模型从头生成时未必会走到这个前缀。实践中只要回放池覆盖充分, 逐状态提升策略依然有效。

## 6. Advanced Policy Gradients

On-policy 策略梯度 (REINFORCE) 每采一批轨迹只更新一次, 样本效率低; 但如果直接拿旧数据反复多轮更新, 又会遭遇重要性采样方差爆炸与策略崩塌。本章沿 "**重要性采样 $\to$ 性能差与代理目标 $\to$ 信赖域与 PPO**" 说明如何安全, 高效地复用旧策略数据。

### 6.1 Importance Sampling & Weight Degeneracy

用旧策略 $\pi$ (即 $\pi_{\theta_{\mathrm{old}}}$) 采集的轨迹评估新策略 $\pi'$ (即 $\pi_\theta$) 时, 由于初始分布 $p_0$ 与环境转移 $P$ 与策略无关, 轨迹概率比中的动力学项全部抵消, 只剩各步动作概率比 $\rho_t=\pi'(a_t\mid s_t)/\pi(a_t\mid s_t)$ 的连乘:

$$
W(\tau) = \frac{p_{\pi'}(\tau)}{p_\pi(\tau)} = \prod_{t=0}^{H-1}\frac{\pi'(a_t\mid s_t)}{\pi(a_t\mid s_t)} = \prod_{t=0}^{H-1}\rho_t.
$$

**权重退化 (Weight Degeneracy)**: 长序列下连乘 $\prod_t\rho_t$ 会呈指数级分化。即使单步策略只差一点点 (如动作概率从 $0.5$ 变为 $0.6$, 连乘 $1000$ 步), 旧策略采出的绝大多数常见轨迹权重也会趋近于 $0$, 而极少数罕见轨迹权重暴涨至数亿倍, 导致有效样本数骤降, 梯度方差爆炸。因此强化学习中无法直接对长轨迹做轨迹级重要性采样。

### 6.2 Performance Difference & Surrogate Objective

**性能差恒等式 (Performance Difference Lemma)** 给出了新旧策略真实期望回报之差的精确表达式, 它完全用**旧策略的优势函数 $A_t^\pi$** 表达, 无需知道新策略的 $A_t^{\pi'}$:

$$
J(\pi') - J(\pi)
= \mathbb E_{\tau\sim\pi'}\!\left[\sum_{t=0}^{H-1}\gamma^t A_t^\pi(s_t,a_t)\right]
= \sum_{t=0}^{H-1}\gamma^t \mathbb E_{s_t\sim p_t^{\pi'},\,a_t\sim\pi'(\cdot\mid s_t)}\!\left[A_t^\pi(s_t,a_t)\right].
$$

为利用旧策略 $\pi$ 采出的数据进行优化, 对上式做两步替换即可得到 TRPO 与 PPO 共用的**代理目标 (Surrogate Objective)** $L_\pi(\pi')$:

1. **替换动作分布 (严格精确)**: 给定 $s_t$, 乘单步概率比 $\rho_t=\pi'(a_t\mid s_t)/\pi(a_t\mid s_t)$, 把内层动作期望从 $\pi'$ 精确换为 $\pi$;
2. **替换状态分布 (引入近似)**: 把未知的新策略状态分布 $p_t^{\pi'}$ 替换为旧策略状态分布 $p_t^\pi$:

$$
L_\pi(\pi') = \sum_{t=0}^{H-1}\gamma^t \mathbb E_{s_t\sim p_t^\pi,\,a_t\sim\pi(\cdot\mid s_t)}\!\left[\frac{\pi'(a_t\mid s_t)}{\pi(a_t\mid s_t)} A_t^\pi(s_t,a_t)\right].
$$

> **核心直觉 - 为何状态分布近似局部有效, 又必须限制更新步幅?**
>
> 在起点 $\pi'=\pi$ 处, 代理目标与真实性能差不仅函数值相等, **一阶梯度也严格相等** (求导多出的状态分布导数项乘以 $\mathbb E_{a\sim\pi}[A^\pi(s,a)]=0$ 恰好消去)。只要新旧策略足够接近, 状态分布偏移带来的误差就是高阶小量; 一旦更新过猛, $d^{\pi'}$ 严重偏离 $d^\pi$, 优化代理目标反而会导致真实性能崩塌。

### 6.3 Trust Region, TRPO & PPO

由 6.2 可得 TRPO 与 PPO 共同的**单步代理目标** (忽略全局常数倍数):

$$
L(\theta) = \mathbb E_t\!\left[\rho_t(\theta)\hat A_t\right],
\qquad \rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}.
$$

为防止策略更新过猛导致状态分布近似失效, 两者都在**策略分布空间**限制新旧策略的差异, 核心区别在于**约束的实现方式**:

- **TRPO** 直接最大化 $L(\theta)$, 同时施加平均 KL 硬约束:

$$
\max_\theta\; \mathbb E_t\!\left[\rho_t(\theta)\hat A_t\right]
\qquad\text{s.t.}\quad
\bar D_{\mathrm{KL}}\!\big(\pi_{\theta_{\mathrm{old}}}\Vert\pi_\theta\big)\le\delta.
$$

为求解硬约束, 需要对 KL 做二阶展开 (Fisher 信息矩阵 $F$), 再配合共轭梯度与回溯线搜索求自然梯度更新: 二阶方法算力贵, 工程复杂, 难以适配共享主干与大模型。

- **PPO** 保留同一代理目标 $L(\theta)$, 舍弃昂贵的二阶 KL 约束, 改用纯一阶的**启发式比率裁剪 (PPO-Clip)**, 可直接配合 Adam 对同一批旧轨迹做多轮 (multi-epoch) mini-batch 更新:

$$
\boxed{
L^{\mathrm{CLIP}}(\theta)
= \mathbb E_t\!\left[\min\!\Big(\rho_t(\theta)\hat A_t,\;\operatorname{clip}\big(\rho_t(\theta),\,1-\epsilon,\,1+\epsilon\big)\hat A_t\Big)\right].
}
$$

外层取 $\min$ 构造**悲观下界**: 只在动作往有利方向偏移过头时截平收益 (梯度归零), 往不利方向走偏时不截断, 保留完整纠偏梯度:

| 优势符号 | 越界情形 | $\min$ 选中项 | 对 $\rho_t$ 的梯度 |
| --- | --- | --- | --- |
| $\hat A_t > 0$ (好动作) | $\rho_t > 1+\epsilon$ (已拉够高) | $(1+\epsilon)\hat A_t$ | $0$ (截断, 停止继续拉高) |
| $\hat A_t > 0$ (好动作) | $\rho_t < 1-\epsilon$ (反被压低) | $\rho_t\hat A_t$ | 非 $0$ (保留, 拉回高概率) |
| $\hat A_t < 0$ (坏动作) | $\rho_t < 1-\epsilon$ (已压够低) | $(1-\epsilon)\hat A_t$ | $0$ (截断, 停止继续压低) |
| $\hat A_t < 0$ (坏动作) | $\rho_t > 1+\epsilon$ (反被拉高) | $\rho_t\hat A_t$ | 非 $0$ (保留, 压回低概率) |

> **工程要点**: 多轮更新中分母 $\pi_{\theta_{\mathrm{old}}}$ 与优势 $\hat A_t$ (来自旧策略的 GAE) 全程锁死, 仅重算分子 $\pi_\theta$。样本进入平坦区只消除**该样本自身**对策略损失的梯度, 同批其他样本仍可通过共享网络参数改变它的动作概率, 因此 Clip 不能严格保证所有状态的 KL 都小 (工程中常监控 `approx_kl` 提前结束本轮 epochs)。

---

## 7. RL for Language Models

将策略优化迁移到大语言模型后训练 (RLHF / RLVR) 时, 生成序列长达数万 token, 词表高达十余万, 且往往只有回答结束后的终局奖励。**GRPO** 针对这些特点去掉了昂贵的 Critic, 用组内相对回报构造优势, 并用轻量采样估计器施加参考策略 KL 约束。

### 7.1 Action Granularity & Length Normalization

语言模型对提示 $q$ 生成回答 $o=(o_1,\dots,o_T)$, 存在两种等价建模视角:

- **回答级 (Contextual Bandit)**: 提示 $q$ 为上下文, 整段回答 $o$ 视作单次动作, 获得终局奖励 $R(q,o)$;
- **Token 级 MDP**: 前缀 $s_t=(q,o_{<t})$ 为状态, 下一个 token $o_t$ 为动作, 中间奖励为 $0$, 末步奖励为 $R(q,o)$ (取 $\gamma=1$)。

设组内 $G$ 条回答长度分别为 $T_i$, 单 token 损失为 $\ell_{i,t}$, 不同聚合方式会直接影响**长度偏差 (Length Bias)**:

| 聚合方式 | 公式 | 每 token 权重 | 偏差与特点 |
| --- | --- | --- | --- |
| 按回答求和 (标准 PG / Dr. GRPO) | $\frac{1}{G}\sum_{i=1}^G\sum_{t=1}^{T_i}\ell_{i,t}$ | $\frac{1}{G}$ (所有 token 等权) | 理论无偏; Dr. GRPO 再统一除以固定常数 $L_{\max}$ 以稳定梯度尺度 |
| 先在回答内平均 (原版 GRPO) | $\frac{1}{G}\sum_{i=1}^G\frac{1}{T_i}\sum_{t=1}^{T_i}\ell_{i,t}$ | $\frac{1}{G\cdot T_i}$ | **存在长度偏差**: 答错 ($A<0$) 时, 长回答的负惩罚被 $T_i$ 稀释, 易诱发啰嗦输出 |
| 按全批 token 平均 (DAPO 常用) | $\frac{\sum_{i=1}^G\sum_{t=1}^{T_i}\ell_{i,t}}{\sum_{i=1}^G T_i}$ | $\frac{1}{\sum_j T_j}$ (批内等权) | 消除同批长短回答权重扭曲, 且梯度量级稳定 |

### 7.2 Group Relative Advantage (GRPO)

大模型 RL 中维护与 Actor 同量级的 Critic 显存开销巨大, 且稀疏终局奖励下 $V_\phi(s_t)$ 难以拟合。**GRPO** 去掉 Critic, 对同一问题 $q$ 用旧策略独立采样 $G$ 条回答 $\{o_1,\dots,o_G\}$, 以组内标准化得分作为该回答所有 token 共享的优势:

$$
A_i = \frac{R_i - \bar R}{\sigma_R + \epsilon}, \qquad \bar R = \frac{1}{G}\sum_{j=1}^G R_j.
$$

- **全组均值 vs. 留一均值 (RLOO)**: 记去掉第 $i$ 条回答后的留一均值 $\bar R_{-i}=\frac{1}{G-1}\sum_{j\neq i}R_j$, 直接展开可得:

$$
R_i - \bar R = \frac{G-1}{G}\big(R_i - \bar R_{-i}\big).
$$

同一题的 $G$ 次采样相互独立, 故 $\bar R_{-i}$ 与第 $i$ 条回答独立, 是严格无偏基线。因此仅做全组均值中心化虽包含 $R_i$ 自身, 其期望梯度只是整体缩放为 $\frac{G-1}{G}\nabla_\theta J$, **方向仍然无偏**。

- **除以 $\sigma_R$ 的难度偏差**: $\sigma_R$ 依赖随机样本且具有非线性耦合。在二值奖励 $R\in\{0,1\}$ 下 $\sigma_R\approx\sqrt{p(1-p)}$, 极简单或极难题目 ($p$ 接近 $0$ 或 $1$) 的 $\sigma_R$ 很小, 除以 $\sigma_R$ 反而会**过度放大极端题目的相对权重** (故 Dr. GRPO 建议去掉分母 $\sigma_R$); 此外当组内全对或全错时 $A_i=0$, 无法产生有效梯度。

### 7.3 Reference Policy & KL Estimation

LLM RL 中同时存在**三个策略**, 对应两类不同的约束, 不可混淆:

| 策略 / 机制 | 作用对象 | 目的 |
| --- | --- | --- |
| 旧策略 $\pi_{\theta_{\mathrm{old}}}$ + **PPO-Clip** | 当前 $\pi_\theta$ vs. 上轮采样 $\pi_{\theta_{\mathrm{old}}}$ | 限制**单步更新幅度**, 替代 TRPO 的信赖域 KL |
| 参考策略 $\pi_{\mathrm{ref}}$ + **KL 正则** | 当前 $\pi_\theta$ vs. 冻结 SFT $\pi_{\mathrm{ref}}$ | 锚定基础语言分布, 防止 **Reward Hacking** 与遗忘 |

将逐 token 裁剪与参考 KL 合并, 即得 **GRPO 目标函数** (其中 $r_{i,t}(\theta)=\pi_\theta(o_{i,t}\mid q,o_{i,<t})/\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q,o_{i,<t})$):

$$
\boxed{
\mathcal J_{\mathrm{GRPO}}(\theta)
= \mathbb E_{q,\,\{o_i\}_{i=1}^G\sim\pi_{\theta_{\mathrm{old}}}}\!\left[
\frac{1}{G}\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}
\Big(\min\!\big(r_{i,t}\hat A_i,\,\operatorname{clip}(r_{i,t},1-\epsilon,1+\epsilon)\hat A_i\big)
- \beta\,\widehat D_{\mathrm{KL}}^{(i,t)}\Big)
\right].
}
$$

#### 为何用 $k_3$ 估计器而不直接算精确词表 KL?

- **显存与通信**: 逐 token 精确 KL 需在每步遍历整个词表 $\sum_{v\in\mathcal V}\pi_\theta(v\mid s_t)\log\frac{\pi_\theta}{\pi_{\mathrm{ref}}}$, 保存与传输张量形状为 `[B, T, |V|]` (15 万词表 × 16K 序列下仅 Ref 缓存便达数百 GB); 采样估计器只取实际生成 token 的标量对数概率, 形状仅为 `[B, T]`, **存储与通信缩小 $|\mathcal V|$ 倍**。
- **Schulman $k_3$ 估计器**: 令 $\Delta = \log\pi_{\mathrm{ref}}(o_{i,t}\mid q,o_{i,<t}) - \log\pi_\theta(o_{i,t}\mid q,o_{i,<t})$, GRPO 采用恒非负且方差更低的估计器:

$$
\widehat D_{\mathrm{KL}}^{(i,t)} = e^\Delta - \Delta - 1 \ge 0.
$$

- **无偏条件**: 当样本来自**当前策略 $\pi_\theta$ (On-policy)** 且满足支持集覆盖时, $\mathbb E_{a\sim\pi_\theta}[e^\Delta]=\sum_a\pi_\theta\frac{\pi_{\mathrm{ref}}}{\pi_\theta}=1$, 故 $\mathbb E_{a\sim\pi_\theta}[e^\Delta-\Delta-1]=D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})$ 严格无偏。多轮更新时样本来自 $\pi_{\theta_{\mathrm{old}}}$ 会引入轻微偏差, 但因 Clip 限制了策略步幅, 工程上通常直接近似使用。
