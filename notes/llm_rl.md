# LLM Reinforcement Learning

## 1. Some RL Basics

LLM RL 推导规则:
- 始终以策略梯度为核心思路，目标函数的形式是为了便于计算策略梯度而推导得到的
- 始终从轨迹 $\tau$ 的期望开始推导, 因为从 $a_t$ 的期望开始本身就是有偏的

### Policy Gradient

首先定义 LLM RL 的优化目标：最大化期望轨迹奖励。

$$
\mathcal{J}(\theta) = \mathbb{E}_{\tau \sim \pi_{\theta}}[\mathcal{R}(\tau)] = \sum_{\tau} \mathcal{R}(\tau) \ P(\tau \mid \theta)
$$

对目标函数求导，推导梯度公式：

$$
\begin{aligned}
\nabla_{\theta} \mathcal{J}(\theta)
&= \sum_{\tau} \mathcal{R}(\tau) \ \nabla_{\theta}P(\tau \mid \theta) \\
&= \sum_{\tau} \mathcal{R}(\tau) \ \frac{\nabla_{\theta}P(\tau \mid \theta)}{P(\tau \mid \theta)} P(\tau \mid \theta) \\
&= \mathbb{E}_{\tau \sim \pi_{\theta}} \left[ \mathcal{R}(\tau) \ \nabla_{\theta} \log P(\tau \mid \theta) \right]
\end{aligned}
$$

注意到 $\tau$ 是 Markov 链，可拆解为一系列连续状态转移：

$$
P(\tau \mid \theta) = \rho(s_0) \prod_{t=0}^{T-1} \pi_{\theta}(a_t \mid s_t) \ p(s_{t+1} \mid s_t, a_t)
$$

将其代入梯度公式:

$$
\begin{aligned}
\nabla_{\theta} \mathcal{J}(\theta)
&= \mathbb{E}_{\tau \sim \pi_{\theta}} \left[ \mathcal{R}(\tau) \ \nabla_{\theta} \log P(\tau \mid \theta) \right] \\
&= \mathbb{E}_{\tau \sim \pi_{\theta}} \left[ \sum_{t=0}^{T-1} \mathcal{R}(\tau) \ \nabla_{\theta} \log \pi_{\theta}(a_t \mid s_t) \right]
\end{aligned}
$$

根据这个梯度函数逆向构造原始目标函数的替代函数为:

$$
\mathcal{J}(\theta) = \mathbb{E}_{\tau \sim \pi_{\theta}} \left[ \sum_{t=0}^{T-1} \mathcal{R}(\tau) \ \log \pi_{\theta}(a_t \mid s_t) \right]
$$

实际实现中，期望通常通过蒙特卡洛采样近似, 同时使用 MC 采样得到的整条轨迹的 return 更新模型 policy 也是 REINFORCE 算法方差很大原因:

$$
\begin{aligned}
\mathcal{J}(\theta) &\approx \frac{1}{N} \sum_{n=0}^{N-1} \sum_{t=0}^{T-1} \mathcal{R}(\tau^{(n)}) \ \log \pi_{\theta}(a_t^{(n)} \mid s_t^{(n)}) \\
\nabla_{\theta} \mathcal{J}(\theta) &\approx \frac{1}{N} \sum_{n=0}^{N-1} \sum_{t=0}^{T-1} \mathcal{R}(\tau^{(n)}) \ \nabla_{\theta} \log \pi_{\theta}(a_t^{(n)} \mid s_t^{(n)})
\end{aligned}
$$

上述公式中，每一步状态转移的权重都是整条轨迹的奖励 $\mathcal{R}(\tau)$。然而，整轨奖励并不能精确反映单步动作的价值，因此需要在单步价值与整轨奖励之间进行权衡。

### Reward Function

一般使用**优势函数** $A_{\pi}(s_t, a_t)$ 作为单步奖励，表示在状态 $s_t$ 下选择动作 $a_t$ 相对于基线的优势：

$$
A_{\pi}(s_t, a_t) = Q_{\pi}(s_t, a_t) - V_{\pi}(s_t)
$$

其中 $V_{\pi}$ 由参数为 $\phi$ 的 Critic 模型估计。直接使用优势函数需要同时估计 $Q$ 和 $V$ 两个值函数，实践中通常用 **TD 误差**作为优势函数的估计：

$$
\begin{aligned}
A_{\pi}(s_t, a_t)
&= Q_{\pi}(s_t, a_t) - V_{\pi}(s_t) \\
&= \mathbb{E}_{s_{t+1} \sim p(\cdot \mid s_t, a_t)} \left[ r_t + \gamma V_{\pi}(s_{t+1}) \right] - V_{\pi}(s_t) \\
&= \mathbb{E}_{s_{t+1} \sim p(\cdot \mid s_t, a_t)} \left[ r_t + \gamma V_{\pi}(s_{t+1}) - V_{\pi}(s_t) \right]
\end{aligned}
$$

其中 $\delta_t = r_t + \gamma V_{\pi}(s_{t+1}) - V_{\pi}(s_t)$ 即为 TD 误差。当 Critic 对状态值的估计准确时，TD 误差是优势函数的无偏估计；若估计存在偏差，TD 误差也是有偏的。训练初期状态值估计通常不准确，因此需要对 TD 误差进行处理以减小偏差（如使用 GAE）。

## 2. From Naive Actor-Critic to PPO

### Naive Actor-Critic

**Actor 优化目标.** Actor 的目标是最大化奖励, 将 TD 误差代入到上述的目标 $\mathcal{J}_{\theta}$ 中, 得到:
$$
\mathcal{J}(\theta) = \mathbb{E}_{\tau \sim \pi_{\theta}} \left[ \sum_{t=0}^{T-1} (r_t + \gamma V_{\pi}(s_{t+1}) - V_{\pi}(s_t)) \ \log \pi_{\theta}(a_t \mid s_t) \right]
$$
由于 TD 误差可以做到单步更新, 因此可以将目标函数写成单步期望的形式:
$$
\mathcal{J}(\theta) = \mathbb{E}_{a_t \sim \pi_{\theta}(\cdot \mid s_t)} \left[(r_t + \gamma V_{\pi}(s_{t+1}) - V_{\pi}(s_t)) \ \log \pi_{\theta}(a_t \mid s_t) \right]
$$

**Critic 优化目标.** Critic 的目标是估计的值函数足够准确, 其单步目标函数为:
$$
\mathcal{J}(\theta) = \mathbb{E}_{s_t} \left[(r_t + \gamma V_{\pi}(s_{t+1}) - V_{\pi}(s_t))^2 \right]
$$
希望当前 critic 模型对状态值的估计 $V(s_t)$ 能够尽可能逼近更为精准的目标值 $r_t + \gamma V(s_{t+1})$。需要注意, 虽然该目标值仍然包含当前模型对下一状态的预测 $\gamma V(s_{t+1})$, 但由于仅向前推进一步, 因此能比全局回报更贴近真实值。这种 bootstrap 的思想正是借鉴自 Bellman 方程的递推特性。

### Generalized Advantage Estimator

GAE 在 Monte Carlo 和 TD 误差之间取得平衡：

- **Monte Carlo**：无偏但方差高。使用累积回报作为状态值的目标，优势函数为 $\sum_{l=0}^{T-t-1} \gamma^l r_{t+l} - V_{\pi}(s_t)$
- **TD 误差**：低方差但有偏。使用 $r_t + \gamma V_{\pi}(s_{t+1}) - V_{\pi}(s_t)$ 作为优势函数，目标为 $r_t + \gamma V_{\pi}(s_{t+1})$。由于 $V_{\pi}(s_{t+1})$ 是估计值，训练初期偏差较大

GAE($\alpha$) 的公式为（其中 $\delta_{t+l} = r_{t+l} + \gamma V_{\pi}(s_{t+l+1}) - V_{\pi}(s_{t+l})$）：

$$
\hat{A}_t^{GAE(\alpha)} = \sum_{l=0}^{T-t-1} (\alpha \gamma)^l \delta_{t+l}
$$

超参 $\alpha \in [0, 1]$ 控制偏差-方差权衡：
- 当 $\alpha = 0$ 时，$\hat{A}_t = \delta_t = r_t + \gamma V_{\pi}(s_{t+1}) - V_{\pi}(s_t)$，退化为 TD 误差
- 当 $\alpha = 1$ 时，$\hat{A}_t = \sum_{l=0}^{T-t-1} \gamma^l r_{t+l} - V_{\pi}(s_t)$，退化为 Monte Carlo

### PPO

**Importance Sampling.** 考虑训练效率：如果每次更新参数都需要重新 rollout 出一批轨迹，那么代价会比较昂贵。因此我们希望复用由旧策略采样得到的同一批样本，并用重要性采样比率对目标进行校正。公式推导如下（本质就是期望换底）：
$$
\begin{aligned}
\nabla_{\theta} \mathcal{J}(\theta)
&= \mathbb{E}_{\tau \sim \pi_{\theta}} \left[ \sum_{t=0}^{T-1} \hat{A}_{\pi}(s_t, a_t) \ \nabla_{\theta} \log \pi_{\theta}(a_t \mid s_t) \right] \\
&= \sum P(\tau \mid \theta) \left[\sum_{t=0}^{T-1} \hat{A}_{\pi}(s_t, a_t) \ \nabla_{\theta} \log \pi_{\theta}(a_t \mid s_t) \right] \\
&= \sum P(\tau \mid \theta_{old}) \frac{P(\tau \mid \theta)}{P(\tau \mid \theta_{old}) } \left[ \sum_{t=0}^{T-1} \hat{A}_{\pi}(s_t, a_t) \ \nabla_{\theta} \log \pi_{\theta}(a_t \mid s_t) \right] \\
&= \mathbb{E}_{\tau \sim \pi_{\theta_{old}}} \left[ \sum_{t=0}^{T-1} \frac{\prod_{t=0}^{T-1} \pi_{\theta}(a_t \mid s_t)}{\prod_{t=0}^{T-1} \pi_{\theta_{old}}(a_t \mid s_t)} \hat{A}_{\pi}(s_t, a_t) \ \nabla_{\theta} \log \pi_{\theta}(a_t \mid s_t)\right] \\
\end{aligned}
$$

由于 $\frac{\prod_{t=0}^{T-1} \pi_{\theta}(a_t \mid s_t)}{\prod_{t=0}^{T-1} \pi_{\theta_{old}}(a_t \mid s_t)}$ 代表整条轨迹, 方差很大, 因此一般只保留当前步对应的那一项即可. 此时有策略梯度如下:
$$
\begin{aligned}
\nabla_{\theta} \mathcal{J}(\theta) 
&= \mathbb{E}_{\tau \sim \pi_{\theta_{old}}} \left[ \sum_{t=0}^{T-1} \frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)} \hat{A}_{\pi}(s_t, a_t) \ \nabla_{\theta} \log \pi_{\theta}(a_t \mid s_t)\right] \\
&= \mathbb{E}_{\tau \sim \pi_{\theta_{old}}} \left[ \sum_{t=0}^{T-1} \frac{\nabla_{\theta} \pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)} \hat{A}_{\pi}(s_t, a_t) \right] 
\end{aligned}
$$

最终根据该策略梯度可以得到经过重要性采样之后的目标函数:
$$
\begin{aligned}
\mathcal{J}(\theta) 
&= \mathbb{E}_{\tau \sim \pi_{\theta_{old}}} \left[ \sum_{t=0}^{T-1} \frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)} \hat{A}_{\pi}(s_t, a_t) \right] \\
& \approx \mathbb{E}_{a_t \sim \pi_{\theta_{old}}(\cdot \mid s_t)} \left[\frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)} \hat{A}_{\pi}(s_t, a_t) \right] \\
\end{aligned}
$$

**Clipped Surrogate Objective.** 首先考虑重要性采样可能的问题: 如果模型新旧策略分布差异过大, 则仅在旧策略中采个别样本的均值可能与真实期望相差很多 (具体原因参考: [人人都能看懂的RL-PPO理论知识](https://zhuanlan.zhihu.com/p/7461863937))。 因此 PPO 中使用了双向裁剪的技巧以防止在使用同一个旧策略生成的轨迹迭代新策略时新策略更新的幅度较大。具体分为两种情况:
- 当优势函数 $\hat{A}_{\pi}(s_t, a_t) > 0$ 时, 限制新策略中该动作出现的概率过高, 即若 $\frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)} > 1 + \epsilon$, 则将比率裁剪为 $1 + \epsilon$；此时该样本对应的比率输出变为常数，因此梯度会被截断，不再推动该样本上的参数更新;
- 当优势函数 $\hat{A}_{\pi}(s_t, a_t) < 0$ 时, 限制新策略中该动作出现的概率过低, 即若 $\frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)} < 1 - \epsilon$, 则将比率裁剪为 $1 - \epsilon$；此时同理, 该样本对应的梯度会被截断，不再推动该样本上的参数更新。

为了实现上述的想法, PPO 不是硬性规定 $\pi_{\theta}(a_t | s_t)$, 而是将允许更新的范围嵌入到目标函数 $\mathcal{J}(\theta)$ 中, 从而达到控制梯度更新的目的。目标函数如下, 其中 $\min$ 函数的目的是在数学上确保： (1) $\hat{A}_{\pi}(s_t, a_t) > 0$ 时不被下界 $1 - \epsilon$ 截断；(2) $\hat{A}_{\pi}(s_t, a_t) < 0$ 时不被上界 $1 + \epsilon$ 截断：
$$
\begin{aligned}
\mathcal{J}(\theta)
&= \mathbb{E}_{\tau \sim \pi_{\theta_{old}}} \left[ \sum_{t=0}^{T-1} \min \big(\frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)} \hat{A}_{\pi}(s_t, a_t), \text{clip}(\frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}, 1 - \epsilon, 1 + \epsilon) \hat{A}_{\pi}(s_t, a_t) \big) \right] \\
& \approx \mathbb{E}_{a_t \sim \pi_{\theta_{old}}(\cdot \mid s_t)} \left[ \min \big(\frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)} \hat{A}_{\pi}(s_t, a_t), \text{clip}(\frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}, 1 - \epsilon, 1 + \epsilon) \hat{A}_{\pi}(s_t, a_t) \big) \right] \\
\end{aligned}
$$

需要注意的是, 双向裁剪只能确保在当前样本对 $(a_t, s_t)$ 自己不会进一步推远策略 $\pi_{\theta}(a_t | s_t)$ (因为在当前样本上梯度为 0), 但是并不会抑制其他样本对 $(a_t', s_t')$ 通过共享模型参数对策略 $\pi_{\theta}(a_t | s_t)$ 的影响。

## 3. LLM-Specific Algorithm Extensions

### PPO
将上述 PPO 应用于 LLM 场景后，公式可写为：
$$
\mathcal{J}_{\text{PPO}} (\theta) = \mathbb{E}_{(q, a) \sim \mathcal{D}, \ o_{\le t} \sim \pi_{\theta_{\text{old}}}} [\min( \frac{\pi_{\theta}(o_t \mid q, o_{< t})}{\pi_{\theta_{\text{old}}}(o_t \mid q, o_{< t})} \hat{A}_t, \text{clip}(\frac{\pi_{\theta}(o_t \mid q, o_{< t})}{\pi_{\theta_{\text{old}}}(o_t \mid q, o_{< t})}, 1 - \epsilon, 1 + \epsilon)\hat{A}_t)]
$$

PPO 中采用的优势函数 $\hat{A}_t$ 为 GAE：
$$
\hat{A}_{t}^{\text{GAE}(\alpha, \gamma)} = \sum_{l=0} (\alpha \gamma)^l \delta_{t+l},
$$

其中：
$$
\delta_{t} = \mathcal{R}_t + \gamma V(s_{t+1}) - V(s_t), 0 \le \alpha, \gamma \le 1.
$$

### GRPO
GRPO 相对于 PPO 主要有两点改进：
- Group Relative Advantage：使用群体相对优势替代 PPO 中的 Critic 网络；
- KL 散度约束：将 KL 散度显式写入目标函数，用于约束新策略与参考策略之间的距离。

GRPO 中使用 Group Relative Advantage 替代 PPO 中的 Critic 网络，形式如下：
$$
\hat{A}_{i,t} = \frac{R_i - \text{mean}(\{R\}_{i=1}^G)}{\text{std}(\{R\}_{i=1}^G)}
$$

其目标函数如下：
$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{(q, a) \sim \mathcal{D}, \ \{o_i\}^G \sim \pi_{\theta_{\text{old}}}} \big[\frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \big( \min(r_{i,t}(\theta) \hat{A}_{i, t}, \text{clip}(r_{i,t}(\theta), 1 - \epsilon, 1 + \epsilon)\hat{A}_{i, t}) - \beta \mathcal{D}_{KL}(\pi_{\theta} \mid \pi_{\theta_{\text{ref}}}) \big) \big]
$$

其中 $r_{i,t}$ 为：
$$
r_{i,t} = \frac{\pi_{\theta}(o_t \mid q, o_{<t})}{\pi_{\theta_{\text{old}}}(o_t \mid q, o_{<t})}
$$

KL 散度采用 unbiased estimator 实现：
$$
\mathcal{D}_{KL}(\pi_{\theta} \mid \pi_{\theta_{\text{ref}}}) = \frac{\pi_{\theta_{\text{ref}}}(o_t \mid q, o_{\le t})}{\pi_{\theta}(o_t \mid q, o_{\le t})} - \log  \frac{\pi_{\theta_{\text{ref}}}(o_t \mid q, o_{\le t})}{\pi_{\theta}(o_t \mid q, o_{\le t})} - 1
$$

### DAPO
DAPO 在 GRPO 的基础上进行了以下四点改进：
- **去除 KL 散度**：在长推理训练设置下，LLM 的策略不可避免地与参考模型策略存在较大差异，因此不再使用 KL 散度约束。
- **Clip higher**：PPO 中裁剪策略的上下界并不对称。对于上界 $1 + \epsilon$，若旧策略 $\pi_{\theta_{\text{old}}}(o_t \mid q, o_{<t})$ 较高，则乘以比例 $1 + \epsilon$ 后新策略的容许范围也较大；若旧策略较小，则容许范围也较小。因此，上界约束会限制那些在旧策略中概率较小的 token 在新策略中的出现概率，即会抑制模型探索，所以需要调高上界。
- **Token-level Loss**：GRPO 中的 loss 是 sample-level，即每个样本权重相同，而不是每个 token 权重相同。这会导致长样本中的 token 在 loss 中贡献较低，更容易被忽略。因此 DAPO 采用 token-level loss（即将求平均提到求和符号外），使每个 token 的贡献更加一致。
- **Dynamic Sampling**：确保 batch 中每个 grouped sample 的 reward 不是全 0 或全 1，否则会导致梯度量级减小，并增加批处理梯度对噪声的敏感性。

综上，DAPO 中的目标函数定义如下：
$$
\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}_{(q, a) \sim \mathcal{D}, \ \{o_i\}^G \sim \pi_{\theta_{\text{old}}}} \big[\frac{1}{\sum_{i=1}^G |o_i|}\sum_{i=1}^G \sum_{t=1}^{|o_i|} \big( \min(r_{i,t}(\theta) \hat{A}_{i, t}, \text{clip}(r_{i,t}(\theta), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})\hat{A}_{i, t}) \big) \big] \\
s.t. \ \ \ \ 0 < | \{o_i \mid \text{is\_equivalent}(a, o_i) \} | < G
$$

其中：
$$
\begin{aligned}
& r_{i,t} = \frac{\pi_{\theta}(o_t \mid q, o_{<t})}{\pi_{\theta_{\text{old}}}(o_t \mid q, o_{<t})} \\
& \hat{A}_{i,t} = \frac{R_i - \text{mean}(\{R\}_{i=1}^G)}{\text{std}(\{R\}_{i=1}^G)} \\
\end{aligned}
$$

## 4. References
- [人人都能看懂的RL-PPO理论知识](https://zhuanlan.zhihu.com/p/7461863937)
- [如何理解 RL Off-Policy 优化中的重要性采样?](https://zhuanlan.zhihu.com/p/1929146355609219788)
- [如何理解 PPO-CLIP 目标函数中的 clip 和 min 操作？过犹不及论](https://zhuanlan.zhihu.com/p/28223597805)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/pdf/2402.03300)
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)
