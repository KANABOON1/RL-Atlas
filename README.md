# CS285 Deep Reinforcement Learning Notes & Practice

UC Berkeley **CS285 (Deep Reinforcement Learning, Spring 2026)** 的个人学习笔记, 复习讲义与算法代码实践仓库。内容涵盖从基础 MDP, 模仿学习, 价值方法, 策略梯度与 Actor-Critic, 到高级策略梯度 (TRPO / PPO) 以及面向大语言模型的 RL (GRPO)。

---

## 目录结构

```text
cs285/
├── docs/
│   ├── RL.md                      # 核心整理笔记 (第 1-7 章)
│   ├── cs285_review.md            # 三天复习讲义 (时间表, 推导清单, 源码题与自测)
│   ├── slides_2026/               # CS285 Spring 2026 课程 Slides (Lec 1-25)
│   ├── discussion_2026/           # CS285 Spring 2026 讨论课讲义 (Section 1-9)
│   ├── figures/                   # 笔记配图
│   └── RLbook2020.pdf             # Sutton & Barto 教材 (第 2 版)
└── src/
    ├── cs285/homework_spring2026/ # CS285 Spring 2026 作业 (hw1-hw5)
    └── rl_practice/               # 经典 RL 算法单文件手写练习
```

---

## 核心笔记导航 (`docs/RL.md`)

笔记按一条连贯的问题演进主线组织:

> **基础建模** -> **模仿学习** -> **价值方法** -> **策略梯度** -> **Actor-Critic** -> **高级策略梯度** -> **LLM RL**

| 章节 | 主题 | 核心内容 |
| --- | --- | --- |
| 1 | [RL Basics](docs/RL.md#1-rl-basics) | SL vs. RL, MDP / POMDP, 轨迹与状态分布, 价值函数与 Bellman 方程 |
| 2 | [Imitation Learning](docs/RL.md#2-imitation-learning) | BC, 分布偏移与 DAgger, 因果混淆, 多峰动作与 Flow Matching, Action Chunking |
| 3 | [Value-based Methods](docs/RL.md#3-value-based-methods) | DP, MC / TD, SARSA 与 Q-learning, DQN / Double DQN, 连续动作与 DDPG |
| 4 | [Policy-based Methods](docs/RL.md#4-policy-based-methods) | REINFORCE, Log-Derivative Trick, Score Function 零均值, Reward-to-Go 与 Baseline |
| 5 | [Actor-Critic](docs/RL.md#5-actor-critic) | TD 残差与自举, GAE 推导与递推, Off-policy Actor-Critic (从 $V$ 到 $Q$) |
| 6 | [Advanced Policy Gradients](docs/RL.md#6-advanced-policy-gradients) | 重要性采样与权重退化, 性能差恒等式与代理目标, TRPO 与 PPO-Clip |
| 7 | [RL for Language Models](docs/RL.md#7-rl-for-language-models) | 动作粒度与长度偏差, GRPO 组内优势 (对比 RLOO / Dr. GRPO), 参考策略与 $k_3$ KL 估计器 |

快速冲刺复习可配合 [docs/cs285_review.md](docs/cs285_review.md) 使用。

---

## 代码实现

### 1. CS285 Spring 2026 作业 (`src/cs285/homework_spring2026/`)

各次作业使用 `uv` 独立管理环境, 进入对应目录后通过 `uv run` 执行:

| 作业 | 主题 | 状态 | 关键算法 / 任务 |
| --- | --- | --- | --- |
| [hw1](src/cs285/homework_spring2026/hw1/) | Imitation Learning | 已完成 | Behavior Cloning, Flow Matching, Action Chunking (Push-T) |
| [hw2](src/cs285/homework_spring2026/hw2/) | Policy Gradients | 已完成 | REINFORCE, Reward-to-Go, Value Baseline, GAE |
| [hw3](src/cs285/homework_spring2026/hw3/) | Q-Learning & Actor-Critic | 已完成 | DQN, Double DQN, Soft Actor-Critic (SAC) |
| [hw4](src/cs285/homework_spring2026/hw4/) | LLM RL | 待完成 | 逐 token 对数概率掩码, GRPO (目前为官方初始模板) |
| [hw5](src/cs285/homework_spring2026/hw5/) | Offline RL | 待完成 | SAC+BC, IQL, FQL (目前为官方初始模板) |

示例 (以 `hw2` 为例):

```bash
cd src/cs285/homework_spring2026/hw2
uv run src/scripts/run.py --env_name CartPole-v0 -n 100 -b 1000 --exp_name cartpole
```

### 2. 独立算法手写练习 (`src/rl_practice/`)

覆盖经典表格法到深度 RL 的最小可读实现:

- **基础与表格法**: `mab.py` (多臂老虎机), `mdp.py`, `dp.py`, `value_iteration.py`, `td.py`, `control_methods.py`
- **深度 RL**: `dqn.py`, `reinforce.py`, `actor_critic.py`, `ppo_from_scratch.py`, `ppo_sb3.py`
- **工具模块**: `rl_utils.py`
