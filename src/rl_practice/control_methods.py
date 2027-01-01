"""
Topic:
1. 使用 Dynamic Programming, Monte Carlo Control, Temporal Difference Control 三种方法求解 optimal Q function (严格来说只有使用 TD 的算法才是 Q-learning).
"""
from typing import Literal
import matplotlib.pyplot as plt
import numpy as np
import random

# 工具函数
def plot_all_results(
    results,
    save_path="outputs/figures/rl_practice/control_methods/tabular_control_comparison.png",
):
    """
    results: dict
    {
        "dp": {"train": [...], "test": [...]},
        "td": {"train": [...], "test": [...]},
        "mc": {"train": [...], "test": [...]},
    }
    """
    modes = ["dp", "td", "mc"]
    titles = {
        "dp": "Dynamic Programming",
        "td": "Temporal Difference (Q-learning)",
        "mc": "Monte Carlo Control",
    }
    colors = {"dp": "#0072B2", "td": "#D55E00", "mc": "#009E73"}
    style = {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
    }

    with plt.rc_context(style):
        fig, axes = plt.subplots(3, 2, figsize=(11, 11), constrained_layout=True)
        fig.suptitle(
            "Comparison of Control Methods on Grid World",
            fontsize=15,
            fontweight="bold",
        )

        for row, mode in enumerate(modes):
            train_data = np.asarray(results[mode]["train"])
            test_data = np.asarray(results[mode]["test"])
            color = colors[mode]

            # Each row contains the training and test results for one method.
            train_ax = axes[row, 0]
            train_x = np.arange(1, len(train_data) + 1)
            if mode == "dp":
                train_ax.plot(
                    train_x,
                    train_data,
                    color=color,
                    linewidth=1.8,
                    marker="o",
                    markersize=4.5,
                )
                train_ax.set_xlabel("Iteration")
                train_ax.set_ylabel("Bellman residual")
                train_ax.set_ylim(bottom=0)
                train_ax.set_xticks(train_x)
                train_ax.annotate(
                    "Converged",
                    xy=(train_x[-1], train_data[-1]),
                    xytext=(-8, 14),
                    textcoords="offset points",
                    ha="right",
                    color=color,
                    fontsize=8,
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 0.8},
                )
            else:
                train_ax.plot(
                    train_x,
                    train_data,
                    color=color,
                    alpha=0.8,
                    linewidth=1.2,
                )
                train_ax.set_xlabel("Episode")
                train_ax.set_ylabel("Total reward")

            test_ax = axes[row, 1]
            test_x = np.arange(1, len(test_data) + 1)
            test_ax.plot(test_x, test_data, color=color, linewidth=1.5, alpha=0.85)
            mean_reward = np.mean(test_data)
            test_ax.axhline(
                mean_reward,
                color="#333333",
                linestyle="--",
                linewidth=1.2,
                label=f"Mean = {mean_reward:.3f}",
            )
            test_ax.set_xlabel("Episode")
            test_ax.set_ylabel("Total reward")
            test_ax.set_ylim(-1, 1)
            test_ax.set_yticks(np.linspace(-1, 1, 5))
            test_ax.legend(frameon=False, loc="lower right")

            for col, ax in enumerate((train_ax, test_ax)):
                phase = "Train" if col == 0 else "Test"
                panel = chr(ord("a") + 2 * row + col)
                ax.set_title(f"({panel}) {titles[mode]} — {phase}", loc="left")
                ax.grid(True, color="#D9D9D9", linewidth=0.6, alpha=0.7)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.tick_params(direction="out", length=3.5, width=0.8)

        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)


# 定义环境
GRID = 4
ACTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # 右、左、下、上
GAMMA = 0.99
STEP_REWARD = -0.01

def is_terminal(s):
    return s == (3, 3) or s == (1, 1)  # G or X

def get_reward(s):
    # NOTE: 使用 next state 得到 reward, 但是更本质地说, 应该是使用 current state + action 得到 reward
    # 只是这里的状态转移是确定性的, 因此可以使用 next state 得到 reward
    if s == (3, 3): return 1.0   # goal
    if s == (1, 1): return -1.0  # trap
    return STEP_REWARD

def get_next_state(s, a):
    ns = (s[0] + a[0], s[1] + a[1])
    if 0 <= ns[0] < GRID and 0 <= ns[1] < GRID:
        return ns
    return s  # 撞墙

START_STATES = [
    (i, j)
    for i in range(GRID)
    for j in range(GRID)
    if not is_terminal((i, j))
]

# Tabular control agent
class TabularControlAgent:
    def __init__(
        self, 
        alpha: float = 0.1, 
        gamma: float = 0.99, 
        epsilon: float = 0.1, 
        mode: Literal["dp", "mc", "td"] = "td",
    ): 
        self.alpha = alpha  # learning rate
        self.gamma = gamma  # discount factor
        self.epsilon = epsilon  # exploration rate, off-policy update
        self.mode = mode  # Q 表的更新算法

        self.Q = np.zeros((GRID, GRID, 4))

    def select_action(self, state):
        r"""有 \epsilon 概率选择随机动作, 有 1-\epsilon 概率选择最优动作
        """
        if random.random() < self.epsilon:
            return random.randint(0, 3)  # 随机选择动作
        else:
            return np.argmax(self.Q[state[0], state[1]])  # 选择最优动作

    def dp_update(self):
        Q_new = self.Q.copy()
        for i in range(GRID):
            for j in range(GRID):
                state = (i, j)
                if is_terminal(state):
                    Q_new[state[0], state[1], :] = 0.0
                    continue

                for action_id, action in enumerate(ACTIONS):
                    next_state = get_next_state(state, action)
                    reward = get_reward(next_state)
                    target_next_q = 0 if is_terminal(next_state) else np.max(self.Q[next_state[0], next_state[1]])
                    Q_new[state[0], state[1], action_id] = reward + self.gamma * target_next_q

        delta = np.max(np.abs(Q_new - self.Q))
        self.Q = Q_new

        return delta
    
    def td_update(self, state, action, reward, next_state, done):
        """Q-learning 更新: Q(s,a) <- Q(s,a) + alpha * [reward + gamma * max_a' Q(s',a') - Q(s,a)]
        """
        # NOTE:
        # 1. 由于 state value 的定义是从当前状态 s 出发, 得到的 discounted return 的期望, 因此到达终点时 state value 为 0;
        # 2. 使用时序差分更新目标
        td_target = reward + (0 if done else self.gamma * np.max(self.Q[next_state[0], next_state[1]]))
        td_error = td_target - self.Q[state[0], state[1], action]
        self.Q[state[0], state[1], action] += self.alpha * td_error

    def mc_update(self, trajectory: list[tuple]):
        discounted_return = 0
        # 利用一次 rollout 出来的完整的 trajectory 更新沿路的 action value
        for state, action, reward in reversed(trajectory):
            discounted_return = reward + self.gamma * discounted_return
            mc_error = discounted_return - self.Q[state[0], state[1], action]
            self.Q[state[0], state[1], action] += self.alpha * mc_error


def train_agent(
    agent: TabularControlAgent,
    episodes: int = 200, 
    max_steps: int = 100, 
    threshold: float = 1e-10
) -> list[float]:   

    history: list[float] = []
    if agent.mode == "dp":
        for _ in range(episodes):
            delta = agent.dp_update()
            history.append(delta)

            if delta < threshold:
                print("Bellman Iteration 已经收敛。")
                break

        return history

    for _ in range(episodes):
        state = random.choice(START_STATES)
        total_reward = 0.0
        trajectory = []
       
        for _ in range(max_steps):
            action_id = agent.select_action(state)
            action = ACTIONS[action_id]
            next_s = get_next_state(state, action)
            reward = get_reward(next_s)
            done = is_terminal(next_s)

            if agent.mode == "td":
                # td 每采样一步即可更新
                agent.td_update(state, action_id, reward, next_s, done)
            elif agent.mode == "mc":
                # mc 需要收集轨迹
                trajectory.append((state, action_id, reward))

            total_reward += reward
            if done:
                break

            state = next_s

        # mc 在收集完毕整条轨迹之后整体更新
        if agent.mode == "mc":
            agent.mc_update(trajectory)

        history.append(total_reward)

    return history

def eval_agent(
    agent: TabularControlAgent,
    episodes: int = 100,
    max_steps: int = 100
) -> list[float]:
    
    total_rewards: list[float] = []
    for _ in range(episodes):
        state = random.choice(START_STATES)
        total_reward = 0.0

        for _ in range(max_steps):
            action_id = agent.select_action(state)
            action = ACTIONS[action_id]
            next_s = get_next_state(state, action)
            reward = get_reward(next_s)
            done = is_terminal(next_s)

            total_reward += reward
            if done:
                break

            state = next_s

        total_rewards.append(total_reward)

    return total_rewards
        

if __name__ == "__main__":
    modes = ["dp", "td", "mc"]
    results = {}
    for i in range(len(modes)):
        mode = modes[i]
        agent = TabularControlAgent(alpha=0.1, gamma=GAMMA, epsilon=0.1, mode=mode)

        # 训练: 带 epsilon-greedy 探索, 即使策略收敛 reward 曲线也会波动
        train_history = train_agent(
            agent=agent,
            episodes=200,
            max_steps=100,
            threshold=1e-10
        )

        # 测试: 完全 greedy 策略, 不探索且不更新 Q 表
        agent.epsilon = 0.0
        test_rewards = eval_agent(
            agent=agent,
            episodes=100,
            max_steps=100
        )

        results[mode] = {
            "train": train_history,
            "test": test_rewards,
        }

        # 绘制 train/test rewards 随 episodes 的图像
    plot_all_results(results)
