"""
Topic:
1. 在 CartPole-V1 上训练 DQN: Q Network 架构, 经验回放, 目标网络。

Takeaways:
1. Replay Buffer: MDP 中交互采样得到的数据本身不满足独立性假设, 因为这一时刻的状态与上一时刻有关。如果仅使用非独立同分布的近期数据更新 Q-Network, 那么网络很容易拟合到近期的数据上。使用 Replay Buffer 可以打破样本之间的相关性, 让数据符合独立性假设。
2. Target Network: 由于 TD target 本身就包含了 Q-Network 的输出, 因此如果使用同一个网络, 那么在进行参数更新时, target 也在不断变化, 造成训练不稳定。
"""
from collections import deque
import math
from pathlib import Path
import random
from typing import Literal

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
import torch.optim as optim


def plot_scores(
    train_scores,
    eval_scores,
    save_path: str | Path = "outputs/figures/rl_practice/dqn/cartpole_learning_curve.png",
) -> Path:
    """Plot training and evaluation returns by episode."""
    train_scores = np.asarray(train_scores, dtype=float).reshape(-1)
    eval_scores = np.asarray(eval_scores, dtype=float).reshape(-1)
    if train_scores.size == 0 or eval_scores.size == 0:
        raise ValueError("train_scores and eval_scores must both be non-empty")
    if not np.isfinite(train_scores).all() or not np.isfinite(eval_scores).all():
        raise ValueError("scores must contain only finite values")

    window = min(25, train_scores.size)
    rolling_mean = np.empty_like(train_scores)
    rolling_q25 = np.empty_like(train_scores)
    rolling_q75 = np.empty_like(train_scores)
    for index in range(train_scores.size):
        values = train_scores[max(0, index - window + 1):index + 1]
        rolling_mean[index] = values.mean()
        rolling_q25[index], rolling_q75[index] = np.quantile(values, [0.25, 0.75])

    blue = "#0072B2"
    light_blue = "#8DBBD8"
    vermillion = "#D55E00"
    dark_gray = "#3C4043"
    style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "savefig.dpi": 300,
    }

    with plt.rc_context(style):
        fig, (train_ax, eval_ax) = plt.subplots(
            1,
            2,
            figsize=(7.2, 3.0),
            gridspec_kw={"width_ratios": (1.75, 1.0)},
            constrained_layout=True,
        )

        episodes = np.arange(1, train_scores.size + 1)
        train_ax.plot(
            episodes,
            train_scores,
            color=light_blue,
            linewidth=0.7,
            alpha=0.55,
            label="Episode return",
            rasterized=True,
        )
        train_ax.fill_between(
            episodes,
            rolling_q25,
            rolling_q75,
            color=blue,
            alpha=0.16,
            linewidth=0,
            label=f"Rolling IQR ({window} ep.)",
        )
        train_ax.plot(
            episodes,
            rolling_mean,
            color=blue,
            linewidth=1.8,
            label=f"Rolling mean ({window} ep.)",
        )
        train_ax.set_xlabel("Training episode")
        train_ax.set_ylabel("Episode return")
        train_ax.set_xlim(1, max(2, train_scores.size))

        eval_episodes = np.arange(1, eval_scores.size + 1)
        eval_ax.plot(
            eval_episodes,
            eval_scores,
            color=vermillion,
            linewidth=1.2,
            alpha=0.9,
        )
        eval_ax.set_xlabel("Evaluation episode")
        eval_ax.set_ylabel("Evaluation return")
        eval_ax.set_xlim(1, max(2, eval_scores.size))

        train_y_max = max(500.0, float(train_scores.max()))
        train_padding = max(10.0, train_y_max * 0.025)
        train_ax.set_ylim(0, train_y_max + train_padding)

        eval_y_min = float(eval_scores.min())
        eval_y_max = float(eval_scores.max())
        eval_padding = max(5.0, (eval_y_max - eval_y_min) * 0.08)
        eval_ax.set_ylim(max(0.0, eval_y_min - eval_padding), eval_y_max + eval_padding)

        for axis in (train_ax, eval_ax):
            axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.65)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)

        train_ax.axhline(
            475,
            color=dark_gray,
            linestyle=(0, (4, 3)),
            linewidth=0.9,
            alpha=0.75,
            zorder=0,
        )
        train_ax.text(
            episodes[0] + 0.02 * max(1, train_scores.size - 1),
            475 + train_padding * 0.25,
            "Solved threshold",
            color=dark_gray,
            fontsize=7.5,
            ha="left",
            va="bottom",
        )
        train_ax.legend(frameon=False, loc="lower right")
        train_ax.text(-0.13, 1.03, "(a)", transform=train_ax.transAxes, fontweight="bold")
        eval_ax.text(-0.23, 1.03, "(b)", transform=eval_ax.transAxes, fontweight="bold")

        output_path = Path(save_path).with_suffix(".png")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)

    print(f"训练图已保存到 {output_path}")
    return output_path

class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.net(x)  # shape: [batch_size, action_dim]

class ReplayBuffer:
    """
    Deep Q-Learning 中的经验回放池
    """
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, terminated):
        # buffer 中的每一个 sample 都是这样的一个 5 元组
        self.buffer.append((state, action, reward, next_state, terminated))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, terminateds = zip(*batch)

        return (
            torch.FloatTensor(states),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(next_states),
            torch.FloatTensor(terminateds)
        )

    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(
        self, 
        state_dim: int, 
        action_dim: int, 
        hidden_dim: int = 128,
        capacity: int = 10000,
        gamma: float = 0.99,
        device: torch.device | str = "cpu",
        mode: Literal["dqn", "double-dqn", "dueling-dqn"] = "dqn",
        loss: Literal["mse", "huber"] = "mse",
        lr: float = 1e-4,
        min_lr: float = 1e-5,
        warmup_steps: int = 1000,
        decay_steps: int = 100000
    ):
        self.gamma = gamma
        self.action_dim = action_dim
        self.device = torch.device(device)
        self.mode = mode
        self.loss_fn = nn.MSELoss() if loss == "mse" else nn.SmoothL1Loss()

        # 创建 Q 网络和目标网络
        self.q_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        # optimizer: 只更新 Q 网络, 目标网络后续直接复制 Q 网络参数
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

        # scheduler: linear warmup + cosine decay
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            
            progress = min((step - warmup_steps) / decay_steps, 1.0)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            min_lr_ratio = min_lr / lr  # NOTE: 最终 ratio 收敛到 min_lr_ratio
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

        # NOTE: lambda_lr 的工作方式为 lr_0 * lambda_ratio
        self.scheduler = optim.lr_scheduler.LambdaLR(
            optimizer=self.optimizer,
            lr_lambda=lr_lambda
        )

        # 创建经验回放池
        self.buffer = ReplayBuffer(capacity)

    def update(self, batch_size: int):
        # 从 replay buffer 中采样 batch_size 个样本
        states, actions, rewards, next_states, terminateds = self.buffer.sample(batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        terminateds = terminateds.to(self.device)

        # 将 states 输入给 target model, 并得到 max Qs
        # 带入公式得到 target
        with torch.no_grad():
            if self.mode == "dqn":
                next_q_max = self.target_net(next_states).max(dim=1)[0]
                targets = rewards + self.gamma * (1 - terminateds) * next_q_max
            elif self.mode == "double-dqn":
                # NOTE: double dqn 将最大动作选择与估算 action value 两个步骤解耦, 
                # 避免 dqn 中由于使用同一个网络估算 action value 导致的过高估计问题
                next_actions = self.q_net(next_states).argmax(dim=1)
                next_q = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
                targets = rewards + self.gamma * (1 - terminateds) * next_q

        # 计算当前的 action values
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 将 target 和当前的 action value 带入 MSE loss
        loss = self.loss_fn(q_values, targets)  # 代码语义上应保持 prediction 在前, target 在后

        # 反向传播与参数更新
        self.optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(self.q_net.parameters(), max_norm=10)
        self.optimizer.step()
        self.scheduler.step()

        return loss.item()

    def select_action(self, state: torch.Tensor, epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.q_net(state_tensor)

        return q_values.argmax(dim=1).item()

    def update_target(self):
        """target net 采用硬更新: 将 Q 网络参数复制到目标网络"""
        self.target_net.load_state_dict(self.q_net.state_dict())

def train_agent(
    agent: DQNAgent,
    env,
    num_episodes: int,
    batch_size: int,
    epsilon_schedule: tuple[float, float, float],
    target_update_freq: int,
    minimal_size: int
) -> list[float]:
    # 解析 epsilon
    epsilon_start = epsilon_schedule[0]
    epsilon_end = epsilon_schedule[1]
    decay_rate = epsilon_schedule[2]
    epsilon = epsilon_start

    scores = []
    for episode in range(num_episodes):
        state, _ = env.reset()
        score = 0

        while True:
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.buffer.push(state, action, reward, next_state, float(terminated))
            if len(agent.buffer) >= minimal_size:
                agent.update(batch_size)
            state = next_state
            score += reward
            if terminated or truncated:
                break

        # \epsilon-greedy 衰减: 随着训练进行越来越鼓励利用
        epsilon = max(epsilon_end, decay_rate * epsilon)

        # 硬编码 target network 的更新频率, 防止目标漂移
        if (episode + 1) % target_update_freq == 0:
            agent.update_target()

        scores.append(score)

    return scores

def eval_agent(
    agent: DQNAgent,
    env,
    num_episodes: int,
) -> list[float]:

    scores = []
    for _ in range(num_episodes):
        state, _ = env.reset()
        score = 0
        while True:
            action = agent.select_action(state, 0.0)
            next_state, reward, terminated, truncated, _ = env.step(action)
            score += reward
            if terminated or truncated:
                break

            state = next_state
            
        scores.append(score)

    return scores
        

if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    mode = "dqn"
    configs = {
        "dqn": {
            "min_lr": 3e-5,
            "target_update_freq": 3,
        },
        "double-dqn": {
            "min_lr": 0.0,
            "target_update_freq": 1,
        },
    }
    config = configs[mode]
    agent = DQNAgent(
        state_dim=4,
        action_dim=2,
        hidden_dim=128,
        capacity=10000,
        gamma=0.99,
        device="cpu",
        mode=mode,
        lr=3e-4,
        min_lr=config["min_lr"],
        warmup_steps=500,
        decay_steps=100000
    )
    episodes = 1000
    batch_size = 64
    epsilon_schedule = (1.0, 0.01, 0.99)
    target_update_freq = config["target_update_freq"]
    minimal_size = 500

    train_scores = train_agent(
        agent=agent, 
        env=env, 
        num_episodes=episodes, 
        batch_size=batch_size,
        epsilon_schedule=epsilon_schedule, 
        target_update_freq=target_update_freq,
        minimal_size=minimal_size
    )
    eval_scores = eval_agent(agent, env, 200)

    save_path = f"outputs/figures/rl_practice/dqn/cartpole_{mode}.png"
    plot_scores(train_scores, eval_scores, save_path)
    env.close()
