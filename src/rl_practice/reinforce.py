"""
Topic:
1. REINFORCE 算法: 利用蒙特卡洛算法采样。
2. Policy gradient 推导。
"""
import gymnasium as gym  # 新版 gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import rl_utils

class PolicyNet(nn.Module):

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            # nn.Softmax(dim=1)  # 一般 network 最后一层不会放 softmax, 而是将这一步放到外面
        )

    def forward(self, x):
        return self.net(x)


class REINFORCE:

    def __init__(
        self, 
        state_dim: int, 
        action_dim: int, 
        hidden_dim: int = 128, 
        learning_rate: float = 1e-3, 
        gamma: float = 0.98,
        device: str = "cpu"
    ):
        self.policy = PolicyNet(state_dim, action_dim, hidden_dim)

        self.gamma = gamma
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.device = device

    def take_action(self, state):
        """随机策略。"""
        state = torch.tensor([state], dtype=torch.float, device=self.device)
        logits = self.policy(state)
        probs = F.softmax(logits, dim=1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()

        return action.item()

    def update(self, transition_dict):
        states = transition_dict["states"]
        actions = transition_dict["actions"]
        rewards = transition_dict["rewards"]

        G = 0
        self.optimizer.zero_grad()
        for i in reversed(range(len(states))):
            state = states[i]
            action = actions[i]
            reward = rewards[i]
            G = G * self.gamma + reward

            # 计算对应动作的 logit
            state = torch.tensor([state], dtype=torch.float, device=self.device)
            action = torch.tensor([action], device=self.device).view(-1, 1)
            logits = self.policy(state)
            log_probs = F.log_softmax(logits, dim=1)  # 使用 log_softmax 避免分开使用 softmax 和 log 导致数值不稳定
            log_prob = log_probs.gather(1, action)

            loss = -G * log_prob
            loss.backward()  # 每一个 step 都反向传播, 但不更新参数, 相当于是 gradient accumulation

        self.optimizer.step()




num_episodes = 1200
learning_rate = 1e-3
gamma = 0.99
device = "cpu"

env_name = "CartPole-v1"
env = gym.make(env_name)
torch.manual_seed(0)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
hidden_dim = 128
agent = REINFORCE(state_dim, action_dim, hidden_dim, learning_rate, gamma, device)

return_list = []

for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):

            state, _ = env.reset()
            episode_return = 0 
            transition_dict = {
                "actions": [],
                "states": [],
                "rewards": []
            }

            # 执行一个 episode 直到终止
            while True:
                action = agent.take_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)

                transition_dict["states"].append(state)
                transition_dict["actions"].append(action)
                transition_dict["rewards"].append(reward)
                episode_return += reward

                if terminated or truncated:
                    break
                state = next_state

            # 一个 episode 结束后统一更新 agent
            agent.update(transition_dict)
            return_list.append(episode_return)

            if (i_episode + 1) % 10 == 0:
                pbar.set_postfix({
                    'episode':
                    '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return':
                    '%.3f' % np.mean(return_list[-10:])
                })
            pbar.update(1)

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('REINFORCE on {}'.format(env_name))
plt.savefig('outputs/figures/rl_practice/reinforce/returns.png')
plt.close()

mv_return = rl_utils.moving_average(return_list, 9)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('REINFORCE on {}'.format(env_name))
plt.savefig('outputs/figures/rl_practice/reinforce/avg_returns.png')
plt.close()

            

