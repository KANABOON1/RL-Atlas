"""
Topic:
1. Actor-Critic 算法: 使用价值网络估计 action value, 而不采用蒙特卡洛采样。显著降低方差, 并且不需要等完整的轨迹结束才更新。
"""

import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import rl_utils

class PolicyNet(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.net(x)

class ValueNet(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x)


class ActorCritic:
    def __init__(
        self, 
        state_dim: int, 
        action_dim: int, 
        hidden_dim: int, 
        actor_lr: float, 
        critic_lr: float,
        gamma: float,
        device: str
    ):
        self.actor = PolicyNet(state_dim, action_dim, hidden_dim)
        self.critic = ValueNet(state_dim, hidden_dim)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.gamma = gamma
        self.device = device

    def take_action(self, state):
        state = torch.tensor([state], dtype=torch.float, device=self.device)
        logits = self.actor(state)
        probs = F.softmax(logits, dim=1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()

        return action.item()

    def update(self, transition_dict):

        states = torch.tensor(transition_dict["states"], dtype=torch.float, device=self.device)
        next_states = torch.tensor(transition_dict["next_states"], dtype=torch.float, device=self.device)
        actions = torch.tensor(transition_dict["actions"], device=self.device).view(-1, 1)
        rewards = torch.tensor(transition_dict["rewards"], dtype=torch.float, device=self.device).view(-1, 1)
        dones = torch.tensor(transition_dict["dones"], dtype=torch.float, device=self.device).view(-1, 1)

        # td target
        with torch.no_grad():
            td_targets = rewards + self.gamma * self.critic(next_states) * (1 - dones)
        
        # actor loss
        td_error = td_targets - self.critic(states)
        logits = self.actor(states)
        log_probs = F.log_softmax(logits, dim=1).gather(1, actions)
        actor_loss = -torch.mean(log_probs * td_error.detach())

        # critic loss 
        critic_loss = torch.mean(nn.MSELoss()(self.critic(states), td_targets.detach()))

        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        actor_loss.backward()
        critic_loss.backward()
        self.actor_optimizer.step()
        self.critic_optimizer.step()


if __name__ == "__main__":

    # 创建环境
    env_name = 'CartPole-v1'
    env = gym.make(env_name)
    torch.manual_seed(0)

    # 创建 agent
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    hidden_dim = 128
    actor_lr = 1e-3
    critic_lr = 1e-2
    gamma = 0.99
    device = "cpu"
    agent = ActorCritic(state_dim, action_dim, hidden_dim, actor_lr, critic_lr, gamma, device)

    num_episodes = 1200

    return_list = rl_utils.train_on_policy_agent(env, agent, num_episodes)

    episodes_list = list(range(len(return_list)))
    plt.plot(episodes_list, return_list)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('Actor-Critic on {}'.format(env_name))
    plt.savefig('outputs/figures/rl_practice/actor_critic/returns.png')
    plt.close()

    mv_return = rl_utils.moving_average(return_list, 9)
    plt.plot(episodes_list, mv_return)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('REINFORCE on {}'.format(env_name))
    plt.savefig('outputs/figures/rl_practice/actor_critic/avg_returns.png')
    plt.close()
