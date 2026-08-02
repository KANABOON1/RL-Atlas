import matplotlib.pyplot as plt
import numpy as np
import random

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

def next_state(s, a):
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

class QLearningAgent: 
    def __init__(self, alpha = 0.1, gamma = 0.99, epsilon = 0.1): 
        self.alpha = alpha  # learning rate
        self.gamma = gamma  # discount factor
        self.epsilon = epsilon  # exploration rate, off-policy update

        self.Q = np.zeros((GRID, GRID, 4))

    def select_action(self, state):
        """有 \epsion 概率选择随机动作, 有 1-\epsilon 概率选择最优动作
        """
        if random.random() < self.epsilon:
            return random.randint(0, 3)  # 随机选择动作
        else:
            return np.argmax(self.Q[state[0], state[1]])  # 选择最优动作
    
    def update(self, state, action, reward, next_state, done):
        """Q-learning 更新: Q(s,a) <- Q(s,a) + alpha * [reward + gamma * max_a' Q(s',a') - Q(s,a)]
        """
        # NOTE: 需要显式考虑终止条件
        td_target = reward + (0 if done else self.gamma * np.max(self.Q[next_state[0], next_state[1]]))
        td_error = td_target - self.Q[state[0], state[1], action]
        self.Q[state[0], state[1], action] += self.alpha * td_error

def run_episode(agent: QLearningAgent, max_steps=100, start_state=None, learn=True):
    """运行一个 episode, 返回总奖励
    """
    state = start_state if start_state is not None else random.choice(START_STATES)
    total_reward = 0.0
    for _ in range(max_steps):
        # agent 采样一次, 得到 (s, a, r, s', done)
        action_id = agent.select_action(state)
        action = ACTIONS[action_id]
        next_s = next_state(state, action)
        reward = get_reward(next_s)
        done = is_terminal(next_s)

        # 根据当前的一次采样, 更新 Q(s,a)
        if learn:
            agent.update(state, action_id, reward, next_s, done)
        total_reward += reward
        
        # 如果终止
        if done:
            break

        # state transition
        state = next_s

    return total_reward


agent = QLearningAgent(alpha=0.1, gamma=GAMMA, epsilon=0.1)

# 训练: 带 epsilon-greedy 探索, 即使策略收敛 reward 曲线也会波动
train_rewards = []
for episode in range(2000):
    reward = run_episode(agent)
    train_rewards.append(reward)

# 测试: 完全 greedy 策略, 不探索且不更新 Q 表
agent.epsilon = 0.0
test_rewards = []
for episode in range(100):
    reward = run_episode(agent, learn=False)
    test_rewards.append(reward)

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

axes[0].plot(train_rewards)
axes[0].set_xlabel('Episode')
axes[0].set_ylabel('Total Reward')
axes[0].set_title('Train')

axes[1].plot(test_rewards)
axes[1].set_xlabel('Episode')
axes[1].set_title('Test')

fig.suptitle('Q-learning on Grid World')
fig.tight_layout()
fig.savefig('src/chapter3_qlearning/qlearning_rewards.png')
