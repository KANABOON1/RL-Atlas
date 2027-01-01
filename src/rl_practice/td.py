"""
Topic:
1. 时序差分的两种算法: Sarsa 和 Q-Learning。
2. Sarsa 是 epsilon-greedy 的 on-policy 算法。
3. Q-Learning 的行为策略为 epsilon-greedy, 目标策略为 greedy, 因此是 off-policy 的算法。

Takeaways:
1. 不再与之前的动态规划相同, 时序差分面对的是无环境模型的场景。因此, 不能只保存 state value, 而是需要保存 action value, 进而才能选择出最优动作。
"""
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

def print_agent(agent, env, action_meaning, disaster=[], end=[]):
    for i in range(env.nrow):
        for j in range(env.ncol):
            if (i * env.ncol + j) in disaster:
                print('****', end=' ')
            elif (i * env.ncol + j) in end:
                print('EEEE', end=' ')
            else:
                a = agent.best_action(i * env.ncol + j)
                pi_str = ''
                for k in range(len(action_meaning)):
                    pi_str += action_meaning[k] if a[k] > 0 else 'o'
                print(pi_str, end=' ')
        print()

class CliffWalkingEnv:
    def __init__(self, ncol, nrow):
        self.nrow = nrow
        self.ncol = ncol
        self.x = 0  # 记录当前智能体位置的横坐标
        self.y = self.nrow - 1  # 记录当前智能体位置的纵坐标

    def step(self, action):  # 外部调用这个函数来改变当前位置
        # 4种动作, change[0]:上, change[1]:下, change[2]:左, change[3]:右。坐标系原点(0,0)
        # 定义在左上角
        change = [[0, -1], [0, 1], [-1, 0], [1, 0]]
        self.x = min(self.ncol - 1, max(0, self.x + change[action][0]))
        self.y = min(self.nrow - 1, max(0, self.y + change[action][1]))
        next_state = self.y * self.ncol + self.x
        reward = -1
        done = False
        if self.y == self.nrow - 1 and self.x > 0:  # 下一个位置在悬崖或者目标
            done = True
            if self.x != self.ncol - 1:
                reward = -100
        return next_state, reward, done

    def reset(self):  # 回归初始状态,坐标轴原点在左上角
        self.x = 0
        self.y = self.nrow - 1
        return self.y * self.ncol + self.x

# --- Sarsa & N-step Sarsa ---
class Sarsa:
    def __init__(self, epsilon, gamma, alpha, ncol, nrow, n_actions):
        self.Q_table = np.zeros([ncol * nrow, n_actions])
        self.epsilon = epsilon
        self.gamma = gamma
        self.alpha = alpha
        self.n_actions = n_actions

    def take_action(self, state):
        """根据 epilon-greedy 策略选择动作。"""
        if np.random.random() < self.epsilon:
            k = np.random.randint(0, self.n_actions)
        else:
            k = np.argmax(self.Q_table[state])
        return k

    def best_action(self, state):  # 用于打印策略
        Q_max = np.max(self.Q_table[state])
        a = [0 for _ in range(self.n_actions)]
        for i in range(self.n_actions):  # 若两个动作的价值一样,都会记录下来
            if self.Q_table[state, i] == Q_max:
                a[i] = 1
        return a
    
    def update(self, state, action, reward, done, next_state, next_action):
        """利用 Bellman 公式, 根据采样得到的一次 step 更新 Q 表。"""
        td_error = reward + self.gamma * self.Q_table[next_state][next_action] * (1 - done) - self.Q_table[state][action]
        self.Q_table[state][action] += self.alpha * td_error

class Nstep_Sarsa(Sarsa):
    def __init__(self, n, epsilon, gamma, alpha, ncol, nrow, n_actions):
        super().__init__(epsilon, gamma, alpha, ncol, nrow, n_actions)
        self.n = n
        self.state_buffer = []
        self.action_buffer = []
        self.reward_buffer = []

    def update(self, state, action, reward, done, next_state, next_action):
        self.state_buffer.append(state)
        self.action_buffer.append(action)
        self.reward_buffer.append(reward)

        # NOTE: 这两个 if block 如果上下置换, 则假设 buffer 中同一个 (s, a) 多次出现, 则会导致 Q(s, a) 的更新顺序改变
        # NOTE: 实验发现如果将 done 这个 block 放在前面优化会更稳定
        # 假设 buffer 中有 [(s, a), (s, a), (s, a)] 完全相同的 3 个 pairs, 
        # done block 放在前面时 Q(s, a) 加上 G 的顺序为 G2 -> G1 -> G0, 其中 G2 = r; n block 放在前面时 Q(s, a) 加上 G 的顺序为 G0 -> G2 -> G1。
        # 说明按照 n_step 的顺序更新 Q(s, a) 更加稳定。
        if done:
            # 如果这一步正好结束, 为了避免已经缓存的 steps 直接丢弃造成浪费, 因此即使不满 n 步也进行更新
            G = 0
            for i in reversed(range(len(self.state_buffer))):
                s = self.state_buffer[i]
                a = self.action_buffer[i]
                r = self.reward_buffer[i]

                G = self.gamma * G + r
                self.Q_table[s][a] += self.alpha * (G - self.Q_table[s][a])
            
            self.state_buffer.clear()
            self.action_buffer.clear()
            self.reward_buffer.clear()

            return

        if len(self.state_buffer) == self.n:
            G = self.Q_table[next_state][next_action] * (1 - done)
            for i in reversed(range(self.n)):
                G = self.gamma * G + self.reward_buffer[i]

            s = self.state_buffer.pop(0)
            a = self.action_buffer.pop(0)
            self.reward_buffer.pop(0)

            self.Q_table[s][a] += self.alpha * (G - self.Q_table[s][a])


np.random.seed(0)

ncol = 12
nrow = 4
n_actions = 4
epsilon = 0.1
gamma = 0.9
alpha = 0.1

env = CliffWalkingEnv(ncol, nrow)
# agent = Sarsa(epsilon, gamma, alpha, ncol, nrow, n_actions)
agent = Nstep_Sarsa(5, epsilon, gamma, alpha, ncol, nrow, n_actions)

num_episodes = 500
return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):

            state = env.reset()
            action = agent.take_action(state)
            done = False
            episode_return = 0
            while not done:
                # NOTE: 采样一步更新一次
                next_state, reward, done = env.step(action)
                next_action = agent.take_action(next_state)
                agent.update(state, action, reward, done, next_state, next_action)

                episode_return += reward
                state = next_state
                action = next_action

            return_list.append(episode_return)

            # 每 10 条序列打印一下这 10 条序列的平均回报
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
plt.title('Sarsa on {}'.format('Cliff Walking'))
plt.savefig("outputs/figures/rl_practice/td/sarsa.png")
plt.close()

action_meaning = ['^', 'v', '<', '>']
print('Sarsa算法最终收敛得到的策略为: ')
print_agent(agent, env, action_meaning, list(range(37, 47)), [47])


# --- Q-Learning ---
class QLearning:
    def __init__(self, epsilon, gamma, alpha, ncol, nrow, n_actions):
        self.Q_table = np.zeros([ncol * nrow, n_actions])
        self.epsilon = epsilon
        self.gamma = gamma
        self.alpha = alpha
        self.n_actions = n_actions

    def take_action(self, state):
        """根据 epilon-greedy 策略选择动作。"""
        if np.random.random() < self.epsilon:
            k = np.random.randint(0, self.n_actions)
        else:
            k = np.argmax(self.Q_table[state])
        return k

    def best_action(self, state):  # 用于打印策略
        Q_max = np.max(self.Q_table[state])
        a = [0 for _ in range(self.n_actions)]
        for i in range(self.n_actions):  # 若两个动作的价值一样,都会记录下来
            if self.Q_table[state, i] == Q_max:
                a[i] = 1
        return a

    def update(self, state, action, reward, done, next_state):
        """利用 Bellman 公式, 根据采样得到的一次 step 更新 Q 表。"""
        td_error = reward + self.gamma * np.max(self.Q_table[next_state]) * (1 - done) - self.Q_table[state][action]
        self.Q_table[state][action] += self.alpha * td_error


np.random.seed(0)

ncol = 12
nrow = 4
n_actions = 4
epsilon = 0.1
gamma = 0.9
alpha = 0.1

env = CliffWalkingEnv(ncol, nrow)
agent = QLearning(epsilon, gamma, alpha, ncol, nrow, n_actions)

num_episodes = 500
return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):
           
            state = env.reset()
            done = False
            episode_return = 0
            while not done:
                # NOTE: 采样一步更新一次
                action = agent.take_action(state)
                next_state, reward, done = env.step(action)
                agent.update(state, action, reward, done, next_state)

                episode_return += reward
                state = next_state

            return_list.append(episode_return)

            # 每 10 条序列打印一下这 10 条序列的平均回报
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
plt.title('Q-Learning on {}'.format('Cliff Walking'))
plt.savefig("outputs/figures/rl_practice/td/qlearning.png")
plt.close()

action_meaning = ['^', 'v', '<', '>']
print('Q-Learning 算法最终收敛得到的策略为: ')
print_agent(agent, env, action_meaning, list(range(37, 47)), [47])