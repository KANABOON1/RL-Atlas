"""
Topic:
1. RL 中的两个经典的动态规划算法: policy iteration 和 value iteration。
2. policy iteration: 利用 Bellman 期望方程, 策略评估和策略提升的循环。
3. value iteration: 利用 Bellman 最优方程进行迭代。可以看作是只进行了一轮的

Takeaways:
1. 这两种基于动态规划的算法由于直接使用 Bellman 公式, 不产生真实交互数据, 因此需要知道环境模型。
2. 上述两种算法均可以理论证明收敛性。
"""
import copy

# --- 悬崖行走环境定义 ---
class CliffWalkingEnv:
    """ 悬崖漫步环境"""
    def __init__(self, ncol=12, nrow=4):
        self.ncol = ncol  # 定义网格世界的列
        self.nrow = nrow  # 定义网格世界的行
        # 转移矩阵P[state][action] = [(p, next_state, reward, done)]包含下一个状态和奖励
        self.P = self.createP()

    def createP(self):
        """构造环境模型: <S, A, P, R, gamma>"""
        # 初始化
        P = [[[] for j in range(4)] for i in range(self.nrow * self.ncol)]
        # 4种动作, change[0]:上,change[1]:下, change[2]:左, change[3]:右。坐标系原点(0,0)
        # 定义在左上角
        change = [[0, -1], [0, 1], [-1, 0], [1, 0]]
        for i in range(self.nrow):
            for j in range(self.ncol):
                for a in range(4):
                    # 位置在悬崖或者目标状态, 因为无法继续交互, 任何动作奖励都为 0
                    if i == self.nrow - 1 and j > 0:
                        P[i * self.ncol + j][a] = [(1, i * self.ncol + j, 0, True)]
                        continue
                    # 其他位置
                    next_x = min(self.ncol - 1, max(0, j + change[a][0]))  # x 坐标控制在 [0, self.ncol - 1]
                    next_y = min(self.nrow - 1, max(0, i + change[a][1]))  # y 坐标控制在 [0, self.nrow - 1]
                    next_state = next_y * self.ncol + next_x
                    reward = -1
                    done = False
                    # 下一个位置在悬崖或者终点
                    if next_y == self.nrow - 1 and next_x > 0:
                        done = True
                        if next_x != self.ncol - 1:  # 下一个位置在悬崖
                            reward = -100
                    P[i * self.ncol + j][a] = [(1, next_state, reward, done)]
        return P

# --- 策略迭代算法 ---
# 通过策略评估和策略提升的循环, 得到最优策略
class PolicyIteration:

    def __init__(self, env, threshold, gamma):
        # 环境模型
        self.env = env

        # state values 的估计值
        self.state_values = [0] * self.env.ncol * self.env.nrow

        # 策略, 以随机策略进行初始化
        self.pi = [[0.25] * 4 for i in range(self.env.ncol * self.env.nrow)]

        self.threshold = threshold
        self.gamma = gamma

    def policy_evaluation(self):
        """策略评估: 在当前策略下, 计算每一个状态的状态价值。"""
        # 循环, 直到两次 S^k 和 S^{k-1} 相差的绝对值的最大值小于阈值 threshold
        # 首先初始化一个全 0 的 S^k
        while True:
            new_state_values = [0] * self.env.ncol * self.env.nrow
            max_diff = 0

            # 依次遍历每一个 state
            # 根据 Bellman 期望方程, 利用动态规划得到 s^k
            for state in range(self.env.ncol * self.env.nrow):
                for action in range(4):
                    for probability, next_state, reward, done in self.env.P[state][action]:
                        new_state_values[state] += self.pi[state][action] * probability * (
                            reward + self.gamma * self.state_values[next_state] * (1 - done)
                        )
                max_diff = max(max_diff, abs(new_state_values[state] - self.state_values[state]))

            self.state_values = new_state_values
            if max_diff < self.threshold:
                break

    def policy_improvement(self):
        """策略提升: 根据当前的状态价值, 选择最优策略 (greedy)。"""

        # 遍历每一个 state s
        # 根据 Bellman 方程计算所有 (s, a') 的 q 值
        # 选择 q 值最大的动作 (有可能有多个动作 q 值一样大, 则都选择)
        # 更新策略 pi 中对应当前状态 s 下的策略分布
        for state in range(self.env.ncol * self.env.nrow):
            action_values = []
            for action in range(4):
                action_value = 0
                for probability, next_state, reward, done in self.env.P[state][action]:
                    action_value += probability * (
                        reward + self.gamma * self.state_values[next_state] * (1 - done)
                    )
                action_values.append(action_value)

            max_action_value = max(action_values)
            best_action_count = action_values.count(max_action_value)
            self.pi[state] = [
                1 / best_action_count if action_value == max_action_value else 0
                for action_value in action_values
            ]

        return self.pi

    def policy_iteration(self):
        """策略评估与策略提升的循环, 最终收敛到一个最优策略。"""
        while True:
            self.policy_evaluation()
            old_pi = copy.deepcopy(self.pi)
            new_pi = self.policy_improvement()

            if new_pi == old_pi:
                # NOTE: 一旦两个策略相等就立刻可以判定 policy iteration 已经收敛
                # policy evaluation: 完全相同的 policy 必然对应完全相同的 state values
                # policy improvement: 完全相同的 state values 必然得到完全相同的 policy
                break

def print_agent(agent, action_meaning, disaster=[], end=[]):
    print("状态价值：")
    for i in range(agent.env.nrow):
        for j in range(agent.env.ncol):
            # 为了输出美观,保持输出6个字符
            print('%6.6s' % ('%.3f' % agent.state_values[i * agent.env.ncol + j]), end=' ')
        print()

    print("策略：")
    for i in range(agent.env.nrow):
        for j in range(agent.env.ncol):
            # 一些特殊的状态,例如悬崖漫步中的悬崖
            if (i * agent.env.ncol + j) in disaster:
                print('****', end=' ')
            elif (i * agent.env.ncol + j) in end:  # 目标状态
                print('EEEE', end=' ')
            else:
                a = agent.pi[i * agent.env.ncol + j]
                pi_str = ''
                for k in range(len(action_meaning)):
                    pi_str += action_meaning[k] if a[k] > 0 else 'o'
                print(pi_str, end=' ')
        print()


env = CliffWalkingEnv()
action_meaning = ['^', 'v', '<', '>']
theta = 0.001
gamma = 0.9
agent = PolicyIteration(env, theta, gamma)
agent.policy_iteration()
print_agent(agent, action_meaning, list(range(37, 47)), [47])

# --- 价值迭代算法 ---
class ValueIteration:

    def __init__(self, env, threshold, gamma):
        self.env = env
        self.state_values = [0] * self.env.ncol * self.env.nrow

        self.threshold = threshold
        self.gamma = gamma

        self.pi = [None for i in range(self.env.ncol * self.env.nrow)]

    def value_iteration(self):
        """利用 Bellman 最优公式迭代得到最优策略的 state values"""
        # 循环, 直到两次 S^k 和 S^{k-1} 相差的绝对值的最大值小于阈值 threshold
        while True:
            # 创建一个全 0 的新的 state_values
            new_state_values = [0] * self.env.ncol * self.env.nrow
            max_diff = 0

            # 遍历每一个 state s
            for state in range(self.env.ncol * self.env.nrow):
                # 根据 bellman 最优公式计算新的 state value, 存到新的 state_values 中
                action_values = []
                for action in range(4):
                    action_value = 0
                    for probability, next_state, reward, done in self.env.P[state][action]:
                        action_value += probability * (
                            reward + self.gamma * self.state_values[next_state] * (1 - done)
                        )

                    action_values.append(action_value)

                new_state_values[state] = max(action_values)
                max_diff = max(max_diff, abs(new_state_values[state] - self.state_values[state]))

            self.state_values = new_state_values

            if max_diff < self.threshold:
                break

        self.get_policy()

    def get_policy(self):
        """根据 state values 得到最优策略。"""

        for state in range(self.env.ncol * self.env.nrow):
            action_values = []
            for action in range(4):
                action_value = 0
                for probability, next_state, reward, done in self.env.P[state][action]:
                    action_value += probability * (
                        reward + self.gamma * self.state_values[next_state] * (1 - done)
                    )
                action_values.append(action_value)

            max_action_value = max(action_values)
            best_action_count = action_values.count(max_action_value)
            self.pi[state] = [
                1 / best_action_count if action_value == max_action_value else 0
                for action_value in action_values
            ]

        return self.pi


env = CliffWalkingEnv()
action_meaning = ['^', 'v', '<', '>']
theta = 0.001
gamma = 0.9
agent = ValueIteration(env, theta, gamma)
agent.value_iteration()
print_agent(agent, action_meaning, list(range(37, 47)), [47])

# --- 冰湖环境下测试 policy / value iteration ---
import gym
env = gym.make("FrozenLake-v1")  # 创建环境
env = env.unwrapped  # 解封装才能访问状态转移矩阵P
env.render()  # 环境渲染,通常是弹窗显示或打印出可视化的环境

holes = set()
ends = set()
for s in env.P:
    for a in env.P[s]:
        for s_ in env.P[s][a]:
            if s_[2] == 1.0:  # 获得奖励为1,代表是目标
                ends.add(s_[1])
            if s_[3] == True:
                holes.add(s_[1])
holes = holes - ends
print("冰洞的索引:", holes)
print("目标的索引:", ends)

for a in env.P[14]:  # 查看目标左边一格的状态转移信息
    print(env.P[14][a])

# 这个动作意义是 Gym 库针对冰湖环境事先规定好的
action_meaning = ['<', 'v', '>', '^']
theta = 1e-5
gamma = 0.9
agent = PolicyIteration(env, theta, gamma)
agent.policy_iteration()
print_agent(agent, action_meaning, [5, 7, 11, 12], [15])

agent = ValueIteration(env, theta, gamma)
agent.value_iteration()
print_agent(agent, action_meaning, [5, 7, 11, 12], [15])