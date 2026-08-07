"""
Topic:
1. MP, MRP, MDP 定义及转换关系
2. 计算 MRP/MDP 中的 state value 的解析解
3. 利用 MC 估计 state value 的值
4. 占用度量定义, 利用 MC 估计占用度量
"""

import numpy as np
np.random.seed(0)

# --- MRP ---
# 计算 MRP 中一个 chain 的 discounted return
# 计算 MRP 下的 state values
# 状态转移矩阵
P = [
    [0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
    [0.5, 0.0, 0.5, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.6, 0.0, 0.4],
    [0.0, 0.0, 0.0, 0.0, 0.3, 0.7],
    [0.0, 0.2, 0.3, 0.5, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
]
P = np.array(P)

# 每一个状态的奖励的期望
rewards = [-1, -2, -2, 10, 1, 0]

# discounted factor
gamma = 0.5

def compute_return(start_idx, state_chain, gamma):
    G = 0
    for i in reversed(range(start_idx, len(state_chain))):  # 从后往前遍历计算 return
        G = gamma * G + rewards[state_chain[i] - 1]  # state 从 1 开始标号

    return G

# 定义状态: s1 -> s2 -> s3 -> s6
chain = [1, 2, 3, 6]
start_index = 0
G = compute_return(start_index, chain, gamma)
print("根据本序列计算得到回报为：%s。" % G)

def compute_state_value(P, rewards, gamma):
    states_num = P.shape[0]
    rewards = np.array(rewards).reshape((-1, 1)) 
    state_values = np.dot(np.linalg.inv(np.eye(states_num, states_num) - gamma * P), rewards)

    return state_values

state_values = compute_state_value(P, rewards, gamma)
print("MRP中每个状态价值分别为\n", state_values)

# --- MDP ---
# 定义一个 MDP <S, A, P, R, gamma>, 对 action 求期望后, MDP 可退化为 MRP
S = ["s1", "s2", "s3", "s4", "s5"]  # 状态集合
A = ["保持s1", "前往s1", "前往s2", "前往s3", "前往s4", "前往s5", "概率前往"]  # 动作集合
# 状态转移函数
P = {
    "s1-保持s1-s1": 1.0,
    "s1-前往s2-s2": 1.0,
    "s2-前往s1-s1": 1.0,
    "s2-前往s3-s3": 1.0,
    "s3-前往s4-s4": 1.0,
    "s3-前往s5-s5": 1.0,
    "s4-前往s5-s5": 1.0,
    "s4-概率前往-s2": 0.2,
    "s4-概率前往-s3": 0.4,
    "s4-概率前往-s4": 0.4,
}
# 奖励函数
R = {
    "s1-保持s1": -1,
    "s1-前往s2": 0,
    "s2-前往s1": -1,
    "s2-前往s3": -2,
    "s3-前往s4": -2,
    "s3-前往s5": 0,
    "s4-前往s5": 10,
    "s4-概率前往": 1,
}
gamma = 0.5  # 折扣因子
MDP = (S, A, P, R, gamma)

# 策略1,随机策略
Pi_1 = {
    "s1-保持s1": 0.5,
    "s1-前往s2": 0.5,
    "s2-前往s1": 0.5,
    "s2-前往s3": 0.5,
    "s3-前往s4": 0.5,
    "s3-前往s5": 0.5,
    "s4-前往s5": 0.5,
    "s4-概率前往": 0.5,
}
# 策略2
Pi_2 = {
    "s1-保持s1": 0.6,
    "s1-前往s2": 0.4,
    "s2-前往s1": 0.3,
    "s2-前往s3": 0.7,
    "s3-前往s4": 0.5,
    "s3-前往s5": 0.5,
    "s4-前往s5": 0.1,
    "s4-概率前往": 0.9,
}


# 把输入的两个字符串通过“-”连接,便于使用上述定义的P、R变量
def join(str1, str2):
    return str1 + '-' + str2

gamma = 0.5
# 转化后的MRP的状态转移矩阵
P_from_mdp_to_mrp = [
    [0.5, 0.5, 0.0, 0.0, 0.0],
    [0.5, 0.0, 0.5, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.5, 0.5],
    [0.0, 0.1, 0.2, 0.2, 0.5],
    [0.0, 0.0, 0.0, 0.0, 1.0],
]
P_from_mdp_to_mrp = np.array(P_from_mdp_to_mrp)
R_from_mdp_to_mrp = [-0.5, -1.5, -1.0, 5.5, 0]

V = compute_state_value(P_from_mdp_to_mrp, R_from_mdp_to_mrp, gamma)
print("MDP中每个状态价值分别为\n", V)

# --- MC ---
# 利用 MC 估计 state values
def sample(MDP, Pi, timestep_max, number):
    """使用蒙特卡洛采样 number 条轨迹。"""
    S, A, P, R, gamma = MDP
    episodes = []

    for i in range(number):
        episode = []
        timestep = 0
        s = S[np.random.randint(0, len(S) - 1)]

        while s != "s5" and timestep <= timestep_max:
            timestep += 1

            # 在当前 state 下 sample 一个 action
            valid_actions = []
            action_probs = []

            for a in A:
                key = join(s, a)

                if key in Pi:
                    valid_actions.append(a)
                    action_probs.append(Pi[key])

            action_probs = np.array(action_probs, dtype=np.float64)
            action_probs /= action_probs.sum()

            a = np.random.choice(valid_actions, p=action_probs).item()

            # 在当前 (state, action) 下 sample 下一个 state
            valid_next_states = []
            next_state_probs = []

            for next_s in S:
                transition_key = join(join(s, a), next_s)

                if transition_key in P:
                    valid_next_states.append(next_s)
                    next_state_probs.append(P[transition_key])

            next_state_probs = np.array(next_state_probs, dtype=np.float64)
            next_state_probs /= next_state_probs.sum()

            next_s = np.random.choice(valid_next_states, p=next_state_probs).item()

            # 记录当前的 step, 每一个都是 (s, a, r, s') 的四元组
            reward = R[join(s, a)]
            episode.append((s, a, reward, next_s))
            s = next_s

        episodes.append(episode)

    return episodes

def MC(states, episodes, gamma):
    """使用蒙特卡洛算法估计每一个 state value。"""
    # 根据传入的 states 列表构造 state_values 和 counts 的字典 (从 0 初始化)
    state_values = {key: 0 for key in states}
    counts = {key: 0 for key in states}

    # 依次遍历 episodes
    for episode in episodes:
        # 倒序遍历 episodes 中的每一个 step, 维护 discounted return G_t 并更新字典
        # 1. counts 字典: N = N + 1
        # 2. state_values 字典: V = V + 1 / N * (G_t - V), 即多次采样得到的 G_t 的均值, 根据大数定律, 随着 N 变大, 该值会趋近于期望
        discounted_return = 0
        for step in reversed(episode):
            state, action, reward, next_state = step
            discounted_return = discounted_return * gamma + reward

            counts[state] += 1
            state_values[state] += 1 / counts[state] * (discounted_return - state_values[state])

    return state_values


episodes = sample(MDP=MDP, Pi=Pi_1, timestep_max=20, number=1000)
print('第一条序列\n', episodes[0])
print('第二条序列\n', episodes[1])
print('第五条序列\n', episodes[4])

gamma = 0.5
state_values = MC(S, episodes, gamma)
print(state_values)

# --- 占用度量 ---
# 利用 MC 估计每一个 (s, a) 的占用度量
def occupancy(episodes, timestep_max, s, a, gamma):
    total_times = np.zeros(timestep_max)
    occur_times = np.zeros(timestep_max)

    for episode in episodes:
        for i, step in enumerate(episode):
            state, action, reward, next_state = step
            total_times[i] += 1

            if state == s and action == a:
                occur_times[i] += 1  # t 时刻访问到这个 (s, a) 的次数

    rho = 0
    for i in reversed(range(timestep_max)):
        if occur_times[i] != 0:
            rho += gamma ** i * occur_times[i] / total_times[i]

    return (1 - gamma) * rho

gamma = 0.5
timestep_max = 1000

episodes_1 = sample(MDP, Pi_1, timestep_max, 1000)
episodes_2 = sample(MDP, Pi_2, timestep_max, 1000)
rho_1 = occupancy(episodes_1, timestep_max, "s4", "概率前往", gamma)
rho_2 = occupancy(episodes_2, timestep_max, "s4", "概率前往", gamma)
print(rho_1, rho_2)