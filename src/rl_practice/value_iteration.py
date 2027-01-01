"""
Topic:
1. 使用 value iteration 算法 (DP) 计算 Bellman 最优策略的 value states。
"""
import numpy as np

GRID = 4
ACTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # 右、左、下、上
GAMMA = 0.99
STEP_REWARD = -0.01


# 三个函数约定 4 x 4 Grid World 环境
def is_terminal(s):
    return s == (3, 3) or s == (1, 1)  # G or X

def get_reward(s):
    if s == (3, 3): return 1.0   # goal
    if s == (1, 1): return -1.0  # trap
    return STEP_REWARD

def next_state(s, a):
    ns = (s[0] + a[0], s[1] + a[1])
    if 0 <= ns[0] < GRID and 0 <= ns[1] < GRID:
        return ns
    return s  # 撞墙

def value_iteration(n_iters=100):
    V = np.zeros((GRID, GRID))
    for it in range(n_iters):
        V_new = V.copy()
        for i in range(GRID):
            for j in range(GRID):
                s = (i, j)
                if is_terminal(s):
                    # NOTE: 奖励约定在 r(s, a), 进入 terminal 后 episode 结束, 没有未来, 因此 v(terminal) = 0
                    # V_new[i, j] = get_reward(s)
                    V_new[i, j] = 0.0  
                    continue
                # Bellman optimality
                values = []
                for a in ACTIONS:
                    ns = next_state(s, a)
                    r = get_reward(ns) if is_terminal(ns) else STEP_REWARD
                    values.append(r + GAMMA * V[ns[0], ns[1]])
                V_new[i, j] = max(values)
        V = V_new
    return V


# 从两个终点处开始向外扩散, 离终点越远越晚收敛
V = value_iteration(0)
print(V)

V = value_iteration(1)
print(V)

V = value_iteration(2)
print(V)

V = value_iteration(3)
print(V)

V = value_iteration(4)
print(V)

V = value_iteration(5)
print(V)

V = value_iteration(20)
print(V)

V = value_iteration(40)
print(V)