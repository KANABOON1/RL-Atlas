"""
Topic:
1. 多臂老虎机, 因为不存在状态信息因此是最简单的 "和环境交互中的学习" 的形式。相当于没有 state 的 Q-Learning 的特例。

Takeaways:
- (decaying) epsilon-greedy 
- ucb
- thompson samping
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

def plot_results(solvers, solver_names, filename):
    """生成累积懊悔随时间变化的图像。输入solvers是一个列表,列表中的每个元素是一种特定的策略。
    而solver_names也是一个列表,存储每个策略的名称"""
    fig, ax = plt.subplots()
    for idx, solver in enumerate(solvers):
        time_list = range(len(solver.regrets))
        ax.plot(time_list, solver.regrets, label=solver_names[idx])
    ax.set_xlabel('Time steps')
    ax.set_ylabel('Cumulative regrets')
    ax.set_title('%d-armed bandit' % solvers[0].bandit.K)
    ax.legend()

    output_dir = Path('outputs/figures/rl_practice/mab')
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    plt.close(fig)


class BernoulliBandit:
    """多臂老虎机模型。"""
    def __init__(self, K):
        self.probs = np.random.uniform(size=K)  # 随机生成 K 个 [0 ~ 1] 的数, 作为摇动每一根拉杆的获奖概率

        self.best_idx = np.argmax(self.probs)
        self.best_prob = self.probs[self.best_idx]
        self.K = K

    def step(self, k):
        """当玩家摇动了 k 号拉杆后, 判断是否获奖"""
        if np.random.rand() < self.probs[k]:
            return 1
        else:
            return 0

class Solver:
    def __init__(self, bandit):
        self.bandit = bandit
        self.counts = np.zeros(bandit.K)
        self.regret = 0
        self.actions = []
        self.regrets = []

    def update_regret(self, k):
        self.regret += self.bandit.best_prob - self.bandit.probs[k]
        self.regrets.append(self.regret)

    def run_one_step(self):
        raise NotImplementedError

    def run(self, num_steps: int):
        # 运行多臂老虎机 num_steps 次
        for _ in range(num_steps):
            k = self.run_one_step()
            self.counts[k] += 1
            self.actions.append(k)
            self.update_regret(k)


class EpsilonGreedy(Solver):
    """epsilon-greedy 算法, 平衡探索与利用。"""
    def __init__(self, bandit, epsilon=0.01, init_prob=1.0):
        super(EpsilonGreedy, self).__init__(bandit)
        self.epsilon = epsilon
        self.estimates = np.array([init_prob] * self.bandit.K)

    def run_one_step(self):
        if np.random.random() < self.epsilon:
            k = np.random.randint(0, self.bandit.K)
        else:
            k = np.argmax(self.estimates)

        reward = self.bandit.step(k)

        # NOTE: 由于多臂老虎机没有状态, 因此直接即时奖励就作为累积回报
        alpha = 1 / (self.counts[k] + 1)
        self.estimates[k] += alpha * (reward - self.estimates[k])
        return k


class DecayingEpsilonGreedy(Solver):
    def __init__(self, bandit, init_prob=1.0):
        super(DecayingEpsilonGreedy, self).__init__(bandit)
        self.estimates = np.array([init_prob] * self.bandit.K)
        self.total_count = 0

    def run_one_step(self):
        self.total_count += 1
        if np.random.random() < 1 / self.total_count:
            k = np.random.randint(0, self.bandit.K)
        else:
            k = np.argmax(self.estimates)

        reward = self.bandit.step(k)
        alpha = 1 / (self.counts[k] + 1)
        self.estimates[k] += alpha * (reward - self.estimates[k])
        return k

class UCB(Solver):
    def __init__(self, bandit, coef, init_prob=1.0):
        super(UCB, self).__init__(bandit)
        self.estimates = np.array([init_prob] * self.bandit.K)
        self.coef = coef
        self.total_count = 0

    def run_one_step(self):
        # 根据置信上界选择最优动作, 自动平衡每一个动作的探索与利用
        self.total_count += 1
        ucb = self.estimates + self.coef * np.sqrt(np.log(self.total_count) / (2 * (self.counts + 1)))
        k = np.argmax(ucb)

        reward = self.bandit.step(k)
        alpha = 1 / (self.counts[k] + 1)
        self.estimates[k] += alpha * (reward - self.estimates[k])
        return k

class ThompsonSampling(Solver):
    def __init__(self, bandit):
        super(ThompsonSampling, self).__init__(bandit)
        # NOTE: 在 thompson 采样中, 不需要再维护获奖概率的点估计, 而是维护获奖概率的 beta 分布
        # self.estimates = np.array([init_prob] * self.bandit.K)
        self._alpha = np.ones(self.bandit.K)
        self._beta = np.ones(self.bandit.K)

    def run_one_step(self):
        samples = np.random.beta(self._alpha, self._beta)
        k = np.argmax(samples)
        reward = self.bandit.step(k)

        self._alpha[k] += reward
        self._beta[k] += (1 - reward)
        return k

# 创建 K-臂老虎机
K = 10
np.random.seed(1)
bandit_10_arm = BernoulliBandit(K)
print("随机生成了一个%d臂伯努利老虎机" % K)
print("获奖概率最大的拉杆为%d号,其获奖概率为%.4f" % (bandit_10_arm.best_idx, bandit_10_arm.best_prob))

# epsilon-greedy 算法测试多个 epsilons
np.random.seed(0)
epsilons = [1e-4, 0.01, 0.1, 0.25, 0.5]
epsilon_greedy_solver_list = [
    EpsilonGreedy(bandit_10_arm, epsilon=e) for e in epsilons
]
epsilon_greedy_solver_names = ["epsilon={}".format(e) for e in epsilons]
for solver in epsilon_greedy_solver_list:
    solver.run(5000)

plot_results(
    epsilon_greedy_solver_list,
    epsilon_greedy_solver_names,
    'epsilon_greedy.png',
)

# decaying epsilon-greedy 算法
np.random.seed(0)
decaying_epsilon_greedy_solver = DecayingEpsilonGreedy(bandit_10_arm)
decaying_epsilon_greedy_solver.run(5000)
print('epsilon值衰减的贪婪算法的累积懊悔为:', decaying_epsilon_greedy_solver.regret)
plot_results(
    [decaying_epsilon_greedy_solver],
    ["DecayingEpsilonGreedy"],
    'decaying_epsilon_greedy.png',
)

# ucb 算法
np.random.seed(0)
ucb_solver = UCB(bandit_10_arm, coef=1)
ucb_solver.run(5000)
print('上置信界算法的累积懊悔为：', ucb_solver.regret)
plot_results([ucb_solver], ["UCB"], 'ucb.png')

# thompson sampling 算法
np.random.seed(0)
thompson_sampling_solver = ThompsonSampling(bandit_10_arm)
thompson_sampling_solver.run(5000)
print('汤普森采样算法的累积懊悔为：', thompson_sampling_solver.regret)
plot_results([thompson_sampling_solver], ["ThompsonSampling"], "thompson_samping.png")