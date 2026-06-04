#!/usr/bin/env python
# coding: utf-8

from __future__ import division
import numpy as np
from numpy.random import rand
import time
import os
import copy
from joblib import Parallel, delayed

# ══════════════════════════════════════════════════════════════
#  参数设定区（每次运行只需修改这里）
# ══════════════════════════════════════════════════════════════

q        = 3        # Potts 模型 q 值：依次设为 2, 3, 4, 5, 6, 8
N        = 40      # 格点尺寸 L×L：依次设为 32, 64, 100

eqSteps  = 5000     # 热化阶段 Wolff sweep 数
                    # Wolff 热化极快，5000 步已远超 Metropolis 的 10000 步效果
                    # 对大格点（N=100）或一阶系统（q≥5）可适当增至 8000

mcSteps  = 10000   # 采样阶段 Wolff sweep 总数
samples  = 10       # 每隔 samples 步保存一个构型
                    # → 每个温度共保存 mcSteps//samples = 10000 个构型
                    # Wolff 自关联时间 τ≈1~5 sweep，间隔10步保证充分独立

prob     = 0.005    # 温度间距
T_min    = 0.5      # 温度扫描起点
T_max    = 2.0      # 温度扫描终点

n_jobs   = 26       # 并行核心数，根据您的工作站CPU核心数调整

# ══════════════════════════════════════════════════════════════
#  温度列表生成
# ══════════════════════════════════════════════════════════════

# 用整数步进生成温度，避免浮点数累积误差导致位数不一致
# 文件名统一格式化为三位小数，例如 0.500, 0.505, ..., 2.000
T_train = [round(T_min + prob * i, 3)
           for i in range(int(round((T_max - T_min) / prob)) + 1)]
T_str_list = [f"{T:.3f}" for T in T_train]   # 统一三位小数字符串

print(f"q={q}, N={N}")
print(f"温度列表: {T_str_list}")
print(f"温度点数: {len(T_train)}")
print(f"每个温度保存构型数: {mcSteps // samples}")
print()

# ══════════════════════════════════════════════════════════════
#  数据保存目录
# ══════════════════════════════════════════════════════════════

save_dir = os.path.join('data', 'q' + str(q), 'data' + str(N))
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# ══════════════════════════════════════════════════════════════
#  辅助函数
# ══════════════════════════════════════════════════════════════

def initialState(N, q):
    """
    初始化格点，与原 Metropolis 代码保持完全一致：
    上半部分固定为自旋 1，下半部分随机，
    有助于系统在低温下更快进入有序相。
    """
    state = np.random.randint(q, size=(N, N)).astype(float)
    state[0:int(N / 2)] = np.float64(1)
    return state

# ══════════════════════════════════════════════════════════════
#  Potts 类（Wolff 团簇算法）
# ══════════════════════════════════════════════════════════════

class potts():
    """Simulating the Potts model using the Wolff cluster algorithm."""

    def wolff_move(self, config, N, beta, q):
        """
        单次 Wolff cluster flip：
          1. 随机选取种子格点，记录其自旋 seed_spin
          2. 以概率 p_add = 1 - exp(-beta) 将同自旋近邻递归加入团簇
          3. 将整个团簇统一翻转为一个新的随机自旋（≠ seed_spin）
        算法满足细致平衡，无需额外的接受/拒绝步骤。
        在临界点附近，Wolff 的动力学指数 z≈0.25，
        远优于 Metropolis 的 z≈2，极大消除临界慢化。
        """
        # 1. 随机选取种子
        seed_i    = np.random.randint(N)
        seed_j    = np.random.randint(N)
        seed_spin = config[seed_i, seed_j]

        # 2. 初始化团簇（布尔矩阵）与随机口袋
        cluster = np.zeros((N, N), dtype=bool)
        cluster[seed_i, seed_j] = True
        pocket  = [(seed_i, seed_j)]

        p_add     = 1.0 - np.exp(-beta)   # Wolff 键连接概率
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        # 3. 生长团簇（随机口袋算法，等价于 BFS 但顺序随机）
        while pocket:
            # 从口袋随机取出一个格点（O(1) swap-and-pop）
            idx  = np.random.randint(len(pocket))
            i, j = pocket[idx]
            pocket[idx] = pocket[-1]
            pocket.pop()

            for di, dj in neighbors:
                ni, nj = (i + di) % N, (j + dj) % N
                if not cluster[ni, nj] and config[ni, nj] == seed_spin:
                    if rand() < p_add:
                        cluster[ni, nj] = True
                        pocket.append((ni, nj))

        # 4. 翻转团簇至新自旋（严格保证 new_spin ≠ seed_spin）
        new_spin = np.random.randint(q - 1)
        if new_spin >= seed_spin:
            new_spin += 1

        config[cluster] = new_spin
        return config


rm = potts()

# ══════════════════════════════════════════════════════════════
#  单温度主函数
# ══════════════════════════════════════════════════════════════

def main(T, T_str):
    beta   = 1.0 / T
    config = initialState(N, q)
    start  = time.time()

    # ── 热化阶段：让系统充分弛豫到平衡态 ──────────────
    for _ in range(eqSteps):
        rm.wolff_move(config, N, beta, q)

    # ── 采样阶段 ────────────────────────────────────────
    b_test = []
    for i in range(mcSteps):
        rm.wolff_move(config, N, beta, q)

        if i % samples == 0:
            x = copy.deepcopy(config)

            # 自旋重标记（与原 Metropolis 代码保持一致）：
            # 将占比最多的自旋重标记为 1.0，保证不同温度的构型
            # 在主导自旋的编号上具有可比性
            l    = sorted([(np.sum(x == s), s) for s in set(x.flat)])
            mask = (x == 1.0)
            x[x == l[-1][1]] = 1.0
            x[mask]          = l[-1][1]

            b_test.append(copy.deepcopy(x))

    end = time.time()
    print('T=%s  构型数=%d  Running time: %.1f Seconds'
          % (T_str, len(b_test), end - start))

    # 文件名使用统一三位小数格式，例如 0.500.npy, 1.135.npy
    save_path = os.path.join(save_dir, T_str + '.npy')
    np.save(save_path, b_test)
    return T_str


# ══════════════════════════════════════════════════════════════
#  并行运行所有温度
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    Parallel(n_jobs=n_jobs)(
        delayed(main)(T, T_str) for T, T_str in zip(T_train, T_str_list)
    )
