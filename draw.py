# -*- coding: utf-8 -*-
# 画图（只画图，不调用 plt.show()）
import numpy as np
from matplotlib import pyplot as plt


# 函数9：画迭代轮数与损失函数的关系图（与实验八相同）
# 输入：loss_list，Logistic_Regression() 返回的损失列表
# 输出：无
def draw_loss(loss_list):
    epochs = np.arange(1, len(loss_list) + 1)
    plt.plot(epochs, loss_list)
    plt.xlabel('迭代轮数')
    plt.ylabel('平均对数损失')
    plt.grid(alpha=0.25)


# 函数10：画散点和多条分类线
# 输入：x，特征，形状 (m, 2)；y，标签，形状 (m,)；
#       w_list，多组参数，每组是 [w0, w1, w2]；label_list，每条分类线的图例文字
# 输出：无
def draw_lines(x, y, w_list, label_list):
    ax = plt.gca()
    for label, name, marker in [(0, '不疲劳', 'o'), (1, '疲劳', '^')]:
        points = x[y == label]
        ax.scatter(points[:, 0], points[:, 1], marker=marker, alpha=0.65, label=name)

    start, end = x[:, 0].min() - 0.5, x[:, 0].max() + 0.5
    drive_hours = np.array([start, end])
    for (w0, w1, w2), label in zip(w_list, label_list):
        if w2 != 0:
            sleep_hours = -(w0 + w1 * drive_hours) / w2
            ax.plot(drive_hours, sleep_hours, label=label)
        elif w1 != 0:
            ax.axvline(-w0 / w1, label=label)

    ax.set_xlim(start, end)
    ax.set_xlabel('连续驾驶时长（小时）')
    ax.set_ylabel('昨晚睡眠时长（小时）')
    ax.legend()
