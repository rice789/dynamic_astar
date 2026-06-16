"""
analyze.py - 从 SQLite 数据库读取训练数据，绘制对比曲线
"""

import sys
import matplotlib.pyplot as plt
from database import TrainingDatabase


def plot_run_curves(run_id):
    db = TrainingDatabase()
    episodes = db.get_episodes_by_run(run_id)
    if not episodes:
        print(f"未找到 run_id={run_id} 的数据")
        return
    ep_nums = [e[0] for e in episodes]
    rewards = [e[1] for e in episodes]
    steps = [e[2] for e in episodes]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    ax1.plot(ep_nums, rewards, label='Total Reward')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(ep_nums, steps, label='Steps', color='green')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.legend()
    ax2.grid(True)

    plt.suptitle(f'Training Run {run_id}')
    plt.tight_layout()
    plt.show()
    db.close()


if __name__ == "__main__":
    db = TrainingDatabase()
    try:
        runs = db.get_all_runs()
        print("已有的训练运行记录：")
        for r in runs:
            print(f"run_id: {r[0]}, 开始: {r[1]}, 结束: {r[2]}, 总回合: {r[3]}")
        if not runs:
            print("数据库为空，请先运行 main.py 进行训练")
            sys.exit(0)
        run_id = int(input("请输入要绘制的 run_id: "))
    finally:
        db.close()
    plot_run_curves(run_id)