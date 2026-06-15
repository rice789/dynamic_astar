"""
main.py - 训练融合 A* 与 DQN 的智能体，在动态环境中学习避障寻路
支持通过 GUI 配置环境参数和算法超参数
"""

import os
import sys
import warnings
import torch
import matplotlib.pyplot as plt

# 屏蔽 pygame 的 pkg_resources 警告
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")

from environment import GridWorld
from dqn_agent import DQNAgent
from fusion_controller import FusionController
from visualizer import Visualizer
from config import *
from database import TrainingDatabase
from config_gui import ConfigWindow

# ====================== 安全创建模型目录 ======================
def ensure_model_dir(dirname="models"):
    """安全创建模型目录，若存在同名文件则删除后重建"""
    if os.path.exists(dirname):
        if os.path.isfile(dirname):
            print(f"警告：发现同名文件 '{dirname}'，正在删除并创建目录...")
            os.remove(dirname)
            os.makedirs(dirname, exist_ok=True)
    else:
        os.makedirs(dirname, exist_ok=True)

ensure_model_dir("models")

# ====================== 获取用户配置（可选）======================
use_gui = True   # 设为 False 可跳过 GUI，直接使用 config.py 中的参数
gui_params = None

if use_gui:
    config_win = ConfigWindow()
    gui_params = config_win.get_params()
    if not gui_params:   # 用户取消了配置
        print("用户取消配置，退出程序。")
        sys.exit(0)

    # 将 GUI 参数应用到全局配置（供后续模块使用）
    GRID_SIZE = gui_params['grid_size']
    START_POINT = gui_params['start']
    GOAL_POINT = gui_params['goal']
    NUM_STATIC_OBS = gui_params['num_static_obs']
    NUM_DYNAMIC_OBS = gui_params['num_dynamic_obs']
    DYNAMIC_OBS_MOVE_INTERVAL = gui_params['dyn_move_interval']
    FPS = gui_params['fps']
    LEARNING_RATE = gui_params['learning_rate']
    GAMMA = gui_params['gamma']
    EPSILON_DECAY = gui_params['epsilon_decay']
    BATCH_SIZE = gui_params['batch_size']
    TRAIN_EPISODES = gui_params['train_episodes']   # 训练回合数

    # 重新计算状态维度（因为网格大小可能改变）
    STATE_DIM = GRID_SIZE * GRID_SIZE

    # 更新 config 模块中的相关变量（供其他模块使用，例如 fusion_controller 中的 ASTAR_ALLOW_DIAGONAL 等）
    # 注意：由于已经 from config import *，直接修改全局变量即可生效（但模块内再次导入不会变，所以最好在本次运行中不再依赖 config 中的变量）
    # 简单处理：后续环境创建直接使用这些变量，不依赖 config 模块内值

# ====================== 初始化环境 ======================
# 创建环境并应用 GUI 参数（如果存在）
env = GridWorld(width=GRID_SIZE, height=GRID_SIZE)
if gui_params:
    env.reconfigure(gui_params)

# ====================== 初始化智能体、控制器、可视化 ======================
agent = DQNAgent(STATE_DIM, ACTION_DIM)
controller = FusionController(env, agent)

# 创建可视化窗口，传入网格大小以便自适应
viz = Visualizer(grid_size=GRID_SIZE) if RENDER_TRAIN else None

# ====================== 数据库初始化 ======================
db = None
run_id = None
if USE_DATABASE:
    db = TrainingDatabase(DATABASE_PATH)
    # 收集超参数快照
    hyperparams_dict = {
        'LEARNING_RATE': LEARNING_RATE,
        'GAMMA': GAMMA,
        'EPSILON_START': EPSILON_START,
        'EPSILON_END': EPSILON_END,
        'EPSILON_DECAY': EPSILON_DECAY,
        'BATCH_SIZE': BATCH_SIZE,
    }
    config_snapshot = {
        'GRID_SIZE': GRID_SIZE,
        'NUM_DYNAMIC_OBS': NUM_DYNAMIC_OBS,
        'NUM_STATIC_OBS': NUM_STATIC_OBS,
        'MAX_STEPS_PER_EPISODE': MAX_STEPS_PER_EPISODE,
        'DYNAMIC_OBS_MOVE_INTERVAL': DYNAMIC_OBS_MOVE_INTERVAL,
        'FPS': FPS,
        **hyperparams_dict
    }
    run_id = db.start_run(total_episodes=TRAIN_EPISODES, config_snapshot=config_snapshot)
    db.save_hyperparams(run_id, hyperparams_dict)
    print(f"数据库记录已启动，run_id = {run_id}")

# ====================== 记录数据 ======================
episode_rewards = []
episode_steps = []

# ====================== 训练主循环 ======================
print("开始训练...")
for ep in range(TRAIN_EPISODES):
    state = env.reset()
    total_reward = 0.0
    step_count = 0
    done = False

    while not done:
        action = controller.get_action(state, eval_mode=False)
        next_state, reward, done = env.step(action)

        agent.memory.push(state, action, reward, next_state, done)
        agent.train_step()
        agent.update_epsilon()

        state = next_state
        total_reward += reward
        step_count += 1

        # 可视化
        if viz is not None:
            viz.draw(
                env=env,
                path=controller.last_astar_path,
                agent_pos=env.agent_pos,
                start=env.start,
                goal=env.goal,
                reached_goal=done,
                extra_info=f"Ep:{ep} Step:{step_count} Rwd:{total_reward:.1f} Eps:{agent.epsilon:.2f}",
                fps=FPS
            )
            ev = viz.handle_events()
            if ev is False:
                viz.close()
                if db:
                    db.close()
                sys.exit(0)
            elif ev == 'reset':
                break

    # Episode 结束，记录数据
    episode_rewards.append(total_reward)
    episode_steps.append(step_count)
    print(f"Episode {ep:3d} | Reward: {total_reward:7.2f} | Steps: {step_count:3d} | Epsilon: {agent.epsilon:.3f}")

    # 保存到数据库
    if USE_DATABASE and db and run_id:
        db.save_episode(run_id, ep, total_reward, step_count, agent.epsilon)

    # 定期保存模型
    if ep % SAVE_MODEL_FREQ == 0 and ep > 0:
        torch.save(agent.policy_net.state_dict(), f"models/dqn_ep{ep}.pth")
        print(f"  模型已保存至 models/dqn_ep{ep}.pth")

# ====================== 保存最终模型 ======================
final_model_path = "models/dqn_final.pth"
torch.save(agent.policy_net.state_dict(), final_model_path)
print("训练完成，最终模型保存至", final_model_path)

# 更新数据库中的结束时间和模型路径
if USE_DATABASE and db and run_id:
    db.end_run(run_id, model_final_path=final_model_path)
    db.close()
    print("训练数据已保存到数据库")

# ====================== 绘制训练曲线 ======================
if episode_rewards:
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards, color='blue')
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Training Reward Curve")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(episode_steps, color='green')
    plt.xlabel("Episode")
    plt.ylabel("Steps per Episode")
    plt.title("Episode Length")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=150)
    print("训练曲线已保存为 training_curve.png")
    if RENDER_TRAIN:
        plt.show()
else:
    print("无训练数据，跳过绘图")

# ====================== 清理 ======================
if viz is not None:
    import time
    time.sleep(2)
    viz.close()