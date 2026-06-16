"""
main.py - 融合 A* 与 DQN 的智能体寻路避障系统

用法:
  # 使用自定义路线图（加载地图 + 融合避障）
  python main.py --map maps/simple.json
  python main.py --map maps/maze.txt --num-dynamic 5
  python main.py --map maps/custom.txt --start 0 0 --goal 24 24 --diagonal

  # 原有训练模式（不带 --map 时保留原行为）
  python main.py
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import torch
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")

from environment import GridWorld
from dqn_agent import DQNAgent
from fusion_controller import FusionController
from visualizer import Visualizer
from config import *
from database import TrainingDatabase
from config_gui import ConfigWindow


# ──────────────────────────────────────────────
# 辅助函数
# ──────────────────────────────────────────────

def ensure_model_dir(dirname="models"):
    if os.path.exists(dirname):
        if os.path.isfile(dirname):
            print(f"警告：发现同名文件 '{dirname}'，正在删除并创建目录...")
            os.remove(dirname)
            os.makedirs(dirname, exist_ok=True)
    else:
        os.makedirs(dirname, exist_ok=True)


def _load_map_to_env(filepath, start=None, goal=None, num_dynamic=3):
    """加载自定义路线图，创建 GridWorld 环境（静态障碍物 + 可选动态障碍物）

    返回: (env, grid, start_pos, goal_pos)
    """
    from pathfinder import load_map

    grid, map_start, map_goal, extra = load_map(filepath)
    rows, cols = grid.shape

    start_pos = tuple(start) if start else map_start
    goal_pos = tuple(goal) if goal else map_goal

    # 校验
    if not (0 <= start_pos[0] < rows and 0 <= start_pos[1] < cols):
        raise ValueError(f"起点 {start_pos} 超出地图范围 ({rows}x{cols})")
    if not (0 <= goal_pos[0] < rows and 0 <= goal_pos[1] < cols):
        raise ValueError(f"终点 {goal_pos} 超出地图范围 ({rows}x{cols})")
    if grid[start_pos] == 1:
        raise ValueError(f"起点 {start_pos} 在障碍物上！")
    if grid[goal_pos] == 1:
        raise ValueError(f"终点 {goal_pos} 在障碍物上！")

    # 手动创建 GridWorld（绕过 __init__ 中的 reset，避免使用 config 默认坐标）
    env = object.__new__(GridWorld)
    env.width = cols
    env.height = rows
    env.start = start_pos
    env.goal = goal_pos
    env.static_obstacles = set()
    env.dynamic_obstacles = []
    env.num_static_obs = NUM_STATIC_OBS
    env.num_dynamic_obs = num_dynamic
    env.dyn_move_interval = DYNAMIC_OBS_MOVE_INTERVAL
    env.dyn_move_counter = 0
    env.agent_pos = list(start_pos)
    env.steps = 0
    env.done = False

    # 用自定义地图填充静态障碍物
    obs_coords = np.argwhere(grid == 1)
    for r, c in obs_coords:
        env.static_obstacles.add((int(r), int(c)))
    env.num_static_obs = len(env.static_obstacles)

    # 生成动态障碍物（避开静态障碍物、起点、终点）
    if num_dynamic > 0:
        _generate_dynamic_manual(env)
    env.num_dynamic_obs = len(env.dynamic_obstacles)

    print(f"[OK] 加载地图: {filepath}  ({rows}x{cols})")
    print(f"     起点: {start_pos}  终点: {goal_pos}  静态障碍物: {len(env.static_obstacles)}  动态障碍物: {num_dynamic}")
    return env, grid, start_pos, goal_pos


def _generate_dynamic_manual(env):
    """在自定义地图上生成动态障碍物（避开静态障碍物、起点、终点）"""
    import random
    env.dynamic_obstacles.clear()
    count = 0
    max_attempts = env.num_dynamic_obs * 100
    attempts = 0
    while count < env.num_dynamic_obs and attempts < max_attempts:
        x = random.randint(0, env.width - 1)
        y = random.randint(0, env.height - 1)
        if not env.is_obstacle(x, y, ignore_dynamic=True) and (x, y) != env.start and (x, y) != env.goal:
            vx = random.choice([-1, 1])
            vy = random.choice([-1, 1])
            env.dynamic_obstacles.append([x, y, vx, vy])
            count += 1
        attempts += 1
    env.num_dynamic_obs = len(env.dynamic_obstacles)


def load_model(agent, model_path):
    """加载预训练模型"""
    if not os.path.exists(model_path):
        print(f"[FAIL] 模型文件不存在: {model_path}")
        return False
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        if isinstance(checkpoint, dict) and 'policy_net' in checkpoint:
            agent.policy_net.load_state_dict(checkpoint['policy_net'])
        else:
            agent.policy_net.load_state_dict(checkpoint)
        agent.policy_net.eval()
        print(f"[OK] 模型加载成功: {model_path}")
        return True
    except Exception as e:
        print(f"[FAIL] 加载模型失败: {e}")
        return False


# ──────────────────────────────────────────────
# 评估模式：在自定义地图上用融合控制器运行
# ──────────────────────────────────────────────

def run_evaluation(env, agent, viz=None, fps=FPS, max_steps=500, diagonal=False):
    """在给定环境上运行融合控制器（A* + DQN）评估"""
    controller = FusionController(env, agent, diagonal=diagonal)
    state = env.reset()
    total_reward = 0.0
    step_count = 0
    done = False
    reached_goal = False

    print("\n开始融合避障...")
    while not done and step_count < max_steps:
        action = controller.get_action(state, eval_mode=True)
        next_state, reward, done = env.step(action)
        state = next_state
        total_reward += reward
        step_count += 1

        if tuple(env.agent_pos) == env.goal:
            reached_goal = True
            done = True

        if viz:
            viz.draw(
                env=env,
                path=controller.last_astar_path,
                agent_pos=env.agent_pos,
                start=env.start,
                goal=env.goal,
                reached_goal=reached_goal,
                extra_info=f"Step:{step_count} Rwd:{total_reward:.1f}",
                fps=fps if not reached_goal else 5,  # 到达后慢放
            )
            ev = viz.handle_events()
            if ev is False:
                viz.close()
                sys.exit(0)

    if reached_goal:
        print(f"[OK] 到达目标！步数: {step_count}, 奖励: {total_reward:.2f}")
    else:
        print(f"[FAIL] 未到达目标（步数: {step_count}, 奖励: {total_reward:.2f}）")

    if viz and reached_goal:
        time.sleep(2)
    return reached_goal, step_count, total_reward


# ──────────────────────────────────────────────
# 训练模式（原有逻辑）
# ──────────────────────────────────────────────

def run_training(env, agent, viz=None, live_curve=True, diagonal=False):
    """训练循环，支持实时曲线"""
    controller = FusionController(env, agent, diagonal=diagonal)

    db = None
    run_id = None
    if USE_DATABASE:
        db = TrainingDatabase(DATABASE_PATH)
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

    episode_rewards = []
    episode_steps = []

    # 实时曲线初始化
    if live_curve:
        plt.ion()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle('Training Progress (Live)', fontsize=14)
        line1, = ax1.plot([], [], 'b-', linewidth=1.5)
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Total Reward')
        ax1.set_title('Reward Curve')
        ax1.grid(True, alpha=0.3)
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Steps')
        ax2.set_title('Episode Length')
        line2, = ax2.plot([], [], 'g-', linewidth=1.5)
        ax2.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.show()
        fig.canvas.draw()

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

        episode_rewards.append(total_reward)
        episode_steps.append(step_count)
        print(f"Episode {ep:3d} | Reward: {total_reward:7.2f} | Steps: {step_count:3d} | Epsilon: {agent.epsilon:.3f}")

        # 更新实时曲线
        if live_curve:
            line1.set_data(range(len(episode_rewards)), episode_rewards)
            line2.set_data(range(len(episode_steps)), episode_steps)
            ax1.relim()
            ax1.autoscale_view()
            ax2.relim()
            ax2.autoscale_view()
            fig.canvas.draw()
            fig.canvas.flush_events()

        if USE_DATABASE and db and run_id:
            db.save_episode(run_id, ep, total_reward, step_count, agent.epsilon)

        if ep % SAVE_MODEL_FREQ == 0 and ep > 0:
            torch.save(agent.policy_net.state_dict(), f"models/dqn_ep{ep}.pth")
            print(f"  模型已保存至 models/dqn_ep{ep}.pth")

    final_model_path = "models/dqn_final.pth"
    torch.save(agent.policy_net.state_dict(), final_model_path)
    print("训练完成，最终模型保存至", final_model_path)

    if USE_DATABASE and db and run_id:
        db.end_run(run_id, model_final_path=final_model_path)
        db.close()
        print("训练数据已保存到数据库")

    # 保存最终曲线图
    if episode_rewards:
        plt.ioff()
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.plot(episode_rewards, color='blue')
        ax1.set_xlabel("Episode")
        ax1.set_ylabel("Total Reward")
        ax1.set_title("Training Reward Curve")
        ax1.grid(True)
        ax2.plot(episode_steps, color='green')
        ax2.set_xlabel("Episode")
        ax2.set_ylabel("Steps per Episode")
        ax2.set_title("Episode Length")
        ax2.grid(True)
        fig2.tight_layout()
        fig2.savefig("training_curve.png", dpi=150)
        print("训练曲线已保存为 training_curve.png")
        if RENDER_TRAIN and not live_curve:
            fig2.show()
        if live_curve:
            try:
                plt.close(fig)
            except NameError:
                pass
    else:
        print("无训练数据，跳过绘图")


# ──────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='融合 A* 与 DQN 的智能体寻路避障系统',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('--map', '-m', type=str, default=None,
                        help='自定义路线图文件路径 (.txt / .json)')
    parser.add_argument('--start', type=int, nargs=2, default=None,
                        metavar=('ROW', 'COL'),
                        help='起点坐标 行 列 (覆盖地图中的起点)')
    parser.add_argument('--goal', type=int, nargs=2, default=None,
                        metavar=('ROW', 'COL'),
                        help='终点坐标 行 列 (覆盖地图中的终点)')
    parser.add_argument('--num-dynamic', type=int, default=3,
                        help='动态障碍物数量（默认 3）')
    parser.add_argument('--diagonal', action='store_true',
                        help='允许 A* 对角线移动')
    parser.add_argument('--model', type=str, default='models/dqn_final.pth',
                        help='预训练 DQN 模型路径')
    parser.add_argument('--eval', action='store_true',
                        help='评估模式：加载预训练模型运行，不训练')
    parser.add_argument('--no-render', action='store_true',
                        help='不显示可视化窗口')
    parser.add_argument('--gui', action='store_true',
                        help='使用 GUI 配置（仅在不指定 --map 时有效）')

    args = parser.parse_args()

    # ── 模式1: 使用自定义路线图 ──
    if args.map:
        ensure_model_dir("models")

        # 加载自定义地图到环境
        env, grid, start_pos, goal_pos = _load_map_to_env(
            args.map, args.start, args.goal, args.num_dynamic
        )

        # 更新状态维度
        state_dim = env.width * env.height
        action_dim = 4

        # 创建 DQN 智能体
        agent = DQNAgent(state_dim, action_dim)
        model_loaded = load_model(agent, args.model)

        # 模型加载失败 → 快速训练适配
        if not model_loaded:
            print("[INFO] 无可用模型（尺寸不匹配或文件缺失），执行快速训练适配...")
            TRAIN_EPISODES_LOCAL = 50
            controller = FusionController(env, agent, diagonal=args.diagonal)

            # 实时训练曲线
            live_curve = not args.no_render
            if live_curve:
                plt.ion()
                fig_q, (ax_r, ax_s) = plt.subplots(1, 2, figsize=(10, 4))
                fig_q.suptitle(f'Quick Training ({grid.shape[0]}x{grid.shape[1]})', fontsize=13)
                lr, = ax_r.plot([], [], 'b-')
                ax_r.set_xlabel('Episode'); ax_r.set_ylabel('Reward')
                ax_r.grid(True, alpha=0.3)
                ls, = ax_s.plot([], [], 'g-')
                ax_s.set_xlabel('Episode'); ax_s.set_ylabel('Steps')
                ax_s.grid(True, alpha=0.3)
                fig_q.tight_layout()
                fig_q.show()
                fig_q.canvas.draw()
                q_rewards, q_steps = [], []

            for ep in range(TRAIN_EPISODES_LOCAL):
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

                if live_curve:
                    q_rewards.append(total_reward)
                    q_steps.append(step_count)
                    lr.set_data(range(len(q_rewards)), q_rewards)
                    ls.set_data(range(len(q_steps)), q_steps)
                    ax_r.relim(); ax_r.autoscale_view()
                    ax_s.relim(); ax_s.autoscale_view()
                    fig_q.canvas.draw()
                    fig_q.canvas.flush_events()

                if (ep + 1) % 10 == 0:
                    print(f"  快速训练 Ep {ep+1:3d}/{TRAIN_EPISODES_LOCAL} | Reward: {total_reward:.1f} | Eps: {agent.epsilon:.2f}")
            # 保存适配后的模型
            adapt_path = f"models/dqn_{grid.shape[0]}x{grid.shape[1]}.pth"
            torch.save(agent.policy_net.state_dict(), adapt_path)
            print(f"[OK] 适配模型已保存: {adapt_path}")
            # 重新加载到 eval 模式
            agent.policy_net.eval()

        # 渲染
        viz = None
        if not args.no_render:
            viz = Visualizer(grid_size=max(env.width, env.height))

        # 运行融合避障评估
        run_evaluation(env, agent, viz=viz, diagonal=args.diagonal)

        if viz:
            viz.close()
        return

    # ── 模式2: 原有训练模式（带可选的 GUI 配置）────
    ensure_model_dir("models")

    global GRID_SIZE, START_POINT, GOAL_POINT, NUM_STATIC_OBS, NUM_DYNAMIC_OBS
    global DYNAMIC_OBS_MOVE_INTERVAL, FPS, LEARNING_RATE, GAMMA, EPSILON_DECAY
    global BATCH_SIZE, TRAIN_EPISODES, STATE_DIM, use_gui

    use_gui = args.gui
    gui_params = None

    if use_gui:
        config_win = ConfigWindow()
        gui_params = config_win.get_params()
        if not gui_params:
            print("用户取消配置，退出程序。")
            sys.exit(0)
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
        TRAIN_EPISODES = gui_params['train_episodes']
        STATE_DIM = GRID_SIZE * GRID_SIZE

    env = GridWorld(width=GRID_SIZE, height=GRID_SIZE)
    if gui_params:
        env.reconfigure(gui_params)

    agent = DQNAgent(STATE_DIM, ACTION_DIM)

    if args.eval:
        load_model(agent, args.model)

    viz = Visualizer(grid_size=GRID_SIZE) if (RENDER_TRAIN and not args.no_render) else None

    run_training(env, agent, viz=viz, diagonal=args.diagonal)

    if viz is not None:
        time.sleep(2)
        viz.close()


if __name__ == '__main__':
    main()
