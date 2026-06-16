"""
evaluate.py - 评估训练好的 DQN 模型
自动从模型文件中提取状态维度，支持任意网格大小的训练模型。
"""

import argparse
import random
import numpy as np
import torch
from environment import GridWorld
from dqn_agent import DQNAgent
from fusion_controller import FusionController
from config import ACTION_DIM   # 动作维度固定为4


def set_seed(seed):
    """固定随机种子，确保评估结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_state_dim_from_model(model_path):
    """从保存的模型权重中提取状态维度（state_dim）"""
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)
    # 尝试查找第一个线性层的输入维度
    for key in checkpoint.keys():
        if 'feature_layer.0.weight' in key:
            # shape: (out_features, in_features)
            state_dim = checkpoint[key].shape[1]
            return state_dim
    # 兼容其他可能的键名（如直接是 'net.0.weight'）
    for key in checkpoint.keys():
        if 'weight' in key and len(checkpoint[key].shape) == 2:
            state_dim = checkpoint[key].shape[1]
            return state_dim
    raise RuntimeError("无法从模型文件中推断 state_dim，请检查模型结构。")


def evaluate(model_path="models/dqn_final.pth", num_episodes=100, render=False, seed=None, diagonal=False):
    """
    评估模型性能
    :param model_path: 模型权重文件路径
    :param num_episodes: 测试回合数
    :param render: 是否显示可视化窗口
    :param seed: 随机种子（可选）
    :return: 评估指标字典
    """
    if seed is not None:
        set_seed(seed)

    # 从模型文件中提取状态维度
    try:
        state_dim = get_state_dim_from_model(model_path)
        print(f"从模型中检测到 state_dim = {state_dim}")
        # 假设网格为正方形，计算网格边长
        grid_size = int(round(state_dim ** 0.5))
        if grid_size * grid_size != state_dim:
            raise ValueError(f"state_dim {state_dim} 不是完全平方数，无法推断网格大小。")
        print(f"对应的网格大小 = {grid_size}x{grid_size}")
    except Exception as e:
        print(f"错误: {e}")
        return None

    # 动态创建环境（使用推断出的网格大小）
    env = GridWorld(width=grid_size, height=grid_size)

    # 创建智能体并加载模型
    agent = DQNAgent(state_dim, ACTION_DIM)
    try:
        agent.policy_net.load_state_dict(torch.load(model_path, map_location=torch.device('cpu'), weights_only=True))
        agent.policy_net.eval()
        print(f"成功加载模型: {model_path}")
    except FileNotFoundError:
        print(f"错误: 未找到模型文件 {model_path}，请先运行 main.py 进行训练。")
        return None
    except RuntimeError as e:
        print(f"加载模型失败: {e}")
        print("请确保模型文件与当前 DQNAgent 网络结构兼容（DuelingDQN）")
        return None

    controller = FusionController(env, agent, diagonal=diagonal)

    # 可选可视化
    if render:
        from visualizer import Visualizer
        viz = Visualizer(grid_size=grid_size)
    else:
        viz = None

    # 统计指标
    success_count = 0
    total_rewards = []
    total_steps = []
    collision_episodes = 0   # 发生碰撞（碰到障碍物）的回合数

    print(f"开始评估，共 {num_episodes} 个回合...")
    for ep in range(num_episodes):
        state = env.reset()
        episode_reward = 0.0
        step = 0
        done = False
        collision_happened = False

        while not done:
            action = controller.get_action(state, eval_mode=True)   # 贪婪策略
            next_state, reward, done = env.step(action)
            episode_reward += reward
            step += 1

            # 检测碰撞（奖励 -1 且未到达终点）
            if reward == -1.0 and not done:
                collision_happened = True

            if viz is not None:
                viz.draw(
                    env=env,
                    path=controller.last_astar_path,
                    agent_pos=env.agent_pos,
                    start=env.start,
                    goal=env.goal,
                    reached_goal=done,
                    extra_info=f"Test Ep:{ep} Step:{step} Rwd:{episode_reward:.1f}",
                    fps=30
                )
                ev = viz.handle_events()
                if ev is False:
                    viz.close()
                    return None

            state = next_state

        # 回合结束，记录数据
        total_rewards.append(episode_reward)
        total_steps.append(step)
        if done and env.agent_pos == list(env.goal):
            success_count += 1
        if collision_happened:
            collision_episodes += 1

        print(f"Episode {ep+1:3d} | Reward: {episode_reward:7.2f} | Steps: {step:3d} | Success: {env.agent_pos == list(env.goal)}")

    if viz is not None:
        viz.close()

    # 计算指标
    success_rate = success_count / num_episodes
    avg_reward = np.mean(total_rewards)
    avg_steps = np.mean(total_steps)
    collision_rate = collision_episodes / num_episodes

    print("\n========== 评估结果 ==========")
    print(f"总测试回合数: {num_episodes}")
    print(f"成功到达终点回合数: {success_count}")
    print(f"成功率: {success_rate:.2%}")
    print(f"平均奖励: {avg_reward:.2f}")
    print(f"平均步数: {avg_steps:.1f}")
    print(f"碰撞率 (至少碰撞一次): {collision_rate:.2%}")
    print("==============================")

    return {
        "num_episodes": num_episodes,
        "success_count": success_count,
        "success_rate": success_rate,
        "avg_reward": avg_reward,
        "avg_steps": avg_steps,
        "collision_rate": collision_rate,
        "total_rewards": total_rewards,
        "total_steps": total_steps
    }


def save_results_to_csv(results, filename="evaluation_results.csv"):
    """将评估结果保存到 CSV 文件"""
    import csv
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Episode", "Reward", "Steps"])
        for i, (reward, step) in enumerate(zip(results["total_rewards"], results["total_steps"])):
            writer.writerow([i+1, reward, step])
        writer.writerow([])
        writer.writerow(["Summary", "Value"])
        for key in ["num_episodes", "success_count", "success_rate", "avg_reward", "avg_steps", "collision_rate"]:
            writer.writerow([key, results[key]])
    print(f"评估结果已保存至 {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估训练好的 DQN 模型")
    parser.add_argument("--model", type=str, default="models/dqn_final.pth", help="模型文件路径")
    parser.add_argument("--episodes", type=int, default=100, help="测试回合数")
    parser.add_argument("--render", action="store_true", help="是否显示可视化窗口")
    parser.add_argument("--no-render", action="store_true", help="不显示可视化窗口（兼容别名）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--diagonal", action="store_true", help="允许 A* 对角线移动")
    parser.add_argument("--save_csv", action="store_true", help="是否保存详细结果到 CSV")
    args = parser.parse_args()

    results = evaluate(model_path=args.model, num_episodes=args.episodes,
                       render=args.render, seed=args.seed, diagonal=args.diagonal)
    if results and args.save_csv:
        save_results_to_csv(results)