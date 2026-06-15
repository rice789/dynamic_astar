"""
demo.py - 使用训练好的 DQN 模型演示动态环境避障寻路
"""

import sys
# 屏蔽 pygame 的 pkg_resources 警告
import warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")
import torch
import pygame

from environment import GridWorld
from dqn_agent import DQNAgent
from fusion_controller import FusionController
from visualizer import Visualizer
from config import STATE_DIM, ACTION_DIM

def demo():
    """加载模型并演示"""
    env = GridWorld()
    agent = DQNAgent(STATE_DIM, ACTION_DIM)

    # 加载训练好的模型
    model_path = "models/dqn_final.pth"
    try:
        agent.policy_net.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        agent.policy_net.eval()
        print(f"成功加载模型: {model_path}")
    except FileNotFoundError:
        print(f"错误: 未找到模型文件 {model_path}，请先运行 main.py 进行训练。")
        return

    controller = FusionController(env, agent)
    viz = Visualizer()

    state = env.reset()
    done = False
    total_reward = 0.0
    step_count = 0

    print("演示开始，按窗口关闭按钮或 ESC 键退出...")

    running = True
    while running and not done:
        action = controller.get_action(state, eval_mode=True)   # 贪婪策略，不探索
        next_state, reward, done = env.step(action)
        total_reward += reward
        step_count += 1

        viz.draw(
            env=env,
            path=controller.last_astar_path,
            agent_pos=env.agent_pos,
            start=env.start,
            goal=env.goal,
            reached_goal=done,
            extra_info=f"Step: {step_count}  Reward: {total_reward:.2f}"
        )

        # 处理事件（关闭窗口 或 按 R 重置）
        ev = viz.handle_events()
        if ev is False:
            running = False
            break
        elif ev == 'reset':
            env.reset()
            state = env.reset()
            done = False
            total_reward = 0.0
            step_count = 0
            continue

        state = next_state

    if done:
        print(f"到达目标！步数: {step_count}, 总奖励: {total_reward:.2f}")
    else:
        print("演示结束")

    pygame.time.wait(2000)
    viz.close()

if __name__ == "__main__":
    demo()