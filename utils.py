# utils.py
import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

def set_seed(seed=42):
    """固定随机种子，保证实验结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(dirpath):
    """安全创建目录（如果存在同名文件则先删除）"""
    if os.path.exists(dirpath):
        if os.path.isfile(dirpath):
            os.remove(dirpath)
            os.makedirs(dirpath, exist_ok=True)
    else:
        os.makedirs(dirpath, exist_ok=True)

def save_model(agent, path):
    """保存 DQN 模型的 policy_net"""
    torch.save(agent.policy_net.state_dict(), path)

def load_model(agent, path, device='cpu'):
    """加载模型权重到 policy_net，并同步 target_net"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"模型文件不存在: {path}")
    agent.policy_net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    agent.target_net.load_state_dict(agent.policy_net.state_dict())
    agent.policy_net.eval()
    agent.target_net.eval()

def compute_avg_reward(reward_list, window=10):
    """计算滑动平均奖励"""
    if len(reward_list) < window:
        return reward_list
    return [np.mean(reward_list[i-window:i]) for i in range(window, len(reward_list)+1)]

def plot_reward_curve(episode_rewards, save_path="reward_curve.png"):
    """绘制奖励曲线并保存"""
    plt.figure()
    plt.plot(episode_rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Training Reward Curve")
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()