"""
dqn_agent.py - Dueling DQN 智能体，包含经验回放、目标网络、优先经验回放（可选）
"""

import random
import math
import numpy as np
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
from config import *

# ====================== Dueling DQN 网络结构 ======================
class DuelingDQN(nn.Module):
    """Dueling DQN 网络：将 Q 值分解为状态价值 V 和优势 A"""
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # 共享特征层
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU()
        )
        # 状态价值流 V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        # 优势流 A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        features = self.feature_layer(x)
        value = self.value_stream(features)           # 形状: (batch, 1)
        advantage = self.advantage_stream(features)   # 形状: (batch, action_dim)
        # Q = V + (A - mean(A))
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q


# ====================== 经验回放缓冲区 ======================
class ReplayBuffer:
    """标准经验回放（均匀采样）"""
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (np.array(state), np.array(action), np.array(reward, dtype=np.float32),
                np.array(next_state), np.array(done, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


# ====================== DQN 智能体（使用 Dueling 网络）======================
class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.policy_net = DuelingDQN(state_dim, action_dim)
        self.target_net = DuelingDQN(state_dim, action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.memory = ReplayBuffer(MEMORY_SIZE)

        self.steps_done = 0
        self.epsilon = EPSILON_START

    def select_action(self, state, eval_mode=False):
        """选择动作：训练时 epsilon-greedy，评估时贪婪"""
        if not eval_mode and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_t)
            return q_values.argmax().item()

    def update_epsilon(self):
        """指数衰减 epsilon"""
        self.epsilon = EPSILON_END + (EPSILON_START - EPSILON_END) * \
                       math.exp(-1. * self.steps_done / EPSILON_DECAY)
        self.steps_done += 1

    def train_step(self):
        """单步训练：采样 batch，计算损失，更新网络"""
        if len(self.memory) < BATCH_SIZE:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(BATCH_SIZE)

        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)

        # 当前 Q 值
        current_q = self.policy_net(states).gather(1, actions).squeeze(1)

        # 目标 Q 值（使用目标网络）
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * GAMMA * next_q

        # Huber Loss 更鲁棒
        loss = nn.SmoothL1Loss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # 软更新目标网络
        if self.steps_done % TARGET_UPDATE_FREQ == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())