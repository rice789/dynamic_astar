"""
environment.py - 栅格环境，包含静态和动态障碍物，支持智能体移动
支持动态配置（起点、终点、障碍物数量、移动速度等）
"""

import numpy as np
import random
from config import (
    GRID_SIZE, START_POINT, GOAL_POINT,
    NUM_DYNAMIC_OBS, NUM_STATIC_OBS, DYNAMIC_OBS_MOVE_INTERVAL,
    MAX_STEPS_PER_EPISODE
)


class GridWorld:
    def __init__(self, width=GRID_SIZE, height=GRID_SIZE):
        self.width = width
        self.height = height
        self.static_obstacles = set()   # 静态障碍物坐标集合 (x, y)
        self.dynamic_obstacles = []     # 动态障碍物 [x, y, vx, vy]
        self.start = START_POINT
        self.goal = GOAL_POINT
        self.num_static_obs = NUM_STATIC_OBS
        self.num_dynamic_obs = NUM_DYNAMIC_OBS
        self.dyn_move_interval = DYNAMIC_OBS_MOVE_INTERVAL  # 每多少步移动一次
        self.dyn_move_counter = 0                           # 移动计数器
        self.agent_pos = None
        self.steps = 0
        self.done = False
        self.reset()

    def reset(self):
        """重置环境，重新生成障碍物和智能体位置"""
        self._generate_obstacles()
        self.agent_pos = list(self.start)
        self.steps = 0
        self.done = False
        self.dyn_move_counter = 0
        return self._get_state()

    def reconfigure(self, params):
        """
        根据 GUI 传入的参数重新配置环境（不重置训练循环，仅重置环境）
        params: 字典，包含以下可选键：
            grid_size: int
            start: tuple (x, y)
            goal: tuple (x, y)
            num_static_obs: int
            num_dynamic_obs: int
            dyn_move_interval: int
        """
        if 'grid_size' in params:
            self.width = params['grid_size']
            self.height = params['grid_size']
        if 'start' in params:
            self.start = params['start']
        if 'goal' in params:
            self.goal = params['goal']
        if 'num_static_obs' in params:
            self.num_static_obs = params['num_static_obs']
        if 'num_dynamic_obs' in params:
            self.num_dynamic_obs = params['num_dynamic_obs']
        if 'dyn_move_interval' in params:
            self.dyn_move_interval = params['dyn_move_interval']
        # 重新生成障碍物
        self._generate_obstacles()
        # 重置智能体位置
        self.agent_pos = list(self.start)
        self.steps = 0
        self.done = False
        self.dyn_move_counter = 0

    def _generate_obstacles(self):
        """生成静态和动态障碍物（避开起点和终点）"""
        # 清空现有障碍物
        self.static_obstacles.clear()
        self.dynamic_obstacles.clear()

        # 生成静态障碍物
        static_count = 0
        max_attempts = self.num_static_obs * 10  # 防止死循环
        attempts = 0
        while static_count < self.num_static_obs and attempts < max_attempts:
            x = random.randint(0, self.width - 1)
            y = random.randint(0, self.height - 1)
            if (x, y) != self.start and (x, y) != self.goal and (x, y) not in self.static_obstacles:
                self.static_obstacles.add((x, y))
                static_count += 1
            attempts += 1

        # 生成动态障碍物
        dynamic_count = 0
        attempts = 0
        while dynamic_count < self.num_dynamic_obs and attempts < max_attempts:
            x = random.randint(0, self.width - 1)
            y = random.randint(0, self.height - 1)
            # 不能与静态障碍物、起点、终点重叠
            if not self.is_obstacle(x, y, ignore_dynamic=True) and (x, y) != self.start and (x, y) != self.goal:
                vx = random.choice([-1, 1])
                vy = random.choice([-1, 1])
                self.dynamic_obstacles.append([x, y, vx, vy])
                dynamic_count += 1
            attempts += 1

    def is_obstacle(self, x, y, ignore_dynamic=False):
        """判断某个格子是否为障碍物（静态或动态）"""
        if not (0 <= x < self.width and 0 <= y < self.height):
            return True
        if (x, y) in self.static_obstacles:
            return True
        if not ignore_dynamic:
            for obs in self.dynamic_obstacles:
                if obs[0] == x and obs[1] == y:
                    return True
        return False

    def move_dynamic_obstacles(self):
        """移动动态障碍物，遇到边界或静态障碍物则反弹"""
        for i, (x, y, vx, vy) in enumerate(self.dynamic_obstacles):
            nx, ny = x + vx, y + vy
            # 检查下一步是否撞墙（边界外）或撞到静态障碍物
            if not (0 <= nx < self.width and 0 <= ny < self.height) or (nx, ny) in self.static_obstacles:
                vx, vy = -vx, -vy
                nx, ny = x + vx, y + vy
                # 再次检查，如果仍然无效则原地不动
                if not (0 <= nx < self.width and 0 <= ny < self.height) or (nx, ny) in self.static_obstacles:
                    nx, ny = x, y
            self.dynamic_obstacles[i] = [nx, ny, vx, vy]

    def step(self, action):
        """
        执行动作
        action: 0=上, 1=下, 2=左, 3=右
        返回: next_state, reward, done
        """
        dx, dy = [(-1, 0), (1, 0), (0, -1), (0, 1)][action]
        nx, ny = self.agent_pos[0] + dx, self.agent_pos[1] + dy

        reward = -0.01  # 每步微小惩罚
        if not self.is_obstacle(nx, ny):
            self.agent_pos = [nx, ny]
            if (nx, ny) == self.goal:
                reward = 100.0
                self.done = True
        else:
            reward = -1.0  # 撞墙/障碍惩罚

        self.steps += 1
        if self.steps >= MAX_STEPS_PER_EPISODE:
            self.done = True

        # 动态障碍物按设定间隔移动
        self.dyn_move_counter += 1
        if self.dyn_move_counter >= self.dyn_move_interval:
            self.move_dynamic_obstacles()
            self.dyn_move_counter = 0

        return self._get_state(), reward, self.done

    def _get_state(self):
        """
        将当前环境编码为神经网络输入
        返回一个二维网格 (width x height) 的扁平化数组
        值含义: 0=空闲, 1=障碍物(静态或动态), 2=目标, 3=智能体自身
        """
        state = np.zeros((self.width, self.height), dtype=np.float32)
        # 静态障碍物
        for (x, y) in self.static_obstacles:
            state[x, y] = 1.0
        # 动态障碍物
        for (x, y, _, _) in self.dynamic_obstacles:
            state[x, y] = 1.0
        # 目标位置
        gx, gy = self.goal
        state[gx, gy] = 2.0
        # 智能体位置
        ax, ay = self.agent_pos
        state[ax, ay] = 3.0
        # 扁平化
        return state.flatten()

    def get_obstacle_map_for_astar(self):
        """返回A*算法需要的障碍物布尔矩阵 (True=不可通行)"""
        obs = np.zeros((self.width, self.height), dtype=bool)
        for (x, y) in self.static_obstacles:
            obs[x, y] = True
        for (x, y, _, _) in self.dynamic_obstacles:
            obs[x, y] = True
        return obs