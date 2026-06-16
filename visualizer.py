"""
visualizer.py - 基于 Pygame 的可视化模块
支持动态网格尺寸，自动调整窗口大小以适应屏幕
"""

import pygame
import sys

# ---------- 颜色常量 ----------
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
GRAY = (128, 128, 128)
LIGHT_BLUE = (173, 216, 230)
ORANGE = (255, 165, 0)


class Visualizer:
    def __init__(self, grid_size=None, max_window_ratio=0.8):
        """
        初始化可视化窗口
        :param grid_size: 网格边长（格子数），若为 None 则从 config 读取
        :param max_window_ratio: 窗口最大占屏幕尺寸的比例（0~1），默认 0.8
        """
        pygame.init()

        # 确定网格尺寸
        if grid_size is None:
            try:
                from config import GRID_SIZE
                self.grid_size = GRID_SIZE
            except ImportError:
                self.grid_size = 20  # 默认值
        else:
            self.grid_size = grid_size

        # 获取屏幕信息并计算合适的格子像素大小
        screen_info = pygame.display.Info()
        max_width = screen_info.current_w * max_window_ratio
        max_height = screen_info.current_h * max_window_ratio

        max_cell_by_width = int(max_width // self.grid_size)
        max_cell_by_height = int(max_height // self.grid_size)
        # 格子大小取两者较小值，且最小为 5 像素，最大为 50 像素（可选上限）
        self.cell_px = max(5, min(max_cell_by_width, max_cell_by_height, 50))

        # 计算窗口实际尺寸并创建
        self.width = self.grid_size * self.cell_px
        self.height = self.grid_size * self.cell_px
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("动态环境 A* + DQN 融合避障寻路")

        self.clock = pygame.time.Clock()
        try:
            self.font = pygame.font.SysFont("Arial", max(12, self.cell_px // 2))
        except Exception:
            self.font = pygame.font.Font(None, max(12, self.cell_px // 2))

    def draw_grid(self):
        """绘制网格线"""
        for x in range(0, self.width, self.cell_px):
            pygame.draw.line(self.screen, GRAY, (x, 0), (x, self.height))
        for y in range(0, self.height, self.cell_px):
            pygame.draw.line(self.screen, GRAY, (0, y), (self.width, y))

    def draw_cell(self, row, col, color):
        """填充单个格子（行列索引）"""
        rect = pygame.Rect(col * self.cell_px, row * self.cell_px, self.cell_px, self.cell_px)
        pygame.draw.rect(self.screen, color, rect)

    def draw_obstacles(self, env):
        """
        根据环境绘制障碍物
        env 应包含 static_obstacles (set) 和 dynamic_obstacles (list)
        """
        # 静态障碍物 (黑色)
        for (r, c) in env.static_obstacles:
            self.draw_cell(r, c, BLACK)
        # 动态障碍物 (橙色)
        for obs in env.dynamic_obstacles:
            if len(obs) >= 2:
                r, c = obs[0], obs[1]
                self.draw_cell(r, c, ORANGE)

    def draw_path(self, path):
        """绘制 A* 路径（浅蓝色）"""
        if not path:
            return
        for (r, c) in path:
            rect = pygame.Rect(c * self.cell_px, r * self.cell_px, self.cell_px, self.cell_px)
            pygame.draw.rect(self.screen, LIGHT_BLUE, rect)
            pygame.draw.rect(self.screen, BLUE, rect, 1)  # 蓝色边框

    def draw_agent(self, pos):
        """绘制智能体（绿色圆）"""
        center_x = pos[1] * self.cell_px + self.cell_px // 2
        center_y = pos[0] * self.cell_px + self.cell_px // 2
        radius = max(4, self.cell_px // 3)
        pygame.draw.circle(self.screen, GREEN, (center_x, center_y), radius)

    def draw_start_goal(self, start, goal):
        """绘制起点（黄）和终点（红）"""
        self.draw_cell(start[0], start[1], YELLOW)
        self.draw_cell(goal[0], goal[1], RED)

    def draw_text(self, text, pos, color=BLACK):
        """在屏幕上显示文字"""
        img = self.font.render(text, True, color)
        self.screen.blit(img, pos)

    def update(self, env, path=None, agent_pos=None, start=None, goal=None,
               reached_goal=False, extra_info="", fps=30):
        """
        完整刷新画面
        :param env: 环境对象（包含 static_obstacles, dynamic_obstacles）
        :param path: 当前规划的路径列表
        :param agent_pos: 智能体位置 (row, col)
        :param start, goal: 起点和终点坐标
        :param reached_goal: 是否已到达终点
        :param extra_info: 额外显示信息
        :param fps: 帧率，控制智能体移动速度
        """
        self.screen.fill(WHITE)
        self.draw_grid()
        self.draw_obstacles(env)
        if start and goal:
            self.draw_start_goal(start, goal)
        if path and not reached_goal:
            self.draw_path(path)
        if agent_pos:
            self.draw_agent(agent_pos)

        # 状态文字
        status = "GOAL REACHED!" if reached_goal else "Moving..."
        self.draw_text(status, (10, 10), BLACK)
        if extra_info:
            self.draw_text(extra_info, (10, 30), BLACK)

        pygame.display.flip()
        self.clock.tick(fps)

    def draw(self, env, path=None, agent_pos=None, start=None, goal=None,
             reached_goal=False, extra_info="", fps=30):
        """update 方法的别名，兼容旧代码"""
        self.update(env, path, agent_pos, start, goal, reached_goal, extra_info, fps)

    def handle_events(self):
        """
        处理事件，返回：
        - False: 退出程序
        - 'reset': 按下 R 键重置
        - True: 继续运行
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    return 'reset'
        return True

    def close(self):
        """关闭 pygame 窗口并退出"""
        pygame.quit()
        sys.exit()