"""
config_gui.py - 可视化参数配置界面（tkinter）
支持修改环境参数和 DQN 超参数，包括训练回合数
"""

import tkinter as tk
from tkinter import messagebox, ttk
from config import (
    GRID_SIZE, START_POINT, GOAL_POINT,
    NUM_DYNAMIC_OBS, NUM_STATIC_OBS,
    DYNAMIC_OBS_MOVE_INTERVAL, FPS,
    LEARNING_RATE, GAMMA, EPSILON_DECAY, BATCH_SIZE,
    TRAIN_EPISODES
)


class ConfigWindow:
    def __init__(self):
        self.window = tk.Tk()
        self.window.title("智能体避障寻路系统 - 参数配置")
        self.window.geometry("550x580")
        self.window.resizable(False, False)

        self.params = {}

        # 创建 Notebook 选项卡
        self.notebook = ttk.Notebook(self.window)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)

        # 环境配置选项卡
        self.env_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.env_frame, text="环境设置")

        # 算法配置选项卡
        self.algo_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.algo_frame, text="算法参数")

        self._create_env_widgets()
        self._create_algo_widgets()

        # 按钮区域
        self.btn_frame = tk.Frame(self.window)
        self.btn_frame.pack(pady=10)

        self.apply_btn = tk.Button(
            self.btn_frame, text="应用并启动训练",
            command=self.apply, bg="green", fg="white", width=15
        )
        self.apply_btn.pack(side=tk.LEFT, padx=5)

        self.cancel_btn = tk.Button(
            self.btn_frame, text="取消",
            command=self.window.destroy, bg="red", fg="white", width=10
        )
        self.cancel_btn.pack(side=tk.LEFT, padx=5)

    def _create_env_widgets(self):
        """环境参数控件"""
        row = 0

        # 网格大小（注意：修改会影响神经网络输入维度，需谨慎）
        tk.Label(self.env_frame, text="网格大小 (N x N):").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.grid_size_var = tk.StringVar(value=str(GRID_SIZE))
        self.grid_size_entry = tk.Entry(self.env_frame, textvariable=self.grid_size_var, width=10)
        self.grid_size_entry.grid(row=row, column=1, padx=10, pady=5)
        tk.Label(self.env_frame, text="(修改后需重启训练)", fg="gray").grid(
            row=row, column=2, sticky='w'
        )
        row += 1

        # 起点坐标
        tk.Label(self.env_frame, text="起点坐标 (x, y):").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.start_x_var = tk.StringVar(value=str(START_POINT[0]))
        self.start_y_var = tk.StringVar(value=str(START_POINT[1]))
        frame_start = tk.Frame(self.env_frame)
        frame_start.grid(row=row, column=1, sticky='w')
        tk.Entry(frame_start, textvariable=self.start_x_var, width=5).pack(side=tk.LEFT)
        tk.Label(frame_start, text=",").pack(side=tk.LEFT)
        tk.Entry(frame_start, textvariable=self.start_y_var, width=5).pack(side=tk.LEFT)
        row += 1

        # 终点坐标
        tk.Label(self.env_frame, text="终点坐标 (x, y):").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.goal_x_var = tk.StringVar(value=str(GOAL_POINT[0]))
        self.goal_y_var = tk.StringVar(value=str(GOAL_POINT[1]))
        frame_goal = tk.Frame(self.env_frame)
        frame_goal.grid(row=row, column=1, sticky='w')
        tk.Entry(frame_goal, textvariable=self.goal_x_var, width=5).pack(side=tk.LEFT)
        tk.Label(frame_goal, text=",").pack(side=tk.LEFT)
        tk.Entry(frame_goal, textvariable=self.goal_y_var, width=5).pack(side=tk.LEFT)
        row += 1

        # 静态障碍物数量
        tk.Label(self.env_frame, text="静态障碍物数量:").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.num_static_var = tk.StringVar(value=str(NUM_STATIC_OBS))
        tk.Scale(
            self.env_frame, from_=0, to=200, orient=tk.HORIZONTAL,
            variable=self.num_static_var, length=200
        ).grid(row=row, column=1, padx=10)
        tk.Label(self.env_frame, textvariable=self.num_static_var, width=5).grid(row=row, column=2)
        row += 1

        # 动态障碍物数量
        tk.Label(self.env_frame, text="动态障碍物数量:").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.num_dynamic_var = tk.StringVar(value=str(NUM_DYNAMIC_OBS))
        tk.Scale(
            self.env_frame, from_=0, to=30, orient=tk.HORIZONTAL,
            variable=self.num_dynamic_var, length=200
        ).grid(row=row, column=1, padx=10)
        tk.Label(self.env_frame, textvariable=self.num_dynamic_var, width=5).grid(row=row, column=2)
        row += 1

        # 动态障碍物移动速度（每多少步移动一次）
        tk.Label(self.env_frame, text="动态障碍物速度 (步/移动):").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.dyn_speed_var = tk.StringVar(value=str(DYNAMIC_OBS_MOVE_INTERVAL))
        tk.Scale(
            self.env_frame, from_=1, to=20, orient=tk.HORIZONTAL,
            variable=self.dyn_speed_var, length=200
        ).grid(row=row, column=1, padx=10)
        tk.Label(self.env_frame, textvariable=self.dyn_speed_var, width=5).grid(row=row, column=2)
        row += 1

    def _create_algo_widgets(self):
        """算法参数控件（DQN相关）"""
        row = 0

        # 帧率（智能体移动速度）
        tk.Label(self.algo_frame, text="智能体移动速度 (FPS):").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.fps_var = tk.StringVar(value=str(FPS))
        tk.Scale(
            self.algo_frame, from_=5, to=120, orient=tk.HORIZONTAL,
            variable=self.fps_var, length=200
        ).grid(row=row, column=1, padx=10)
        tk.Label(self.algo_frame, textvariable=self.fps_var, width=5).grid(row=row, column=2)
        row += 1

        # 学习率
        tk.Label(self.algo_frame, text="学习率 (Learning Rate):").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.lr_var = tk.StringVar(value=str(LEARNING_RATE))
        tk.Entry(self.algo_frame, textvariable=self.lr_var, width=10).grid(row=row, column=1, padx=10)
        row += 1

        # 折扣因子
        tk.Label(self.algo_frame, text="折扣因子 (Gamma):").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.gamma_var = tk.StringVar(value=str(GAMMA))
        tk.Entry(self.algo_frame, textvariable=self.gamma_var, width=10).grid(row=row, column=1, padx=10)
        row += 1

        # 探索率衰减步数
        tk.Label(self.algo_frame, text="探索率衰减步数 (Decay):").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.decay_var = tk.StringVar(value=str(EPSILON_DECAY))
        tk.Entry(self.algo_frame, textvariable=self.decay_var, width=10).grid(row=row, column=1, padx=10)
        row += 1

        # 批大小
        tk.Label(self.algo_frame, text="批大小 (Batch Size):").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.batch_var = tk.StringVar(value=str(BATCH_SIZE))
        tk.Entry(self.algo_frame, textvariable=self.batch_var, width=10).grid(row=row, column=1, padx=10)
        row += 1

        # 训练回合数（新增）
        tk.Label(self.algo_frame, text="训练回合数 (Episodes):").grid(
            row=row, column=0, sticky='w', padx=10, pady=5
        )
        self.train_episodes_var = tk.StringVar(value=str(TRAIN_EPISODES))
        tk.Scale(
            self.algo_frame, from_=1, to=1000, orient=tk.HORIZONTAL,
            variable=self.train_episodes_var, length=200
        ).grid(row=row, column=1, padx=10)
        tk.Label(self.algo_frame, textvariable=self.train_episodes_var, width=5).grid(row=row, column=2)
        row += 1

    def apply(self):
        """应用参数并关闭窗口"""
        try:
            # 环境参数
            grid_size = int(self.grid_size_var.get())
            start = (int(self.start_x_var.get()), int(self.start_y_var.get()))
            goal = (int(self.goal_x_var.get()), int(self.goal_y_var.get()))
            num_static = int(self.num_static_var.get())
            num_dynamic = int(self.num_dynamic_var.get())
            dyn_move_interval = int(self.dyn_speed_var.get())

            # 算法参数
            fps = int(self.fps_var.get())
            lr = float(self.lr_var.get())
            gamma = float(self.gamma_var.get())
            epsilon_decay = int(self.decay_var.get())
            batch_size = int(self.batch_var.get())
            train_episodes = int(self.train_episodes_var.get())

            # 简单校验
            if grid_size < 5:
                messagebox.showerror("错误", "网格大小至少为5")
                return
            if not (0 <= start[0] < grid_size and 0 <= start[1] < grid_size):
                messagebox.showerror("错误", "起点坐标超出网格范围")
                return
            if not (0 <= goal[0] < grid_size and 0 <= goal[1] < grid_size):
                messagebox.showerror("错误", "终点坐标超出网格范围")
                return
            if start == goal:
                messagebox.showerror("错误", "起点和终点不能相同")
                return
            if num_static >= grid_size * grid_size - 2:
                messagebox.showerror("错误", "静态障碍物过多，可能无解")
                return
            if lr <= 0 or lr > 1:
                messagebox.showerror("错误", "学习率应在 (0,1] 范围内")
                return
            if gamma < 0 or gamma > 1:
                messagebox.showerror("错误", "折扣因子应在 [0,1] 范围内")
                return

            self.params = {
                'grid_size': grid_size,
                'start': start,
                'goal': goal,
                'num_static_obs': num_static,
                'num_dynamic_obs': num_dynamic,
                'dyn_move_interval': dyn_move_interval,
                'fps': fps,
                'learning_rate': lr,
                'gamma': gamma,
                'epsilon_decay': epsilon_decay,
                'batch_size': batch_size,
                'train_episodes': train_episodes,
            }
            self.window.destroy()
        except ValueError:
            messagebox.showerror("错误", "请输入有效的数字")

    def get_params(self):
        self.window.mainloop()
        return self.params