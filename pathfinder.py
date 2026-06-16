#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pathfinder.py — 自定义路线图最短路径查找器

功能:
  1. 加载自定义地图文件（.txt / .json 格式）
  2. 指定起点和终点
  3. A* 寻路（四方向 / 八方向）
  4. 可选 DQN 模型寻路
  5. 可视化展示（matplotlib / pygame）
  6. 随机地图生成

用法:
  python pathfinder.py --map maps/maze.txt
  python pathfinder.py --map maps/maze.txt --start 3 1 --goal 18 18
  python pathfinder.py --map maps/custom.txt --diagonal
  python pathfinder.py --generate --size 30 --save maps/my_map.txt
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

from astar_planner import a_star_path
from environment import GridWorld
from dqn_agent import DQNAgent

# ──────────────────────────────────────────────
# 地图加载
# ──────────────────────────────────────────────

# 符号 → 数值映射（txt 格式用）
_SYM_TO_VAL = {
    'S': 2,  # 起点
    'G': 3,  # 终点
    '.': 0,  # 空地
    '#': 1,  # 障碍物
    'X': 1,
    'x': 1,
    '@': 1,  # 障碍物
    's': 2,  # 小写起点
    'g': 3,  # 小写终点
    '0': 0,
    '1': 1,
}


def load_map_txt(filepath):
    """加载 .txt 格式地图，返回 (grid, start, goal)

    格式：空格分隔的符号矩阵
      S = 起点  G = 终点  . = 空地  #/@/X = 障碍物
    注释行以 '#' 开头且含多字符 token
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        raw_lines = f.readlines()

    # 过滤注释和空行
    data_lines = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        # 首 token 以 # 开头，且存在长度 > 1 的 token → 注释行
        if tokens[0].startswith('#'):
            if any(len(t) > 1 for t in tokens):
                continue
        data_lines.append(tokens)

    if not data_lines:
        raise ValueError("地图文件中未找到有效数据行")

    rows = len(data_lines)
    cols = len(data_lines[0])
    grid = np.zeros((rows, cols), dtype=np.int32)
    start = None
    goal = None

    for r, tokens in enumerate(data_lines):
        for c, sym in enumerate(tokens):
            val = _SYM_TO_VAL.get(sym, 0)
            grid[r, c] = val
            if val == 2:
                start = (r, c)
            elif val == 3:
                goal = (r, c)

    if start is None or goal is None:
        raise ValueError("地图中必须包含起点 S 和终点 G")

    return grid, start, goal


def load_map_json(filepath):
    """加载 .json 格式地图，返回 (grid, start, goal, extra)

    JSON 格式:
      { "grid": [[...]], "start": [r, c], "goal": [r, c],
        "allow_diagonal": false, "description": "..." }
    grid 值: 0=空地 1=障碍物 2=起点 3=终点
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    grid = np.array(data['grid'], dtype=np.int32)
    rows, cols = grid.shape

    # 从 grid 中提取起点/终点
    start = tuple(data.get('start')) if 'start' in data else None
    goal = tuple(data.get('goal')) if 'goal' in data else None

    if start is None:
        coords = np.argwhere(grid == 2)
        if len(coords) > 0:
            start = tuple(coords[0])
    if goal is None:
        coords = np.argwhere(grid == 3)
        if len(coords) > 0:
            goal = tuple(coords[0])

    if start is None or goal is None:
        raise ValueError("JSON 地图中必须包含起点和终点")

    extra = {k: v for k, v in data.items() if k not in ('grid', 'start', 'goal')}
    return grid, start, goal, extra


def load_map_image(filepath):
    """加载图片格式地图，返回 (grid, start, goal, extra)

    颜色规则（每像素 = 每网格一格）:
      白色 / 浅色  = 空地 (0)
      黑色 / 深色  = 障碍物 (1)
      绿色 (0,255,0)    = 起点 (2)
      红色 (255,0,0)    = 终点 (3)
    """
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("请安装 Pillow: pip install Pillow")

    img = Image.open(filepath).convert('RGB')
    w, h = img.size
    pixels = img.load()

    grid = np.zeros((h, w), dtype=np.int32)
    start = None
    goal = None

    for y in range(h):
        for x in range(w):
            r, g, b = pixels[x, y]
            # 绿色 → 起点
            if g > 200 and r < 50 and b < 50:
                grid[y, x] = 2
                start = (y, x)
            # 红色 → 终点
            elif r > 200 and g < 50 and b < 50:
                grid[y, x] = 3
                goal = (y, x)
            # 黑色 / 深色 → 障碍物
            elif r < 80 and g < 80 and b < 80:
                grid[y, x] = 1
            else:
                grid[y, x] = 0

    if start is None or goal is None:
        raise ValueError("图片中必须包含绿色起点和红色终点")

    return grid, start, goal, {'source': filepath, 'width': w, 'height': h}


def load_map(filepath):
    """自动识别格式加载地图，返回 (grid, start, goal, extra)"""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.json':
        grid, start, goal, extra = load_map_json(filepath)
        return grid, start, goal, extra
    elif ext in ('.png', '.jpg', '.jpeg', '.bmp', '.gif'):
        grid, start, goal, extra = load_map_image(filepath)
        return grid, start, goal, extra
    else:
        grid, start, goal = load_map_txt(filepath)
        return grid, start, goal, {}


def save_map_txt(filepath, grid, start, goal):
    """将地图保存为 .txt 格式"""
    rows, cols = grid.shape
    sym_map = {0: '.', 1: '#', 2: 'S', 3: 'G'}
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"# 自动生成地图 {rows}x{cols}\n")
        f.write(f"# S=起点({start[0]},{start[1]})  G=终点({goal[0]},{goal[1]})\n")
        for r in range(rows):
            line = ' '.join(sym_map.get(grid[r, c], '.') for c in range(cols))
            f.write(line + '\n')


def save_map_json(filepath, grid, start, goal, extra=None):
    """将地图保存为 .json 格式"""
    data = {
        'grid': grid.tolist(),
        'start': list(start),
        'goal': list(goal),
    }
    if extra:
        data.update(extra)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def generate_example_map(size=20, obstacle_ratio=0.2, seed=None):
    """生成随机地图，返回 (grid, start, goal)"""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    grid = np.zeros((size, size), dtype=np.int32)
    # 随机放置障碍物
    num_obs = int(size * size * obstacle_ratio)
    obs_positions = random.sample(
        [(r, c) for r in range(size) for c in range(size)],
        num_obs + 2  # 多选几个备用
    )

    for r, c in obs_positions:
        grid[r, c] = 1

    # 起点在左上角
    start = (0, 0)
    grid[start] = 0
    # 终点在右下角
    goal = (size - 1, size - 1)
    grid[goal] = 0
    grid[start] = 2
    grid[goal] = 3

    return grid, start, goal


# ──────────────────────────────────────────────
# A* 寻路（matplotlib 可视化）
# ──────────────────────────────────────────────


def pathfinder_astar(grid, start, goal, diagonal=False, render=True,
                     verbose=False):
    """使用 A* 算法寻路，可选 matplotlib 可视化

    返回: 路径坐标列表 [(r,c), ...] 或 None
    """
    # 构建障碍物布尔矩阵（True=不可通行）
    rows, cols = grid.shape
    obstacle_map = np.zeros((rows, cols), dtype=bool)
    obstacle_map[grid == 1] = True

    if verbose:
        print(f"地图尺寸: {rows} x {cols}")
        print(f"起点: {start}  终点: {goal}")
        print(f"对角线移动: {'是' if diagonal else '否'}")

    # 路径搜索
    path = a_star_path(start, goal, obstacle_map, diagonal=diagonal)

    if path is None:
        if verbose:
            print("[FAIL] A* 无法找到路径！")
        return None

    path_length = len(path)
    if verbose:
        print(f"[OK] 找到路径！长度: {path_length} 步")
        print(f"路径坐标: {' → '.join(str(p) for p in [start] + path)}")

    # 可视化
    if render:
        _render_path_matplotlib(grid, start, goal, path, "A* Pathfinding")

    return path


def _render_path_matplotlib(grid, start, goal, path, title):
    """使用 matplotlib 可视化路径"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[WARN] matplotlib 未安装，跳过可视化")
        return

    rows, cols = grid.shape
    # 准备显示用矩阵
    display = np.zeros((rows, cols, 3), dtype=np.uint8)
    # 空地 = 白色
    display.fill(255)
    # 障碍物 = 灰色
    display[grid == 1] = [100, 100, 100]
    # 路径 = 浅蓝
    for (r, c) in path:
        display[r, c] = [100, 200, 255]

    fig, ax = plt.subplots(figsize=(max(6, cols * 0.5), max(6, rows * 0.5)))
    ax.imshow(display)

    # 标注起点 (绿) 和终点 (红)
    ax.plot(start[1], start[0], marker='o', markersize=10,
            markeredgecolor='black', markerfacecolor='lime')
    ax.plot(goal[1], goal[0], marker='*', markersize=14,
            markeredgecolor='black', markerfacecolor='red')

    # 网格线
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(True, which='minor', color='gray', linewidth=0.5)
    ax.tick_params(which='both', bottom=False, left=False,
                   labelbottom=False, labelleft=False)

    # 图例
    legend_elements = [
        mpatches.Patch(color='lime', label='Start'),
        mpatches.Patch(color='red', label='Goal'),
        mpatches.Patch(color='lightblue', label='Path'),
        mpatches.Patch(color='gray', label='Obstacle'),
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    ax.set_title(title)
    plt.tight_layout()
    plt.show()


# ──────────────────────────────────────────────
# DQN 寻路（使用训练好的模型）
# ──────────────────────────────────────────────


def _grid_to_env(grid, start, goal):
    """将静态 grid 转换为 GridWorld 环境供 DQN 使用"""
    rows, cols = grid.shape
    env = GridWorld(width=rows, height=cols)
    env.start = start
    env.goal = goal
    # 置换静态障碍物
    env.static_obstacles.clear()
    obs_coords = np.argwhere(grid == 1)
    for r, c in obs_coords:
        env.static_obstacles.add((int(r), int(c)))
    # 清除动态障碍物
    env.dynamic_obstacles.clear()
    env.num_dynamic_obs = 0
    env.agent_pos = list(start)
    return env


def pathfinder_dqn(grid, start, goal, model_path, render=True, verbose=False):
    """使用训练好的 DQN 模型寻路"""
    rows, cols = grid.shape
    state_dim = rows * cols

    # 检查模型文件
    if not os.path.exists(model_path):
        print(f"[FAIL] 模型文件不存在: {model_path}")
        return None

    # 加载模型
    try:
        agent = DQNAgent(state_dim, 4)
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        if isinstance(checkpoint, dict) and 'policy_net' in checkpoint:
            agent.policy_net.load_state_dict(checkpoint['policy_net'])
        else:
            agent.policy_net.load_state_dict(checkpoint)
        agent.policy_net.eval()
        if verbose:
            print(f"[OK] 模型加载成功: {model_path}")
    except Exception as e:
        print(f"[FAIL] 加载模型失败: {e}")
        return None

    # 创建环境
    env = _grid_to_env(grid, start, goal)
    state = env._get_state()
    path = [start]
    step_count = 0
    total_reward = 0

    # 可选 pygame 渲染
    viz = None
    if render:
        try:
            from visualizer import Visualizer
            viz = Visualizer(grid_size=max(rows, cols))
            viz.update(env, path=None, agent_pos=env.agent_pos,
                       start=start, goal=goal)
        except Exception:
            viz = None

    while not env.done and step_count < 500:
        action = agent.select_action(state, eval_mode=True)
        next_state, reward, done = env.step(action)
        state = next_state
        total_reward += reward
        step_count += 1
        path.append(tuple(env.agent_pos))

        if viz:
            viz.update(env, path=path, agent_pos=env.agent_pos,
                       start=start, goal=goal,
                       reached_goal=(tuple(env.agent_pos) == goal),
                       extra_info=f"Step: {step_count}")

        if tuple(env.agent_pos) == goal:
            if verbose:
                print(f"[OK] DQN 到达目标！步数: {step_count}, 奖励: {total_reward:.2f}")
            if viz:
                time.sleep(1)
            return path

    if verbose:
        print(f"[FAIL] DQN 未到达目标（步数: {step_count}, 超时/碰撞）")
    return None


# 在 pathfinder_dqn 中使用 torch（已导入）


# ──────────────────────────────────────────────
# CLI 入口
# ──────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description='自定义路线图最短路径查找器',
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--map', '-m', type=str, default=None,
                        help='地图文件路径 (.txt / .json)')
    parser.add_argument('--start', type=int, nargs=2, default=None,
                        metavar=('ROW', 'COL'),
                        help='起点坐标 行 列 (覆盖地图文件中的起点)')
    parser.add_argument('--goal', type=int, nargs=2, default=None,
                        metavar=('ROW', 'COL'),
                        help='终点坐标 行 列 (覆盖地图文件中的终点)')
    parser.add_argument('--diagonal', action='store_true',
                        help='允许对角线移动（八方向）')
    parser.add_argument('--mode', type=str, default='astar',
                        choices=['astar', 'dqn'],
                        help='寻路模式: astar（默认）/ dqn')
    parser.add_argument('--model', type=str, default=None,
                        help='DQN 模型路径 (mode=dqn 时必需)')
    parser.add_argument('--no-render', action='store_true',
                        help='不显示可视化窗口')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='输出详细信息')
    parser.add_argument('--generate', action='store_true',
                        help='生成随机地图并寻路')
    parser.add_argument('--size', type=int, default=20,
                        help='生成地图尺寸（默认 20）')
    parser.add_argument('--obstacle-ratio', type=float, default=0.2,
                        help='障碍物比例 0~1（默认 0.2）')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子')  # 注意 typo: "dest" 不是 "deafult"
    parser.add_argument('--save', type=str, default=None,
                        help='保存生成的地图到文件')

    args = parser.parse_args()
    render = not args.no_render

    # ── 模式1: 生成随机地图 ──
    if args.generate:
        grid, start, goal = generate_example_map(
            args.size, args.obstacle_ratio, args.seed
        )
        print(f"生成地图: {args.size}x{args.size}, "
              f"起点={start}, 终点={goal}")

        if args.save:
            ext = os.path.splitext(args.save)[1].lower()
            if ext == '.json':
                save_map_json(args.save, grid, start, goal,
                              {'allow_diagonal': args.diagonal})
            else:
                save_map_txt(args.save, grid, start, goal)
            print(f"地图已保存: {args.save}")

        # 寻路
        if args.mode == 'dqn':
            model_path = args.model or 'models/dqn_final.pth'
            pathfinder_dqn(grid, start, goal, model_path,
                           render=render, verbose=True)
        else:
            pathfinder_astar(grid, start, goal, diagonal=args.diagonal,
                             render=render, verbose=True)
        return

    # ── 模式2: 加载地图文件 ──
    if not args.map:
        parser.print_help()
        print("\n[FAIL] 请指定 --map 或使用 --generate")
        sys.exit(1)

    if not os.path.exists(args.map):
        print(f"[FAIL] 地图文件不存在: {args.map}")
        sys.exit(1)

    grid, start, goal, extra = load_map(args.map)
    rows, cols = grid.shape

    # 命令行覆盖起点/终点
    if args.start:
        start = tuple(args.start)
    if args.goal:
        goal = tuple(args.goal)

    # 校验坐标
    if not (0 <= start[0] < rows and 0 <= start[1] < cols):
        print(f"[FAIL] 起点 {start} 超出地图范围 ({rows}x{cols})")
        sys.exit(1)
    if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
        print(f"[FAIL] 终点 {goal} 超出地图范围 ({rows}x{cols})")
        sys.exit(1)
    if grid[start] == 1:
        print(f"[FAIL] 起点 {start} 在障碍物上！")
        sys.exit(1)
    if grid[goal] == 1:
        print(f"[FAIL] 终点 {goal} 在障碍物上！")
        sys.exit(1)

    # 执行寻路
    if args.mode == 'dqn':
        model_path = args.model or 'models/dqn_final.pth'
        pathfinder_dqn(grid, start, goal, model_path,
                       render=render, verbose=args.verbose)
    else:
        pathfinder_astar(grid, start, goal, diagonal=args.diagonal,
                         render=render, verbose=args.verbose)


if __name__ == '__main__':
    main()
