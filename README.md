# Dynamic A* + DQN — 融合寻路避障系统

融合 **A\* 算法** 与 **深度强化学习 (DQN)** 的智能体自主避障寻路系统。支持**自定义路线图**（文本/JSON/图片格式），在动态障碍物环境中全局规划 + 局部避障。

---

## 功能特性

- **融合路径规划** — A\* 处理静态全局路径，DQN 应对动态障碍物，优势互补
- **自定义路线图** — 支持 `.txt` / `.json` / `.png` / `.jpg` 三种地图格式
- **图片地图导入** — 直接传入像素图（白=空地 黑=障碍 绿=起点 红=终点）
- **动态障碍物** — 多个移动障碍物随机反弹，速度可调
- **实时训练曲线** — 训练时动态更新奖励曲线和步数曲线
- **可视化** — pygame 窗口展示网格、障碍物、路径、智能体
- **参数配置** — Tkinter GUI / 命令行 / config.py 三种配置方式
- **训练数据记录** — SQLite 数据库存储超参数、每轮奖励、步数
- **评估脚本** — 自动测试模型成功率、平均奖励、碰撞率

---

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

如无 requirements.txt，手动安装：

```bash
pip install pygame torch numpy matplotlib pillow
```

### 目录结构

```
dynamic_astar/
├── main.py                # 训练 & 自定义地图融合避障入口
├── pathfinder.py          # 自定义路线图 A*/DQN 寻路工具
├── evaluate.py            # 模型评估脚本
├── fusion_controller.py   # A* + DQN 融合控制器
├── environment.py         # 栅格环境（静态+动态障碍物）
├── dqn_agent.py           # Dueling DQN 智能体
├── visualizer.py          # pygame 可视化
├── astar_planner.py       # A* 路径规划算法
├── config.py              # 默认配置参数
├── config_gui.py          # Tkinter 参数配置窗口
├── database.py            # SQLite 数据库操作
├── view_db.py             # 查看数据库内容的工具
├── analyze.py             # 数据库分析绘图脚本
├── demo.py                # 演示脚本（加载已训练模型运行）
├── pack.py                # PyInstaller 打包脚本
├── utils.py               # 通用工具函数
├── requirements.txt       # Python 依赖列表
├── README.md              # 项目说明文档
├── maps/                  # 示例路线图
│   ├── simple.json        # 10×10 JSON 地图
│   ├── maze.txt           # 20×20 文本迷宫
│   ├── custom.txt         # 25×25 城市街区
│   └── maze_image.png     # 20×20 图片地图
└── models/                # 训练好的模型
    └── dqn_final.pth
```

---

## 文件详细说明

### 核心入口

| 文件 | 用途 | 主要功能 |
|------|------|---------|
| `main.py` | **主程序入口** | 训练 DQN 模型；加载自定义路线图运行 A\*+DQN 融合避障；支持 `--map` 加载任意格式地图 |
| `pathfinder.py` | **寻路工具** | A\* 纯寻路 / DQN 寻路；地图加载（txt/json/图片）；随机地图生成；matplotlib 可视化 |

### 算法模块

| 文件 | 用途 | 主要功能 |
|------|------|---------|
| `astar_planner.py` | **A\* 路径规划** | 四方向 A\* 算法，曼哈顿距离启发式，带 closed set 优化 |
| `dqn_agent.py` | **DQN 深度强化学习** | Dueling DQN 网络结构；经验回放；epsilon-greedy 策略；目标网络软更新 |
| `fusion_controller.py` | **A\* + DQN 融合决策** | 优先 A\* 全局规划，路径被动态障碍物阻塞时自动切换到 DQN 局部避障 |

### 环境与可视化

| 文件 | 用途 | 主要功能 |
|------|------|---------|
| `environment.py` | **栅格环境** | 静态障碍物 + 动态障碍物（随机方向、边界反弹）；状态编码；动作执行 |
| `visualizer.py` | **pygame 可视化** | 绘制网格、障碍物、路径、智能体、状态文字；自适应窗口大小 |

### 配置与工具

| 文件 | 用途 | 主要功能 |
|------|------|---------|
| `config.py` | **默认配置** | 网格尺寸、障碍物数量、DQN 超参数、训练参数等全局常量 |
| `config_gui.py` | **Tkinter 配置窗口** | 可视化编辑环境参数和算法超参数；输入校验 |
| `utils.py` | **通用工具** | 随机种子固定；目录安全创建；模型保存/加载；奖励曲线绘制 |
| `database.py` | **SQLite 数据库** | 训练运行记录、episode 数据、超参数的持久化存储与查询 |

### 数据分析

| 文件 | 用途 | 主要功能 |
|------|------|---------|
| `evaluate.py` | **模型评估** | 自动从模型文件推断网格尺寸；批量测试成功率/平均奖励/碰撞率；CSV 导出 |
| `analyze.py` | **训练数据分析** | 从数据库读取训练记录，绘制奖励和步数对比曲线 |
| `view_db.py` | **数据库查看** | 命令行查看 training_data.db 中的表结构和数据内容 |

### 其他

| 文件 | 用途 | 主要功能 |
|------|------|---------|
| `demo.py` | **演示脚本** | 加载已训练的模型，在默认环境中运行 A\*+DQN 融合避障演示 |
| `pack.py` | **打包脚本** | 使用 PyInstaller 将项目打包为 Windows 可执行文件 |
| `requirements.txt` | **依赖清单** | 记录项目运行所需的 Python 包及版本要求 |

### 数据目录

| 路径 | 说明 |
|------|------|
| `maps/` | 示例路线图文件（txt/json/png 三种格式的演示地图） |
| `models/` | 训练好的 DQN 模型权重文件（`.pth`） |
| `training_data.db` | SQLite 数据库（自动生成，记录训练超参数和每轮数据） |
| `training_curve.png` | 训练曲线图（自动生成） |

---

## 地图格式

系统支持三种格式的路线图，通过 `--map` 参数自动识别。

### 1. 文本格式 (.txt)

```
S . . . . # . . G      ← S=起点 G=终点 .=空地 #=障碍物
. # # . . . . . .
. . . # . . # . .
```

- 空格分隔的符号矩阵
- 注释行以 `#` 开头（含多字符 token）
- 支持符号：`S`(起点) `G`(终点) `.`(空地) `#`/`@`/`X`(障碍物)

### 2. JSON 格式 (.json)

```json
{
  "grid": [
    [2, 0, 0, 0, 0, 0, 0, 0, 0, 3],
    [0, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    ...
  ],
  "start": [0, 0],
  "goal": [0, 9]
}
```

数字含义：`0`=空地 `1`=障碍物 `2`=起点 `3`=终点

### 3. 图片格式 (.png / .jpg / .bmp)

每个像素 = 一个网格格子：

| 颜色 | 含义 |
|------|------|
| 白色 (255,255,255) | 空地 |
| 黑色 (0,0,0) | 障碍物 |
| 绿色 (0,255,0) | 起点 |
| 红色 (255,0,0) | 终点 |

**用画图软件就能做**，每像素一格，保存即可使用。

---

## 使用指南

### 1. A\* 纯寻路（快速看路径）

```bash
python pathfinder.py --map maps/simple.json
python pathfinder.py --map maps/maze.txt --verbose --no-render
python pathfinder.py --map maps/maze_image.png --diagonal
```

### 2. 融合避障（A\* + DQN + 动态障碍物）

```bash
# 加载自定义路线图 + 3个动态障碍物
python main.py --map maps/simple.json --num-dynamic 3

# 指定起点终点 + 更多障碍物
python main.py --map maps/custom.txt --start 0 0 --goal 24 24 --num-dynamic 5

# 图片地图
python main.py --map maps/maze_image.png --num-dynamic 3

# 用已有模型评估（不训练）
python main.py --map maps/simple.json --eval
```

### 3. 训练新模型

```bash
# 默认参数训练（20×20，50 回合）
python main.py --no-render

# 使用 GUI 配置参数
python main.py --gui
```

### 4. 模型评估

```bash
# 默认评估（100 回合）
python evaluate.py

# 带可视化
python evaluate.py --render --episodes 50

# 保存 CSV 结果
python evaluate.py --seed 42 --save_csv
```

### 完整参数参考

#### main.py

| 参数 | 说明 |
|------|------|
| `--map` / `-m` | 路线图文件（.txt/.json/.png） |
| `--start ROW COL` | 覆盖起点坐标 |
| `--goal ROW COL` | 覆盖终点坐标 |
| `--num-dynamic N` | 动态障碍物数量（默认 3） |
| `--diagonal` | 允许 A\* 对角线移动 |
| `--model` | 预训练 DQN 模型路径 |
| `--eval` | 评估模式，不训练 |
| `--no-render` | 不显示可视化窗口 |
| `--gui` | 使用 Tkinter 配置窗口 |

#### pathfinder.py

| 参数 | 说明 |
|------|------|
| `--map` / `-m` | 地图文件路径 |
| `--start` / `--goal` | 覆盖起点/终点 |
| `--diagonal` | 八方向移动 |
| `--mode astar/dqn` | 寻路模式 |
| `--model` | DQN 模型路径 |
| `--generate` | 生成随机地图 |
| `--size` / `--obstacle-ratio` | 生成地图参数 |
| `--save` | 保存生成的地图 |
| `--no-render` / `--verbose` | 输出控制 |

---

## 系统架构

```
用户交互层
  ├── 命令行 (pathfinder.py / main.py)
  ├── 可视化窗口 (pygame)
  └── 参数配置面板 (Tkinter)
        ↓
算法调度层
  ├── A* 规划模块 (astar_planner.py)
  ├── DQN 智能体 (dqn_agent.py)
  └── 融合控制器 (fusion_controller.py)
        ↓
数据与模型层
  ├── 栅格环境 (environment.py)
  ├── 经验回放池
  └── Dueling DQN 网络
        ↓
可视化与输出层
  ├── 路径动态绘制 (pygame)
  ├── 实时训练曲线 (matplotlib)
  └── 评估报告 (evaluate.py)
```

---

## 常见问题

**Q: 提示 `ModuleNotFoundError: No module named 'pygame'`**
A: 执行 `pip install pygame torch numpy matplotlib pillow`

**Q: 模型加载报 `size mismatch`**
A: 预训练模型与当前地图尺寸不同，系统会自动训练适配。或使用同尺寸地图。

**Q: 可视化窗口超出屏幕**
A: 系统已自适应屏幕大小，可调小网格尺寸或降低格子大小。

**Q: 如何创建自己的地图？**
A: 用文本编辑器写 `.txt` 文件、或编辑 `.json`、或用画图软件画像素图，然后 `--map` 引用即可。
