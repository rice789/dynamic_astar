# config.py

# ========== 环境尺寸 ==========
GRID_SIZE = 20
CELL_PX = 30

# ========== 起点终点 ==========
START_POINT = (1, 1)
GOAL_POINT = (GRID_SIZE - 2, GRID_SIZE - 2)

# ========== 障碍物参数 ==========
NUM_DYNAMIC_OBS = 3
NUM_STATIC_OBS = 40
DYNAMIC_OBS_MOVE_INTERVAL = 1   # 每1步移动一次

# ========== 智能体移动速度 ==========
FPS = 30

# ========== A* 参数 ==========
ASTAR_ALLOW_DIAGONAL = False

# ========== DQN 超参数 ==========
STATE_DIM = GRID_SIZE * GRID_SIZE
ACTION_DIM = 4
LEARNING_RATE = 0.001
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 500
MEMORY_SIZE = 10000
BATCH_SIZE = 64
TARGET_UPDATE_FREQ = 100

# ========== 训练参数 ==========
TRAIN_EPISODES = 50
MAX_STEPS_PER_EPISODE = 200
RENDER_TRAIN = True
SAVE_MODEL_FREQ = 50

# ========== 融合策略 ==========
FUSION_MODE = "switch"

# ========== 数据库配置 ==========
USE_DATABASE = True
DATABASE_PATH = "training_data.db"