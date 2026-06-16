"""
database.py - SQLite 数据库操作封装，用于持久化训练数据
"""

import sqlite3
import json
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple

class TrainingDatabase:
    def __init__(self, db_path: str = "training_data.db"):
        self.db_path = db_path
        self.conn = None
        self.cursor = None
        self._init_tables()

    def _init_tables(self):
        """创建数据库表（如果不存在）"""
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
        self.conn = sqlite3.connect(self.db_path)
        self.cursor = self.conn.cursor()

        # 训练运行记录表
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS training_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time TEXT NOT NULL,
                end_time TEXT,
                total_episodes INTEGER,
                config_snapshot TEXT,
                model_final_path TEXT
            )
        ''')

        # Episode 详细数据表
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS episode_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                episode_num INTEGER NOT NULL,
                total_reward REAL,
                steps INTEGER,
                epsilon REAL,
                timestamp TEXT,
                FOREIGN KEY (run_id) REFERENCES training_runs (run_id)
            )
        ''')

        # 超参数表（可选，用于对比实验）
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS hyperparams (
                param_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                learning_rate REAL,
                gamma REAL,
                epsilon_start REAL,
                epsilon_end REAL,
                epsilon_decay INTEGER,
                batch_size INTEGER,
                FOREIGN KEY (run_id) REFERENCES training_runs (run_id)
            )
        ''')

        self.conn.commit()

    def start_run(self, total_episodes: int, config_snapshot: Optional[Dict] = None) -> int:
        """
        开始一次训练运行，插入运行记录，返回 run_id
        config_snapshot: 可传入 config.py 中的关键参数（字典）
        """
        start_time = datetime.now().isoformat()
        config_json = json.dumps(config_snapshot, ensure_ascii=False) if config_snapshot else None
        self.cursor.execute(
            "INSERT INTO training_runs (start_time, total_episodes, config_snapshot) VALUES (?, ?, ?)",
            (start_time, total_episodes, config_json)
        )
        self.conn.commit()
        return self.cursor.lastrowid

    def end_run(self, run_id: int, model_final_path: str = None):
        """更新运行结束时间和模型路径"""
        end_time = datetime.now().isoformat()
        self.cursor.execute(
            "UPDATE training_runs SET end_time = ?, model_final_path = ? WHERE run_id = ?",
            (end_time, model_final_path, run_id)
        )
        self.conn.commit()

    def save_episode(self, run_id: int, episode_num: int, total_reward: float, steps: int, epsilon: float):
        """保存单个 episode 的数据"""
        timestamp = datetime.now().isoformat()
        self.cursor.execute(
            "INSERT INTO episode_data (run_id, episode_num, total_reward, steps, epsilon, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, episode_num, total_reward, steps, epsilon, timestamp)
        )
        self.conn.commit()

    def save_hyperparams(self, run_id: int, params: Dict[str, Any]):
        """保存超参数配置"""
        self.cursor.execute('''
            INSERT INTO hyperparams 
            (run_id, learning_rate, gamma, epsilon_start, epsilon_end, epsilon_decay, batch_size)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            run_id,
            params.get('LEARNING_RATE'),
            params.get('GAMMA'),
            params.get('EPSILON_START'),
            params.get('EPSILON_END'),
            params.get('EPSILON_DECAY'),
            params.get('BATCH_SIZE')
        ))
        self.conn.commit()

    def get_all_runs(self) -> List[Tuple]:
        """查询所有训练运行记录（用于分析）"""
        self.cursor.execute("SELECT run_id, start_time, end_time, total_episodes FROM training_runs ORDER BY run_id DESC")
        return self.cursor.fetchall()

    def get_episodes_by_run(self, run_id: int) -> List[Tuple]:
        """查询某次运行的所有 episode 数据"""
        self.cursor.execute("SELECT episode_num, total_reward, steps, epsilon FROM episode_data WHERE run_id = ? ORDER BY episode_num", (run_id,))
        return self.cursor.fetchall()

    def close(self):
        """关闭数据库连接"""
        if self.conn:
            self.conn.close()