"""查看训练数据库内容"""
import sqlite3
import sys

db_path = sys.argv[1] if len(sys.argv) > 1 else "training_data.db"

try:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # 查看所有表
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    if not tables:
        print(f"数据库 '{db_path}' 中无数据表")
        sys.exit(1)
    print(f"=== 数据库: {db_path} ===")
    print(f"数据表: {[t[0] for t in tables]}\n")

    # 查看 training_runs
    cursor.execute("SELECT * FROM training_runs ORDER BY run_id DESC;")
    rows = cursor.fetchall()
    if rows:
        print(f"--- training_runs ({len(rows)} 条) ---")
        for r in rows:
            print(f"  run_id={r[0]}, 开始={r[1]}, 结束={r[2]}, 回合={r[3]}")

    # 查看 episode_data 前 20 行
    cursor.execute("SELECT * FROM episode_data LIMIT 20;")
    rows = cursor.fetchall()
    if rows:
        print(f"\n--- episode_data (显示前 {len(rows)} 条) ---")
        for r in rows:
            print(f"  run_id={r[1]}, ep={r[2]}, reward={r[3]:.2f}, steps={r[4]}, eps={r[5]:.3f}")
    else:
        print("\nepisode_data 为空")

    conn.close()
except sqlite3.Error as e:
    print(f"数据库错误: {e}")
except FileNotFoundError:
    print(f"数据库文件不存在: {db_path}")