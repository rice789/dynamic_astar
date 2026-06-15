import sqlite3

conn = sqlite3.connect("training_data.db")
cursor = conn.cursor()

# 查看所有表
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
print("Tables:", cursor.fetchall())

# 查看 episode_data 前 20 行
cursor.execute("SELECT * FROM episode_data LIMIT 20;")
for row in cursor.fetchall():
    print(row)

conn.close()