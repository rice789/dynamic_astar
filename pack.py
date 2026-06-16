"""
pack.py - 使用 PyInstaller 打包项目为可执行文件
运行方式：在项目根目录下执行 python pack.py
"""

import os
import sys
from PyInstaller.__main__ import run

# ---------- 配置参数 ----------
# 主程序入口
MAIN_SCRIPT = "main.py"

# 需要打包的额外数据文件/目录 (源路径;目标路径)
# 注意：Windows 使用分号 ; 分隔，Linux/macOS 使用冒号 :
if sys.platform == "win32":
    SEP = ";"
else:
    SEP = ":"

DATA_FILES = [
    ("models", "models"),           # 模型文件夹
    ("maps", "maps"),               # 地图文件
    ("training_data.db", "."),      # 数据库文件
]

# 需要隐藏导入的模块（防止动态导入缺失）
HIDDEN_IMPORTS = [
    "PIL", "PIL.Image",
    "matplotlib.backends.backend_tkagg",
    "tkinter", "sqlite3",
    "pygame", "torch", "numpy", "matplotlib",
]

# PyInstaller 选项
OPTIONS = [
    "--onedir",                     # 打包成文件夹（推荐，启动快）
    "--console",                    # 显示控制台窗口（debug/输出可见）
    "--name", "DynamicAstar",     # 输出 exe 的名称
    #"--icon", "icon.ico",                 # 可设置图标路径，如 "icon.ico"
]

# 构建命令行参数
args = [MAIN_SCRIPT] + OPTIONS

# 添加数据文件
for src, dst in DATA_FILES:
    args.append(f"--add-data={src}{SEP}{dst}")

# 添加隐藏导入
for mod in HIDDEN_IMPORTS:
    args.append(f"--hidden-import={mod}")

# 可选：添加排除不必要的模块以减小体积（可根据需要添加）
# args.append("--exclude-module=test")
# args.append("--exclude-module=tkinter.test")

# 运行打包
print("开始打包，请稍候...")
print(f"命令行参数: {args}")
run(args)

print("打包完成！可执行文件位于 ./dist/DynamicAstar/ 目录下")