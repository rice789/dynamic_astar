import heapq
import numpy as np

def heuristic(a, b):
    """曼哈顿距离"""
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def a_star_path(start, goal, obstacle_map):
    """返回从start到goal的路径列表（不含起点），若不存在返回None

    参数:
        start: (row, col) 起点
        goal: (row, col) 终点
        obstacle_map: bool矩阵，True=不可通行
    返回:
        [(r,c), ...] 路径坐标列表（不含起点），或 None
    """
    start_node = tuple(start)
    goal_node = tuple(goal)

    # 起点=终点
    if start_node == goal_node:
        return []

    rows, cols = obstacle_map.shape
    open_set = []
    closed_set = set()

    g_score = {start_node: 0}
    f_score = {start_node: heuristic(start_node, goal_node)}
    parent = {}

    heapq.heappush(open_set, (f_score[start_node], start_node))

    while open_set:
        _, current = heapq.heappop(open_set)

        if current in closed_set:
            continue

        if current == goal_node:
            path = []
            while current in parent:
                path.append(current)
                current = parent[current]
            path.reverse()
            return path

        closed_set.add(current)

        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = current[0] + dx, current[1] + dy
            if not (0 <= nx < rows and 0 <= ny < cols):
                continue
            if obstacle_map[nx, ny]:
                continue
            neighbor = (nx, ny)
            if neighbor in closed_set:
                continue

            tentative_g = g_score[current] + 1
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                parent[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal_node)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))

    return None