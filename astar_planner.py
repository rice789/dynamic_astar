import heapq
import numpy as np


def heuristic(a, b, diagonal=False):
    """启发式距离: 四方向用曼哈顿, 八方向用切比雪夫"""
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    if diagonal:
        return max(dr, dc)  # 切比雪夫距离
    return dr + dc          # 曼哈顿距离


def a_star_path(start, goal, obstacle_map, diagonal=False):
    """返回从start到goal的路径列表（不含起点），若不存在返回None

    参数:
        start: (row, col) 起点
        goal: (row, col) 终点
        obstacle_map: bool矩阵，True=不可通行
        diagonal: 是否允许对角线移动（八方向）
    返回:
        [(r,c), ...] 路径坐标列表（不含起点），或 None
    """
    start_node = tuple(start)
    goal_node = tuple(goal)

    if start_node == goal_node:
        return []

    rows, cols = obstacle_map.shape
    open_set = []
    closed_set = set()

    # 方向集
    if diagonal:
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (-1, 1), (1, -1), (1, 1)]
    else:
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    g_score = {start_node: 0}
    f_score = {start_node: heuristic(start_node, goal_node, diagonal)}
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

        for dx, dy in directions:
            nx, ny = current[0] + dx, current[1] + dy
            if not (0 <= nx < rows and 0 <= ny < cols):
                continue
            if obstacle_map[nx, ny]:
                continue
            neighbor = (nx, ny)
            if neighbor in closed_set:
                continue

            # 对角线移动成本略高（约1.414），取近似值1.0或1.414
            step_cost = 1.414 if diagonal and dx != 0 and dy != 0 else 1.0
            tentative_g = g_score[current] + step_cost
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                parent[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal_node, diagonal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))

    return None