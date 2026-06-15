import heapq
import numpy as np
from config import ASTAR_ALLOW_DIAGONAL

def heuristic(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def a_star_path(start, goal, obstacle_map):
    """返回从start到goal的路径列表（不包括起点），若不存在返回None"""
    rows, cols = obstacle_map.shape
    open_set = []
    start_node = (start[0], start[1])
    goal_node = (goal[0], goal[1])

    g_score = {start_node: 0}
    f_score = {start_node: heuristic(start_node, goal_node)}
    parent = {}

    heapq.heappush(open_set, (f_score[start_node], start_node))

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal_node:
            # 重建路径
            path = []
            while current in parent:
                path.append(current)
                current = parent[current]
            path.reverse()
            return path

        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx, ny = current[0]+dx, current[1]+dy
            if 0 <= nx < rows and 0 <= ny < cols and not obstacle_map[nx, ny]:
                neighbor = (nx, ny)
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    parent[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + heuristic(neighbor, goal_node)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
    return None