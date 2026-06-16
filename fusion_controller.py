"""
fusion_controller.py - 算法融合控制器
优先使用 A* 规划全局路径，若路径被阻塞或不可用时切换到 DQN 智能体决策
"""

from astar_planner import a_star_path


class FusionController:
    def __init__(self, env, dqn_agent, diagonal=False):
        """
        :param env: GridWorld 环境实例
        :param dqn_agent: DQNAgent 实例
        :param diagonal: 是否允许 A* 对角线移动
        """
        self.env = env
        self.dqn_agent = dqn_agent
        self.diagonal = diagonal
        self.last_astar_path = None   # 最近一次 A* 规划的路径列表（不含起点）
        self.path_index = 0            # 当前路径索引

    def get_action(self, state, eval_mode=False):
        """
        融合决策：
        1. 尝试使用 A* 规划全局路径
        2. 如果 A* 成功找到路径且路径未被阻塞，则沿路径移动一步
        3. 否则（A* 失败或路径被阻塞），使用 DQN 选择动作

        :param state: 当前状态（扁平化网格）
        :param eval_mode: 是否为评估模式（若为 True，DQN 不探索）
        :return: 动作 (0=上, 1=下, 2=左, 3=右)
        """
        # 获取当前障碍物地图
        obs_map = self.env.get_obstacle_map_for_astar()
        start = tuple(self.env.agent_pos)
        goal = self.env.goal

        # 尝试 A* 规划（当路径为空或已走到尽头时重新规划）
        need_replan = (self.last_astar_path is None or
                       self.path_index >= len(self.last_astar_path))

        if need_replan:
            path = a_star_path(start, goal, obs_map, diagonal=self.diagonal)
            if path is not None:
                self.last_astar_path = path
                self.path_index = 0
            else:
                # A* 无路，直接使用 DQN
                return self.dqn_agent.select_action(state, eval_mode)
        else:
            # 检查当前路径下一步是否仍然可行（未被动态障碍物阻塞）
            if self.path_index < len(self.last_astar_path):
                next_step = self.last_astar_path[self.path_index]
                if self.env.is_obstacle(next_step[0], next_step[1]):
                    # 路径被阻塞，重新规划
                    new_path = a_star_path(start, goal, obs_map, diagonal=self.diagonal)
                    if new_path is not None:
                        self.last_astar_path = new_path
                        self.path_index = 0
                    else:
                        return self.dqn_agent.select_action(state, eval_mode)

        # 沿着 A* 路径移动一步
        if self.last_astar_path and self.path_index < len(self.last_astar_path):
            next_pos = self.last_astar_path[self.path_index]
            dx = next_pos[0] - self.env.agent_pos[0]
            dy = next_pos[1] - self.env.agent_pos[1]

            # 动作映射
            action_map = {(-1, 0): 0, (1, 0): 1, (0, -1): 2, (0, 1): 3}

            if (dx, dy) not in action_map:
                # 对角线步 → 拆解为第一个合法轴向步
                cardinals = []
                if dx != 0:
                    cardinals.append((dx if dx > 0 else -1, 0))
                if dy != 0:
                    cardinals.append((0, dy if dy > 0 else -1))
                # 取第一个可通过的轴向步
                for cdx, cdy in cardinals:
                    nx, ny = self.env.agent_pos[0] + cdx, self.env.agent_pos[1] + cdy
                    if not self.env.is_obstacle(nx, ny):
                        return action_map[(cdx, cdy)]
                # 全部堵死 → DQN 兜底
                self.last_astar_path = None
                self.path_index = 0
                return self.dqn_agent.select_action(state, eval_mode)

            action = action_map[(dx, dy)]
            self.path_index += 1
            return action
        else:
            # 兜底：使用 DQN
            return self.dqn_agent.select_action(state, eval_mode)