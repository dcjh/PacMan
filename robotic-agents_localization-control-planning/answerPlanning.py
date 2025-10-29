import numpy as np
from typing import List
from utils import TreeNode
from simuScene import PlanningMap
import time

### 定义一些你需要的变量和函数 ###
STEP_DISTANCE = 0.5
TARGET_THRESHOLD = 0.25
MAX_ITERATIONS = 1000
PATH_FOLLOW_STEPS = 5
SMOOTHING_FACTOR = 0.2
VELOCITY_SCALE = 0.5
NEARBY_FOOD_RADIUS = 0.5
### 定义一些你需要的变量和函数 ###


class RRT:
    def __init__(self, walls) -> None:
        """
        输入包括地图信息，你需要按顺序吃掉的一列事物位置 
        注意：只有按顺序吃掉上一个食物之后才能吃下一个食物，在吃掉上一个食物之前Pacman经过之后的食物也不会被吃掉
        """
        self.map = PlanningMap(walls)
        self.walls = walls
        
        # 其他需要的变量
        ### 你的代码 ###      
        self.path = []
        self.tree = []
        self.current_target_idx = 0
        self.next_food = None
        self.follow_count = 0
        ### 你的代码 ###
        
        
    def find_path(self, current_position, next_food):
        """
        在程序初始化时，以及每当 pacman 吃到一个食物时，主程序会调用此函数
        current_position: pacman 当前的仿真位置
        next_food: 下一个食物的位置
        
        本函数的默认实现是调用 build_tree，并记录生成的 path 信息。你可以在此函数增加其他需要的功能
        """
        
        ### 你的代码 ###               
        self.next_food = np.array(next_food)
        self.path = []
        
        if not self.map.checkline(current_position.tolist(), self.next_food.tolist())[0]:
            self.path = [np.array(current_position), self.next_food]
            self.current_target_idx = 0
            return True

        for _ in range (200):
            path = self.build_tree(current_position, self.next_food)
            if path is not None and len(path) > 0:
                self.path = path
                self.current_target_idx = 0
                return True
            
        if not self.map.checkline(current_position.tolist(), self.next_food.tolist())[0]:
            self.path = [np.array(current_position), self.next_food]
            self.current_target_idx = 0
            return True

        self.path = [self.next_food]
        self.current_target_idx = 0
        return False  # Indicate we couldn't find a proper path
        ### 你的代码 ###
        
        
    def get_target(self, current_position, current_velocity):
        """
        主程序将在每个仿真步内调用此函数，并用返回的位置计算 PD 控制力来驱动 pacman 移动
        current_position: pacman 当前的仿真位置
        current_velocity: pacman 当前的仿真速度
        一种可能的实现策略是，仅作为参考：
        （1）记录该函数的调用次数
        （2）假设当前 path 中每个节点需要作为目标 n 次
        （3）记录目前已经执行到当前 path 的第几个节点，以及它的执行次数，如果超过 n，则将目标改为下一节点
        
        你也可以考虑根据当前位置与 path 中节点位置的距离来决定如何选择 target
        
        同时需要注意，仿真中的 pacman 并不能准确到达 path 中的节点。你可能需要考虑在什么情况下重新规划 path
        """
        target_pose = np.zeros_like(current_position)
        ### 你的代码 ###
        current_position = np.array(current_position)
        current_velocity = np.array(current_velocity)
        
        if self.next_food is None:
            return current_position
            
        # Check if we can go directly to the food
        if not self.map.checkline(current_position.tolist(), self.next_food.tolist())[0]:
            return self.next_food
            
        # If no path, try to find one
        if len(self.path) == 0:
            if not self.find_path(current_position, self.next_food):
                return self.next_food
            self.current_target_idx = 0
            
        # Make sure current target index is valid
        if self.current_target_idx >= len(self.path):
            self.current_target_idx = len(self.path) - 1
            
        target = self.path[self.current_target_idx]
        dist_to_target = np.linalg.norm(current_position - target)
        
        # If close to current target, move to next point in path
        if dist_to_target < TARGET_THRESHOLD:
            self.current_target_idx += 1
            if self.current_target_idx >= len(self.path):
                # Reached end of path, check if we can go directly to food
                if not self.map.checkline(current_position.tolist(), self.next_food.tolist())[0]:
                    return self.next_food
                # Otherwise replan path
                if not self.find_path(current_position, self.next_food):
                    return self.next_food
                self.current_target_idx = 0
                target = self.path[self.current_target_idx]
            else:
                target = self.path[self.current_target_idx]
                dist_to_target = np.linalg.norm(current_position - target)
                
        # Look ahead in path to find next visible point
        look_ahead = min(self.current_target_idx + 3, len(self.path) - 1)
        for i in range(self.current_target_idx + 1, look_ahead + 1):
            next_point = self.path[i]
            if not self.map.checkline(current_position.tolist(), next_point.tolist())[0]:
                target = next_point
                self.current_target_idx = i
                dist_to_target = np.linalg.norm(current_position - target)
                break
                
        # Calculate target direction
        target_dir = (target - current_position) / (dist_to_target + 1e-6)
        
        # Consider current velocity for smoother movement
        current_speed = np.linalg.norm(current_velocity)
        if current_speed > 0.1:
            velocity_dir = current_velocity / (current_speed + 1e-6)
            alignment = np.dot(velocity_dir, target_dir)
            if alignment > 0.7:  # If moving roughly in right direction
                target_dir = 0.8 * target_dir + 0.2 * velocity_dir
                target_dir = target_dir / (np.linalg.norm(target_dir) + 1e-6)
        
        # Calculate target position with velocity consideration
        target_pose = current_position + target_dir * min(VELOCITY_SCALE, dist_to_target)
        ### 你的代码 ###
        return target_pose
        
    ### 以下是RRT中一些可能用到的函数框架，全部可以修改，当然你也可以自己实现 ###
    def build_tree(self, start, goal):
        """
        实现你的快速探索搜索树，输入为当前目标食物的编号，规划从 start 位置食物到 goal 位置的路径
        返回一个包含坐标的列表，为这条路径上的pd targets
        你可以调用find_nearest_point和connect_a_to_b两个函数
        另外self.map的checkoccupy和checkline也可能会需要，可以参考simuScene.py中的PlanningMap类查看它们的用法
        """
        path = []
        graph: List[TreeNode] = []
        graph.append(TreeNode(-1, start[0], start[1]))
        ### 你的代码 ###
        start = np.array(start)
        goal = np.array(goal)
        
        graph.append(TreeNode(-1, start[0], start[1]))
        self.tree = graph
        
        # Get map bounds for sampling
        min_bounds = np.min(self.walls, axis=0) - STEP_DISTANCE
        max_bounds = np.max(self.walls, axis=0) + STEP_DISTANCE
        wall_positions = np.array(self.walls)
        
        for _ in range(MAX_ITERATIONS):
            # Higher probability to sample goal directly
            if np.random.random() < 0.3:
                sample = goal
            else:
                sample = np.random.uniform(min_bounds, max_bounds)
                
                # Avoid sampling too close to walls
                distances = np.linalg.norm(wall_positions - sample, axis=1)
                if np.min(distances) < STEP_DISTANCE * 0.8:
                    continue
                    
            nearest_idx, _ = self.find_nearest_point(sample, graph)
            if nearest_idx == -1:
                continue
                
            nearest = graph[nearest_idx].pos
            is_empty, new_point = self.connect_a_to_b(nearest, sample)
            
            if is_empty:
                graph.append(TreeNode(nearest_idx, new_point[0], new_point[1]))
                
                # Check if we're close enough to goal
                if np.linalg.norm(new_point - goal) < STEP_DISTANCE * 1.5:
                    if not self.map.checkline(new_point.tolist(), goal.tolist())[0]:
                        path = [goal]
                        curr_idx = len(graph) - 1
                        while curr_idx != -1:
                            path.append(graph[curr_idx].pos)
                            curr_idx = graph[curr_idx].parent_idx
                        path = path[::-1]
                        
                        # Simplify path by removing unnecessary waypoints
                        if len(path) > 2:
                            # Validate the path isn't going through walls
                            for i in range(len(path)-1):
                                if self.map.checkline(path[i].tolist(), path[i+1].tolist())[0]:
                                    return []  # Invalid path
                            i = 0
                            while i < len(path) - 2:
                                next_idx = min(i + 3, len(path) - 1)
                                while next_idx > i + 1:
                                    if not self.map.checkline(path[i].tolist(), path[next_idx].tolist())[0]:
                                        path[i+1:next_idx] = []
                                        break
                                    next_idx -= 1
                                i += 1
                        return path
        ### 你的代码 ###
        return path

    @staticmethod
    def find_nearest_point(point, graph):
        """
        找到图中离目标位置最近的节点，返回该节点的编号和到目标位置距离、
        输入：
        point：维度为(2,)的np.array, 目标位置
        graph: List[TreeNode]节点列表
        输出：
        nearest_idx, nearest_distance 离目标位置距离最近节点的编号和距离
        """
        nearest_idx = -1
        nearest_distance = 10000000.
        ### 你的代码 ###
        if not graph:
            return nearest_idx, nearest_distance
            
        point = np.array(point)
        positions = np.array([node.pos for node in graph])
        distances = np.linalg.norm(positions - point, axis=1)
        nearest_idx = np.argmin(distances)
        nearest_distance = distances[nearest_idx]
        ### 你的代码 ###
        return nearest_idx, nearest_distance
    
    def connect_a_to_b(self, point_a, point_b):
        """
        以A点为起点，沿着A到B的方向前进STEP_DISTANCE的距离，并用self.map.checkline函数检查这段路程是否可以通过
        输入：
        point_a, point_b: 维度为(2,)的np.array，A点和B点位置，注意是从A向B方向前进
        输出：
        is_empty: bool，True表示从A出发前进STEP_DISTANCE这段距离上没有障碍物
        newpoint: 从A点出发向B点方向前进STEP_DISTANCE距离后的新位置，如果is_empty为真，之后的代码需要把这个新位置添加到图中
        """
        is_empty = False
        newpoint = np.zeros(2)
        ### 你的代码 ###
        point_a = np.array(point_a)
        point_b = np.array(point_b)
        
        direction = point_b - point_a
        distance = np.linalg.norm(direction)
        
        if distance > 0:
            direction = direction / distance
            step = min(STEP_DISTANCE, distance)
            test_point = point_a + direction * step
            
            hit, _ = self.map.checkline(point_a.tolist(), test_point.tolist())
            if not hit and not self.map.checkoccupy(test_point.tolist()):
                newpoint = test_point
                is_empty = True
        ### 你的代码 ###
        return is_empty, newpoint
