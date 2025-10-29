from typing import List
import numpy as np
from utils import Particle

### 可以在这里写下一些你需要的变量和函数 ###
COLLISION_DISTANCE = 1
MAX_ERROR = 50
K_WEIGHT = 7.75  # Reduced from 8.0 for more stable weights
POSITION_NOISE = 0.03  # Increased from 0.02 for better exploration
THETA_NOISE = 0.15  # Increased from 0.1 for better orientation diversity
MIN_WALL_DIST = 0.4  # Reduced from 0.5 to allow more coverage
RESAMPLE_RATIO = 0.7  # Portion of particles to keep during resampling
MIN_WEIGHT = 1e-100  # Minimum weight to prevent numerical underflow
### 可以在这里写下一些你需要的变量和函数 ###


def generate_uniform_particles(walls, N):
    """
    输入：
    walls: 维度为(xxx, 2)的np.array, 地图的墙壁信息，具体设定请看README关于地图的部分
    N: int, 采样点数量
    输出：
    particles: List[Particle], 返回在空地上均匀采样出的N个采样点的列表，每个点的权重都是1/N
    """
    all_particles: List[Particle] = []
    ### 你的代码 ###
    # Get map boundaries with safe margin
    min_x, max_x = min(walls[:,0]) + 0.5, max(walls[:,0])
    min_y, max_y = min(walls[:,1]) + 0.5, max(walls[:,1])
    
    # Generate particles in valid positions
    while len(all_particles) < N:
        x = np.random.uniform(min_x, max_x)
        y = np.random.uniform(min_y, max_y)
        theta = np.random.uniform(0, 2*np.pi)
        
        # Check against all walls
        valid = True
        for wall in walls:
            if np.linalg.norm([x-wall[0], y-wall[1]]) < MIN_WALL_DIST:
                valid = False
                break
        if valid:
            all_particles.append(Particle(x, y, theta, 1.0/N))
    ### 你的代码 ###
    return all_particles


def calculate_particle_weight(estimated, gt):
    """
    输入：
    estimated: np.array, 该采样点的距离传感器数据
    gt: np.array, Pacman实际位置的距离传感器数据
    输出：
    weight, float, 该采样点的权重
    """
    weight = 1.0
    ### 你的代码 ###
    error = np.abs(estimated - gt)
    clipped_error = np.clip(error, 0, 5.0)  # Clip extreme errors
    total_error = np.mean(clipped_error)
    
    # Stable weight calculation
    weight = np.exp(-K_WEIGHT * total_error) + MIN_WEIGHT
    return weight


def resample_particles(walls, particles: List[Particle]):
    """
    输入：
    walls: 维度为(xxx, 2)的np.array, 地图的墙壁信息，具体设定请看README关于地图的部分
    particles: List[Particle], 上一次采样得到的粒子，注意是按权重从大到小排列的
    输出：
    particles: List[Particle], 返回重采样后的N个采样点的列表
    """
    resampled_particles: List[Particle] = []
    ### 你的代码 ###
    weights = np.array([p.weight for p in particles])
    weights = np.clip(weights, MIN_WEIGHT, 1.0)  # Ensure numerical stability
    weights /= np.sum(weights)
    
    # Systematic resampling with partial renewal
    N_keep = int(len(particles) * RESAMPLE_RATIO)
    N_new = len(particles) - N_keep
    
    # Resample majority of particles
    indices = np.random.choice(len(particles), size=N_keep, p=weights)
    for idx in indices:
        p = particles[idx]
        # Add reduced noise to good particles
        noise_scale = 0.5 * (1.0 - weights[idx])
        new_pos = p.position + noise_scale * np.random.normal(0, POSITION_NOISE, 2)
        new_theta = (p.theta + noise_scale * np.random.normal(0, THETA_NOISE)) % (2*np.pi)
        resampled_particles.append(Particle(new_pos[0], new_pos[1], new_theta, 1.0/len(particles)))
    
    # Add completely new particles to maintain diversity
    resampled_particles.extend(generate_uniform_particles(walls, N_new))
    ### 你的代码 ###
    return resampled_particles

def apply_state_transition(p: Particle, traveled_distance, dtheta):
    """
    输入：
    p: 采样的粒子
    traveled_distance, dtheta: ground truth的Pacman这一步相对于上一步运动方向改变了dtheta，并移动了traveled_distance的距离
    particle: 按照相同方式进行移动后的粒子
    """
    ### 你的代码 ###
    move_noise = POSITION_NOISE * (1.0 + min(traveled_distance, 1.0))
    rot_noise = THETA_NOISE * (1.0 + min(abs(dtheta), 1.0))
    
    # Update orientation first
    p.theta = (p.theta + dtheta + np.random.normal(0, rot_noise)) % (2*np.pi)
    
    # Then update position
    effective_distance = max(0, traveled_distance + np.random.normal(0, move_noise))
    p.position[0] += effective_distance * np.cos(p.theta)
    p.position[1] += effective_distance * np.sin(p.theta)
    ### 你的代码 ###
    return p

def get_estimate_result(particles: List[Particle]):
    """
    输入：
    particles: List[Particle], 全部采样粒子
    输出：
    final_result: Particle, 最终的猜测结果
    """
    final_result = Particle()
    ### 你的代码 ###
    # Use robust averaging of top particles
    particles.sort(key=lambda p: p.weight, reverse=True)
    top_particles = particles[:max(30, len(particles)//5)]  # Top 20% or 20 particles
    
    # Position as weighted median (more robust than mean)
    positions = np.array([p.position for p in top_particles])
    weights = np.array([p.weight for p in top_particles])
    final_result.position = np.average(positions, axis=0, weights=weights)
    
    # Orientation as circular mean
    final_result.theta = np.arctan2(
        np.sum([np.sin(p.theta) * p.weight for p in top_particles]),
        np.sum([np.cos(p.theta) * p.weight for p in top_particles])
    )
    ### 你的代码 ###
    return final_result