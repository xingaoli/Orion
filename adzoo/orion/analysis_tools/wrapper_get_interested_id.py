import pickle
import sys
from gc import set_threshold
from zipfile import error
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.spatial import KDTree
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

def invert_pose(pose):
    inv_pose = np.eye(4)
    inv_pose[:3, :3] = np.transpose(pose[:3, :3])
    inv_pose[:3, -1] = - inv_pose[:3, :3] @ pose[:3, -1]
    return inv_pose

class AdaptiveObstacleFilter:
    def __init__(self, trajectory, frame_idx):
        """
        自适应的障碍物过滤器，支持直行和弯道场景

        参数:
            trajectory: 自车轨迹点 (N×2数组)
        """
        self.trajectory = np.array(trajectory)
        self.frame_idx = frame_idx
        self._setup_reference()

    def _setup_reference(self):
        """设置参考坐标系并构建Frenet系统"""
        # 当前自车位置（轨迹最后一个点）
        cur_idx = self.frame_idx
        self.current_pos = self.trajectory[cur_idx] if len(self.trajectory) > 0 else np.array([0, 0])

        # 构建Frenet坐标系系统
        if len(self.trajectory) >= 3 and not trajectory.sum()==0:
            self._build_frenet_system()
        else:
            self.frenet_system = None
            raise 'error!!!'

    def preprocess_trajectory(self, traj, window_size=20, poly_order=3, resample_step=1):
        """
        轨迹预处理流水线：滤波→样条→重采样
        :param traj: 原始轨迹点 [N,2]
        :param window_size: 滤波窗口大小
        :param poly_order: 多项式阶数
        :param resample_step: 重采样间距(米)
        """
        # 1. Savitzky-Golay滤波 (核心降噪步骤)
        traj_filt = np.empty_like(traj)
        traj_filt[:, 0] = savgol_filter(traj[:, 0], window_size, poly_order)
        traj_filt[:, 1] = savgol_filter(traj[:, 1], window_size, poly_order)

        # 2. 构建三次样条曲线
        diff = np.diff(traj_filt, axis=0)
        dists = np.linalg.norm(diff, axis=1)
        dists[dists < 1e-6] = 1e-6  # 关键修复：避免零距离

        print("最小距离:", np.min(dists))

        s = np.concatenate(([0], np.cumsum(dists)))

        spline_x = CubicSpline(s, traj_filt[:, 0])
        spline_y = CubicSpline(s, traj_filt[:, 1])

        # 3. 均匀重采样（平滑输出）
        total_length = s[-1]
        new_s = np.arange(0, total_length, resample_step)
        new_traj = np.column_stack([
            spline_x(new_s),
            spline_y(new_s)
        ])

        self.trajectory = new_traj

    def _build_frenet_system(self):
        """为弯道场景构建Frenet坐标系系统"""
        self.preprocess_trajectory(self.trajectory)

        # 计算累积弧长（基于滤波后轨迹）
        diff = np.diff(self.trajectory, axis=0)
        distances = np.linalg.norm(diff, axis=1)
        self.s = np.concatenate(([0], np.cumsum(distances)))

        self.spline_x = CubicSpline(self.s, self.trajectory[:, 0])
        self.spline_y = CubicSpline(self.s, self.trajectory[:, 1])

        # 构建KDTree用于最近点搜索
        self.kdtree = KDTree(self.trajectory)

        _, cur_idx = self.kdtree.query(self.current_pos)

        # 计算行驶方向
        if len(self.trajectory) >= 2 and not self.trajectory.sum() == 0 and cur_idx < len(self.trajectory) - 1:
            self.direction = self.trajectory[cur_idx + 1] - self.trajectory[cur_idx]
            # 归一化方向向量
            self.direction = self.direction / np.linalg.norm(self.direction)
        else:
            self.direction = np.array([1, 0])  # 默认向前

        self.frenet_system = True

    def filter_obstacles(self, obstacles):
        """
        过滤感兴趣区域内的障碍物

        参数:
            obstacles: 障碍物列表，每个障碍物为字典，包含'position'(x,y)

        返回:
            在ROI内的障碍物列表
        """
        roi_obstacles = []

        for obs in obstacles:
            position = np.array(obs['position'])

            # 根据场景选择过滤方法
            if self.frenet_system:
                # 弯道场景：使用Frenet坐标系
                in_roi = self._frenet_filter(position)
            else:
                # 直行场景：使用简化矩形过滤
                in_roi = self._simple_rect_filter(position)

            if in_roi:
                roi_obstacles.append(obs)

        return roi_obstacles

    def _simple_rect_filter(self, position):
        """直行场景的矩形区域过滤"""
        # 计算相对于自车的坐标
        rel_pos = position - self.current_pos

        # 在行驶方向上的投影（纵向）
        s = np.dot(rel_pos, self.direction)

        # 垂直于行驶方向的投影（横向）
        d = np.dot(rel_pos, np.array([-self.direction[1], self.direction[0]]))

        # 检查是否在ROI内：纵向-10到10m，横向-7.5到7.5m
        return (-10 <= s <= 10) and (-7.5 <= d <= 7.5)

    def _frenet_filter(self, position):
        """弯道场景的Frenet坐标系过滤"""
        # 找到轨迹上最近的点
        dist, idx = self.kdtree.query(position)
        closest_point = self.trajectory[idx]

        distance_threshold = 15.0  # 设定一个合理的最大关联距离阈值 (例如15米)
        if dist > distance_threshold:
            return False  # 障碍物距离参考轨迹太远，不考虑

        # 计算当前点的切线方向
        tangent = self._get_tangent_at_index(idx)
        tangent = tangent / np.linalg.norm(tangent)

        # 计算法线方向
        normal = np.array([-tangent[1], tangent[0]])

        # 计算障碍物到最近点的向量
        vector_to_point = position - closest_point

        # 计算横向偏移（d坐标）
        d = np.dot(vector_to_point, normal)

        # 计算纵向偏移（s坐标） - 相对车辆位置
        # 先找到自车位置的弧长
        _, ego_idx = self.kdtree.query(self.current_pos)
        ego_s = self.s[ego_idx]

        # 计算障碍物位置的弧长
        obs_s = self.s[idx]

        # 相对弧长 = 障碍物弧长 - 自车弧长
        s = obs_s - ego_s

        # 检查是否在ROI内：纵向-10到10m，横向-7.5到7.5m
        return (-10 <= s <= 10) and (-7.5 <= d <= 7.5)

    def _get_tangent_at_index(self, idx):
        """获取指定索引处的切线方向（导数）"""
        # 如果是第一个点
        if idx == 0:
            return self.trajectory[1] - self.trajectory[0]

        # 如果是最后一个点
        if idx == len(self.trajectory) - 1:
            return self.trajectory[-1] - self.trajectory[-2]

        # 中间点使用样条导数
        s_val = self.s[idx]
        dx = self.spline_x.derivative()(s_val)
        dy = self.spline_y.derivative()(s_val)
        return np.array([dx, dy])

    def get_roi_boundary(self):
        """获取ROI区域的边界点，用于可视化"""
        if not self.frenet_system or len(self.trajectory) < 3:
            # 直行场景：返回矩形角点
            return self._get_rect_roi_boundary()
        else:
            # 弯道场景：返回沿轨迹的ROI边界
            return self._get_frenet_roi_boundary()

    def _get_rect_roi_boundary(self):
        """获取矩形ROI区域的边界点"""
        pos = self.current_pos
        direction = self.direction
        normal = np.array([-direction[1], direction[0]])

        # 计算矩形的四个角点
        corners = [
            pos - 10 * direction + 7.5 * normal,
            pos - 10 * direction - 7.5 * normal,
            pos + 10 * direction - 7.5 * normal,
            pos + 10 * direction + 7.5 * normal,
            pos - 10 * direction + 7.5 * normal  # 闭合
        ]

        return np.array(corners)

    def _get_frenet_roi_boundary(self):
        """获取弯道场景的ROI边界点"""
        # 找到自车位置的弧长
        _, ego_idx = self.kdtree.query(self.current_pos)
        ego_s = self.s[ego_idx]

        # 确定ROI范围的弧长区间（前后各10米）
        s_min = max(0, ego_s - 10)
        s_max = min(self.s[-1], ego_s + 10)
        s_points = np.linspace(s_min, s_max, 20)

        # 计算左右边界点
        left_bound = []
        right_bound = []

        for i, s in enumerate(s_points):
            # 路径点位置
            x = self.spline_x(s_points[i])
            y = self.spline_y(s_points[i])

            # 切线方向
            dx = self.spline_x.derivative()(s_points[i])
            dy = self.spline_y.derivative()(s_points[i])
            tangent = np.array([dx, dy])
            tangent = tangent / np.linalg.norm(tangent)

            # 法线方向
            normal = np.array([-tangent[1], tangent[0]])

            # 左右边界点
            left_bound.append(np.array([x, y]) + 7.5 * normal)
            right_bound.append(np.array([x, y]) - 7.5 * normal)

        # 确保边界闭合
        boundary = left_bound + list(reversed(right_bound)) + [left_bound[0]]

        return np.array(boundary)

class AdvancedVisualizer:
    def __init__(self, filter, obstacles):
        """
        高级障碍物可视化器

        参数:
            filter: AdaptiveObstacleFilter实例
            obstacles: 障碍物列表
        """
        self.filter = filter
        self.obstacles = obstacles
        self.roi_obstacles = filter.filter_obstacles(obstacles)

    def visualize(self):
        """创建高级可视化图表"""
        plt.figure(figsize=(12, 10))

        # 绘制自车轨迹
        self._plot_trajectory()

        # 绘制自车当前位置
        self._plot_ego_vehicle()

        # 绘制所有障碍物
        self._plot_obstacles()

        # 绘制ROI区域
        self._plot_roi_area()

        # 设置图表属性
        plt.title('ego obstacle filter')
        plt.xlabel('X cor (meter)')
        plt.ylabel('Y cor (meter)')
        plt.grid(True)
        plt.axis('equal')
        plt.legend()
        plt.show()

    def _plot_trajectory(self):
        """绘制自车轨迹"""
        traj = self.filter.trajectory
        _, ego_idx = self.filter.kdtree.query(self.filter.current_pos)
        if len(traj) > 1:
            plt.plot(traj[:, 0], traj[:, 1], 'g-o', linewidth=1, markersize=6, label='ego trajs')
            plt.plot(traj[ego_idx][0], traj[ego_idx][1], 'ro', markersize=8)
        elif len(traj) == 1:
            plt.plot(traj[0, 0], traj[0, 1], 'go', markersize=10, label='自车位置')

    def _plot_ego_vehicle(self):
        """绘制自车当前位置"""
        pos = self.filter.current_pos
        # 绘制自车矩形
        car_width, car_length = 2.0, 4.5

        # 计算自车方向角度（单位：度）
        angle_rad = np.arctan2(self.filter.direction[1], self.filter.direction[0])
        angle_deg = np.degrees(angle_rad)

        car_rect = patches.Rectangle(
            (pos[0] - car_length / 2, pos[1] - car_width / 2),
            car_length, car_width,
            angle=angle_deg,
            edgecolor='green',
            facecolor='none',
            linewidth=2,
            label='ego'
        )
        plt.gca().add_patch(car_rect)

        # 标注自车位置
        plt.text(pos[0], pos[1], 'ego',
                 fontsize=12, ha='center', va='center', color='green',
                 bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

    def _plot_obstacles(self):
        """绘制所有障碍物"""
        for obs in self.obstacles:
            pos = obs['position']
            color = 'red' if obs in self.roi_obstacles else 'blue'

            # 绘制障碍物矩形
            obs_width, obs_length = 1.8, 1.8
            angle_deg = 0  # 障碍物方向不重要，设为0

            obs_rect = patches.Rectangle(
                (pos[0] - obs_length / 2, pos[1] - obs_width / 2),
                obs_length, obs_width,
                angle=angle_deg,
                edgecolor=color,
                facecolor='none',
                linewidth=1.5,
                alpha=0.7
            )
            plt.gca().add_patch(obs_rect)

            # 添加ID标签
            plt.text(pos[0], pos[1] + 1.5, f"{obs['id']}",
                     fontsize=6, ha='center', va='center',
                     color='white', bbox=dict(facecolor=color, alpha=0.8, edgecolor='none'))

    def _plot_roi_area(self):
        """绘制ROI区域"""
        # 获取ROI边界点
        roi_boundary = self.filter.get_roi_boundary()

        # 绘制ROI区域边界
        plt.plot(roi_boundary[:, 0], roi_boundary[:, 1], 'r--', linewidth=1.5, label='ROI region')

        # 填充ROI区域
        plt.fill(roi_boundary[:, 0], roi_boundary[:, 1], 'r', alpha=0.1)

        # 添加文本标注
        scenario = "turn scenario" if self.filter.frenet_system else "straight scenario"
        plt.text(self.filter.current_pos[0] - 10, self.filter.current_pos[1] + 10,
                 f"mode: {scenario}", fontsize=12, bbox=dict(facecolor='white', alpha=0.8))

def parse_args():
    parser = argparse.ArgumentParser(description='format gt for visualization')
    parser.add_argument('--input_path', help='inference result file path')
    parser.add_argument('--output_path', help='the dir to save visualization results')
    args = parser.parse_args()

    return args

# 测试代码 - 弯道场景
if __name__ == "__main__":

    args = parse_args()
    datas = pickle.load(open(args.input_path, 'rb'))
    ego_trajs = [i['ego2global_translation'] for i in datas]
    ego_trajs = np.stack(ego_trajs)[:, :2]

    for i in range(len(datas)):
        data = datas[i]
        cur_frame_idx = data['frame_idx']
        lidar2ego = data['sensors']['LIDAR_TOP']['lidar2ego']
        ego2global_r = data['ego2global_rotation']
        ego2global_t = data['ego2global_translation']
        ego2global = np.eye(4)
        ego2global[:3, :3] = ego2global_r
        ego2global[:3, 3] = ego2global_t
        lidar2global = ego2global @ lidar2ego

        lidar2global_r = lidar2global[:2, :2]
        lidar2global_t = lidar2global[:2, 3]

        gt_bboxes = data['gt_boxes_anno_info']['gt_bboxes_3d'][:, :2]
        gt_bboxes = gt_bboxes @ np.transpose(lidar2global_r) + lidar2global_t

        gt_bboxes_id = data['gt_boxes_anno_info']['gt_bboxes_3d'][:, 9]
        print("===== 弯道场景测试 =====")

        trajectory = ego_trajs

        obstacles = []
        for i in range(len(gt_bboxes_id)):
            obstacles.append({
                'id': gt_bboxes_id[i],
                'position': (gt_bboxes[i][0], gt_bboxes[i][1]),
            })

        # 创建过滤器
        filter = AdaptiveObstacleFilter(trajectory, cur_frame_idx)

        # 创建可视化器
        visualizer = AdvancedVisualizer(filter, obstacles)

        # 执行可视化
        print("自车位置:", filter.current_pos)
        print("行驶方向:", filter.direction)
        print(f"轨迹点数: {len(trajectory)}")
        print(f"ROI模式: {'弯道场景' if filter.frenet_system else '直行场景'}")
        interested_id = [obs['id'] for obs in visualizer.roi_obstacles]
        print("ROI内障碍物ID:", interested_id)
        # visualizer.visualize()

        data['gt_boxes_anno_info']['interested_id'] = interested_id

    interested_id_list = [v['gt_boxes_anno_info']['interested_id'] for v in datas]
    gt_id_list = [v['gt_boxes_anno_info']['gt_bboxes_3d'][:, 9] for v in datas]
    for i in range(len(interested_id_list)):
        for interested_id in interested_id_list[i]:
            if interested_id not in gt_id_list[i]:
                raise 'error!'

    pickle.dump(datas, open(args.output_path, 'wb'))