import pickle
import sys
sys.path.append('')
import os
import argparse
import os.path as osp
from PIL import Image
from tqdm import tqdm
from typing import List, Dict

import cv2
import mmcv
import torch
import numpy as np

# 兼容numpy2.0+环境保存的文件
import sys
import numpy.core as np_core
sys.modules['numpy._core'] = np_core
sys.modules['numpy._core.multiarray'] = np_core.multiarray

import matplotlib.pyplot as plt
from pyquaternion import Quaternion
from matplotlib.collections import LineCollection
from nuscenes.utils.data_classes import Box
from nuscenes.eval.common.data_classes import EvalBoxes, EvalBox
from shapely.geometry import LineString
from mmcv.core.bbox.structures.nuscenes_box import CustomNuscenesBox, CustomDetectionBox, color_map
from mmcv.datasets.map_utils.struct import LiDARInstanceLines

# TODO: whether to rotate traj
def boxes_to_sensor(boxes: List[EvalBox], pose_record: Dict, cs_record: Dict):
    """
    Map boxes from global coordinates to the vehicle's sensor coordinate system.
    :param boxes: The boxes in global coordinates.
    :param pose_record: The pose record of the vehicle at the current timestamp.
    :param cs_record: The calibrated sensor record of the sensor.
    :return: The transformed boxes.
    """
    boxes_out = []
    for box in boxes:
        # Create Box instance.
        box = CustomNuscenesBox(
            box.translation, box.size, Quaternion(box.rotation), box.fut_trajs, name=box.detection_name
        )
        # Move box to ego vehicle coord system.
        box.translate(-np.array(pose_record['translation']))
        box.rotate(Quaternion(pose_record['rotation']).inverse)
        # Move box to sensor coord system.
        box.translate(-np.array(cs_record['translation']))
        box.rotate(Quaternion(cs_record['rotation']).inverse)

        boxes_out.append(box)

    return boxes_out

def enforce_orthogonal(R):
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt  # 保证正交性

def transform_matrix_to_dict(matrix):
    """将4x4齐次变换矩阵转换为包含四元数和位移的字典"""
    # 检查输入是否为4x4矩阵
    assert matrix.shape == (4, 4), "输入必须是4x4齐次变换矩阵"

    # 提取位移
    translation = matrix[:3, 3].tolist()

    # 提取旋转并转为四元数
    rotation_matrix = enforce_orthogonal(matrix[:3, :3])
    quaternion = Quaternion(matrix=rotation_matrix).q.tolist()

    return {
        'translation': translation,
        'rotation': quaternion
    }

def invert_pose(pose):
    inv_pose = np.eye(4)
    inv_pose[:3, :3] = np.transpose(pose[:3, :3])
    inv_pose[:3, -1] = - inv_pose[:3, :3] @ pose[:3, -1]
    return inv_pose

def get_gt_vec_maps(sample_id) -> None:
    """
    Get gt vec map for a given sample.
    """
    gt_masks = []
    gt_labels = []
    gt_bboxes = []

    map_element_class = {'Broken': 0, 'Solid': 1, 'SolidSolid': 2, 'Center': 3, 'TrafficLight': 4, 'StopSign': 5}
    mapped_class_names = list(map_element_class.keys())
    point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
    polyline_points_num = 20

    sample_anno = anno[sample_id]
    town_name = sample_anno['map_location']
    map_info = map_anno[town_name]
    lane_points = map_info['lane_points']
    lane_sample_points = map_info['lane_sample_points']
    lane_types = map_info['lane_types']
    trigger_volumes_points = map_info['trigger_volumes_points']
    trigger_volumes_sample_points = map_info['trigger_volumes_sample_points']
    trigger_volumes_types = map_info['trigger_volumes_types']
    world2lidar = np.array(sample_anno['sensors']['LIDAR_TOP']['map_pts_world2lidar'])
    ego_xy = np.linalg.inv(world2lidar)[0:2, 3]
    max_distance = 50
    chosed_idx = []

    for idx in range(len(lane_sample_points)):
        single_sample_points = lane_sample_points[idx]
        distance = np.linalg.norm((single_sample_points[:, 0:2] - ego_xy), axis=-1)
        if np.min(distance) < max_distance:
            chosed_idx.append(idx)

    polylines = []
    for idx in chosed_idx:
        if not lane_types[idx] in map_element_class.keys():
            continue
        points = lane_points[idx]
        points = np.concatenate([points, np.ones((points.shape[0], 1))], axis=-1)
        points_in_lidar = (world2lidar @ points.T).T
        mask = (points_in_lidar[:, 0] > point_cloud_range[0]) & (
                    points_in_lidar[:, 0] < point_cloud_range[3]) & (
                           points_in_lidar[:, 1] > point_cloud_range[1]) & (
                           points_in_lidar[:, 1] < point_cloud_range[4])
        points_in_lidar_range = points_in_lidar[mask, 0:2]
        if len(points_in_lidar_range) > 1:
            polylines.append(LineString(points_in_lidar_range))
            gt_label = map_element_class[lane_types[idx]]
            gt_labels.append(gt_label)

    for idx in range(len(trigger_volumes_points)):
        if not trigger_volumes_types[idx] in map_element_class.keys():
            continue
        points = trigger_volumes_points[idx]
        points = np.concatenate([points, np.ones((points.shape[0], 1))], axis=-1)
        points_in_lidar = (world2lidar @ points.T).T
        mask = (points_in_lidar[:, 0] > point_cloud_range[0]) & (
                    points_in_lidar[:, 0] < point_cloud_range[3]) & (
                           points_in_lidar[:, 1] > point_cloud_range[1]) & (
                           points_in_lidar[:, 1] < point_cloud_range[4])
        points_in_lidar_range = points_in_lidar[mask, 0:2]
        if mask.all():
            polylines.append(LineString(np.concatenate((points_in_lidar_range, points_in_lidar_range[0:1]), axis=0)))
            gt_label = map_element_class[trigger_volumes_types[idx]]
            gt_labels.append(gt_label)

    gt_labels = torch.tensor(gt_labels)
    gt_bboxes = LiDARInstanceLines(polylines, fixed_num=polyline_points_num,
                                   patch_size=(point_cloud_range[4] - point_cloud_range[1],
                                               point_cloud_range[3] - point_cloud_range[0]))
    gt_vecs = gt_bboxes.instance_list
    gt_vec_list = []
    for i, (gt_label, gt_vec) in enumerate(zip(gt_labels.numpy(), gt_vecs)):
        name = mapped_class_names[gt_label]
        one_map_anno_dict = dict(
            pts=np.array(list(gt_vec.coords)),
            pts_num=len(list(gt_vec.coords)),
            cls_name=name,
            type=gt_label,
        )
        gt_vec_list.append(one_map_anno_dict)
    return gt_vec_list

def visualize_sample(sample_token: str,
                     pred_boxes: EvalBoxes,
                     map_boxes,
                     conf_th: float = 0.4,
                     savepath: str = None,
                     traj_use_perstep_offset: bool = True,
                     colors_plt = ['cornflowerblue', 'cornflowerblue', 'yellow', 'green', 'red', 'red']) -> None:

    # 如果boxes不在lidar坐标系下，比如在全局坐标系下，需要旋转到lidar坐标系下
    # 以下只是为了对齐boxes_to_sensor的输入
    # lidar2ego = anno[sample_token]['sensors']['LIDAR_TOP']['lidar2ego']
    # lidar2global = invert_pose(anno[sample_token]['sensors']['LIDAR_TOP']['world2lidar'])
    # ego2global = lidar2global @ np.linalg.inv(lidar2ego)
    # lidar2ego = transform_matrix_to_dict(lidar2ego)
    # ego2global = transform_matrix_to_dict(ego2global)

    sample_id = sample_token_list.index(sample_token)

    boxes_est_local = pred_boxes[sample_token]

    boxes_out = []
    for box in boxes_est_local:
        # Create Box instance.
        box = CustomNuscenesBox(
            box.translation, box.size, Quaternion(box.rotation), box.fut_trajs, name=box.detection_name
        )
        boxes_out.append(box)

    boxes_est = boxes_out

    # Add scores to EST boxes.
    for box_est, box_est_global in zip(boxes_est, boxes_est_local):
        box_est.score = box_est_global.detection_score

    # Init axes.
    fig, axes = plt.subplots(1, 1, figsize=(4, 4))
    plt.xlim(xmin=-30, xmax=30)
    plt.ylim(ymin=-30, ymax=30)

    # Show Pred Map
    for vector in map_boxes:
        if 'confidence_level' in vector and vector['confidence_level'] < 0.6:
            continue
        pred_pts_3d = vector['pts']
        pred_label_3d = vector['type']
        pts_x = np.array([pt[0] for pt in pred_pts_3d])
        pts_y = np.array([pt[1] for pt in pred_pts_3d])

        axes.plot(pts_x, pts_y, color=colors_plt[pred_label_3d],linewidth=1,alpha=0.8,zorder=-1)
        axes.scatter(pts_x, pts_y, color=colors_plt[pred_label_3d],s=1,alpha=0.8,zorder=-1)  

    ignore_list = ['barrier', 'bicycle', 'traffic_cone']

    # Show Pred boxes.
    for i, box in enumerate(boxes_est):
        if box.name in ignore_list:
            continue
        # Show only predictions with a high score.
        assert not np.isnan(box.score), 'Error: Box score cannot be NaN!'
        # if box.score < conf_th or abs(box.center[0]) > 15 or abs(box.center[1]) > 30:
        #     continue
        if abs(box.center[0]) > 15 or abs(box.center[1]) > 30:
            continue
        box.render(axes, view=np.eye(4), colors=('tomato', 'tomato', 'tomato'), linewidth=1, box_idx=None)
        # if box.name in ['pedestrian']:
        #     continue
        # if traj_use_perstep_offset:
        #     mode_idx = [0, 1, 2, 3, 4, 5]
        #     box.render_fut_trajs_grad_color(axes, linewidth=1, mode_idx=mode_idx, fut_ts=6, cmap='autumn')
        # else:
        #     box.render_fut_trajs_coords(axes, color='tomato', linewidth=1)
        box.render_fut_trajs_coords(axes, color='tomato', linewidth=1, fut_ts=6)

    # Show Planning.
    axes.plot([-0.9, -0.9], [-2, 2], color='mediumseagreen', linewidth=1, alpha=0.8)
    axes.plot([-0.9, 0.9], [2, 2], color='mediumseagreen', linewidth=1, alpha=0.8)
    axes.plot([0.9, 0.9], [2, -2], color='mediumseagreen', linewidth=1, alpha=0.8)
    axes.plot([0.9, -0.9], [-2, -2], color='mediumseagreen', linewidth=1, alpha=0.8)
    axes.plot([0.0, 0.0], [0.0, 2], color='mediumseagreen', linewidth=1, alpha=0.8)
    plan_cmd = np.argmax(anno[sample_id]['ego_fut_cmd'])
    plan_traj = np.array(anno[sample_id]['ego_fut_trajs'])
    plan_traj[abs(plan_traj) < 0.01] = 0.0
    plan_traj = plan_traj.cumsum(axis=0)
    plan_traj = np.concatenate((np.zeros((1, plan_traj.shape[1])), plan_traj), axis=0)
    plan_traj = np.stack((plan_traj[:-1], plan_traj[1:]), axis=1)

    plan_vecs = None
    for i in range(plan_traj.shape[0]):
        plan_vec_i = plan_traj[i]
        x_linspace = np.linspace(plan_vec_i[0, 0], plan_vec_i[1, 0], 51)
        y_linspace = np.linspace(plan_vec_i[0, 1], plan_vec_i[1, 1], 51)
        xy = np.stack((x_linspace, y_linspace), axis=1)
        xy = np.stack((xy[:-1], xy[1:]), axis=1)
        if plan_vecs is None:
            plan_vecs = xy
        else:
            plan_vecs = np.concatenate((plan_vecs, xy), axis=0)

    cmap = 'winter'
    y = np.sin(np.linspace(1/2*np.pi, 3/2*np.pi, 301))
    colors = color_map(y[:-1], cmap)
    line_segments = LineCollection(plan_vecs, colors=colors, linewidths=1, linestyles='solid', cmap=cmap)
    axes.add_collection(line_segments)

    axes.axes.xaxis.set_ticks([])
    axes.axes.yaxis.set_ticks([])
    axes.axis('off')
    fig.set_tight_layout(True)
    fig.canvas.draw()
    plt.savefig(savepath+'/bev_pred.png', bbox_inches='tight', dpi=200)
    plt.close()

def lidar_render(sample_token, data, out_path=None, pred_data=None, traj_use_perstep_offset=True):
    bbox_gt_list = []

    sample_id = sample_token_list.index(sample_token)
    one_sample_gt_anno = data[sample_id]['gt_boxes_anno_info']
    gt_boxes_3d = one_sample_gt_anno['gt_bboxes_3d']

    if pred_data is not None:
        one_sample_gt_anno = pred_data[sample_id]['pred_boxes_anno_info']
        gt_boxes_3d = one_sample_gt_anno['gt_bboxes_3d']

    for idx in range(len(gt_boxes_3d)):
        gt_fut_trajs = one_sample_gt_anno['gt_fut_trajs']

        bbox_gt_list.append(CustomDetectionBox(
            sample_token=sample_token,
            translation=gt_boxes_3d[idx, 0:3],
            size=gt_boxes_3d[idx, 3:6],
            rotation=list(Quaternion(axis=[0, 0, 1], radians=-gt_boxes_3d[idx, 6] - np.pi / 2)),
            velocity=gt_boxes_3d[idx, 7:9],
            fut_trajs=tuple(gt_fut_trajs[idx].cumsum(axis=0)),
            ego_translation=(0.0, 0.0, 0.0) if 'ego2global_translation' not in one_sample_gt_anno
            else tuple(one_sample_gt_anno['ego2global_translation'][idx]),
            num_pts=-1 if 'num_pts' not in one_sample_gt_anno else int(one_sample_gt_anno['num_pts'][idx]),
            # detection_name=category_to_detection_name(content['category_name']),
            detection_name=one_sample_gt_anno['gt_names'][idx],
            detection_score=-1.0 if 'detection_score' not in one_sample_gt_anno else float(one_sample_gt_anno['detection_score'][idx]),
            attribute_name=''))

    if pred_data is not None and 'pred_map_anno_info' in pred_data:
        pass
    else:
        if pred_data is not None:
            gt_maps = get_gt_vec_maps(sample_token_list_gt.index(sample_token_list[sample_id]))
        else:    
            gt_maps = get_gt_vec_maps(sample_id)

    gt_annotations = EvalBoxes()
    gt_annotations.add_boxes(sample_token, bbox_gt_list)
    visualize_sample(sample_token, gt_annotations, map_boxes=gt_maps,
                     savepath=out_path, traj_use_perstep_offset=traj_use_perstep_offset)

def render_sample_data(
        sample_token: str,
        out_path: str,
        vis_data,
        pred_data,
        traj_use_perstep_offset: bool = True
      ) -> None:
    lidar_render(sample_token, data=vis_data, out_path=out_path, pred_data=pred_data, traj_use_perstep_offset=traj_use_perstep_offset)

def parse_args():
    parser = argparse.ArgumentParser(description='Visualize VAD predictions')
    parser.add_argument('--result_path', default='', help='inference result file path')
    parser.add_argument('--data_info_vis_path', help='inference result file path')
    parser.add_argument('--big_map_info_path', help='inference result file path')
    parser.add_argument('--save_path', help='the dir to save visualization results')
    parser.add_argument('--vis_mode', help='the dir to save visualization results')

    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()

    out_path = args.save_path
    big_map_info_path = args.big_map_info_path
    bench2drive_mini_img_path_prefix = 'data/bench2drive_full/bench2drive'

    gt_data_info_vis_format_path = args.data_info_vis_path
    anno = pickle.load(open(gt_data_info_vis_format_path, 'rb'))
    sample_token_list = [v['sample_token'] for v in anno]
    map_anno = pickle.load(open(big_map_info_path, 'rb'))

    pred_results = None
    if args.vis_mode == 'pred':
        inference_result_path = args.result_path
        pred_results = pickle.load(open(inference_result_path, 'rb'))
        sample_token_list_gt = sample_token_list
        sample_token_list = [v['sample_token'] for v in pred_results]

    imgs = []
    fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
    video_path = osp.join(out_path, 'vis.mp4')

    mmcv.mkdir_or_exist(out_path)
    print(f"确保目录已创建: {out_path}")

    # 1. 定义要添加的白色区域的高度和文本内容
    bottom_panel_height = 400  # 您可以根据需要调整这个高度
    video = cv2.VideoWriter(video_path, fourcc, 10, (2933, 800+bottom_panel_height), True)
    for id in tqdm(range(len(sample_token_list))):
        
        if args.vis_mode == 'pred':
            gt_id = sample_token_list_gt.index(sample_token_list[id])
        else:
            gt_id = id

        render_sample_data(sample_token_list[id],
                           vis_data=anno,
                           out_path=out_path,
                           pred_data=pred_results)

        pred_path = osp.join(out_path, 'bev_pred.png')
        pred_img = cv2.imread(pred_path)
        os.remove(pred_path)

        cams = [
            'CAM_FRONT_LEFT',
            'CAM_FRONT',
            'CAM_FRONT_RIGHT',
            'CAM_BACK_LEFT',
            'CAM_BACK',
            'CAM_BACK_RIGHT',
            'TOP_DOWN'
        ]

        cam_imgs = []
        for cam in cams:
            data_path = anno[gt_id]['sensors'][cam]['data_path']
            data_path = f'{bench2drive_mini_img_path_prefix}/{data_path}'
            data = Image.open(data_path)
            # Show image.
            _, ax = plt.subplots(1, 1, figsize=(6, 12))
            ax.imshow(data)

            if cam == 'CAM_FRONT' or cam == 'TOP_DOWN':
                plan_cmd = np.argmax(anno[gt_id]['ego_fut_cmd'])
                plan_traj = np.array(anno[gt_id]['ego_fut_trajs'])
                plan_traj[abs(plan_traj) < 0.01] = 0.0
                plan_traj = plan_traj.cumsum(axis=0)
                plan_traj = np.concatenate((
                    plan_traj[:, [0]],
                    plan_traj[:, [1]],
                    -1.0*np.ones((plan_traj.shape[0], 1)),
                    np.ones((plan_traj.shape[0], 1)),
                ), axis=1)
                # add the start point in lcf
                plan_traj = np.concatenate((np.zeros((1, plan_traj.shape[1])), plan_traj), axis=0)
                # plan_traj[0, :2] = 2*plan_traj[1, :2] - plan_traj[2, :2]
                plan_traj[0, 0] = 0.3
                plan_traj[0, 2] = -1.0
                plan_traj[0, 3] = 1.0

                lidar2img_rt = anno[gt_id]['sensors'][cam]['lidar2img']
                plan_traj = lidar2img_rt @ plan_traj.T
                plan_traj = plan_traj[0:2, ...] / np.maximum(
                    plan_traj[2:3, ...], np.ones_like(plan_traj[2:3, ...]) * 1e-5)
                plan_traj = plan_traj.T
                plan_traj = np.stack((plan_traj[:-1], plan_traj[1:]), axis=1)

                plan_vecs = None
                for i in range(plan_traj.shape[0]):
                    plan_vec_i = plan_traj[i]
                    x_linspace = np.linspace(plan_vec_i[0, 0], plan_vec_i[1, 0], 51)
                    y_linspace = np.linspace(plan_vec_i[0, 1], plan_vec_i[1, 1], 51)
                    xy = np.stack((x_linspace, y_linspace), axis=1)
                    xy = np.stack((xy[:-1], xy[1:]), axis=1)
                    if plan_vecs is None:
                        plan_vecs = xy
                    else:
                        plan_vecs = np.concatenate((plan_vecs, xy), axis=0)

                cmap = 'winter'
                y = np.sin(np.linspace(1/2*np.pi, 3/2*np.pi, 301))
                colors = color_map(y[:-1], cmap)
                line_segments = LineCollection(plan_vecs, colors=colors, linewidths=2, linestyles='solid', cmap=cmap)
                ax.add_collection(line_segments)

            ax.set_xlim(0, data.size[0])
            ax.set_ylim(data.size[1], 0)
            ax.axis('off')
            if out_path is not None:
                savepath = osp.join(out_path, f'{cam}_PRED')
                plt.savefig(savepath, bbox_inches='tight', dpi=200, pad_inches=0.0)
            plt.close()

            # Load boxes and image.
            data_path = osp.join(out_path, f'{cam}_PRED.png')
            cam_img = cv2.imread(data_path)
            lw = 6
            tf = max(lw - 3, 1)
            w, h = cv2.getTextSize(cam, 0, fontScale=lw / 6, thickness=tf)[0]  # text width, height
            txt_color=(255, 255, 255)
            cv2.putText(cam_img,
                        cam, (10, h + 10),
                        0,
                        lw / 6,
                        txt_color,
                        thickness=tf,
                        lineType=cv2.LINE_AA)
            cam_imgs.append(cam_img)

        # carla里的6种命令，-1：VOID 1：left 2：right 3：straight 4：lanefollow  5：changelaneleft 6：changelaneright
        plan_cmd_name = anno[gt_id]['ego_fut_cmd_name']
        pred_img = cv2.copyMakeBorder(pred_img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, None, value = 0)
        # font
        font = cv2.FONT_HERSHEY_SIMPLEX
        # fontScale
        fontScale = 1
        # Line thickness of 2 px
        thickness = 3
        # org
        org = (20, 40)      
        # Blue color in BGR
        color = (0, 0, 0)
        # Using cv2.putText() method
        pred_img = cv2.putText(pred_img, 'BEV', org, font, 
                        fontScale, color, thickness, cv2.LINE_AA)
        pred_img = cv2.putText(pred_img, plan_cmd_name, (20, 770), font,
                        fontScale, color, thickness, cv2.LINE_AA)
        
        sample_img = pred_img
        cam_img_top = cv2.hconcat([cam_imgs[0], cam_imgs[1], cam_imgs[2]])
        cam_img_down = cv2.hconcat([cam_imgs[3], cam_imgs[4], cam_imgs[5]])
        cam_img = cv2.vconcat([cam_img_top, cam_img_down])
        size = (2133, 800)
        cam_img = cv2.resize(cam_img, size)
        vis_img = cv2.hconcat([cam_img, sample_img])


        default_texts = [
            "Q1: This is a text question",
            "A1: OK.",
            "Q2: This is a text question",
            "A2: OK."
        ]  # 替换为您的QA对

        if args.vis_mode == 'gt' and 'text' in anno[gt_id]:
            texts = []
            for d in anno['text']:
                for k, v in d.items():
                    if k == 'Q':
                        texts.append('Q:' + v)
                    elif k == 'A':
                        texts.append('A:' + v[0])
        elif args.vis_mode == 'pred' and 'text' in pred_results[id]:
            texts = []
            for d in pred_results[id]['text']:
                for k, v in d.items():
                    if k == 'Q':
                        texts.append('Q:' + v)
                    elif k == 'A':
                        texts.append('A:' + v[0])
        else:
            texts = default_texts

        # 2. 创建新的画布（高度为原高 + 面板高，宽度不变）
        new_height = vis_img.shape[0] + bottom_panel_height
        new_width = vis_img.shape[1]
        # 创建一个新的白色背景图像
        new_image = np.ones((new_height, new_width, 3), dtype=np.uint8) * 255
        # 将原图粘贴到新图像的顶部
        new_image[0:vis_img.shape[0], 0:vis_img.shape[1]] = vis_img

        # 3. 设置文本参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8  # 字体大小，根据您的需求调整
        font_color = (0, 0, 0)  # 黑色
        line_type = 2  # 线宽

        # 计算文本的起始位置（从白色面板的顶部开始）
        text_start_x = 50
        text_start_y = vis_img.shape[0] + 50  # 从原图底部往下50像素开始
        line_height = 45  # 行高，根据字体大小调整

        # 4. 逐个绘制文本行
        for i, text in enumerate(texts):
            y = text_start_y + i * line_height
            if text.startswith('Q'):
                color = (0, 0, 255)  # 红色问题
            else:
                color = (0, 100, 0)  # 深绿色答案
            cv2.putText(new_image, text, (text_start_x, y), font, font_scale, color, line_type)

        video.write(new_image)
    
    video.release()
    cv2.destroyAllWindows()