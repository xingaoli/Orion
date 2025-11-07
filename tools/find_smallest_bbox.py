import os
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import view_points
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def project_and_get_2d_bbox(box_cam: Box, cam_intrinsic: np.ndarray, imsize: tuple):
    """
    从相机坐标系下的3D框，投影到2D图像，计算AABB并返回有效角点。

    Args:
        box_cam (Box): 相机坐标系下的3D边界框。
        cam_intrinsic (np.ndarray): 相机内参 (3x3)。
        imsize (tuple): (width, height)

    Returns:
        tuple: (area, bbox_2d, valid_corners_2d_pix, valid_mask)
    """
    # 1. 获取相机坐标系下的8个3D角点
    corners_3d = box_cam.corners()  # shape: (3, 8)

    # 2. 投影到归一化图像坐标 [0, 1]
    corners_2d_norm = view_points(corners_3d, cam_intrinsic, normalize=True)[:2, :]

    corners_2d_pix = corners_2d_norm
    # 3. 转换为像素坐标
    # corners_2d_pix = np.zeros_like(corners_2d_norm)
    # corners_2d_pix[0, :] = corners_2d_norm[0, :] * imsize[0]
    # corners_2d_pix[1, :] = corners_2d_norm[1, :] * imsize[1]

    # 4. 有效性检查：只保留相机前方的点 (Z > 0.1)
    valid_mask = corners_3d[2, :] > 0.1

    if not np.any(valid_mask):
        return 0, None, None, None

    # 5. 计算2D轴对齐边界框（仅用有效点）
    valid_pts = corners_2d_pix[:, valid_mask]
    xmin = np.min(valid_pts[0, :])
    ymin = np.min(valid_pts[1, :])
    xmax = np.max(valid_pts[0, :])
    ymax = np.max(valid_pts[1, :])

    if xmin+1 > imsize[0] or ymin+1 > imsize[1] or xmax > imsize[0] or ymax > imsize[1]:
        return 0, None, None, None

    width = xmax - xmin
    height = ymax - ymin
    area = width * height

    if area <= 0:
        return 0, None, None, None

    bbox_2d = (xmin, ymin, xmax, ymax)
    return area, bbox_2d, corners_2d_pix, valid_mask


def find_smallest_2d_bbox_simple(nusc: NuScenes):
    """
    使用 nusc.get_sample_data() 直接获取相机坐标系下的3D框，寻找最小2D投影面积。
    """
    min_area = float('inf')
    min_info = None

    for idx, sample in enumerate(nusc.sample):
        print(idx)
        for cam in ['CAM_FRONT']:
            cam_data = nusc.get('sample_data', sample['data'][cam])
            imsize = (cam_data['width'], cam_data['height'])
            image_path = os.path.join(nusc.dataroot, cam_data['filename'])

            # 直接获取相机坐标系下的3D框列表
            _, boxes, cam_intrinsic = nusc.get_sample_data(cam_data['token'])

            for box in boxes:
                # 获取原始标注以拿到 category 和 token
                ann = nusc.get('sample_annotation', box.token)
                area, bbox_2d, corners_2d, valid_mask = project_and_get_2d_bbox(
                    box, cam_intrinsic, imsize
                )
                if area > 0 and area < min_area and ann['category_name'] == 'vehicle.car':
                    min_area = area
                    min_info = {
                        'sample_token': sample['token'],
                        'cam': cam,
                        'category': ann['category_name'],
                        'area': area,
                        'bbox_2d': bbox_2d,
                        'corners_2d': corners_2d,
                        'valid_mask': valid_mask,
                        'image_path': image_path
                    }
                    print(f"New smallest area found: {min_area:.2f} pixels², Category: {min_info['category']}")
                    print(idx)
    return min_info


def find_2d_bbox_simple(nusc: NuScenes):
    """
    使用 nusc.get_sample_data() 直接获取相机坐标系下的3D框，寻找最小2D投影面积。
    """
    min_area = float('inf')
    min_info = None

    for idx, sample in enumerate(nusc.sample):
        if idx == 225:
            for cam in ['CAM_FRONT']:
                cam_data = nusc.get('sample_data', sample['data'][cam])
                imsize = (cam_data['width'], cam_data['height'])
                image_path = os.path.join(nusc.dataroot, cam_data['filename'])

                # 直接获取相机坐标系下的3D框列表
                _, boxes, cam_intrinsic = nusc.get_sample_data(cam_data['token'])

                for box in boxes:
                    # 获取原始标注以拿到 category 和 token
                    ann = nusc.get('sample_annotation', box.token)
                    area, bbox_2d, corners_2d, valid_mask = project_and_get_2d_bbox(
                        box, cam_intrinsic, imsize
                    )
                    min_info = {
                        'sample_token': sample['token'],
                        'cam': cam,
                        'category': ann['category_name'],
                        'area': area,
                        'bbox_2d': bbox_2d,
                        'corners_2d': corners_2d,
                        'valid_mask': valid_mask,
                        'image_path': image_path
                    }
                    # if ann['category_name'] == 'vehicle.car':
                    if area > 10:
                        draw_boxes_on_image(min_info['image_path'], min_info['corners_2d'], min_info['valid_mask'], min_info['bbox_2d'])

    return min_info


def draw_boxes_on_image(image_path, corners_2d, valid_mask, bbox_2d):
    """
    只绘制在相机前方的有效3D框边，并叠加2D AABB。
    """
    image = Image.open(image_path)
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image)

    # 定义3D框的12条边
    lines = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
        [0, 4], [1, 5], [2, 6], [3, 7]  # 竖直边
    ]

    # 只绘制两个端点都在相机前方的边
    for start_idx, end_idx in lines:
        if valid_mask[start_idx] and valid_mask[end_idx]:
            x = [corners_2d[0, start_idx], corners_2d[0, end_idx]]
            y = [corners_2d[1, start_idx], corners_2d[1, end_idx]]
            ax.plot(x, y, color='lime', linewidth=2)

    # 绘制2D AABB (红色)
    xmin, ymin, xmax, ymax = bbox_2d
    rect = plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                         fill=False, edgecolor='red', linewidth=2)
    ax.add_patch(rect)

    ax.set_title('3D Box Projection (Green) and 2D AABB (Red)')
    ax.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    NUSCENES_DATAROOT = '/home/datasets/nuscenes'  # 👈 请修改为你的路径

    nusc = NuScenes(version='v1.0-trainval', dataroot=NUSCENES_DATAROOT, verbose=True)
    result = find_smallest_2d_bbox_simple(nusc)

    if result:
        print("\n=== 最小2D边界框信息 ===")
        print(f"面积: {result['area']:.2f} 像素²")
        print(f"类别: {result['category']}")
        print(f"相机: {result['cam']}")
        print(f"图像路径: {result['image_path']}")
        print(f"2D边界框 (xmin, ymin, xmax, ymax): {result['bbox_2d']}")

        draw_boxes_on_image(
            result['image_path'],
            result['corners_2d'],
            result['valid_mask'],
            result['bbox_2d']
        )
    else:
        print("未找到有效的2D边界框。")