#!/usr/bin/env python3
import json
import os
import subprocess
from pathlib import Path
from tqdm import tqdm
from config_loader import get_config

def main():
    # 配置路径参数 - 从环境变量或默认值加载
    env_config = get_config()
    config = {
        "B2D_DATA_ROOT": env_config['B2D_DATA_ROOT'],
        "B2D_MAP_ROOT": env_config['B2D_MAP_ROOT'],
        "B2D_INFO_ROOT": env_config['B2D_INFO_ROOT'],
        "OUT_DIR": env_config['OUT_DIR'],
    }

    TEST_SCENARIO_NAME_LIST_FILE = json.load(open(config['OUT_DIR']+'/test_scenario.json', 'r'))
    TEST_SCENARIO_NAME_LIST = TEST_SCENARIO_NAME_LIST_FILE['val']

    for scenario_name in tqdm(TEST_SCENARIO_NAME_LIST):
        print('Process Scenario:', scenario_name)
        TEST_SCENARIO_NAME = scenario_name
        dummy_json_obj = {'val': [TEST_SCENARIO_NAME]}
        os.makedirs(config['OUT_DIR']+'/tmp_data/v1', exist_ok=True)
        dummy_json_obj_file = f"{config['OUT_DIR']}/tmp_data/{TEST_SCENARIO_NAME}.json"
        json.dump(dummy_json_obj, open(dummy_json_obj_file, 'w'))

        # prepare_B2D参数
        config["INFOS_OUT_DIR"] = f"{config['OUT_DIR']}/{TEST_SCENARIO_NAME}"
        config["TEST_SCENARIO_FILE"] = dummy_json_obj_file

        # 格式化GT信息参数
        config["B2D_GT_INFOS_FILE"] = "b2d_infos_val.pkl"
        config["B2D_GT_INFOS_VIS"] = "b2d_infos_val_vis_format.pkl"

        # 添加感兴趣的id参数
        config["B2D_GT_INFOS_VIS_W_ID"] = "b2d_infos_val_vis_format_w_id.pkl"

        # 可视化GT数据参数
        config["B2D_BIG_MAP_INFOS"] = f"{config['B2D_INFO_ROOT']}/b2d_map_infos.pkl"
        config["VIS_SAVE_PATH"] = f"{config['INFOS_OUT_DIR']}/visualization_gt"
        config["VIS_MODE"] = "gt"

        # 创建输出目录
        os.makedirs(config["INFOS_OUT_DIR"], exist_ok=True)
        os.makedirs(config["VIS_SAVE_PATH"], exist_ok=True)

        # 执行命令序列
        commands = [
            # 准备B2D数据
            [
                "python", "mmcv/datasets/prepare_B2D.py",
                "--workers=4",
                f"--data_root={config['B2D_DATA_ROOT']}",
                f"--map_root={config['B2D_MAP_ROOT']}",
                f"--out_dir={config['INFOS_OUT_DIR']}",
                f"--scenario_file={config['TEST_SCENARIO_FILE']}",
                "--mode=special"
            ],
            # 格式化GT信息用于可视化
            [
                "python", "adzoo/orion/analysis_tools/format_b2d_gt_infos_4vis.py",
                f"--gt_path={config['INFOS_OUT_DIR']}/{config['B2D_GT_INFOS_FILE']}",
                f"--save_path={config['INFOS_OUT_DIR']}/{config['B2D_GT_INFOS_VIS']}"
            ],
            # 添加感兴趣的ID
            [
                "python", "adzoo/orion/analysis_tools/wrapper_get_interested_id.py",
                f"--input_path={config['INFOS_OUT_DIR']}/{config['B2D_GT_INFOS_VIS']}",
                f"--output_path={config['INFOS_OUT_DIR']}/{config['B2D_GT_INFOS_VIS_W_ID']}"
            ],
            # 可视化GT数据
            [
                "python", "adzoo/orion/analysis_tools/visualization_custom.py",
                f"--data_info_vis_path={config['INFOS_OUT_DIR']}/{config['B2D_GT_INFOS_VIS']}",
                f"--big_map_info_path={config['B2D_BIG_MAP_INFOS']}",
                f"--save_path={config['VIS_SAVE_PATH']}",
                f"--vis_mode={config['VIS_MODE']}",
            ],
        ]

        for idx, cmd in enumerate(commands):
            print(f"\n▶️ 执行步骤 {idx}/{len(commands)}: {' '.join(cmd)}")
            try:
                # 实时打印输出+错误流
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True
                )

                # 实时输出日志
                for line in process.stdout:
                    print(line, end='')

                # 检查返回值
                if process.wait() != 0:
                    print(f"❌ 步骤 {idx} 执行失败", file=sys.stderr)
                    return 1

            except Exception as e:
                print(f"❌ 步骤 {idx} 发生异常: {str(e)}", file=sys.stderr)
                return 1

        print("This scenario completed successfully!")

    print("All scenario completed successfully!")

    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())