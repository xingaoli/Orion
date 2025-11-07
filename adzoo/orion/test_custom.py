# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------
import argparse
import os
import torch
import numpy as np
import warnings
from pyquaternion import Quaternion
from mmcv.utils import get_dist_info, init_dist, wrap_fp16_model, set_random_seed, Config, DictAction, load_checkpoint
from mmcv.models import build_model, fuse_conv_bn
from torch.nn import DataParallel
from torch.nn.parallel.distributed import DistributedDataParallel
import pickle
from mmcv.datasets import build_dataset, build_dataloader, replace_ImageToTensor
import time
import os.path as osp
from adzoo.orion.apis.test import custom_multi_gpu_test, single_gpu_test
import json
import warnings
warnings.filterwarnings("ignore")

def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--json_dir', help='json parent dir name file') # NOTE: json file parent folder name
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function (deprecate), '
        'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local-rank', type=int, default=0)

    parser.add_argument(
        '--scenario_name',
        type=str,
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')

    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both specified, '
            '--options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args

def post_process_results(results, text_all):

    perception_results = results['results']
    map_results = results['map_results']
    plan_results = results['plan_results']
    text_results = text_all
    all_pred_results = []
    i = 0
    for pr_k, pr_v in perception_results.items():
        pred_results = {}
        gt_bboxes_3d = []
        gt_names = []
        gt_fut_trajs = []
        for bbox in pr_v:
            quat = Quaternion(bbox['rotation'])
            yaw = quat.yaw_pitch_roll[0]
            gt_bbox_3d = np.zeros(9)
            gt_bbox_3d[:3] = bbox['translation']
            gt_bbox_3d[3:6] = bbox['size']
            gt_bbox_3d[6] = -yaw-np.pi/2
            gt_bbox_3d[7:9] = bbox['velocity']
            gt_bboxes_3d.append(gt_bbox_3d)
            gt_names.append(bbox['detection_name'])
            gt_fut_traj = np.array(bbox['fut_traj']).reshape(6, -1, 2)
            gt_fut_trajs.append(gt_fut_traj)

        gt_bboxes_3d = np.stack(gt_bboxes_3d)
        gt_names = np.stack(gt_names)
        gt_fut_trajs = np.stack(gt_fut_trajs)

        pred_results['scene_token'] = '_'.join(pr_k.split('_')[:-1])
        pred_results['sample_token'] = pr_k
        pred_results['frame_idx'] = pr_k.split('_')[-1]
        pred_results['pred_boxes_anno_info'] = {}
        pred_results['pred_boxes_anno_info']['gt_bboxes_3d'] = gt_bboxes_3d
        pred_results['pred_boxes_anno_info']['gt_names'] = gt_names
        pred_results['pred_boxes_anno_info']['gt_fut_trajs'] = gt_fut_trajs
        pred_results['text'] = text_results[i]

        ego_fut_traj6 = np.array(plan_results[pr_k][2][0])
        # ego_fut_cmd = np.argmax(plan_results[pr_k][1])
        ego_fut_cmd = np.array(plan_results[pr_k][1][0][0][0])
        # ego_fut_traj = np.array(ego_fut_traj6[ego_fut_cmd])
        pred_results['ego_fut_trajs'] = ego_fut_traj6
        pred_results['ego_fut_cmd'] = ego_fut_cmd
        all_pred_results.append(pred_results)
        i += 1

    return  all_pred_results

def post_process_metrics(metrics, results):

    sample_token_list = [i['sample_token'] for i in results]
    all_metrics = {}
    frame_metrics = []
    planning_l2_1s = 0
    planning_l2_2s = 0
    planning_l2_3s = 0
    cnt_fut_valid_true = 0
    for i, v in enumerate(metrics):
        sample_token = sample_token_list[i]
        metric = {}
        metric['sample_token'] = sample_token
        metric['metrics'] = {}
        metric['metrics_valid_flag'] = {}

        if metrics[i]['fut_valid_flag'] is True:
            metric['metrics']['planning_L2_1s'] = v['plan_L2_1s']
            metric['metrics']['planning_L2_2s'] = v['plan_L2_2s']
            metric['metrics']['planning_L2_3s'] = v['plan_L2_3s']
            metric['metrics_valid_flag']['planning_L2_1s'] = True
            metric['metrics_valid_flag']['planning_L2_2s'] = True
            metric['metrics_valid_flag']['planning_L2_3s'] = True
            planning_l2_1s += v['plan_L2_1s']
            planning_l2_2s += v['plan_L2_2s']
            planning_l2_3s += v['plan_L2_3s']
            cnt_fut_valid_true += 1
        else:
            metric['metrics']['planning_L2_1s'] = 0
            metric['metrics']['planning_L2_2s'] = 0
            metric['metrics']['planning_L2_3s'] = 0
            metric['metrics_valid_flag']['planning_L2_1s'] = False
            metric['metrics_valid_flag']['planning_L2_2s'] = False
            metric['metrics_valid_flag']['planning_L2_3s'] = False

        frame_metrics.append(metric)

    all_metrics['frame_metrics'] = frame_metrics
    all_metrics['perception'] = None
    all_metrics['motion'] = None
    all_metrics['planning'] = {}
    
    if cnt_fut_valid_true != 0:
        all_metrics['planning']['mean_planning_L2_1s'] = planning_l2_1s / cnt_fut_valid_true
        all_metrics['planning']['mean_planning_L2_2s'] = planning_l2_2s / cnt_fut_valid_true
        all_metrics['planning']['mean_planning_L2_3s'] = planning_l2_3s / cnt_fut_valid_true
    else:
        all_metrics['planning']['mean_planning_L2_1s'] = 0
        all_metrics['planning']['mean_planning_L2_2s'] = 0
        all_metrics['planning']['mean_planning_L2_3s'] = 0

    return  all_metrics

def main():
    args = parse_args()

    assert args.out or args.eval or args.format_only or args.show \
        or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show the '
         'results / save the results) with the argument "--out", "--eval"'
         ', "--format-only", "--show" or "--show-dir"')

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

    cfg = Config.fromfile(args.config)

    if args.scenario_name:
        scenario_name = args.scenario_name
        print(scenario_name)
        cfg.data.test['ann_file'] = "output/format_data/v1/" + scenario_name + f"/b2d_infos_val.pkl"
        cfg.pred_results_root = "output/format_data/v1/" + scenario_name + f"/results"
    else:
        raise "must set scenario_name for single scenario test"
    
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    
    if cfg.get('close_tf32', False):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    cfg.model.pretrained = None
    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # build the dataloader
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler,
    )

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        # wrap_fp16_model(model)
        custom_wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES
    # palette for visualization in segmentation tasks
    if 'PALETTE' in checkpoint.get('meta', {}):
        model.PALETTE = checkpoint['meta']['PALETTE']
    elif hasattr(dataset, 'PALETTE'):
        # segmentation dataset has `PALETTE` attribute
        model.PALETTE = dataset.PALETTE

    if not distributed:
        model = DataParallel(model, device_ids=[0])
        outputs = single_gpu_test(model, data_loader)
    else:
        model = DistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
        outputs = custom_multi_gpu_test(model, data_loader, args.tmpdir,
                                        args.gpu_collect)

    rank, _ = get_dist_info()
    if rank == 0:
        if args.out:
            print(f'\nwriting results to {args.out}')
            
        kwargs = {} if args.eval_options is None else args.eval_options
        kwargs['jsonfile_prefix'] = cfg.pred_results_root

        # kwargs['jsonfile_prefix'] = osp.join('test', args.config.split(
        #     '/')[-1].split('.')[-2], time.ctime().replace(' ', '_').replace(':', '_'))
        if args.format_only:
            dataset.format_results(outputs, **kwargs)

        if args.eval:
            eval_kwargs = cfg.get('evaluation', {}).copy()
            # hard-code way to remove EvalHook args
            for key in [
                    'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
                    'rule'
            ]:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))

            print(dataset.evaluate(outputs['bbox_results'], **eval_kwargs))
    
        metric_all = []
        for res in outputs['bbox_results']:
            for k in res['metric_results'].keys():
                if type(res['metric_results'][k]) is np.ndarray:
                    res['metric_results'][k] = res['metric_results'][k].tolist()
                elif type(res['metric_results'][k]) is torch.Tensor:
                    res['metric_results'][k] = res['metric_results'][k].cpu().numpy().tolist()
            metric_all.append(res['metric_results'])

        print('start saving to json done')
        with open(kwargs['jsonfile_prefix']+'/metric_results.json', "w", encoding="utf-8") as f2:
            json.dump(metric_all, f2, indent=4)
        print('save to json done')

        text_all = []
        for res in outputs['bbox_results']:
            text_all.append(res['text_out'])
                
        time.sleep(2)
        print('-------------convert output format to customer---------------------')

        results = json.load(open(kwargs['jsonfile_prefix']+'/pts_bbox/results_nusc.json', 'r'))
        results = post_process_results(results, text_all)
        metrics = json.load(open(kwargs['jsonfile_prefix']+'/metric_results.json', 'r'))
        metrics = post_process_metrics(metrics, results)

        with open(kwargs['jsonfile_prefix']+'/results.pkl', "wb") as f2:
            pickle.dump(results, f2)

        with open(kwargs['jsonfile_prefix']+'/metrics.pkl', "wb") as f2:
            pickle.dump(metrics, f2)
        print('save to pkl done')



custom_fp16 = dict(
                    map_head=False,
                    pts_bbox_head=False)
def custom_wrap_fp16_model(model):
    for m in model.modules():
        if hasattr(m, 'fp16_enabled'):
            m.fp16_enabled = True
    for module_name, v in custom_fp16.items():
        model._modules[module_name].fp16_enabled = v

if __name__ == '__main__':
    main()