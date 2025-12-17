# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------
import random
import warnings

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import DataParallel
from torch.nn.parallel.distributed import DistributedDataParallel
from mmcv.runner import (HOOKS, DistSamplerSeedHook, EpochBasedRunner,
                         Fp16OptimizerHook, OptimizerHook,
                         build_runner, )
from mmcv.optims import build_optimizer
from mmcv.utils import build_from_cfg

from mmcv.core import EvalHook

from mmcv.datasets import (build_dataset, replace_ImageToTensor)
from mmcv.utils import get_root_logger, get_dist_info
import time
import os.path as osp
from mmcv.datasets import build_dataloader
from mmcv.core.evaluation.eval_hooks import CustomDistEvalHook
from adzoo.orion.apis.test import custom_multi_gpu_test

# fsdp
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.fully_sharded_data_parallel import ShardingStrategy
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
import functools

def wrap_model_with_fsdp(model, cfg):
    """Wrap model with FSDP for ZeRO-3 training."""

    # 2. 定义自动包装策略（按参数量大小分片）
    # 通常 100M 参数为一个分片单元（可根据模型调整）
    min_num_params = 1e8  # 100M
    auto_wrap_policy = functools.partial(
        size_based_auto_wrap_policy, min_num_params=min_num_params
    )

    # 3. 执行 FSDP 包装 
    fsdp_model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.NO_SHARD,  # ZeRO-3
        mixed_precision=None,
        auto_wrap_policy=auto_wrap_policy,
        device_id=torch.cuda.current_device(),  # 关键：指定当前 GPU
        sync_module_states=True,  # 确保所有 rank 的模型初始状态一致
        use_orig_params=True,     # 允许直接访问原始参数（兼容部分hook，对优化器更友好）
    )

    # fsdp_model.lm_head.gradient_checkpointing_enable()
    return fsdp_model


def custom_train_detector(model,
                   dataset,
                   cfg,
                   distributed=False,
                   validate=False,
                   timestamp=None,
                   eval_model=None,
                   meta=None):
    logger = get_root_logger(cfg.log_level)
    # prepare data loaders
    dataset = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    #assert len(dataset)==1s
    if 'imgs_per_gpu' in cfg.data:
        logger.warning('"imgs_per_gpu" is deprecated in MMDet V2.0. '
                       'Please use "samples_per_gpu" instead')
        if 'samples_per_gpu' in cfg.data:
            logger.warning(
                f'Got "imgs_per_gpu"={cfg.data.imgs_per_gpu} and '
                f'"samples_per_gpu"={cfg.data.samples_per_gpu}, "imgs_per_gpu"'
                f'={cfg.data.imgs_per_gpu} is used in this experiments')
        else:
            logger.warning(
                'Automatically set "samples_per_gpu"="imgs_per_gpu"='
                f'{cfg.data.imgs_per_gpu} in this experiments')
        cfg.data.samples_per_gpu = cfg.data.imgs_per_gpu

    data_loaders = [
        build_dataloader(
            ds,
            cfg.data.samples_per_gpu,
            cfg.data.workers_per_gpu,
            # cfg.gpus will be ignored if distributed
            len(cfg.gpu_ids),
            dist=distributed,
            seed=cfg.seed,
            shuffler_sampler=cfg.data.shuffler_sampler,  # dict(type='DistributedGroupSampler'),
            nonshuffler_sampler=cfg.data.nonshuffler_sampler,  # dict(type='DistributedSampler'),
            runner_type=cfg.runner
        ) for ds in dataset
    ]

    # 遍历所有参数，仅保留 map_head 相关参数可训练
    # for name, param in model.named_parameters():
    #     if 'map_head.cls_branches' in name:  # 非目标参数
    #         param.requires_grad = True
    #     else:
    #         param.requires_grad = False
    #     elif 'map_head' in name:
    #         param.requires_grad = False
    #     elif 'pts_head' in name:
    #         param.requires_grad = False
    #     # elif 'pts_bbox_head' in name:
    #     #     param.requires_grad = False


    if dist.get_rank() == 0:
        print(f"Original model params: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

    if cfg.use_fsdp:
        model = wrap_model_with_fsdp(model, cfg)
    elif distributed:
        find_unused_parameters = cfg.get('find_unused_parameters', False)
        # Sets the `find_unused_parameters` parameter in
        # torch.nn.parallel.DistributedDataParallel
        model = DistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters)
        if eval_model is not None:
            eval_model = DistributedDataParallel(
                eval_model.cuda(),
                device_ids=[torch.cuda.current_device()],
                broadcast_buffers=False,
                find_unused_parameters=find_unused_parameters)
    else:
        model = DataParallel(
            model.cuda(cfg.gpu_ids[0]), device_ids=cfg.gpu_ids)
        if eval_model is not None:
            eval_model = DataParallel(
                eval_model.cuda(cfg.gpu_ids[0]), device_ids=cfg.gpu_ids)

    # FSDP 包装后
    if cfg.use_fsdp:
        if isinstance(model, FSDP):
            print(f"[Rank {dist.get_rank()}] FSDP wrapped, sharded params: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

    # 检查参数冻结情况
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数总数: {trainable_params}")
    # time.sleep(2)

    optimizer = build_optimizer(model, cfg.optimizer)

    if 'runner' not in cfg:
        cfg.runner = {
            'type': 'EpochBasedRunner',
            'max_epochs': cfg.total_epochs
        }
        warnings.warn(
            'config is now expected to have a `runner` section, '
            'please set `runner` in your config.', UserWarning)
    else:
        if 'total_epochs' in cfg:
            assert cfg.total_epochs == cfg.runner.max_epochs
    if eval_model is not None:
        runner = build_runner(
            cfg.runner,
            default_args=dict(
                model=model,
                eval_model=eval_model,
                optimizer=optimizer,
                work_dir=cfg.work_dir,
                logger=logger,
                meta=meta))
    else:
        runner = build_runner(
            cfg.runner,
            default_args=dict(
                model=model,
                optimizer=optimizer,
                work_dir=cfg.work_dir,
                logger=logger,
                meta=meta))

    runner.timestamp = timestamp

    # 在 runner.run() 之前
    if dist.get_rank() == 0:
        print(f"Optimizer param groups: {len(runner.optimizer.param_groups)}")
        total_opt_params = sum(
            p.numel() for group in runner.optimizer.param_groups for p in group['params']
        )
        print(f"Optimizer managing {total_opt_params / 1e9:.2f}B params")
    
    # fp16 setting
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        optimizer_config = Fp16OptimizerHook(
            **cfg.optimizer_config, **fp16_cfg, distributed=distributed)
    elif distributed and 'type' not in cfg.optimizer_config:
        optimizer_config = OptimizerHook(**cfg.optimizer_config)
    else:
        if cfg.use_fsdp:
            # optimizer_config = dict(type='FSDPFp16OptimizerHook', loss_scale='dynamic', grad_clip=dict(max_norm=35, norm_type=2))
            optimizer_config = dict(type='FSDPGradientCumulativeFp16OptimizerHook', loss_scale='dynamic', grad_clip=dict(max_norm=35, norm_type=2), cumulative_iters=4)
        else:
            optimizer_config = cfg.optimizer_config

    # register hooks
    runner.register_training_hooks(cfg.lr_config, optimizer_config,
                                   cfg.checkpoint_config, cfg.log_config,
                                   cfg.get('momentum_config', None))
    

    if distributed:
        if isinstance(runner, EpochBasedRunner):
            runner.register_hook(DistSamplerSeedHook())

    if validate:
        val_samples_per_gpu = cfg.data.val.pop('samples_per_gpu', 1)
        if val_samples_per_gpu > 1:
            assert False
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.val.pipeline = replace_ImageToTensor(
                cfg.data.val.pipeline)
        val_dataset = build_dataset(cfg.data.val, dict(test_mode=True))

        val_dataloader = build_dataloader(
            val_dataset,
            samples_per_gpu=val_samples_per_gpu,
            workers_per_gpu=cfg.data.workers_per_gpu,
            dist=distributed,
            shuffle=False,
            shuffler_sampler=cfg.data.shuffler_sampler,  
            nonshuffler_sampler=cfg.data.nonshuffler_sampler,
        )
        eval_cfg = cfg.get('evaluation', {})
        eval_cfg['by_epoch'] = cfg.runner['type'] != 'IterBasedRunner'
        eval_cfg['jsonfile_prefix'] = osp.join('val', cfg.work_dir, time.ctime().replace(' ','_').replace(':','_'))
        eval_hook = CustomDistEvalHook if distributed else EvalHook
        runner.register_hook(eval_hook(val_dataloader, test_fn=custom_multi_gpu_test, **eval_cfg))

    # user-defined hooks
    if cfg.get('custom_hooks', None):
        custom_hooks = cfg.custom_hooks
        assert isinstance(custom_hooks, list), \
            f'custom_hooks expect list type, but got {type(custom_hooks)}'
        for hook_cfg in cfg.custom_hooks:
            assert isinstance(hook_cfg, dict), \
                'Each item in custom_hooks expects dict type, but got ' \
                f'{type(hook_cfg)}'
            hook_cfg = hook_cfg.copy()
            priority = hook_cfg.pop('priority', 'NORMAL')
            hook = build_from_cfg(hook_cfg, HOOKS)
            runner.register_hook(hook, priority=priority)

    if cfg.resume_from:
        runner.resume(cfg.resume_from)
    elif cfg.load_from:
        # 这里测试FSDP时如果load了非shard的权重会自动gather所有的权重到本地GPU，会超显存，因为一张4090
        # 存不下float32的7B模型；但是这个问题使用H800就不存在了，所以没必要解决。如果要解决就是这里要load shard格式的权重
        runner.load_checkpoint(cfg.load_from)
    runner.run(data_loaders, cfg.workflow)

