#!/usr/bin/env bash


T=`date +%m%d%H%M`
xvfb-run -s "-screen 0 1024x768x24" \
python -m torch.distributed.launch \
    --nproc_per_node=1 \
    --master_port=29501 \
    --nnodes=1 \
    adzoo/orion/train.py \
    adzoo/orion/configs/orion_stage1_train_custom.py \
    --launcher=pytorch \
    --deterministic \
    --work-dir=./output/train/stage1
