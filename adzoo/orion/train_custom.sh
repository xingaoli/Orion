#!/usr/bin/env bash

T=`date +%m%d%H%M`

python -m torch.distributed.launch \
    --nproc_per_node=2 \
    --master_port=29501 \
    --nnodes=1 \
    adzoo/orion/train.py \
    adzoo/orion/configs/orion_stage1_train_custom.py \
    --launcher=pytorch \
    --deterministic \
    --work-dir=./output/stage1