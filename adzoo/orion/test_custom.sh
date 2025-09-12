#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES="3"

python -m torch.distributed.launch \
    --nproc_per_node=1 \
    --master_port=29501 \
    --nnodes=1 \
    adzoo/orion/test_custom.py \
    adzoo/orion/configs/orion_stage3_fp16_custom.py \
    ckpts/Orion.pth \
    --launcher=pytorch \
    --deterministic \
    --eval=bbox