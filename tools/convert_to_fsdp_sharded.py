# convert_ckpt_to_fsdp_sharded.py
import torch
import torch.distributed as dist
import os
import sys
from mmcv.models import build_model

def main():
    # 1. 模拟单卡分布式环境（CPU）
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "12345"
    dist.init_process_group(backend="gloo", rank=0, world_size=1)

    # 2. 复用你的复杂模型构建和加载逻辑
    from mmcv import Config
    
    cfg = Config.fromfile("adzoo/orion/configs/orion_stage1_train_custom.py")
    model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    model.init_weights()

    # 3. 用 FSDP 包装（仍在 CPU）
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    fsdp_model = FSDP(
        model,
        device_id=torch.device("cpu"),  # ✅ 此处允许 CPU（单进程）
        sync_module_states=False,
        use_orig_params=True,
    )

    # 4. 保存分片 checkpoint
    from torch.distributed.fsdp import StateDictType
    with FSDP.state_dict_type(fsdp_model, StateDictType.SHARDED_STATE_DICT):
        state_dict = fsdp_model.state_dict()
        torch.save(state_dict, "ckpts/sharded_ckpt.pt")

    print("✅ 转换完成！")

if __name__ == "__main__":
    main()