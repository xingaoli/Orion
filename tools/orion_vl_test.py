from mmcv import Config
from mmcv.models import build_model
import torch
import os
from transformers import AutoTokenizer
from mmcv.datasets.data_utils.data_utils import preprocess

os.environ['CUDA_VISIBLE_DEVICES'] = '2'

config_path = "adzoo/orion/configs/orion_stage3_fp16_custom.py"
checkpoint_path = "ckpts/Orion.pth"
tokenizer_config_path = "ckpts/pretrain_qformer"

cfg = Config.fromfile(config_path)
model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))

model.init_weights()

checkpoint = torch.load(checkpoint_path, map_location='cpu')
model.load_state_dict(checkpoint['state_dict'], strict=False)

llm = model.lm_head
llm = llm.to('cuda')

tokenizer = AutoTokenizer.from_pretrained(tokenizer_config_path,
                                        model_max_length=2048,
                                        padding_side="right",
                                        use_fast=True,
                                        )

messages = [[{"from": 'human',
             "value": "output: abc"},
             {"from": 'gpt',
             "value": ""}
]]

vqa_converted = preprocess(messages, tokenizer, has_image=False, training_mode=False, only_one_system_prompt = True)

input_ids = vqa_converted['input_ids'].to(llm.device)

with torch.no_grad():
        output_ids = llm.generate(
                        inputs=input_ids,
                        images=None,
                        do_sample=True,
                        temperature=0.1,
                        top_p=0.75,
                        num_beams=1,
                        max_new_tokens=320,
                        use_cache=True
                        )

print(output_ids)
generated_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True),
print(generated_text)
