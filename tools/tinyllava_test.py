import torch
from transformers import AutoTokenizer, LlavaForConditionalGeneration, AutoProcessor
from PIL import Image
import requests

# 1. 加载模型（最基本的加载方式）
model_path = "ckpts/TinyLlava-TinyLlama-1.1B/"
print(f"加载模型: {model_path}")

try:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = LlavaForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float16, device_map="auto")
    print("✓ 模型加载成功")
except Exception as e:
    print(f"✗ 加载失败: {e}")
    exit(1)

# 2. 快速检查权重是否包含nan
print("\n检查权重...")
for name, param in model.named_parameters():
    if "layernorm" in name.lower() and "weight" in name:
        if torch.isnan(param).any():
            print(f"✗ {name} 包含 {torch.isnan(param).sum().item()} 个NaN")
            break
else:
    print("✓ 权重检查通过")

processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")

prompt = "USER: <image>\nWhat's the content of the image? ASSISTANT:"
url = "https://www.ilankelman.org/stopsigns/australia.jpg"
image = Image.open(requests.get(url, stream=True).raw)
inputs = processor(images=image, text=prompt, return_tensors="pt")
generate_ids = model.generate(**inputs, max_new_tokens=15)
text = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
print(text)
