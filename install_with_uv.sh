#!/bin/bash
# 用 uv 安装 Orion 项目依赖的脚本

set -e

# 检查 nvcc 是否可用
if ! command -v nvcc &> /dev/null; then
    echo "错误: 找不到 nvcc，请确保 CUDA 工具链已安装并在 PATH 中"
    echo "可以设置: export CUDA_HOME=/usr/local/cuda"
    echo "        export PATH=\$CUDA_HOME/bin:\$PATH"
    exit 1
fi

echo "检测到 nvcc: $(nvcc --version | grep release)"

# 创建虚拟环境（如果不存在）
if [ ! -d ".venv" ]; then
    echo "确保 Python 3.8 在 uv 缓存中..."
    uv python install 3.8 --quiet

    echo "创建虚拟环境（基于 uv 缓存的 Python 3.8）..."
    uv venv --python 3.8
fi

# 激活环境
echo "激活虚拟环境..."
source .venv/bin/activate

# 确保 pip 是最新的
echo "升级 pip..."
uv pip install --upgrade pip setuptools wheel

# 先安装 torch（从 PyTorch 官方源，必须在项目安装前）
echo "安装 PyTorch with CUDA 11.8..."
uv pip install torch==2.4.1+cu118 torchvision==0.19.1+cu118 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu118

# 安装 flash-attn（需要编译，且依赖 torch）
echo "安装 flash-attn..."
uv pip install flash-attn==0.2.8 --no-build-isolation

# 安装项目本身（会从 pyproject.toml 读取 dependencies 并安装所有依赖）
# 同时编译 mmcv 的 CUDA 扩展
echo "安装 Orion 项目及所有依赖（编译 mmcv CUDA 扩展）..."
uv pip install -e . --no-build-isolation

echo ""
echo "========================================="
echo "安装完成！"
echo "使用 'source .venv/bin/activate' 激活环境"
echo "========================================="
