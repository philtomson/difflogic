#!/bin/bash
set -e
cd /workspace

export HSA_OVERRIDE_GFX_VERSION=11.5.1
export JULIA_AMDGPU_DISABLE_ARTIFACTS=1
export PYTORCH_ROCM_ARCH=gfx1151

echo "=== Python/Torch info ==="
python3 -c "import torch; print('torch:', torch.__version__, '| HIP:', torch.version.hip, '| CUDA avail (HIP):', torch.cuda.is_available())"

echo ""
echo "=== Building difflogic HIP extension ==="
python3 setup.py build_ext --inplace

echo ""
echo "=== Installing dependencies ==="
pip install --quiet tqdm scikit-learn joblib torchvision

echo ""
echo "=== Running MNIST experiment ==="
python3 -m experiments.main \
    --dataset mnist \
    --device cuda \
    --batch-size 100 \
    --tau 30 \
    --num-iterations 5000 \
    --eval-freq 1000 \
    --num_neurons 12000 \
    --num_layers 3
