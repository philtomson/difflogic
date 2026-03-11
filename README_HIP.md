# Running difflogic on AMD GPUs with ROCm/HIP

This guide explains how to build and run `difflogic` on AMD GPUs using the ROCm platform.

## Prerequisites

*   A Linux system with an AMD GPU supported by ROCm.
*   Docker installed.
*   ROCm/PyTorch Docker image (Recommended: `rocm/pytorch:rocm6.4.3_ubuntu24.04_py3.12_pytorch_release_2.6.0`).

## 1. Run the MNIST Experiment natively in Docker

The easiest and most reliable way to run `difflogic` on an AMD GPU is using the official AMD ROCm PyTorch Docker image, which comes with PyTorch compiled specifically for ROCm.

We have provided a script (`run_in_docker.sh`) that will automatically build the HIP extension, install python dependencies, and run the complete MNIST dataset experiment.

First, pull the correct Docker image for ROCm 7.2:
```bash
docker pull rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.10.0
```

Then, run the experiment with this single command from your `difflogic` root directory:

```bash
docker run --rm -it \
    --device /dev/kfd --device /dev/dri \
    --group-add video --group-add render \
    -e HSA_OVERRIDE_GFX_VERSION=11.5.1 \
    -e PYTORCH_ROCM_ARCH=gfx1151 \
    -v $(pwd):/workspace \
    -w /workspace \
    rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.10.0 \
    bash /workspace/run_in_docker.sh
```

### What this does:
*   `--device /dev/kfd --device /dev/dri`: Enables GPU access inside the container.
*   `HSA_OVERRIDE_GFX_VERSION=11.5.1`: Ensures compatibility for newer APUs (like Strix Point / `gfx1151`).
*   `-v $(pwd):/workspace`: Mounts the repository to `/workspace`.
*   The `run_in_docker.sh` script handles building the `difflogic_hip` extension in-place via `setup.py`, installing dependencies (like `scikit-learn`), and running `experiments/main.py`.

*   **Note on Device**: PyTorch on ROCm uses the device name `cuda` for AMD GPUs. The `run_in_docker.sh` script explicitly runs the experiment using `--device cuda`, which automatically maps to the HIP backend.

## 2. Running Manually (Interactive Mode)

If you prefer to enter the container interactively to run commands yourself, drop the script execution and launch a `bash` shell instead:

```bash
docker run --rm -it \
    --device /dev/kfd --device /dev/dri \
    --group-add video --group-add render \
    -e HSA_OVERRIDE_GFX_VERSION=11.5.1 \
    -e PYTORCH_ROCM_ARCH=gfx1151 \
    -v $(pwd):/workspace \
    -w /workspace \
    rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.10.0 \
    bash
```

Once inside the container shell, you can run the build and experiment manually:

1. **Build the extension**:
   ```bash
   python3 setup.py build_ext --inplace
   ```
2. **Install dependencies**:
   You can either install the specific packages directly:
   ```bash
   pip install tqdm scikit-learn joblib torchvision
   ```
   *Or* install them using the provided requirements file:
   ```bash
   pip install -r experiments/requirements.txt
   ```
3. **Run the experiment**:
   ```bash
   python3 -m experiments.main \
       --dataset mnist \
       --device cuda \
       --batch-size 100 \
       --tau 30 \
       --num-iterations 5000 \
       --eval-freq 1000 \
       --num_neurons 32000 \
       --num_layers 4
   ```

### Verification

If the training starts and you see progress bars, it is working. The `LogicLayer` will automatically use the optimized HIP kernel.

To explicitly verify the backend implementation in a script:

```python
import torch
from difflogic import LogicLayer

model = LogicLayer(784, 10, device='hip')
print(f"Implementation: {model.implementation}")
# Output should be: Implementation: hip
```

## Troubleshooting

### Segmentation Fault / Core Dump on Strix Point APUs (gfx1151)

If you are using a newer AMD APU like the Ryzen AI 300 series (Strix Point, `gfx1151`) and experience a segmentation fault (core dump) immediately upon initializing a PyTorch tensor (`torch.randn(3, 3).cuda()`) or running any compiled HIP binary (`hip_test`), this is often caused by ROCm struggling to allocate unified memory via the IOMMU on Linux.

**Workaround (Host Kernel Parameters):**
You may need to add specific parameters to your host's bootloader (e.g., GRUB). Try adding one of the following combinations to your Linux kernel command line and rebooting:

1. Target host memory limits:
   `amdgpu.gttsize=131072 ttm.pages_limit=33554432`
2. Disable or pass-through AMD IOMMU (can affect other virtualization features):
   `amd_iommu=off` or `iommu=pt`

After updating your host's GRUB and rebooting, the segmentation faults inside the ROCm Docker container should be resolved.
