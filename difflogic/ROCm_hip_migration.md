# Migrating difflogic to ROCm/HIP

This document outlines the steps taken to migrate the `difflogic` library from CUDA to ROCm/HIP, enabling it to run on AMD GPUs.

## 1. Code Translation and Modifications

The primary task was to translate the CUDA-specific code to its HIP equivalent. This involved modifying several files:

### `difflogic_kernel.cu` -> `difflogic_kernel.hip.cu`

The original CUDA kernel file was translated to HIP. The key changes were:

*   **Headers:** Replaced `<cuda.h>` and `<cuda_runtime.h>` with `<hip/hip_runtime.h>`.
*   **API Calls:** All CUDA API calls were replaced with their HIP counterparts (e.g., `cudaError_t` -> `hipError_t`, `cudaSuccess` -> `hipSuccess`, `cudaPeekAtLastError` -> `hipPeekAtLastError`, `cudaDeviceSynchronize` -> `hipDeviceSynchronize`).
*   **Macros:** The `CHECK_CUDA` macro was updated to `CHECK_HIP` to verify tensors are on the HIP device (`x.is_hip()`).
*   **PyTorch API:** The deprecated `x.type()` was replaced with `x.scalar_type()` in all `AT_DISPATCH` macros to ensure compatibility with modern PyTorch versions.

### `difflogic.cpp` -> `difflogic.hip.cpp`

This file contains the C++ bindings for PyTorch. It was modified to:

*   Declare and expose the new HIP functions (e.g., `logic_layer_hip_forward`).
*   Update the `pybind11` module to call the HIP functions instead of the CUDA functions.

### `difflogic.py`

This file contains the main `LogicLayer` class. It was modified to:

*   Import the new `difflogic_hip` module.
*   Recognize `'hip'` as a valid device and implementation option.
*   Call the new HIP functions from the `difflogic_hip` extension when the `'hip'` implementation is selected.
*   The path to the compiled `.so` file was added to `sys.path` to ensure it can be found by the interpreter.

### `packbitstensor.py`

This file was also updated to use the HIP module:

*   It now imports and calls functions from the `difflogic_hip` module.
*   The device check was updated from `'cuda'` to `'hip'`.

## 2. Build Instructions

To compile the HIP code, we created a `setup.py` script. This script uses PyTorch's C++ extension mechanism to build the HIP code into a shared library that Python can import.

### Dependencies

*   **ROCm Toolkit:** You need the ROCm toolkit installed, which includes the `hipcc` compiler.
*   **PyTorch for ROCm:** You need a version of PyTorch that is built for ROCm.

### Building the Extension

From the `/home/phil/devel/difflogic/difflogic` directory, run the following command:

```bash
python setup.py build_ext --inplace
```

This will create a `difflogic_hip.cpython-310-x86_64-linux-gnu.so` file in the current directory. This is the compiled HIP extension.

## 3. Usage

Once the extension is built, you can use the HIP-accelerated `LogicLayer` in your Python code. The modifications made to `difflogic.py` allow for seamless integration.

### Example

To use the HIP implementation, instantiate `LogicLayer` with `device='hip'`:

```python
import torch
from difflogic import LogicLayer, GroupSum

# Make sure you are running python from the /home/phil/devel/difflogic directory

# Example usage:
# model = LogicLayer(in_dim=784, out_dim=100, device='hip')
# ...
```

## 4. Important Note on `CompiledLogicNet`

The `CompiledLogicNet` class and the associated `apply_compiled_net.py` script are designed for **CPU execution only**. The code in `compiled_model.py` generates and compiles a C library for the CPU and does not have a GPU implementation. Therefore, running this experiment will not use the HIP backend we have created.

## 5. Verifying the HIP Implementation

Here are a few ways you can verify that you are using the `difflogic_hip` backend:

### 1. Check the `implementation` attribute

The `LogicLayer` class has an `implementation` attribute that tells you which backend is being used. When you create a `LogicLayer` with `device='hip'`, this attribute will be set to `'hip'`.

You can check it like this:

```python
from difflogic import LogicLayer

# Make sure you are in the /home/phil/devel/difflogic directory
model = LogicLayer(in_dim=10, out_dim=5, device='hip')

print(f"LogicLayer implementation: {model.implementation}")
print(f"Model parameters are on device: {model.weights.device}")
```

When you run this code, you should see the following output:

```
LogicLayer implementation: hip
Model parameters are on device: hip:0
```

### 2. Add a Print Statement

For a more direct confirmation, you can add a print statement to the `forward_hip` method in the `/home/phil/devel/difflogic/difflogic/difflogic.py` file.

For example, you could change this:

```python
def forward_hip(self, x):
    if self.training:
        assert x.device.type == 'hip', x.device
    # ...
```

To this:

```python
def forward_hip(self, x):
    print("--> Using HIP implementation for forward pass.")
    if self.training:
        assert x.device.type == 'hip', x.device
    # ...
```

Now, whenever you call your model (e.g., `model(x)`), you will see the message "--> Using HIP implementation for forward pass." printed to the console.