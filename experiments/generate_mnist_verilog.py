import torch
import torch.nn as nn
import os
import sys

# Add parent directory to path so we can find difflogic
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from difflogic import CompiledLogicNet, LogicLayer, GroupSum

import torch
import torch.nn as nn
import os
import sys
import argparse

# Add parent directory to path so we can find difflogic
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from difflogic import CompiledLogicNet, LogicLayer, GroupSum

def main():
    parser = argparse.ArgumentParser(description='Generate Verilog from trained difflogic model')
    parser.add_argument('--num_neurons', type=int, default=None, help='(Optional) Auto-detected if not provided')
    parser.add_argument('--num_layers', type=int, default=None, help='(Optional) Auto-detected if not provided')
    parser.add_argument('--model_path', type=str, default='models/mnist_best.pt', help='Path to trained weights')
    
    args = parser.parse_args()

    # Load the state dict first to auto-detect architecture if possible
    if not os.path.exists(args.model_path):
        print(f"Error: model weights not found at {args.model_path}.")
        print("Please provide a valid --model_path, or you must explicitly provide --num_neurons and --num_layers to generate an untrained model.")
        sys.exit(1)
        
    state_dict = torch.load(args.model_path, map_location='cpu', weights_only=True)
    
    # Auto-detect architecture from state_dict keys (e.g., '1.weights', '2.weights')
    layer_keys = [k for k in state_dict.keys() if k.endswith('.weights')]
    detected_num_layers = len(layer_keys)
    
    if detected_num_layers > 0:
        detected_num_neurons = state_dict[layer_keys[0]].shape[0]
        
        num_layers = args.num_layers if args.num_layers is not None else detected_num_layers
        num_neurons = args.num_neurons if args.num_neurons is not None else detected_num_neurons
        
        print(f"Auto-detected from {args.model_path}: {detected_num_layers} layers, {detected_num_neurons} neurons.")
    else:
        num_layers = args.num_layers or 6
        num_neurons = args.num_neurons or 64000

    if num_layers != detected_num_layers or num_neurons != detected_num_neurons:
        print(f"Warning: Command line arguments override auto-detection: using {num_layers} layers and {num_neurons} neurons.")

    # 1. Define the model architecture dynamically
    print(f"Building model with {num_layers} layers and {num_neurons} neurons...")
    
    layers = [nn.Flatten()]
    
    # First layer (input 784 for MNIST)
    layers.append(LogicLayer(in_dim=784, out_dim=num_neurons, device='cpu', implementation='python'))
    
    # Intermediate layers
    for _ in range(num_layers - 1):
        layers.append(LogicLayer(in_dim=num_neurons, out_dim=num_neurons, device='cpu', implementation='python'))
        
    # GroupSum layer
    layers.append(GroupSum(k=10, tau=1.0, device='cpu'))
    
    model = nn.Sequential(*layers)

    # 2. Load the trained weights
    model.load_state_dict(state_dict)
    print(f"Loaded trained model weights from {args.model_path}.")

    # 3. Create CompiledLogicNet wrapper
    compiled_model = CompiledLogicNet(model, num_bits=64)

    # 4. Export to Verilog
    print("Generating Verilog...")

    # MODE A: Standard FPGA (Width=1)
    compiled_model.save_verilog(
        "mnist_net_w1.v", 
        module_name="mnist_net", 
        width=1
    )
    print("Saved mnist_net_w1.v (Low Latency Mode)")

    # MODE B: SIMD / Batch Processing (Width=64)
    compiled_model.save_verilog(
        "mnist_net_w64.v", 
        module_name="mnist_net_simd", 
        width=64
    )
    print("Saved mnist_net_w64.v (High Throughput Mode)")

if __name__ == '__main__':
    main()
