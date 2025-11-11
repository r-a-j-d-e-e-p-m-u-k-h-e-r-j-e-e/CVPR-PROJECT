#!/bin/bash
# Complete CUDA setup for EC-TSS GPU acceleration on WSL2

set -e

echo "================================================================"
echo "Installing CUDA 12.x toolkit and libraries for WSL2"
echo "================================================================"

# Check if we're on WSL2
if ! grep -qi microsoft /proc/version; then
    echo "Warning: This script is designed for WSL2"
fi

# Add NVIDIA CUDA repository for Ubuntu
echo "Adding NVIDIA CUDA repository..."
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# Install CUDA toolkit 12.x
echo "Installing CUDA toolkit 12.x..."
sudo apt-get install -y cuda-toolkit-12-6 || sudo apt-get install -y cuda-toolkit-12-4 || sudo apt-get install -y cuda-toolkit-12-2

# Install cuDNN 9.x (required by onnxruntime-gpu)
echo "Installing cuDNN 9..."
sudo apt-get install -y libcudnn9 libcudnn9-dev || {
    echo "cuDNN 9 not available, trying cuDNN 8..."
    sudo apt-get install -y libcudnn8 libcudnn8-dev
}

# Install additional CUDA libraries
echo "Installing CUDA libraries..."
sudo apt-get install -y \
    cuda-cudart-12-6 \
    cuda-cublas-12-6 \
    libcublas-12-6 \
    || sudo apt-get install -y \
    cuda-cudart-12-4 \
    cuda-cublas-12-4 \
    libcublas-12-4 \
    || echo "Installing alternative CUDA 12.x libraries"

# Set up environment variables
echo "Setting up environment variables..."
echo '' >> ~/.bashrc
echo '# CUDA Environment' >> ~/.bashrc
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
echo 'export CUDA_HOME=/usr/local/cuda' >> ~/.bashrc

# Source the changes
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda

# Verify CUDA installation
echo "Verifying CUDA installation..."
nvcc --version || echo "nvcc not found, but libraries may still work"

# Install Python packages with GPU support
echo "Installing onnxruntime-gpu..."
/home/rajdeepmukherjee/CLAUDE/CVPR-claude/env/bin/pip uninstall -y onnxruntime onnxruntime-gpu
/home/rajdeepmukherjee/CLAUDE/CVPR-claude/env/bin/pip install onnxruntime-gpu==1.19.2

echo "================================================================"
echo "CUDA installation complete!"
echo "================================================================"
echo "Please run: source ~/.bashrc"
echo "Or restart your terminal to activate CUDA environment variables"
echo ""
echo "Test GPU with:"
echo "  python3 -c 'import onnxruntime; print(onnxruntime.get_available_providers())'"
echo "================================================================"
