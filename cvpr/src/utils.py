"""Utility functions for EC-TSS."""


def detect_gpu_availability():
    """Detect if GPU is available for ONNX Runtime.

    Automatically detects and returns the best available execution providers
    for ONNX Runtime, preferring GPU over CPU when available.

    Supports:
    - NVIDIA CUDA (Linux, Windows)
    - DirectML (Windows)
    - CoreML (Apple Silicon)

    Returns:
        list: List of execution providers, with GPU first if available,
              CPU as fallback
    """
    import onnxruntime as ort

    available_providers = ort.get_available_providers()

    # Check for CUDA (NVIDIA GPU)
    if "CUDAExecutionProvider" in available_providers:
        print("✓ GPU detected: NVIDIA CUDA")
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    # Check for DirectML (Windows GPU)
    if "DmlExecutionProvider" in available_providers:
        print("✓ GPU detected: DirectML (Windows)")
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    # Check for CoreML (Apple Silicon)
    if "CoreMLExecutionProvider" in available_providers:
        print("✓ GPU detected: CoreML (Apple Silicon)")
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    # Fallback to CPU
    print("ℹ No GPU detected, using CPU")
    return ["CPUExecutionProvider"]


__all__ = ["detect_gpu_availability"]
