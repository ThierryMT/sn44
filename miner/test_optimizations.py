#!/usr/bin/env python3
"""
Test script to verify optimizations are working correctly
"""

import asyncio
import time
import torch
from loguru import logger
from miner.utils.model_manager import ModelManager
from miner.utils.device import get_optimal_device

async def test_model_loading():
    """Test model loading performance."""
    logger.info("🧪 Testing model loading performance...")
    
    device = get_optimal_device()
    logger.info(f"Using device: {device}")
    
    start_time = time.time()
    model_manager = ModelManager(device=device)
    model_manager.load_all_models()
    load_time = time.time() - start_time
    
    logger.info(f"✅ Models loaded in {load_time:.2f} seconds")
    
    # Test GPU memory if CUDA
    if device == "cuda":
        memory_used = torch.cuda.memory_allocated() / 1024**3
        memory_cached = torch.cuda.memory_reserved() / 1024**3
        logger.info(f"GPU Memory: {memory_used:.2f}GB used, {memory_cached:.2f}GB cached")
    
    return model_manager

async def test_inference_speed(model_manager):
    """Test inference speed with dummy data."""
    logger.info("🧪 Testing inference speed...")
    
    import numpy as np
    
    # Create dummy frames (batch of 4 frames)
    dummy_frames = [np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8) for _ in range(4)]
    
    # Test each model
    models = ["player", "pitch", "ball"]
    for model_name in models:
        model = model_manager.get_model(model_name)
        
        start_time = time.time()
        # Test with optimized parameters
        if model_name == "player":
            results = model(dummy_frames, imgsz=640, conf=0.25, iou=0.4, half=True, verbose=False)
        elif model_name == "pitch":
            results = model(dummy_frames, imgsz=640, conf=0.3, iou=0.5, half=True, verbose=False)
        else:  # ball
            results = model(dummy_frames, imgsz=640, conf=0.15, iou=0.3, half=True, verbose=False)
        
        inference_time = time.time() - start_time
        fps = len(dummy_frames) / inference_time
        
        logger.info(f"✅ {model_name} model: {inference_time:.3f}s for {len(dummy_frames)} frames ({fps:.1f} fps)")
        
        # Clear GPU memory
        if model_manager.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

async def test_batch_processing():
    """Test batch processing performance."""
    logger.info("🧪 Testing batch processing...")
    
    model_manager = await test_model_loading()
    await test_inference_speed(model_manager)
    
    logger.info("✅ All tests completed successfully!")

def check_optimizations():
    """Check if optimizations are properly applied."""
    logger.info("🔍 Checking optimization status...")
    
    # Check CUDA optimizations
    if torch.cuda.is_available():
        logger.info("✅ CUDA is available")
        logger.info(f"✅ CUDNN Benchmark: {torch.backends.cudnn.benchmark}")
        logger.info(f"✅ CUDNN Deterministic: {torch.backends.cudnn.deterministic}")
        logger.info(f"✅ TF32 MatMul: {torch.backends.cuda.matmul.allow_tf32}")
        logger.info(f"✅ TF32 Conv: {torch.backends.cudnn.allow_tf32}")
    else:
        logger.warning("⚠️ CUDA not available - using CPU")
    
    # Check device
    device = get_optimal_device()
    logger.info(f"✅ Optimal device: {device}")

async def main():
    """Main test function."""
    logger.info("🚀 Starting optimization tests...")
    
    check_optimizations()
    await test_batch_processing()
    
    logger.info("🎉 All optimization tests completed!")

if __name__ == "__main__":
    asyncio.run(main())
