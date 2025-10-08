import os
import httpx
import json
import time
import torch
from typing import Optional, Dict, Any, List, Tuple
import supervision as sv
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
import asyncio
from pathlib import Path
from loguru import logger
import threading

from fiber.logging_utils import get_logger
from miner.core.models.config import Config
from miner.core.configuration import factory_config
from miner.dependencies import get_config, verify_request, blacklist_low_stake
from sports.configs.soccer import SoccerPitchConfiguration
from miner.utils.device import get_optimal_device
from miner.utils.model_manager import ModelManager
from miner.utils.video_processor import VideoProcessor
from miner.utils.shared import miner_lock
from miner.utils.video_downloader import download_video

logger = get_logger(__name__)

CONFIG = SoccerPitchConfiguration()

# Global model managers for both GPUs
model_managers = {}
gpu_lock = threading.Lock()

def get_model_managers(config: Config = Depends(get_config)) -> Dict[int, ModelManager]:
    """Initialize model managers for all available GPUs."""
    global model_managers
    
    with gpu_lock:
        if not model_managers and torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            logger.info(f"🚀 Detected {num_gpus} GPU(s) - Initializing multi-GPU setup")
            
            for gpu_id in range(num_gpus):
                logger.info(f"Loading models on GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}")
                model_managers[gpu_id] = ModelManager(device=f"cuda:{gpu_id}")
                model_managers[gpu_id].load_all_models()
                
            # Optimize memory usage: GPU 0 for models, GPU 1 for processing
            if num_gpus > 1:
                # Clear GPU 1 models to free memory for processing
                with torch.cuda.device(1):
                    torch.cuda.empty_cache()
                logger.info("🚀 DUAL GPU OPTIMIZATION: GPU 0 for models, GPU 1 for processing")
                
            logger.info(f"✓ All models loaded on {num_gpus} GPUs")
        elif not model_managers:
            # Fallback to single device
            logger.warning("No CUDA GPUs detected, using single device")
            model_managers[0] = ModelManager(device=config.device)
            model_managers[0].load_all_models()
    
    return model_managers

async def process_soccer_video(
    video_path: str,
    model_managers: Dict[int, ModelManager],
) -> Dict[str, Any]:
    """Process a soccer video with focus on eval_score - minimum 99 frames per branch."""
    start_time = time.time()
    
    try:
        # Use the first GPU's device for video processor
        first_device = list(model_managers.values())[0].device
        video_processor = VideoProcessor(
            device=first_device,
            cuda_timeout=10800.0,
            mps_timeout=10800.0,
            cpu_timeout=10800.0
        )
        
        if not await video_processor.ensure_video_readable(video_path):
            raise HTTPException(
                status_code=400,
                detail="Video file is not readable or corrupted"
            )
        
        # Initialize trackers for each GPU
        trackers = {gpu_id: sv.ByteTrack() for gpu_id in model_managers.keys()}
        
        tracking_data = {"frames": []}
        
        # Minimum detection sizes (validators require these)
        MIN_WIDTH = 15
        MIN_HEIGHT = 40
        MIN_BALL_SIZE = 10
        
        # DUAL GPU OPTIMIZATION: Use both GPUs efficiently with 48GB total VRAM
        num_gpus = len(model_managers)
        MIN_FRAMES_PER_BRANCH = 99  # Critical for eval_score
        BATCH_SIZE = 99 if num_gpus > 1 else 99  # Use full 48GB VRAM efficiently
        
        frames = []
        frame_numbers = []

        # Collect ALL frames first
        async for frame_number, frame in video_processor.stream_frames(video_path):
            frames.append(frame)
            frame_numbers.append(frame_number)

        total_frames = len(frames)
        logger.info(f"🎯 DUAL GPU OPTIMIZED RTX 4090: Processing {total_frames} frames with {MIN_FRAMES_PER_BRANCH} frames per branch")
        logger.info(f"📊 Batch size: {BATCH_SIZE} frames | High Image size: 1920 | Dual RTX 4090s (48GB VRAM)")
        logger.info(f"🔧 EVAL-OPTIMIZED Detection params: Player conf=0.08, Ball conf=0.05, Pitch conf=0.08")

        # Process frames in batches ensuring minimum 99 frames per branch
        all_frame_data = []
        current_gpu = 0
        
        for batch_start in range(0, total_frames, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, total_frames)
            batch_frames = frames[batch_start:batch_end]
            batch_frame_numbers = frame_numbers[batch_start:batch_end]
            
            # Ensure we have at least 99 frames for this branch
            if len(batch_frames) < MIN_FRAMES_PER_BRANCH and batch_start + BATCH_SIZE < total_frames:
                # Extend batch to reach minimum 99 frames
                remaining_frames = MIN_FRAMES_PER_BRANCH - len(batch_frames)
                extended_end = min(batch_start + BATCH_SIZE + remaining_frames, total_frames)
                batch_frames = frames[batch_start:extended_end]
                batch_frame_numbers = frame_numbers[batch_start:extended_end]
                batch_end = extended_end
            
            batch_num = batch_start // BATCH_SIZE + 1
            total_batches = (total_frames + BATCH_SIZE - 1) // BATCH_SIZE
            logger.info(f"Processing branch {batch_num}/{total_batches} ({len(batch_frames)} frames) on GPU 1 (free memory)")
            
            # DUAL GPU OPTIMIZATION: Use GPU 1 for processing (free memory)
            model_manager = model_managers[1]  # Use GPU 1 for models (free memory)
            tracker = trackers[current_gpu]    # Use current GPU for tracking
            
            player_model = model_manager.get_model("player")
            pitch_model = model_manager.get_model("pitch")
            ball_model = model_manager.get_model("ball")
            
            # Process on GPU 1 (free memory) - models are already on GPU 1
            with torch.cuda.device(1):
                # DUAL GPU HIGH RESOLUTION INFERENCE - 1920 resolution with 48GB VRAM
                pitch_results = pitch_model(batch_frames, imgsz=1920, half=True, verbose=False, conf=0.08)
                player_results = player_model(batch_frames, imgsz=1920, conf=0.08, iou=0.4, half=True, verbose=False)
                ball_results = ball_model(batch_frames, imgsz=1920, conf=0.05, iou=0.2, half=True, verbose=False)

            # Process results for each frame in this batch
            for idx, frame_number in enumerate(batch_frame_numbers):
                pitch_result = pitch_results[idx]
                player_result = player_results[idx]
                ball_result = ball_results[idx]
                
                keypoints = sv.KeyPoints.from_ultralytics(pitch_result)
                
                # Detect players with good resolution for validator approval
                player_detections = sv.Detections.from_ultralytics(player_result)
                
                # Detect ball (CRITICAL for good scores!)
                ball_detections = sv.Detections.from_ultralytics(ball_result)
                
                # Filter player detections by minimum size
                if len(player_detections) > 0:
                    valid_mask = []
                    for bbox in player_detections.xyxy:
                        width = bbox[2] - bbox[0]
                        height = bbox[3] - bbox[1]
                        valid_mask.append(width >= MIN_WIDTH and height >= MIN_HEIGHT)
                    if any(valid_mask):
                        player_detections = player_detections[np.array(valid_mask)]
                    else:
                        player_detections = sv.Detections.empty()
                
                # Filter ball detections by minimum size
                if len(ball_detections) > 0:
                    valid_mask = []
                    for bbox in ball_detections.xyxy:
                        width = bbox[2] - bbox[0]
                        height = bbox[3] - bbox[1]
                        valid_mask.append(width >= MIN_BALL_SIZE and height >= MIN_BALL_SIZE)
                    if any(valid_mask):
                        ball_detections = ball_detections[np.array(valid_mask)]
                    else:
                        ball_detections = sv.Detections.empty()
                
                # Merge detections: ball first (class_id=0), then players
                if len(ball_detections) > 0 and len(player_detections) > 0:
                    detections = sv.Detections.merge([ball_detections, player_detections])
                elif len(ball_detections) > 0:
                    detections = ball_detections
                elif len(player_detections) > 0:
                    detections = player_detections
                else:
                    detections = sv.Detections.empty()
                
                detections = tracker.update_with_detections(detections)
                
                # Convert numpy arrays to Python native types
                frame_data = {
                    "frame_number": int(frame_number),
                    "keypoints": keypoints.xy[0].tolist() if keypoints and keypoints.xy is not None else [],
                    "objects": [
                        {
                            "id": int(tracker_id),
                            "bbox": [float(x) for x in bbox],
                            "class_id": int(class_id)
                        }
                        for tracker_id, bbox, class_id in zip(
                            detections.tracker_id,
                            detections.xyxy,
                            detections.class_id
                        )
                    ] if detections and detections.tracker_id is not None else []
                }
                all_frame_data.append((frame_number, frame_data))
            
            # Clear batch data to free GPU memory
            del batch_frames, pitch_results, player_results, ball_results
            torch.cuda.empty_cache()
            
            # Alternate between GPUs for load balancing
            current_gpu = (current_gpu + 1) % num_gpus
        
        # Sort by frame number and add to tracking data
        all_frame_data.sort(key=lambda x: x[0])
        tracking_data["frames"] = [frame_data for _, frame_data in all_frame_data]
        
        processing_time = time.time() - start_time
        tracking_data["processing_time"] = processing_time
        
        total_frames_processed = len(tracking_data["frames"])
        fps = total_frames_processed / processing_time if processing_time > 0 else 0
        logger.info(
            f"✅ EVAL-SCORE OPTIMIZED: Completed {total_frames_processed} frames in {processing_time:.1f}s "
            f"({fps:.2f} fps) using {num_gpus} GPU(s)"
        )
        logger.info(f"📈 Processed {total_frames_processed} frames with minimum {MIN_FRAMES_PER_BRANCH} frames per branch for optimal eval_score")
        
        # Clear all GPU caches
        if torch.cuda.is_available():
            for gpu_id in range(num_gpus):
                with torch.cuda.device(gpu_id):
                    torch.cuda.empty_cache()
        
        return tracking_data
        
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Video processing error: {str(e)}")

# API Integration for Score Vision Results
async def fetch_challenge_results(challenge_id: str, miner_hotkey: str):
    """Fetch results for a specific challenge from Score Vision API."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                f"https://api.scorevision.io/api/challenges/{challenge_id}/leaderboard",
                params={"limit": 1000}
            )
            
            if response.status_code == 200:
                data = response.json()
                entries = data.get("entries", [])
                
                for entry in entries:
                    if entry.get("miner_hotkey") == miner_hotkey:
                        return {
                            "challenge_id": challenge_id,
                            "total_miners": data.get("total_miners", 0),
                            "our_rank": entries.index(entry) + 1,
                            "eval_score": entry.get("eval_score", 0),
                            "speed_score": entry.get("speed_score", 0),
                            "processing_time": entry.get("processing_time", 0),
                            "total_score": entry.get("total_score", 0),
                            "submitted_at": entry.get("submitted_at", "")
                        }
                
                logger.warning(f"Challenge {challenge_id}: Our miner not found in results yet")
                return None
            else:
                logger.warning(f"API request failed: {response.status_code}")
                return None
                
    except Exception as e:
        logger.error(f"Error fetching results for challenge {challenge_id}: {str(e)}")
        return None

async def log_challenge_results(challenge_id: str, processing_time: float, miner_hotkey: str):
    """Log challenge results after processing."""
    logger.info(f"📊 Fetching results for challenge {challenge_id}...")
    
    await asyncio.sleep(2)
    
    results = await fetch_challenge_results(challenge_id, miner_hotkey)
    
    if results:
        logger.info("🎯 CHALLENGE RESULTS:")
        logger.info(f"   Challenge ID: {results['challenge_id']}")
        logger.info(f"   Total Miners: {results['total_miners']}")
        logger.info(f"   Our Rank: #{results['our_rank']}")
        logger.info(f"   Eval Score: {results['eval_score']:.3f}")
        logger.info(f"   Speed Score: {results['speed_score']:.3f}")
        logger.info(f"   Total Score: {results['total_score']:.3f}")
        logger.info(f"   Processing Time: {results['processing_time']:.2f}s")
        logger.info(f"   Submitted At: {results['submitted_at']}")
        
        if results['our_rank'] == 1:
            logger.info("🏆 RANK #1! EXCELLENT PERFORMANCE!")
        elif results['our_rank'] <= 3:
            logger.info("🥇 TOP 3! Great performance!")
        elif results['our_rank'] <= 10:
            logger.info("🥈 TOP 10! Good performance!")
        else:
            logger.info("📈 Room for improvement - keep optimizing!")
            
    else:
        logger.info(f"⏳ Results for challenge {challenge_id} not available yet")

async def process_challenge(
    request: Request,
    config: Config = Depends(get_config),
):
    logger.info("Attempting to acquire miner lock...")
    async with miner_lock:
        logger.info("Miner lock acquired, processing challenge...")
        try:
            challenge_data = await request.json()
            challenge_id = challenge_data.get("challenge_id")
            video_url = challenge_data.get("video_url")
            
            logger.info(f"Received challenge data: {json.dumps(challenge_data, indent=2)}")
            
            if not video_url:
                raise HTTPException(status_code=400, detail="No video URL provided")
            
            logger.info(f"Processing challenge {challenge_id} with video {video_url}")
            
            # Initialize model managers for all GPUs
            managers = get_model_managers(config)
            
            video_path = await download_video(video_url)
            
            try:
                tracking_data = await process_soccer_video(
                    video_path,
                    managers
                )
                
                response = {
                    "challenge_id": challenge_id,
                    "frames": tracking_data["frames"],
                    "processing_time": tracking_data["processing_time"]
                }
                
                logger.info(f"Completed challenge {challenge_id} in {tracking_data['processing_time']:.2f} seconds")
                
                miner_hotkey = "5CB8yyaVjt35DwFHPFxgwZLMbmYkDUJwdH56zLGSh4mGsn44"
                
                asyncio.create_task(log_challenge_results(
                    challenge_id, 
                    tracking_data["processing_time"], 
                    miner_hotkey
                ))
                
                return response
                
            finally:
                try:
                    os.unlink(video_path)
                except:
                    pass
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error processing soccer challenge: {str(e)}")
            logger.exception("Full error traceback:")
            raise HTTPException(status_code=500, detail=f"Challenge processing error: {str(e)}")
        finally:
            logger.info("Releasing miner lock...")

# Create router with dependencies
router = APIRouter()
router.add_api_route(
    "/challenge",
    process_challenge,
    tags=["soccer"],
    dependencies=[Depends(blacklist_low_stake), Depends(verify_request)],
    methods=["POST"],
)
