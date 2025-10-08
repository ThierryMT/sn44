#!/usr/bin/env python3
"""
Quick test script to verify miner detections are valid
Run this before deploying to check if you'll get non-zero scores
"""
import sys
import asyncio
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from miner.utils.model_manager import ModelManager
from miner.endpoints.soccer import process_soccer_video
from miner.utils.video_downloader import download_video


async def test_miner():
    print("=" * 60)
    print("MINER QUICK TEST - Checking Detection Quality")
    print("=" * 60)
    
    # Use a sample video URL (you can replace this)
    test_video_url = input("\nEnter video URL to test (or press Enter for default): ").strip()
    if not test_video_url:
        test_video_url = "https://drive.google.com/file/d/your_test_video_id/view"
        print(f"Using default test video...")
    
    try:
        print("\n[1/4] Downloading video...")
        video_path = await download_video(test_video_url)
        print(f"✓ Video downloaded to: {video_path}")
        
        print("\n[2/4] Loading models...")
        model_manager = ModelManager(device="cuda")  # Change to "cpu" if no GPU
        model_manager.load_all_models()
        print("✓ Models loaded:")
        print("  - Player detection model")
        print("  - Ball detection model")
        print("  - Pitch keypoint model")
        
        print("\n[3/4] Processing video...")
        result = await process_soccer_video(video_path, model_manager)
        print(f"✓ Processed {len(result['frames'])} frames")
        print(f"✓ Processing time: {result['processing_time']:.2f}s")
        
        print("\n[4/4] Analyzing detections...")
        total_detections = 0
        ball_detections = 0
        player_detections = 0
        frames_with_ball = 0
        frames_with_players = 0
        frames_with_keypoints = 0
        
        for frame in result['frames']:
            objects = frame.get('objects', [])
            keypoints = frame.get('keypoints', [])
            
            if objects:
                for obj in objects:
                    total_detections += 1
                    if obj['class_id'] == 0:  # Ball
                        ball_detections += 1
                    else:  # Players (1,2,3)
                        player_detections += 1
                
                if any(obj['class_id'] == 0 for obj in objects):
                    frames_with_ball += 1
                if any(obj['class_id'] in [1,2,3] for obj in objects):
                    frames_with_players += 1
            
            if keypoints:
                frames_with_keypoints += 1
        
        print("\n" + "=" * 60)
        print("DETECTION SUMMARY")
        print("=" * 60)
        print(f"Total frames:              {len(result['frames'])}")
        print(f"Total detections:          {total_detections}")
        print(f"  - Ball detections:       {ball_detections}")
        print(f"  - Player detections:     {player_detections}")
        print(f"\nFrame coverage:")
        print(f"  - Frames with ball:      {frames_with_ball} ({frames_with_ball/len(result['frames'])*100:.1f}%)")
        print(f"  - Frames with players:   {frames_with_players} ({frames_with_players/len(result['frames'])*100:.1f}%)")
        print(f"  - Frames with keypoints: {frames_with_keypoints} ({frames_with_keypoints/len(result['frames'])*100:.1f}%)")
        
        print("\n" + "=" * 60)
        print("QUALITY ASSESSMENT")
        print("=" * 60)
        
        issues = []
        if ball_detections == 0:
            issues.append("⚠️  CRITICAL: No ball detected! Validator expects ball detections.")
        elif frames_with_ball < len(result['frames']) * 0.3:
            issues.append(f"⚠️  WARNING: Ball only detected in {frames_with_ball/len(result['frames'])*100:.1f}% of frames")
        
        if player_detections == 0:
            issues.append("⚠️  CRITICAL: No players detected! Validator expects player detections.")
        elif frames_with_players < len(result['frames']) * 0.8:
            issues.append(f"⚠️  WARNING: Players only detected in {frames_with_players/len(result['frames'])*100:.1f}% of frames")
        
        if frames_with_keypoints < len(result['frames']) * 0.5:
            issues.append(f"⚠️  WARNING: Keypoints only detected in {frames_with_keypoints/len(result['frames'])*100:.1f}% of frames")
        
        avg_objects_per_frame = total_detections / len(result['frames']) if result['frames'] else 0
        if avg_objects_per_frame < 10:
            issues.append(f"⚠️  WARNING: Only {avg_objects_per_frame:.1f} objects per frame on average (expect 15-25)")
        
        if issues:
            print("\n".join(issues))
            print("\n❌ RECOMMENDATION: Fix issues above before deploying")
            return False
        else:
            print("✅ All checks passed!")
            print("✅ Detection quality looks good")
            print("✅ Ready to deploy and earn rewards")
            return True
            
    except Exception as e:
        print(f"\n❌ Error during test: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = asyncio.run(test_miner())
    sys.exit(0 if success else 1) 