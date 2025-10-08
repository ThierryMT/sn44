# 🚀 Quick Fix Guide: Zero → Earning Rewards

## Problem Diagnosed
Your miner was getting **ALL ZEROS** because:

1. ❌ **Missing ball detections** - You weren't using the ball model
2. ❌ **Confidence threshold too high** - Missing visible objects in frames
3. ❌ **No size filtering** - Detecting invalid tiny objects (grass, crowd)

## Changes Made

### File: `/miner/endpoints/soccer.py`

#### ✅ Added Ball Detection
```python
ball_model = model_manager.get_model("ball")
ball_result = ball_model(frame, imgsz=1280, conf=0.10, iou=0.3, verbose=False)[0]
```

#### ✅ Lowered Confidence Thresholds
```python
# Players: conf=0.15 (was default ~0.25)
player_result = player_model(frame, imgsz=1280, conf=0.15, iou=0.5, verbose=False)[0]

# Ball: conf=0.10 (ball is hard to detect)
ball_result = ball_model(frame, imgsz=1280, conf=0.10, iou=0.3, verbose=False)[0]
```

#### ✅ Added Size Filtering
```python
MIN_WIDTH = 15      # From validator bbox_clip.py
MIN_HEIGHT = 40     # From validator bbox_clip.py
MIN_BALL_SIZE = 10  # Ball can be smaller
```

This prevents detecting grass/crowd/background that gets scored **-1.0** by CLIP.

#### ✅ Added Detection Merging
Properly merges ball + player detections with correct class IDs.

---

## 📋 Deployment Steps

### Step 1: Test Locally (IMPORTANT!)
```bash
cd /root/score-vision/miner
python scripts/quick_test.py
```

This will:
- ✓ Check if ball is being detected
- ✓ Check if players are being detected  
- ✓ Check keypoint detection
- ✓ Verify average objects per frame (expect 15-25)
- ✓ Give you a GO/NO-GO recommendation

### Step 2: Restart Your Miner
```bash
# Stop current miner
pm2 stop sn44-miner

# Restart with new code
cd /root/score-vision
source .venv/bin/activate
cd miner

pm2 restart sn44-miner
# or if starting fresh:
pm2 start \
  --name "sn44-miner" \
  --interpreter "../.venv/bin/python" \
  "../.venv/bin/uvicorn" \
  -- main:app --host 0.0.0.0 --port 7999
```

### Step 3: Monitor Logs
```bash
pm2 logs sn44-miner --lines 100
```

Look for:
- ✓ `Loading ball model` - Confirms ball model is loaded
- ✓ `Detected X players, Y balls` - Confirms detections are happening
- ✓ No errors about missing models

### Step 4: Wait for Next Challenge (~60 min)
Validators send challenges every `CHALLENGE_INTERVAL = 60 minutes`.

Check your dashboard after 1-2 challenges to see scores improving.

---

## 🎯 Expected Improvements

### Before (Current):
```
Scores: 0.00
Speed: 0.00  
Quality: 0.00
Rewards: $0
```

### After (Expected):
```
Scores: 0.3 - 0.6 (baseline)
Speed: 0.2 - 0.8 (depends on hardware)
Quality: 0.2 - 0.5 (bbox + keypoints)
Rewards: Starting to earn!
```

**Note**: You won't immediately jump to top scores, but you'll start earning instead of getting zeros.

---

## 🔍 Understanding the Scoring

### Quality Score (65% of final score)
```python
quality_score = (bbox_score * 0.5) + (keypoints_final_score * 0.5)
```

**Your changes improve `bbox_score`:**
- Ball detection: Crucial for completeness
- Lower confidence: Catches all visible objects
- Size filtering: Avoids -1.0 penalties

### Speed Score (35% of final score)
```python
if bbox_score <= 0.2:  # ← This was killing you!
    speed_score = 0.0
else:
    speed_score = calculate_speed_score(processing_time, min_time, max_time)
```

**Once bbox_score > 0.2, you get speed points too!**

---

## 📈 Next Level Optimizations (Phase 2)

Once you're earning baseline rewards, optimize further:

### 1. Fine-tune on SoccerNet-GSR
Download the dataset and retrain models:
```bash
# Get SoccerNet-GSR dataset
# Fine-tune YOLO models on football-specific data
# Expect +20-30% accuracy improvement
```

### 2. Better Tracking
```python
# Current: ByteTrack (good)
# Upgrade to: BoT-SORT or OC-SORT
# Better handles occlusions = higher Association score
```

### 3. TensorRT Optimization
```bash
# Convert models to TensorRT
# 2-3x faster inference = better speed score
```

### 4. Keypoint Optimization
The keypoint score is currently the weakest link. Improve by:
- Using better pitch detection model
- Implementing temporal smoothing
- Adding reprojection error minimization

---

## 🆘 Troubleshooting

### Problem: Still getting zeros after deploy
**Check:**
1. Is PM2 process running? `pm2 status`
2. Are models loaded? Check logs for "Loading ball model"
3. Is miner receiving challenges? Look for "Received challenge" in logs
4. Test locally first with `quick_test.py`

### Problem: Ball detection count is still zero
**Solutions:**
- Lower ball confidence even more: `conf=0.05`
- Check ball model downloaded: `ls miner/data/football-ball-detection.pt`
- Use higher resolution: `imgsz=1920` (slower but more accurate)

### Problem: Processing time > 15 seconds (gets 0 speed score)
**Solutions:**
- Use smaller image size: `imgsz=640` (faster but less accurate)
- Reduce frame rate: Sample every 2nd or 3rd frame
- Get better GPU or optimize with TensorRT

### Problem: bbox_score still < 0.2
**This means CLIP is rejecting your detections:**
- Too many false positives (grass, crowd, background)
- Bounding boxes too small/large
- Wrong classifications
**Solution:** Tighten size filters or add confidence boost

---

## 📊 Monitoring Your Improvement

### Dashboard to Watch
Your validator dashboard shows:
- `Score`: Final weighted score (should go from 0 → 0.3+)
- `Speed`: Processing time score (unlocks once bbox > 0.2)
- `Quality`: Detection + keypoint quality

### Target Scores for Breaking Even
- **Minimum viable**: 0.20 (starts earning small rewards)
- **Competitive**: 0.40-0.60 (decent rewards)
- **Top tier**: 0.70+ (requires fine-tuning + optimization)

---

## 🎓 Learning Resources

- [SoccerNet-GSR Challenge](https://www.soccer-net.org/tasks/game-state-reconstruction)
- [YOLO Confidence Tuning](https://docs.ultralytics.com/modes/predict/#inference-arguments)
- [ByteTrack Paper](https://arxiv.org/abs/2110.06864)
- [CLIP Model](https://github.com/openai/CLIP)

---

## ✅ Success Checklist

- [x] Ball detection added to `soccer.py`
- [x] Confidence thresholds lowered (0.15 for players, 0.10 for ball)
- [x] Size filtering implemented (MIN_WIDTH=15, MIN_HEIGHT=40)
- [x] Detection merging fixed
- [ ] Local test passed with `quick_test.py`
- [ ] Miner restarted with new code
- [ ] Logs show models loading correctly
- [ ] Dashboard showing non-zero scores after 1-2 challenges

---

## 💬 Support

If you're still getting zeros after following this guide:
1. Run the test script and paste output
2. Share PM2 logs: `pm2 logs sn44-miner --lines 200`
3. Check validator is sending challenges to your miner

Good luck! 🚀 