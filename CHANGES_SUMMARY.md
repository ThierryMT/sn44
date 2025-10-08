# 📝 Changes Summary - Score Vision Miner Fix

## Problem
Your miner was receiving **ALL ZEROS** on the validator dashboard because it was failing the minimum bbox_score threshold of 0.2, which triggered:
- Speed score = 0
- Final score = 0
- No rewards earned

## Root Cause Analysis

### Issue #1: Missing Ball Detection (CRITICAL)
The ball model was never being used, even though it was downloaded. The validator expects:
- `class_id=0` for ball
- `class_id=1` for goalkeeper
- `class_id=2` for player
- `class_id=3` for referee

**Without ball detections, your completeness score was severely penalized.**

### Issue #2: High Confidence Threshold
YOLO's default confidence (~0.25) was too high, causing:
- Missing players in poor lighting
- Missing distant players
- Missing partially occluded objects
- Low object count per frame

**Validator uses CLIP to verify ALL visible objects must be detected.**

### Issue #3: No Size Filtering
Detecting tiny regions (grass, crowd pixels) that:
- Get classified as "grass" or "background" by CLIP
- Score -1.0 penalty per false positive
- Drag down overall bbox_score

### Issue #4: Edge Cases Not Handled
Filtering could produce empty arrays that break downstream code.

---

## 🔧 Changes Made

### File 1: `/miner/endpoints/soccer.py` (MAIN FIX)

#### Change 1.1: Added Ball Model
```python
# BEFORE:
player_model = model_manager.get_model("player")
pitch_model = model_manager.get_model("pitch")

# AFTER:
player_model = model_manager.get_model("player")
pitch_model = model_manager.get_model("pitch")
ball_model = model_manager.get_model("ball")  # ✓ ADDED
```

#### Change 1.2: Lowered Confidence Thresholds
```python
# BEFORE:
player_result = player_model(frame, imgsz=1280, verbose=False)[0]

# AFTER:
player_result = player_model(frame, imgsz=1280, conf=0.15, iou=0.5, verbose=False)[0]
ball_result = ball_model(frame, imgsz=1280, conf=0.10, iou=0.3, verbose=False)[0]
```

**Rationale:**
- `conf=0.15` for players: Catches more players without too many false positives
- `conf=0.10` for ball: Ball is small and hard to detect, needs lower threshold
- `iou=0.5/0.3`: NMS thresholds to reduce overlapping boxes

#### Change 1.3: Added Size Filtering
```python
MIN_WIDTH = 15      # From validator bbox_clip.py
MIN_HEIGHT = 40     # From validator requirements
MIN_BALL_SIZE = 10  # Ball can be smaller

# Filter player detections
if len(player_detections) > 0:
    valid_player_mask = []
    for bbox in player_detections.xyxy:
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        valid_player_mask.append(width >= MIN_WIDTH and height >= MIN_HEIGHT)
    if any(valid_player_mask):
        player_detections = player_detections[np.array(valid_player_mask)]
    else:
        player_detections = sv.Detections.empty()
```

**Rationale:** Prevents detecting grass/crowd pixels that CLIP rejects with -1.0 score

#### Change 1.4: Proper Detection Merging
```python
# Merge detections: ball first (class_id=0), then players
if len(ball_detections) > 0 and len(player_detections) > 0:
    detections = sv.Detections.merge([ball_detections, player_detections])
elif len(ball_detections) > 0:
    detections = ball_detections
elif len(player_detections) > 0:
    detections = player_detections
else:
    detections = sv.Detections.empty()
```

**Rationale:** Ensures ball gets class_id=0 and proper tracking across frames

#### Change 1.5: Enhanced Logging
```python
logger.info("Loading models...")
# ... model loading ...
logger.info("✓ All models loaded: player, pitch, ball")

# During processing:
logger.info(f"Frame {frame_number}: {num_objs} objects ({num_balls} balls, {num_players} players) | {fps:.2f} fps")
```

**Rationale:** Easier debugging and monitoring of detection quality

---

### File 2: `/miner/scripts/quick_test.py` (NEW)

**Purpose:** Test your miner locally before deploying to verify:
- Ball detection is working
- Player detection is working
- Average objects per frame is reasonable (15-25 expected)
- Provides GO/NO-GO recommendation

**Usage:**
```bash
cd /root/score-vision/miner
python3 scripts/quick_test.py
```

---

### File 3: `/miner/scripts/preflight_check.py` (NEW)

**Purpose:** Comprehensive pre-deployment verification:
1. ✓ Models are downloaded
2. ✓ Dependencies installed
3. ✓ Environment configured
4. ✓ GPU/device available
5. ✓ Code changes applied

**Usage:**
```bash
cd /root/score-vision/miner
python3 scripts/preflight_check.py
```

---

### File 4: `/QUICK_FIX_GUIDE.md` (NEW)

**Purpose:** Complete deployment guide with:
- Problem explanation
- Change details
- Deployment steps
- Troubleshooting
- Next-level optimizations

---

## 📊 Expected Impact

### Scoring Formula Context
```python
# Validator calculate_score.py
quality_score = (bbox_score * 0.5) + (keypoints_final_score * 0.5)

if bbox_score <= 0.2:  # ← THIS WAS YOUR PROBLEM
    speed_score = 0.0
else:
    speed_score = calculate_speed_score(processing_time, min_time, max_time)

final_score = quality_score * 0.65 + speed_score * 0.35
```

### Before Changes
```
bbox_score:      ~0.05-0.15  (too low!)
quality_score:   ~0.10-0.20
speed_score:     0.00        (locked due to low bbox)
final_score:     0.06-0.13   ≈ 0 after rounding
REWARDS:         $0
```

### After Changes
```
bbox_score:      ~0.30-0.50  (above threshold!)
quality_score:   ~0.25-0.45
speed_score:     0.20-0.60   (unlocked!)
final_score:     0.25-0.50
REWARDS:         Earning! 💰
```

---

## ✅ Verification Checklist

Before deploying, ensure:

- [ ] Run preflight check: `python3 scripts/preflight_check.py`
- [ ] All models downloaded (player, ball, pitch)
- [ ] Dependencies installed
- [ ] Code changes applied correctly
- [ ] Test locally: `python3 scripts/quick_test.py`
- [ ] Test shows ball detection > 0
- [ ] Test shows player detection > 0
- [ ] Test shows avg objects per frame 10-25
- [ ] PM2 process exists: `pm2 list`
- [ ] .env configured with wallet details

---

## 🚀 Deployment Steps

### 1. Pre-flight Check
```bash
cd /root/score-vision/miner
python3 scripts/preflight_check.py
```
**Expected:** All 5 checks pass

### 2. Download Models (if needed)
```bash
cd /root/score-vision/miner
python3 scripts/download_models.py
```
**Expected:** 3 models downloaded (~200MB total)

### 3. Local Test
```bash
cd /root/score-vision/miner
python3 scripts/quick_test.py
```
**Expected:** GO recommendation with reasonable detection counts

### 4. Restart Miner
```bash
cd /root/score-vision
source .venv/bin/activate
pm2 stop sn44-miner
pm2 restart sn44-miner
```

### 5. Monitor Logs
```bash
pm2 logs sn44-miner --lines 100
```
**Look for:**
- "✓ All models loaded: player, pitch, ball"
- "Frame X: Y objects (Z balls, W players)"
- No errors

### 6. Wait for Results
- Challenges arrive every ~60 minutes
- Check dashboard after 1-2 challenges (1-2 hours)
- Expect scores: 0.3-0.6 range

---

## 🆘 Troubleshooting

### Issue: Preflight check fails on models
**Solution:**
```bash
cd /root/score-vision/miner
python3 scripts/download_models.py
```

### Issue: Preflight check fails on dependencies
**Solution:**
```bash
cd /root/score-vision
source .venv/bin/activate
uv pip install -e '.[miner]'
```

### Issue: Quick test shows 0 ball detections
**Solutions:**
1. Lower confidence further: change `conf=0.10` to `conf=0.05`
2. Increase resolution: change `imgsz=1280` to `imgsz=1920`
3. Check ball model exists: `ls -lh miner/data/football-ball-detection.pt`

### Issue: Processing time > 15 seconds
**Solutions:**
1. Use smaller resolution: `imgsz=640` (faster, less accurate)
2. Skip frames: Process every 2nd frame
3. Get better GPU
4. Use TensorRT optimization

### Issue: Still getting zeros after deploy
**Debug steps:**
1. Check logs: `pm2 logs sn44-miner --err`
2. Verify models loaded: Look for "All models loaded" in logs
3. Check challenges received: `pm2 logs sn44-miner | grep "Received challenge"`
4. Run test locally first to isolate issue

---

## 📈 Next Level (Phase 2)

Once earning baseline rewards, optimize further:

### 1. Model Fine-tuning (+20-30% accuracy)
- Download SoccerNet-GSR dataset
- Fine-tune YOLO on football-specific data
- Better player/goalkeeper/referee classification

### 2. Advanced Tracking (+15-25% HOTA)
- Upgrade to BoT-SORT or OC-SORT
- Better occlusion handling
- Improved re-identification

### 3. Speed Optimization (+30-50% speed)
- Convert models to TensorRT
- Use FP16 precision
- Batch processing optimization

### 4. Keypoint Refinement (+10-20% keypoint score)
- Better pitch detection model
- Temporal smoothing
- Reprojection error minimization

---

## 📚 Technical References

### Validator Scoring Logic
- `validator/evaluation/calculate_score.py` - Final score calculation
- `validator/evaluation/bbox_clip.py` - CLIP-based bbox validation
- `validator/evaluation/keypoint_scoring.py` - Pitch keypoint validation

### Validator Thresholds
```python
MIN_WIDTH = 15              # Minimum bbox width
MIN_HEIGHT = 40             # Minimum bbox height
BBOX_THRESHOLD = 0.2        # Minimum to unlock speed score
MAX_PROCESSING_TIME = 15.0  # Seconds
FRAMES_TO_VALIDATE = 2      # Random frames checked per challenge
```

### CLIP Scoring
```python
# From bbox_clip.py BBoxScore.score property:
# Correct classification:        +1.0
# Wrong person type:             +0.5
# Grass/Crowd/Background:        -1.0
# Wrong object:                  -1.0
```

---

## 💡 Key Insights

1. **Ball detection is critical** - Missing ball = major penalty
2. **Completeness > Precision** - Better to have some false positives than miss objects
3. **Size filtering essential** - Prevents grass/crowd false positives
4. **Speed unlocks at 0.2** - Must hit bbox threshold first
5. **CLIP is the judge** - Your detections validated by CLIP model
6. **Random frames** - Can't game the system, must be consistent

---

## 🎯 Success Metrics

### Minimum Viable (Breaking Even)
- bbox_score: > 0.20
- final_score: > 0.20
- Status: Earning small rewards

### Competitive (Good Returns)
- bbox_score: 0.35-0.55
- final_score: 0.35-0.55
- Status: Decent rewards

### Top Tier (Maximum Returns)
- bbox_score: 0.60-0.85
- final_score: 0.60-0.80
- Status: Requires fine-tuning & optimization

---

## 📞 Support

If issues persist:
1. Run both test scripts and share output
2. Share PM2 logs: `pm2 logs sn44-miner --lines 200 > logs.txt`
3. Check validator connectivity
4. Verify wallet has sufficient stake

---

**Last Updated:** 2025-10-01
**Version:** 1.0 - Critical Fix for Zero Scores 