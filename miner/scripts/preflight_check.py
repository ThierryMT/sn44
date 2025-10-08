#!/usr/bin/env python3
"""
Pre-flight Check Script
Verifies all requirements are met before deploying the miner
"""
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

def check_models():
    """Check if all required models are downloaded."""
    print("\n[1/5] Checking Models...")
    data_dir = Path(__file__).parent.parent / "data"
    
    required_models = [
        "football-player-detection.pt",
        "football-ball-detection.pt",
        "football-pitch-detection.pt"
    ]
    
    all_present = True
    for model in required_models:
        model_path = data_dir / model
        if model_path.exists():
            size_mb = model_path.stat().st_size / (1024 * 1024)
            print(f"  ✓ {model} ({size_mb:.1f} MB)")
        else:
            print(f"  ✗ {model} - MISSING")
            all_present = False
    
    if not all_present:
        print("\n  ⚠️  Models are missing! Run this to download:")
        print("     cd /root/score-vision/miner")
        print("     python scripts/download_models.py")
        return False
    
    print("  ✓ All models present")
    return True


def check_dependencies():
    """Check if required Python packages are installed."""
    print("\n[2/5] Checking Dependencies...")
    
    required = [
        "supervision",
        "ultralytics",
        "numpy",
        "opencv-python",
        "fastapi",
        "uvicorn"
    ]
    
    # Map package names to their import names
    import_names = {
        "opencv-python": "cv2"
    }
    
    missing = []
    for package in required:
        try:
            import_name = import_names.get(package, package.replace("-", "_"))
            __import__(import_name)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - MISSING")
            missing.append(package)
    
    if missing:
        print("\n  ⚠️  Missing packages! Run this to install:")
        print("     cd /root/score-vision")
        print("     source .venv/bin/activate")
        print("     uv pip install -e '.[miner]'")
        return False
    
    print("  ✓ All dependencies installed")
    return True


def check_env_config():
    """Check if environment variables are configured."""
    print("\n[3/5] Checking Environment Configuration...")
    
    miner_dir = Path(__file__).parent.parent
    env_file = miner_dir / ".env"
    
    if not env_file.exists():
        print(f"  ✗ .env file not found at {env_file}")
        print("\n  ⚠️  Create .env file:")
        print("     cp miner/.env.example miner/.env")
        print("     # Edit .env with your wallet details")
        return False
    
    print(f"  ✓ .env file exists")
    
    # Check key variables
    from dotenv import load_dotenv
    load_dotenv(env_file)
    
    required_vars = ["WALLET_NAME", "HOTKEY_NAME", "NETUID"]
    missing_vars = []
    
    for var in required_vars:
        value = os.getenv(var)
        if value:
            print(f"  ✓ {var} = {value}")
        else:
            print(f"  ✗ {var} - NOT SET")
            missing_vars.append(var)
    
    if missing_vars:
        print(f"\n  ⚠️  Missing variables in .env: {', '.join(missing_vars)}")
        return False
    
    print("  ✓ Environment configured")
    return True


def check_device():
    """Check available compute devices."""
    print("\n[4/5] Checking Compute Device...")
    
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"  ✓ CUDA available: {device_name}")
            print(f"    GPU Memory: {memory_gb:.1f} GB")
            
            if memory_gb < 4:
                print(f"  ⚠️  WARNING: Low GPU memory ({memory_gb:.1f} GB)")
                print("     Consider using smaller image size (imgsz=640)")
            
            return True
        elif torch.backends.mps.is_available():
            print("  ✓ MPS (Apple Silicon) available")
            return True
        else:
            print("  ⚠️  No GPU detected - will use CPU")
            print("     Processing will be slower on CPU")
            print("     Consider using a GPU instance for better performance")
            return True
    except Exception as e:
        print(f"  ✗ Error checking device: {e}")
        return False


def check_code_changes():
    """Verify the code changes are applied."""
    print("\n[5/5] Checking Code Changes...")
    
    soccer_file = Path(__file__).parent.parent / "endpoints" / "soccer.py"
    
    if not soccer_file.exists():
        print(f"  ✗ soccer.py not found at {soccer_file}")
        return False
    
    content = soccer_file.read_text()
    
    checks = [
        ("Ball model loading", 'ball_model = model_manager.get_model("ball")'),
        ("Player confidence threshold", "conf=0.15"),
        ("Ball confidence threshold", "conf=0.10"),
        ("Size filtering", "MIN_WIDTH = 15"),
        ("Detection merging", "sv.Detections.merge"),
    ]
    
    all_present = True
    for check_name, check_pattern in checks:
        if check_pattern in content:
            print(f"  ✓ {check_name}")
        else:
            print(f"  ✗ {check_name} - MISSING")
            all_present = False
    
    if not all_present:
        print("\n  ⚠️  Code changes not applied correctly!")
        print("     Please review the QUICK_FIX_GUIDE.md")
        return False
    
    print("  ✓ All code changes applied")
    return True


def main():
    print("=" * 60)
    print("PRE-FLIGHT CHECK - Score Vision Miner")
    print("=" * 60)
    
    checks = [
        check_models,
        check_dependencies,
        check_env_config,
        check_device,
        check_code_changes
    ]
    
    results = []
    for check in checks:
        try:
            result = check()
            results.append(result)
        except Exception as e:
            print(f"\n  ✗ Check failed with error: {e}")
            results.append(False)
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    if all(results):
        print("✅ ALL CHECKS PASSED!")
        print("\nYour miner is ready to deploy.")
        print("\nNext steps:")
        print("  1. Test locally: python scripts/quick_test.py")
        print("  2. Restart miner: pm2 restart sn44-miner")
        print("  3. Monitor logs: pm2 logs sn44-miner")
        return 0
    else:
        failed_count = sum(1 for r in results if not r)
        print(f"❌ {failed_count}/{len(results)} CHECKS FAILED")
        print("\nPlease fix the issues above before deploying.")
        print("\nSee QUICK_FIX_GUIDE.md for detailed instructions.")
        return 1


if __name__ == "__main__":
    sys.exit(main()) 