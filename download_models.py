#!/usr/bin/env python3
"""
download_models.py - Cross-platform model downloader for chatllm
Fixed: removed deprecated resume_download parameter
"""

import os
import sys
import time
import argparse
import shutil
from pathlib import Path
from typing import Optional

def setup_imports():
    """Install huggingface-hub if needed"""
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download
    except ImportError:
        print("📦 Installing huggingface-hub...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface-hub", "-q"])
        from huggingface_hub import snapshot_download
        return snapshot_download

def clear_incomplete_download(model_dir: Path):
    """Remove incomplete/corrupted downloads"""
    if model_dir.exists():
        print(f"🔄 Clearing incomplete download in {model_dir.name}...")
        try:
            # Remove only large model files that might be corrupted
            for file in model_dir.glob("*"):
                if file.is_file():
                    file_size = file.stat().st_size
                    # If it's a model file and suspiciously small
                    if any(ext in file.name for ext in ['.safetensors', '.bin', '.pth']):
                        if file_size < 100_000_000:  # Less than 100MB for model file
                            print(f"   Removing suspicious file: {file.name} ({file_size/1e6:.1f}MB)")
                            file.unlink()
        except Exception as e:
            print(f"   Warning: {e}")

def download_model(
    repo_id: str,
    local_dir: Path,
    description: str = "model",
    ignore_patterns: Optional[list] = None,
    max_retries: int = 3
):
    """Download a model with progress tracking and retries"""
    print(f"\n🚀 Downloading {description}...")
    print(f"   Repository: {repo_id}")
    print(f"   Destination: {local_dir.absolute()}")
    
    snapshot_download = setup_imports()
    
    # Clear incomplete downloads first
    clear_incomplete_download(local_dir)
    
    for attempt in range(max_retries):
        try:
            start_time = time.time()
            
            # FIXED: removed deprecated resume_download parameter
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(local_dir),
                local_files_only=False,
                ignore_patterns=ignore_patterns or [],
            )
            
            download_time = time.time() - start_time
            print(f"✅ {description} downloaded in {download_time:.1f} seconds")
            return True
            
        except Exception as e:
            print(f"❌ Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                print(f"   Retrying in 2 seconds...")
                time.sleep(2)
                # Clear and retry
                if local_dir.exists():
                    shutil.rmtree(local_dir)
                local_dir.mkdir(parents=True, exist_ok=True)
            else:
                print(f"❌ Failed to download {description} after {max_retries} attempts")
                return False
    
    return False

def verify_model_files(model_dir: Path, required_files: list):
    """Verify model files with size checks"""
    if not model_dir.exists():
        return False, "Directory not found"
    
    files = [f for f in model_dir.iterdir() if f.is_file()]
    
    # Check for required files
    missing = []
    for req in required_files:
        req_path = model_dir / req
        if not req_path.exists():
            missing.append(req)
        else:
            # Check file size
            size = req_path.stat().st_size
            if 'model.safetensors' in req and size < 4_000_000_000:  # Less than 4GB
                return False, f"model.safetensors too small ({size/1e9:.1f}GB)"
            elif 'pytorch_model.bin' in req and size < 80_000_000:  # Less than 80MB
                return False, f"pytorch_model.bin too small ({size/1e6:.1f}MB)"
    
    if missing:
        return False, f"Missing files: {missing}"
    
    return True, f"OK ({len(files)} files)"

def verify_models(models_base: Path):
    """Verify downloaded models with size validation"""
    print("\n🔍 Verifying downloaded models...")
    
    models_to_check = {
        "phi-2": {
            "required": ["config.json", "model.safetensors", "tokenizer.json"],
            "min_size_gb": 4.5  # Phi-2 should be ~5GB
        },
        "tinyllama": {
            "required": ["config.json", "model.safetensors", "tokenizer.json"],
            "min_size_gb": 1.8  # TinyLlama should be ~2GB
        },
        "minilm": {
            "required": ["config.json", "pytorch_model.bin", "tokenizer_config.json"],
            "min_size_gb": 0.08  # MiniLM should be ~90MB
        }
    }
    
    all_ok = True
    for model_name, info in models_to_check.items():
        model_dir = models_base / model_name
        if not model_dir.exists():
            print(f"❌ {model_name}: Directory not found")
            all_ok = False
            continue
        
        is_ok, message = verify_model_files(model_dir, info["required"])
        
        if is_ok:
            # Check total size
            total_size = sum(f.stat().st_size for f in model_dir.iterdir() if f.is_file())
            size_gb = total_size / (1024**3)
            
            print(f"\n{model_name.upper()}:")
            print(f"  ✅ Verified: {message}")
            print(f"  📊 Size: {size_gb:.2f} GB")
            
            if "min_size_gb" in info and size_gb < info["min_size_gb"]:
                print(f"  ⚠️  Warning: Model seems smaller than expected")
        else:
            print(f"\n{model_name.upper()}:")
            print(f"  ❌ Failed: {message}")
            all_ok = False
    
    return all_ok

def download_phi2(models_dir: Path):
    """Download Phi-2 with special handling"""
    return download_model(
        repo_id="microsoft/phi-2",
        local_dir=models_dir / "phi-2",
        description="Phi-2 (2.7B)",
        ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
        max_retries=2
    )

def download_tinyllama(models_dir: Path):
    """Download TinyLlama (smaller alternative)"""
    return download_model(
        repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        local_dir=models_dir / "tinyllama",
        description="TinyLlama (1.1B)",
        max_retries=2
    )

def download_minilm(models_dir: Path):
    """Download MiniLM embedding model"""
    return download_model(
        repo_id="sentence-transformers/all-MiniLM-L6-v2",
        local_dir=models_dir / "minilm",
        description="MiniLM embedding model",
        max_retries=2
    )

def download_all_models(models_dir: Path, use_mirror: bool = False, use_small: bool = False):
    """Download all required models"""
    
    # Create directories
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Set mirror if requested
    if use_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("🌐 Using HuggingFace mirror: hf-mirror.com")
    
    print(f"📁 Models directory: {models_dir.absolute()}")
    
    # Download models
    success = True
    
    if use_small:
        print("\n📦 Using smaller model (TinyLlama)")
        success &= download_tinyllama(models_dir)
    else:
        print("\n📦 Using Phi-2 model")
        success &= download_phi2(models_dir)
    
    success &= download_minilm(models_dir)
    
    return success

def main():
    parser = argparse.ArgumentParser(
        description="Download models for chatllm - Cross-platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python download_models.py                    # Download Phi-2 + MiniLM
  python download_models.py --small            # Download TinyLlama instead
  python download_models.py --mirror           # Use mirror for faster download
  python download_models.py --verify-only      # Only verify existing models
        """
    )
    
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("chatllm") / "models",
        help="Models directory (default: chatllm/models)"
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Use HuggingFace mirror (hf-mirror.com) for faster download"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing models, don't download"
    )
    parser.add_argument(
        "--small",
        action="store_true",
        help="Download smaller model (TinyLlama) instead of Phi-2"
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("📥 CHATLLM MODEL DOWNLOADER")
    print("="*60)
    print(f"Python: {sys.version}")
    print(f"Platform: {sys.platform}")
    print(f"Current dir: {Path.cwd()}")
    print("="*60)
    
    if args.verify_only:
        print("\n🔍 Verifying existing models...")
        all_ok = verify_models(args.dir)
        sys.exit(0 if all_ok else 1)
    
    # Check disk space
    try:
        import shutil
        total, used, free = shutil.disk_usage(args.dir)
        free_gb = free / (1024**3)
        print(f"\n💾 Disk space: {free_gb:.1f} GB free")
        
        if args.small:
            needed_gb = 3.0  # TinyLlama + MiniLM
        else:
            needed_gb = 6.0  # Phi-2 + MiniLM
            
        if free_gb < needed_gb:
            print(f"❌ Need at least {needed_gb:.1f} GB free space")
            sys.exit(1)
    except:
        pass  # Skip disk check if not available
    
    # Download models
    success = download_all_models(args.dir, args.mirror, args.small)
    
    if success:
        all_ok = verify_models(args.dir)
        if all_ok:
            print("\n" + "="*60)
            print("🎉 ALL MODELS DOWNLOADED SUCCESSFULLY!")
            print("="*60)
        else:
            print("\n⚠️  Some files may be missing or corrupted")
            print("   Try: python download_models.py --small --mirror")
        
        print(f"\n📁 Models location: {args.dir.absolute()}")
        print("\n🚀 To start chatllm:")
        print("   python -m chatllm")
        print("\n🌐 Open in browser: http://localhost:8080")
    else:
        print("\n❌ Download failed!")
        print("\n💡 Troubleshooting:")
        print("   1. Check internet connection")
        print(f"   2. Ensure enough disk space (>{'3' if args.small else '6'}GB)")
        print("   3. Try: python download_models.py --small --mirror")
        print("   4. Try deleting chatllm/models/ and running again")
        sys.exit(1)

if __name__ == "__main__":
    main()