import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
HF_CACHE_DIR = ARTIFACTS_DIR / "huggingface"
TIKTOKEN_CACHE_DIR = ARTIFACTS_DIR / "tiktoken"

HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
TIKTOKEN_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(TIKTOKEN_CACHE_DIR))
