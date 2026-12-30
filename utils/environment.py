import importlib.metadata
import platform
import random
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import ultralytics

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
RUNS_DIR = PROJECT_DIR / "runs"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
REPORT_DIR = PROJECT_DIR / "summary"

def isColab():
    return 'google.colab' in sys.modules

def setSeed(randomSeed=0):
    random.seed(randomSeed)
    np.random.seed(randomSeed)
    torch.manual_seed(randomSeed)

def selectDevice():
    return 0 if torch.cuda.is_available() else 'cpu'

def environmentInfo():
    return {
        'platform': 'Google Colab' if isColab() else platform.system(),
        'python': platform.python_version(),
        'opencv': cv2.__version__,
        'torch': torch.__version__,
        'ultralytics': ultralytics.__version__,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }

def saveRequirements(path=OUTPUTS_DIR / 'requirements.txt'):
    packages = {f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions() if dist.metadata['Name']}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('\n'.join(sorted(packages, key=str.lower)) + '\n', encoding='utf-8')

    return path
