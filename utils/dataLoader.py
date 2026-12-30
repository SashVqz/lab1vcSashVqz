import json
from dataclasses import dataclass
from pathlib import Path
import cv2
import yaml
from utils.galaxySky import generateSky

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

@dataclass
class GalaxyDataset:
    dataYaml: str
    videoPath: str
    classNames: dict
    trainImages: list
    validationImages: list
    testImages: list
    truth: dict = None

def loadGalaxyDataset(dataYaml, videoPath, truthPath=None):
    root = Path(dataYaml).parent
    classNames = yaml.safe_load(Path(dataYaml).read_text(encoding='utf-8'))['names']
    truth = json.loads(Path(truthPath).read_text(encoding='utf-8')) if truthPath else None

    return GalaxyDataset(
        dataYaml=str(dataYaml),
        videoPath=str(videoPath),
        classNames=classNames,
        trainImages=[str(path) for path in sorted((root / 'images' / 'train').glob('*.jpg'))],
        validationImages=[str(path) for path in sorted((root / 'images' / 'val').glob('*.jpg'))],
        testImages=[str(path) for path in sorted((root / 'images' / 'test').glob('*.jpg'))],
        truth=truth,
    )

def prepareGalaxyData(dataDir=DATA_DIR / 'sky'):
    return loadGalaxyDataset(*generateSky(dataDir))

def labelPath(imagePath):
    imagePath = Path(imagePath)

    return imagePath.parents[2] / 'labels' / imagePath.parent.name / f'{imagePath.stem}.txt'

def yoloToXyxy(line, width, height):
    classId, cx, cy, w, h = line.split()
    cx, w = float(cx) * width, float(w) * width
    cy, h = float(cy) * height, float(h) * height

    return int(classId), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

def loadLabels(imagePath):
    height, width = cv2.imread(str(imagePath)).shape[:2]
    boxes = []

    for line in labelPath(imagePath).read_text(encoding='utf-8').splitlines():
        classId, x1, y1, x2, y2 = yoloToXyxy(line, width, height)
        boxes.append((x1, y1, x2, y2, 1.0, classId))

    return boxes
