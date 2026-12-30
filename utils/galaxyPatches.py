import cv2
import numpy as np
from utils.galaxyCatalog import CLASS_NAMES, loadCrops
from utils.galaxySky import MARGIN, WIDTH, SkyField

def cutGalaxy(image, corners, padding=0.15):
    x1, y1, x2, y2 = corners[:4]
    half = int(max(x2 - x1, y2 - y1) * (1 + 2 * padding) / 2) + 1
    padded = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT)
    centerX, centerY = int((x1 + x2) / 2) + half, int((y1 + y2) / 2) + half

    return padded[centerY - half:centerY + half, centerX - half:centerX + half]

def _jitter(corners, rng, share=0.04):
    x1, y1, x2, y2 = corners
    scale = np.array([x2 - x1, y2 - y1, x2 - x1, y2 - y1])

    return np.array(corners) + rng.normal(0, share, 4) * scale

def _writePatches(root, split, crops, numImages, randomSeed, rng=None):
    for i in range(numImages):
        field = SkyField(crops, WIDTH + 2 * MARGIN, randomSeed=randomSeed + i)
        image = field.render(MARGIN)
        for j, (classId, *corners) in enumerate(field.visibleBoxes(MARGIN)):
            folder = root / split / CLASS_NAMES[classId]
            folder.mkdir(parents=True, exist_ok=True)
            patch = cutGalaxy(image, corners if rng is None else _jitter(corners, rng))
            cv2.imwrite(str(folder / f'sky{i:04d}galaxy{j}.png'), patch)

def generatePatches(root, numTrain=800, numValidation=60, randomSeed=0):
    if not (root / 'val').exists():
        crops = loadCrops()
        _writePatches(root, 'train', crops['train'], numTrain, randomSeed + 20000, np.random.default_rng(randomSeed))
        _writePatches(root, 'val', crops['val'], numValidation, randomSeed + 60000)

    return root
