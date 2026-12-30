import time
from pathlib import Path
import numpy as np
import pandas as pd
from ultralytics import YOLO
from utils.environment import MODELS_DIR, RUNS_DIR
from utils.galaxyCatalog import CLASS_NAMES
from utils.galaxyPatches import cutGalaxy

IMAGENET_WEIGHTS = MODELS_DIR / 'yolov8n-cls.pt'

class GalaxyClassifier:
    def __init__(self, weights, imageSize=128, device='cpu'):
        self.imageSize = imageSize
        self.device = device
        self.model = YOLO(str(weights))
        self.order = [CLASS_NAMES.index(self.model.names[i]) for i in range(len(CLASS_NAMES))]

    def classify(self, image, boxes):
        patches = [cutGalaxy(image, box) for box in boxes]
        if not patches:
            return []
        results = self.model(patches, imgsz=self.imageSize, device=self.device, verbose=False)

        return [self.order[result.probs.top1] for result in results]

def trainClassifier(patchesDir, epochs=12, imageSize=128, device='cpu', randomSeed=0, runName='classifier'):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(IMAGENET_WEIGHTS))
    start = time.perf_counter()
    model.train(
        data=str(patchesDir),
        epochs=epochs,
        imgsz=imageSize,
        batch=32,
        seed=randomSeed,
        device=device,
        workers=0,
        degrees=180,
        flipud=0.5,
        scale=0.2,
        erasing=0,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
        project=str(RUNS_DIR),
        name=runName,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    history = pd.read_csv(Path(model.trainer.save_dir) / 'results.csv').rename(columns=str.strip)

    return str(model.trainer.best), history, (time.perf_counter() - start) / 60

def confusionMatrix(actualIds, predictedIds, classNames):
    matrix = np.zeros((len(classNames), len(classNames)), int)
    for actual, predicted in zip(actualIds, predictedIds):
        matrix[actual, predicted] += 1

    return [{'actual': classNames[i], **{classNames[j]: int(matrix[i, j]) for j in range(len(classNames))}} for i in range(len(classNames))]
