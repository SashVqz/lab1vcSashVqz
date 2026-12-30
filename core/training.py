import time
from pathlib import Path
import pandas as pd
from ultralytics import YOLO
from core.detector import COCO_WEIGHTS
from utils.environment import RUNS_DIR

class FineTuner:
    def __init__(self, weights=COCO_WEIGHTS, epochs=15, imageSize=640, device='cpu', randomSeed=0, runName='galaxies'):
        self.epochs = epochs
        self.imageSize = imageSize
        self.device = device
        self.randomSeed = randomSeed
        self.runName = runName
        self.model = YOLO(str(weights))

        self.runDir = None
        self.bestWeights = None
        self.minutes = None

    def _train(self, dataYaml):
        self.model.train(
            data=dataYaml,
            epochs=self.epochs,
            imgsz=self.imageSize,
            seed=self.randomSeed,
            device=self.device,
            workers=0,
            project=str(RUNS_DIR),
            name=self.runName,
            exist_ok=True,
            plots=False,
            verbose=False,
        )

    def fit(self, dataYaml):
        start = time.perf_counter()
        self._train(dataYaml)
        self.minutes = (time.perf_counter() - start) / 60
        self.runDir = Path(self.model.trainer.save_dir)
        self.bestWeights = str(self.model.trainer.best)

        return self

    @property
    def history(self):
        history = pd.read_csv(self.runDir / 'results.csv')

        return history.rename(columns=str.strip)
