import time
import numpy as np
from ultralytics import YOLO
from utils.environment import MODELS_DIR, RUNS_DIR

COCO_WEIGHTS = MODELS_DIR / 'yolov8n.pt'

def extractBoxes(result):
    boxes = []
    for corners, confidence, classId in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
        boxes.append((*corners, confidence, int(classId)))

    return boxes

def countParameters(model):
    return sum(parameter.numel() for parameter in model.model.parameters())

class GalaxyDetector:
    def __init__(self, weights=COCO_WEIGHTS, imageSize=640, device='cpu'):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.weights = str(weights)
        self.imageSize = imageSize
        self.device = device
        self.model = YOLO(self.weights)

    def infer(self, image, confidence=0.25, iou=None, classes=None):
        options = {} if iou is None else {'iou': iou}

        return self.model(image, conf=confidence, imgsz=self.imageSize, device=self.device, agnostic_nms=True, classes=classes, verbose=False, **options)[0]

    def predict(self, image, confidence=0.25, iou=None):
        return extractBoxes(self.infer(image, confidence, iou))

    def countBoxes(self, image, confidence=0.25, iou=None, classes=None):
        return len(self.infer(image, confidence, iou, classes).boxes)

    def validate(self, dataYaml, runName, split='val'):
        return self.model.val(data=dataYaml, split=split, imgsz=self.imageSize, device=self.device, workers=0, verbose=False, plots=False, project=str(RUNS_DIR), name=runName, exist_ok=True)

    def measureLatency(self, frames, confidence=0.25, warmup=2):
        times = []
        for frame in frames:
            start = time.perf_counter()
            self.infer(frame, confidence)
            times.append((time.perf_counter() - start) * 1000)

        return float(np.median(times[warmup:]))

    @property
    def classNames(self):
        return self.model.names
