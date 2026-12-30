import time
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml
from core.detector import GalaxyDetector
from utils.videoReader import iterateFrames

def isClipped(corners, hiddenZones, margin=4):
    return any(abs(corners[2] - start) < margin or abs(corners[0] - end) < margin for start, end in hiddenZones)

class GalaxyTracker:
    def __init__(self, weights, confidence, device='cpu', tracker='bytetrack.yaml', hiddenZones=(), classifier=None):
        self.detector = GalaxyDetector(weights, device=device)
        self.confidence = confidence
        self.settings = IterableSimpleNamespace(**YAML.load(check_yaml(tracker)))
        self.hiddenZones = hiddenZones
        self.classifier = classifier
        self.numDetections = 0

    def _wholeBoxes(self, boxes):
        kept = [box for box in boxes if not isClipped(box, self.hiddenZones)]

        return np.array(kept, dtype=np.float32).reshape(-1, 6)

    def track(self, videoPath, stride=1):
        byteTracker = BYTETracker(self.settings)
        self.numDetections = 0

        for frameIndex, frame in iterateFrames(videoPath, stride):
            detections = self.detector.predict(frame, self.confidence)
            self.numDetections += len(detections)
            boxes = self._wholeBoxes(detections)
            rows = byteTracker.update(Boxes(boxes, frame.shape[:2]), frame)
            tracks = [(int(row[4]), int(row[6]), *(float(value) for value in row[:4])) for row in rows]

            if self.classifier and tracks:
                classIds = self.classifier.classify(frame, [track[2:] for track in tracks])
                tracks = [(track[0], classId, *track[2:]) for track, classId in zip(tracks, classIds)]

            yield frameIndex, frame, tracks

def measurePipeline(tracker, videoPath, maxFrames=300, warmup=5):
    times = []
    start = time.perf_counter()
    for frameIndex, _, _ in tracker.track(videoPath):
        now = time.perf_counter()
        times.append((now - start) * 1000)
        start = now
        if frameIndex == maxFrames - 1:
            break

    return round(float(np.median(times[warmup:])), 1)
