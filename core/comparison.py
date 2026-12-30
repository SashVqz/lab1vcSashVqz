from collections import Counter
import cv2
import numpy as np
from utils.dataLoader import loadLabels
from utils.galaxySky import CHIP_GAP
from utils.metrics import iou, matchDetections, precisionRecallF1

# Every model on the same images, with the threshold chosen on validation
class ModelComparison:
    def __init__(self, dataset, confidences, baseConfidence=0.05):
        self.imagePaths = {'val': dataset.validationImages, 'test': dataset.testImages}
        self.confidences = confidences
        self.baseConfidence = baseConfidence
        self.galaxyNames = dict(dataset.classNames)
        self.images = {path: cv2.imread(path) for paths in self.imagePaths.values() for path in paths}
        self.actuals = {path: loadLabels(path) for path in self.images}
        self.predictions = {}
        self.classNames = {}
        self.confidence = {}

    # The classes of a model that knows no galaxies go after ours, so they never count as a right type
    def shiftBoxes(self, boxes):
        return [(*box[:5], box[5] + len(self.galaxyNames)) for box in boxes]

    def _add(self, name, predictions, classNames, useClass=True):
        self.predictions[name] = predictions
        self.classNames[name] = classNames
        self.confidence[name] = bestConfidence(self.thresholdSweep(name, useClass))

    def addDetector(self, name, detector, knowsGalaxies=True):
        predictions = {path: detector.predict(image, self.baseConfidence) for path, image in self.images.items()}
        classNames = self.galaxyNames
        if not knowsGalaxies:
            predictions = {path: self.shiftBoxes(boxes) for path, boxes in predictions.items()}
            classNames = {**classNames, **{classId + len(classNames): className for classId, className in detector.classNames.items()}}

        self._add(name, predictions, classNames, useClass=knowsGalaxies)

    def addClassifier(self, name, detectorName, classifier):
        predictions = {path: classifiedBoxes(classifier, self.images[path], boxes) for path, boxes in self.predictions[detectorName].items()}
        self._add(name, predictions, self.galaxyNames)

    def boxes(self, name, path, confidence=None):
        confidence = self.confidence[name] if confidence is None else confidence

        return [box for box in self.predictions[name][path] if box[4] >= confidence]

    def _matches(self, name, split, confidence=None, useClass=True):
        return np.array([matchDetections(self.boxes(name, path, confidence), self.actuals[path], useClass=useClass) for path in self.imagePaths[split]])

    def thresholdSweep(self, name, useClass=True):
        rows = []
        for confidence in self.confidences:
            truePositives, falsePositives, falseNegatives = (int(total) for total in self._matches(name, 'val', confidence, useClass).sum(axis=0))
            precision, recall, f1 = precisionRecallF1(truePositives, falsePositives, falseNegatives)
            rows.append({
                'conf': confidence,
                'truePositives': truePositives,
                'falsePositives': falsePositives,
                'falseNegatives': falseNegatives,
                'precision': round(precision, 3),
                'recall': round(recall, 3),
                'f1': round(f1, 3),
            })

        return rows

    # Actual and predicted class of each test galaxy, None when no box covers it
    def galaxyTypes(self, name, confidence=None):
        types = {}
        for path in self.imagePaths['test']:
            boxes = self.boxes(name, path, confidence)
            for j, actual in enumerate(self.actuals[path]):
                matched = [box for box in boxes if iou(box, actual) >= 0.5]
                types[path, j] = (actual[5], max(matched, key=lambda box: box[4])[5] if matched else None)

        return types

    def locatedTypes(self, name, confidence=None):
        return {galaxy: pair for galaxy, pair in self.galaxyTypes(name, confidence).items() if pair[1] is not None}

    def _summaryRow(self, name, confidence=None):
        precision, recall, f1 = precisionRecallF1(*(int(total) for total in self._matches(name, 'test', confidence).sum(axis=0)))
        pairs = self.locatedTypes(name, confidence).values()
        numGalaxies = sum(len(self.actuals[path]) for path in self.imagePaths['test'])
        numRight = sum(actual == predicted for actual, predicted in pairs)

        return {
            'model': name,
            'conf': self.confidence[name] if confidence is None else confidence,
            'precision': round(precision, 3),
            'recall': round(recall, 3),
            'f1': round(f1, 3),
            'located': len(pairs),
            'missed': numGalaxies - len(pairs),
            'locatedShare': round(len(pairs) / numGalaxies, 3),
            'wrongType': len(pairs) - numRight,
            'typeAccuracy': round(numRight / max(len(pairs), 1), 3),
        }

    def summary(self, names=None, confidence=None):
        return [self._summaryRow(name, confidence) for name in names or self.predictions]

    # Galaxies that the second model corrects and the ones that it spoils
    def typeChanges(self, before, after, confidence=None):
        first, second = self.galaxyTypes(before, confidence), self.galaxyTypes(after, confidence)
        right = {galaxy: (first[galaxy][0] == first[galaxy][1], second[galaxy][0] == second[galaxy][1]) for galaxy in first}

        return [galaxy for galaxy in right if right[galaxy] == (False, True)], [galaxy for galaxy in right if right[galaxy] == (True, False)]

    def f1Interval(self, before, after, numSamples=5000, randomSeed=0):
        rng = np.random.default_rng(randomSeed)
        first, second = self._matches(before, 'test'), self._matches(after, 'test')
        gains = []
        for _ in range(numSamples):
            chosen = rng.integers(0, len(first), len(first))
            gains.append(precisionRecallF1(*second[chosen].sum(axis=0))[2] - precisionRecallF1(*first[chosen].sum(axis=0))[2])
        low, high = np.percentile(gains, [2.5, 97.5])

        return {'before': before, 'after': after, 'low': round(float(low), 4), 'high': round(float(high), 4)}

    def typeErrors(self, name):
        rows = []
        for (path, j), (actual, predicted) in self.locatedTypes(name).items():
            x1, y1, x2, y2 = self.actuals[path][j][:4]
            rows.append({
                'path': path,
                'galaxy': j,
                'actual': actual,
                'predicted': predicted,
                'cut': _isCut((x1, y1, x2, y2), self.images[path].shape),
                'size': round(max(x2 - x1, y2 - y1)),
            })

        return [row for row in rows if row['actual'] != row['predicted']], [row for row in rows if row['actual'] == row['predicted']]

def bestConfidence(rows):
    return max(rows, key=lambda row: row['f1'])['conf']

def classifiedBoxes(classifier, image, boxes):
    return [(*box[:5], classId) for box, classId in zip(boxes, classifier.classify(image, boxes))]

def _isCut(corners, shape, margin=2):
    x1, y1, x2, y2 = corners
    height, width = shape[:2]
    touchesBorder = x1 <= margin or y1 <= margin or x2 >= width - margin or y2 >= height - margin

    return bool(touchesBorder or (x1 <= CHIP_GAP[1] + margin and x2 >= CHIP_GAP[0] - margin))

def cutSummary(wrong, right):
    return [{
        'type': name,
        'galaxies': len(rows),
        'cut': sum(row['cut'] for row in rows),
        'cutPct': round(100 * sum(row['cut'] for row in rows) / max(len(rows), 1), 1),
        'medianSize': float(np.median([row['size'] for row in rows])) if rows else None,
    } for name, rows in (('wrong', wrong), ('right', right))]

def commonConfusions(wrong):
    return [pair for pair, _ in Counter((row['actual'], row['predicted']) for row in wrong).most_common()]
