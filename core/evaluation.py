import cv2
import numpy as np
from utils.dataLoader import loadLabels
from utils.metrics import matchDetections

def confidenceSweep(detector, controlFrame, frames, confidences):
    rows = []
    for confidence in confidences:
        controlBoxes = detector.countBoxes(controlFrame, confidence)
        boxesPerFrame = np.mean([detector.countBoxes(frame, confidence) for frame in frames])

        rows.append({'conf': confidence, 'controlBoxes': controlBoxes, 'boxesPerFrame': round(float(boxesPerFrame), 2)})

    return rows

def classFilterTable(detector, frames, confidences, classIds=None):
    classIds = detector.classNames if classIds is None else classIds
    rows = []
    for confidence in confidences:
        row = {'conf': confidence}
        for name, classes in [('noFilter', None), *((detector.classNames[classId], [classId]) for classId in classIds)]:
            row[name] = round(float(np.mean([detector.countBoxes(frame, confidence, classes=classes) for frame in frames])), 2)
        rows.append(row)

    return rows

def readMap(validation):
    return float(validation.box.map50), float(validation.box.map)

def classAgnosticRecall(detector, imagePaths, confidence=0.25):
    truePositives = total = 0
    for path in imagePaths:
        actuals = loadLabels(path)
        matched, _, _ = matchDetections(detector.predict(cv2.imread(path), confidence), actuals, useClass=False)
        truePositives += matched
        total += len(actuals)

    return truePositives / total

def evaluateDetector(detector, dataset, modelName, runName, split='val'):
    imagePaths = dataset.testImages if split == 'test' else dataset.validationImages
    validation = detector.validate(dataset.dataYaml, runName, split)
    map50, map5095 = readMap(validation)
    row = {
        'model': modelName,
        'mAP50': round(map50, 3),
        'mAP5095': round(map5095, 3),
        'classAgnosticRecall': round(classAgnosticRecall(detector, imagePaths), 3),
    }

    return row, validation

def apPerClass(validation, classNames):
    box = validation.box

    return [{'className': classNames[int(classId)], 'AP50': round(float(ap50), 3), 'AP5095': round(float(ap), 3)} for classId, ap50, ap in zip(box.ap_class_index, box.ap50, box.ap)]
