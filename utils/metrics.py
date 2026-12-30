def iou(boxA, boxB):
    overlapWidth = max(0, min(boxA[2], boxB[2]) - max(boxA[0], boxB[0]))
    overlapHeight = max(0, min(boxA[3], boxB[3]) - max(boxA[1], boxB[1]))
    intersection = overlapWidth * overlapHeight

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - intersection

    return intersection / union if union > 0 else 0.0

def matchDetections(predictions, actuals, threshold=0.5, useClass=True):
    free = list(range(len(actuals)))
    truePositives = 0

    for prediction in sorted(predictions, key=lambda box: -box[4]):
        candidates = [(iou(prediction, actuals[j]), j) for j in free if not useClass or actuals[j][5] == prediction[5]]
        if candidates and max(candidates)[0] >= threshold:
            free.remove(max(candidates)[1])
            truePositives += 1

    return truePositives, len(predictions) - truePositives, len(free)

def precisionRecallF1(truePositives, falsePositives, falseNegatives):
    precision = truePositives / max(truePositives + falsePositives, 1)
    recall = truePositives / max(truePositives + falseNegatives, 1)

    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-9)
