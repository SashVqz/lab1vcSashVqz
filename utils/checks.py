from core.counting import crossesLine
from core.detector import extractBoxes
from utils.dataLoader import yoloToXyxy
from utils.metrics import iou
from utils.videoReader import measureReading

def checkReading(videoPath):
    shapes = []
    numFrames, _ = measureReading(videoPath)
    measureReading(videoPath, process=lambda frame: shapes.append(frame.shape), maxFrames=5)
    assert numFrames == 300, f'TODO 1: expected 300 frames, got {numFrames}'
    assert len(shapes) == 5, 'TODO 1: process(frame) is not called on every iteration'
    print('TODO 1 ok')

def checkBoxes(result):
    boxes = extractBoxes(result)
    assert len(boxes) == len(result.boxes), f'TODO 2: {len(result.boxes)} detections but {len(boxes)} boxes'
    assert all(len(box) == 6 and isinstance(box[4], float) and isinstance(box[5], int) for box in boxes), 'TODO 2: each box must be (x1, y1, x2, y2, float, int)'
    print('TODO 2 ok')

def checkSweep(sweep):
    assert sweep['controlBoxes'].dtype != object and sweep['boxesPerFrame'].notna().all(), 'TODO 3: both columns must be numbers'
    assert sweep['controlBoxes'].is_monotonic_decreasing, 'TODO 3: a higher confidence cannot give more boxes'
    print('TODO 3 ok')

def checkLabels():
    assert yoloToXyxy('2 0.5 0.5 0.25 0.5', 640, 360) == (2, 240.0, 90.0, 400.0, 270.0), 'TODO 4: expected (2, 240, 90, 400, 270)'
    print('TODO 4 ok')

def checkIou():
    assert abs(iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-9, 'TODO 5: equal boxes have IoU 1'
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0, 'TODO 5: separate boxes have IoU 0'
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9, 'TODO 5: expected IoU 1/3'
    print('TODO 5 ok')

def checkTraining(tuner):
    assert getattr(tuner.model, 'trainer', None) is not None, 'TODO 6: model.train(...) was not called'
    print('TODO 6 ok')

def checkMap(row):
    assert isinstance(row['mAP50'], float) and isinstance(row['mAP5095'], float), 'TODO 7: both values must be floats'
    assert row['mAP50'] >= row['mAP5095'], 'TODO 7: mAP50 cannot be lower than mAP50-95'
    print('TODO 7 ok')

def checkCrossing():
    assert crossesLine(470, 482, 480) is True, 'TODO 8: from 470 to 482 crosses 480'
    assert crossesLine(482, 490, 480) is False, 'TODO 8: it was already to the right'
    assert crossesLine(460, 470, 480) is False, 'TODO 8: it has not arrived yet'
    assert crossesLine(490, 470, 480) is False, 'TODO 8: right to left does not count'
    print('TODO 8 ok')

def checkCounter(counter):
    assert counter.total(counter.lines[0]) > 0, 'TODO 9: no galaxy was counted'
    for line in counter.lines:
        trackIds = [event['trackId'] for event in counter.events if event['line'] == line]
        assert len(trackIds) == len(set(trackIds)), f'TODO 9: a track was counted twice in line {line}'
    print('TODO 9 ok')

def checkStrides(experiment):
    assert set(experiment['stride']) == {1, 3, 6} and experiment['system'].notna().all(), 'TODO 10: missing counts for strides 3 and 6'
    print('TODO 10 ok')
