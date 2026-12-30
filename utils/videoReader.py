import time
import cv2

def videoProperties(videoPath):
    capture = cv2.VideoCapture(str(videoPath))
    if not capture.isOpened():
        raise OSError(f"Cannot open video '{videoPath}'")

    fps = capture.get(cv2.CAP_PROP_FPS)
    properties = {
        'width': int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': fps,
        'numFrames': int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        'budgetMs': 1000 / fps,
    }
    capture.release()

    return properties

def readFrame(videoPath, frameIndex):
    capture = cv2.VideoCapture(str(videoPath))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frameIndex)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise OSError(f"Cannot read frame {frameIndex} of '{videoPath}'")

    return frame

def iterateFrames(videoPath, stride=1):
    capture = cv2.VideoCapture(str(videoPath))
    frameIndex = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frameIndex % stride == 0:
            yield frameIndex, frame
        frameIndex += 1

    capture.release()

def sampleFrames(videoPath, every=30):
    return [frame for _, frame in iterateFrames(videoPath, every)]

def measureReading(videoPath, process=None, maxFrames=300):
    capture = cv2.VideoCapture(str(videoPath))
    numFrames = 0
    start = time.perf_counter()

    while numFrames < maxFrames:
        ok, frame = capture.read()
        if not ok:
            break
        if process is not None:
            process(frame)
        numFrames += 1

    msPerFrame = (time.perf_counter() - start) * 1000 / max(numFrames, 1)
    capture.release()

    return numFrames, msPerFrame

def preprocessFrame(frame):
    return cv2.cvtColor(cv2.resize(frame, (640, 640)), cv2.COLOR_BGR2RGB)

def applyHeavyFilter(frame):
    return cv2.GaussianBlur(preprocessFrame(frame), (0, 0), 6)

def readingBenchmark(videoPath, budgetMs):
    stages = {'read': None, 'read + preprocess': preprocessFrame, 'read + preprocess + heavy filter': applyHeavyFilter}
    rows = []

    for stage, process in stages.items():
        numFrames, msPerFrame = measureReading(videoPath, process)
        rows.append({
            'stage': stage,
            'frames': numFrames,
            'msPerFrame': round(msPerFrame, 2),
            'fps': round(1000 / msPerFrame, 1),
            'budgetPct': round(100 * msPerFrame / budgetMs, 1),
        })

    return rows
