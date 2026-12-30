from collections import Counter, defaultdict
import cv2
from utils.plotting import drawTracks
from utils.videoReader import videoProperties

def crossesLine(previousX, currentX, lineX):
    return previousX < lineX <= currentX

class LineCounter:
    def __init__(self, lines, classNames):
        self.lines = lines
        self.classNames = classNames
        self.previousX = {}
        self.classVotes = defaultdict(Counter)
        self.countedIds = {line: set() for line in lines}
        self.counts = {line: Counter() for line in lines}
        self.events = []
        self.history = defaultdict(dict)

    def _updateLine(self, line, frameIndex, trackId, className, centerX, centerY):
        if trackId not in self.previousX or trackId in self.countedIds[line]:
            return

        if crossesLine(self.previousX[trackId], centerX, line):
            self.countedIds[line].add(trackId)
            self.counts[line][className] += 1
            self.events.append({'line': line, 'frame': frameIndex, 'trackId': trackId, 'className': className, 'centerY': round(centerY, 1)})

    def update(self, frameIndex, tracks):
        for trackId, classId, x1, y1, x2, y2 in tracks:
            centerX, centerY = (x1 + x2) / 2, (y1 + y2) / 2
            self.history[trackId][frameIndex] = (x1, y1, x2, y2, classId)
            self.classVotes[trackId][self.classNames[classId]] += 1
            className = self.classVotes[trackId].most_common(1)[0][0]
            for line in self.lines:
                self._updateLine(line, frameIndex, trackId, className, centerX, centerY)
            self.previousX[trackId] = centerX

    def total(self, line):
        return sum(self.counts[line].values())

    @property
    def numTracks(self):
        return len(self.previousX)

def countGalaxies(tracker, videoPath, lines, classNames, stride=1, outputPath=None):
    counter = LineCounter(lines, classNames)
    writer = None

    for frameIndex, frame, tracks in tracker.track(videoPath, stride):
        counter.update(frameIndex, tracks)

        if outputPath:
            if writer is None:
                fps = videoProperties(videoPath)['fps'] / stride
                writer = cv2.VideoWriter(str(outputPath), cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame.shape[1], frame.shape[0]))
            writer.write(drawTracks(frame, tracks, classNames, lines[0], frameIndex, counter.total(lines[0])))

    if writer is not None:
        writer.release()

    return counter

def _strideRows(counter, stride, crossings):
    return [{
        'stride': stride,
        'lineX': line,
        'system': counter.total(line),
        'actual': len(crossings[line]) if crossings else None,
        'numTracks': counter.numTracks,
    } for line in counter.lines]

def strideExperiment(tracker, videoPath, baseCounter, strides, crossings=None):
    rows = _strideRows(baseCounter, 1, crossings)
    for stride in strides:
        counter = countGalaxies(tracker, videoPath, baseCounter.lines, baseCounter.classNames, stride=stride)

        rows.extend(_strideRows(counter, stride, crossings))

    return rows
