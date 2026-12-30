import json
from pathlib import Path
import cv2
import numpy as np
from utils.galaxyCatalog import CLASS_NAMES, loadCrops, loadSubset

WIDTH, HEIGHT, FPS = 640, 360, 30
SPEED = 5
MARGIN = 60
CHIP_GAP = (300, 334)
MIN_VISIBLE = 0.5

class SkyField:
    def __init__(self, crops, length, spacing=105, randomSeed=0):
        self.rng = np.random.default_rng(randomSeed)
        self.length = length
        self.sky = self._background(length)
        self.galaxies = []
        self._addStars(numStars=length // 9)
        self._addGalaxies(crops, spacing)

    def _background(self, length):
        texture = self.rng.normal(0, 1, (HEIGHT // 8, length // 8 + 1)).astype(np.float32)
        glow = cv2.resize(cv2.GaussianBlur(texture, (0, 0), 4), (length, HEIGHT), interpolation=cv2.INTER_CUBIC)

        return np.repeat((14 + 10 * glow)[..., None], 3, axis=2) * np.array([1.1, 1.0, 0.95], np.float32)

    def _addStars(self, numStars):
        for _ in range(numStars):
            x, y = int(self.rng.integers(8, self.length - 8)), int(self.rng.integers(8, HEIGHT - 8))
            sigma = self.rng.uniform(0.7, 1.5)
            grid = np.arange(-7, 8, dtype=np.float32)
            profile = np.exp(-(grid[:, None] ** 2 + grid[None] ** 2) / (2 * sigma ** 2))
            color = np.array([1.0, 1.0, 1.0]) + self.rng.uniform(-0.25, 0.25) * np.array([1.0, 0.0, -1.0])
            self.sky[y - 7:y + 8, x - 7:x + 8] += profile[..., None] * color.astype(np.float32) * min(30 + self.rng.exponential(70), 240)

    def _transform(self, light, mask):
        size = int(self.rng.integers(60, 120))
        center = (light.shape[0] - 1) / 2
        rotation = cv2.getRotationMatrix2D((center, center), float(self.rng.uniform(0, 360)), 0.85 * size / light.shape[0])
        rotation[:, 2] += (size - 1) / 2 - center
        light = cv2.warpAffine(light.astype(np.float32), rotation, (size, size), flags=cv2.INTER_AREA)
        mask = cv2.warpAffine(mask.astype(np.float32), rotation, (size, size))

        if self.rng.random() < 0.5:
            light, mask = light[:, ::-1], mask[:, ::-1]

        return light * self.rng.uniform(0.8, 1.2), mask > 0.5

    def _addGalaxies(self, crops, spacing):
        pools = {classId: [] for classId in crops}
        x = float(self.rng.uniform(0, spacing))

        while x < self.length:
            classId = int(self.rng.integers(len(crops)))
            if not pools[classId]:
                pools[classId] = list(self.rng.permutation(len(crops[classId])))
            light, mask = self._transform(*crops[classId][pools[classId].pop()])
            size = len(mask)
            left = int(x) - size // 2
            position = self._freePosition(left, size)

            if position is not None and left >= 0 and left + size <= self.length:
                self.sky[position:position + size, left:left + size] += light
                self.galaxies.append({'classId': classId, 'left': left, 'top': position, 'size': size, 'mask': mask})
            x += self.rng.exponential(spacing)

    def _freePosition(self, left, size, attempts=20):
        for _ in range(attempts):
            top = int(self.rng.integers(6, HEIGHT - size - 6))
            overlaps = (left < other['left'] + other['size'] and other['left'] < left + size and top < other['top'] + other['size'] and other['top'] < top + size for other in self.galaxies)
            if not any(overlaps):
                return top

        return None

    def render(self, offset):
        frame = self.sky[:, offset:offset + WIDTH] + 4 * self.rng.standard_normal((HEIGHT, WIDTH, 3), dtype=np.float32)
        frame[:, CHIP_GAP[0]:CHIP_GAP[1]] = 4

        return np.clip(frame, 0, 255).astype(np.uint8)

    def visibleBoxes(self, offset):
        boxes = []
        for galaxy in self.galaxies:
            rows, columns = np.nonzero(galaxy['mask'])
            x, y = columns + galaxy['left'] - offset, rows + galaxy['top']
            visible = (x >= 0) & (x < WIDTH) & ((x < CHIP_GAP[0]) | (x >= CHIP_GAP[1]))
            if visible.mean() >= MIN_VISIBLE:
                boxes.append((galaxy['classId'], x[visible].min(), y[visible].min(), x[visible].max() + 1, y[visible].max() + 1))

        return boxes

def _writeSplit(root, split, crops, numImages, randomSeed):
    for folder in ('images', 'labels'):
        (root / folder / split).mkdir(parents=True, exist_ok=True)

    for i in range(numImages):
        field = SkyField(crops, WIDTH + 2 * MARGIN, randomSeed=randomSeed + i)
        cv2.imwrite(str(root / 'images' / split / f'sky{i:04d}.jpg'), field.render(MARGIN), [cv2.IMWRITE_JPEG_QUALITY, 90])
        lines = [f'{classId} {(x1 + x2) / 2 / WIDTH:.6f} {(y1 + y2) / 2 / HEIGHT:.6f} {(x2 - x1) / WIDTH:.6f} {(y2 - y1) / HEIGHT:.6f}' for classId, x1, y1, x2, y2 in field.visibleBoxes(MARGIN)]
        (root / 'labels' / split / f'sky{i:04d}.txt').write_text('\n'.join(lines), encoding='utf-8')

def _videoField(crops, numFrames, randomSeed):
    lastOffset = SPEED * (numFrames - 1) + MARGIN

    return SkyField(crops, lastOffset + WIDTH + MARGIN, randomSeed=randomSeed), lastOffset

def videoLabels(frameIndex, numFrames=900, randomSeed=0):
    field, lastOffset = _videoField(loadCrops()['video'], numFrames, randomSeed + 9000)

    return [(*(float(value) for value in corners), 1.0, classId) for classId, *corners in field.visibleBoxes(lastOffset - SPEED * frameIndex)]

def _writeVideo(videoPath, truthPath, crops, numFrames, randomSeed):
    field, lastOffset = _videoField(crops, numFrames, randomSeed)
    writer = cv2.VideoWriter(str(videoPath), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise OSError(f"Cannot create video '{videoPath}'")

    for frameIndex in range(numFrames):
        writer.write(field.render(lastOffset - SPEED * frameIndex))
    writer.release()

    records = []
    for galaxy in field.galaxies:
        rows, columns = np.nonzero(galaxy['mask'])
        startX = float(galaxy['left'] + (columns.min() + columns.max() + 1) / 2 - lastOffset)
        entry = max(0, int(np.ceil((-MARGIN - startX) / SPEED)))
        centerY = float(galaxy['top'] + (rows.min() + rows.max() + 1) / 2)
        records.append({'className': CLASS_NAMES[galaxy['classId']], 'startFrame': entry, 'startX': startX + SPEED * entry, 'speed': SPEED, 'centerY': centerY})

    records.sort(key=lambda record: (record['startFrame'], -record['startX']))
    truth = {'numFrames': numFrames, 'fps': FPS, 'width': WIDTH, 'height': HEIGHT, 'chipGap': CHIP_GAP, 'classNames': CLASS_NAMES, 'galaxies': records}
    Path(truthPath).write_text(json.dumps(truth, indent=1), encoding='utf-8')

def _writeDataYaml(root, splits):
    names = ''.join(f'  {i}: {name}\n' for i, name in enumerate(CLASS_NAMES))
    folders = ''.join(f'{split}: images/{split}\n' for split in splits)
    (root / 'data.yaml').write_text(f'path: {json.dumps(root.resolve().as_posix())}\n{folders}names:\n{names}', encoding='utf-8')

    return root / 'data.yaml'

def generateSmallDataset(root, numTrain=320, numValidation=60, randomSeed=0):
    root = Path(root)
    if not (root / 'images' / 'val').exists():
        crops = loadSubset()
        _writeSplit(root, 'train', crops['train'], numTrain, randomSeed + 1000)
        _writeSplit(root, 'val', crops['val'], numValidation, randomSeed + 5000)

    return str(_writeDataYaml(root, ('train', 'val')))

def generateSky(root, numTrain=640, numValidation=60, numTest=150, numFrames=900, randomSeed=0):
    root = Path(root)
    videoPath, truthPath = root / 'sky.mp4', root / 'truth.json'

    if not (truthPath.exists() and (root / 'dataset' / 'images' / 'test').exists()):
        crops = loadCrops()
        _writeSplit(root / 'dataset', 'train', crops['train'], numTrain, randomSeed + 1000)
        _writeSplit(root / 'dataset', 'val', crops['val'], numValidation, randomSeed + 5000)
        _writeSplit(root / 'dataset', 'test', crops['test'], numTest, randomSeed + 90000)
        _writeVideo(videoPath, truthPath, crops['video'], numFrames, randomSeed + 9000)

    return _writeDataYaml(root / 'dataset', ('train', 'val', 'test')), videoPath, truthPath
