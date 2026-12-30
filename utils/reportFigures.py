from pathlib import Path
import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from core.comparison import commonConfusions
from utils.environment import PROJECT_DIR, REPORT_DIR
from utils.galaxyCatalog import CLASS_NAMES, CROPS_PATH
from utils.galaxyPatches import cutGalaxy
from utils.galaxySky import HEIGHT, SPEED, WIDTH, SkyField
from utils.metrics import iou
from utils.plotting import BOX_COLORS, plotImage
from utils.videoReader import readFrame

IMAGES_DIR = REPORT_DIR / 'Images'
DATA_DIR = REPORT_DIR / 'data'
CLASS_PHOTOS_DIR = PROJECT_DIR / 'assets' / 'galaxyClasses'
# The font that comes with matplotlib, so the figures are the same on every computer
FONT_PATH = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf' / 'DejaVuSans-Bold.ttf'

RGB_COLORS = [color[::-1] for color in BOX_COLORS]
GALAXY_COLORS, OTHER_COLOR = RGB_COLORS[:3], RGB_COLORS[3]
MISSED_COLOR = (255, 255, 255)
LOST_COLOR = (255, 110, 110)
CLASS_PHOTOS = ['elliptical', 'lenticular', 'spiral', 'barredSpiral', 'edgeOn', 'irregular', 'ring', 'merger']
EXAMPLE_ASSET_ID = 231661

def _font(size):
    return ImageFont.truetype(str(FONT_PATH), size)

def _toPil(image, size):
    return Image.fromarray(cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))

def _saveFigure(image, name, maxWidth=2600):
    if image.width > maxWidth:
        image = image.resize((maxWidth, round(image.height * maxWidth / image.width)), Image.LANCZOS)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    image.save(IMAGES_DIR / name, quality=93)
    plotImage(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR), name)

def _grid(images, columns, gap=14):
    width, height = images[0].size
    rows = (len(images) + columns - 1) // columns
    output = Image.new('RGB', (columns * width + (columns - 1) * gap, rows * height + (rows - 1) * gap), 'white')
    for i, image in enumerate(images):
        output.paste(image, (i % columns * (width + gap), i // columns * (height + gap)))

    return output

def _touches(first, second):
    return first[0] < second[2] and second[0] < first[2] and first[1] < second[3] and second[1] < first[3]

def _labelPlace(box, labelSize, imageSize, otherBoxes, usedLabels):
    x1, y1, x2, y2 = box
    width, height = labelSize
    corners = [(x, y) for y in (y1 - height, y2) for x in (x1, x2 - width, (x1 + x2 - width) / 2)] + [(x2, y1), (x1 - width, y1)]
    places = []
    for x, y in corners:
        x, y = min(max(x, 0), imageSize[0] - width), min(max(y, 0), imageSize[1] - height)
        place = (x, y, x + width, y + height)
        overlap = 10 * sum(_touches(place, used) for used in usedLabels) + 3 * sum(_touches(place, other) for other in otherBoxes) + 2 * _touches(place, (x1 + 2, y1 + 2, x2 - 2, y2 - 2))
        places.append((overlap, place))

    return min(places, key=lambda item: item[0])[1]

def _drawPanel(image, items, title, scale=3, fontSize=52, lineWidth=9):
    panel = _toPil(image, (image.shape[1] * scale, image.shape[0] * scale))
    draw, font = ImageDraw.Draw(panel), _font(fontSize)
    usedLabels = []

    if title:
        right, bottom = draw.textbbox((0, 0), title, font=font)[2:]
        usedLabels.append((0, 0, right + 20, bottom + 14))
        draw.rectangle(usedLabels[0], fill='black')
        draw.text((10, 5), title, font=font, fill='white')

    boxes = [tuple(value * scale for value in corners) for corners, _, _ in items]
    for box, (_, _, color) in zip(boxes, items):
        draw.rectangle(box, outline=color, width=lineWidth)
    for i, (_, text, color) in enumerate(items):
        right, bottom = draw.textbbox((0, 0), text, font=font)[2:]
        place = _labelPlace(boxes[i], (right + 12, bottom + 10), panel.size, boxes[:i] + boxes[i + 1:], usedLabels)
        usedLabels.append(place)
        draw.rectangle(place, fill=color)
        draw.text((place[0] + 6, place[1] + 4), text, font=font, fill='black')

    return panel

def _drawTags(image, tags, fontSize, tagHeight):
    output = Image.new('RGB', (image.width, image.height + tagHeight * len(tags)), 'white')
    output.paste(image, (0, 0))
    draw = ImageDraw.Draw(output)
    for i, (text, classId) in enumerate(tags):
        top = image.height + i * tagHeight
        draw.rectangle((0, top, image.width, top + tagHeight), fill=GALAXY_COLORS[classId])
        draw.text((image.width / 40, top + tagHeight / 2), f'{text}: {CLASS_NAMES[classId]}', font=_font(fontSize), fill='black', anchor='lm')

    return output

def labelItems(labels):
    return [(box[:4], CLASS_NAMES[box[5]], GALAXY_COLORS[box[5]]) for box in labels]

def trackItems(counter, frameIndex):
    tracks = [(trackId, places[frameIndex]) for trackId, places in counter.history.items() if frameIndex in places]

    return [(track[:4], f'ID {trackId} {CLASS_NAMES[track[4]]}', GALAXY_COLORS[track[4]]) for trackId, track in tracks]

def detectionItems(boxes, actuals, classNames, showConfidence=True, showMissed=False):
    items, found = [], set()
    for box in boxes:
        overlap, j = max(((iou(box, actual), j) for j, actual in enumerate(actuals)), default=(0, None))
        classId, text = box[5], classNames[box[5]]
        if overlap >= 0.5:
            found.add(j)

        if classId >= len(CLASS_NAMES):
            items.append((box[:4], f'{text} {box[4]:.2f}', OTHER_COLOR))
            continue
        if overlap < 0.5:
            text += ' (extra)'
        elif actuals[j][5] != classId:
            text += f' (true: {CLASS_NAMES[actuals[j][5]]})'
        elif showConfidence:
            text += f' {box[4]:.2f}'
        items.append((box[:4], text, GALAXY_COLORS[classId]))

    if showMissed:
        items += [(actual[:4], 'missed', MISSED_COLOR) for j, actual in enumerate(actuals) if j not in found]

    return items

def saveClassesFigure(fileName='galaxyClasses.jpg', size=600):
    photos = []
    for name in CLASS_PHOTOS:
        image = cv2.imread(str(CLASS_PHOTOS_DIR / f'{name}.jpg'))
        half, center = (170 if name == 'merger' else 115), image.shape[0] // 2
        photo = _toPil(image[center - half:center + half, center - half:center + half], (size, size))
        draw, font = ImageDraw.Draw(photo), _font(50)
        color = GALAXY_COLORS[CLASS_NAMES.index(name)] if name in CLASS_NAMES else None
        text = 'barred spiral' if name == 'barredSpiral' else name

        right, bottom = draw.textbbox((0, 0), text, font=font)[2:]
        draw.rectangle((0, 0, right + 28, bottom + 20), fill=color or 'white')
        draw.text((14, 8), text, font=font, fill='black')
        if color:
            draw.rectangle((0, 0, size - 1, size - 1), outline=color, width=12)
        photos.append(photo)

    _saveFigure(_grid(photos, 4, gap=20), fileName)

def _exampleSky(crop, mask, classId, minSize=95):
    for randomSeed in range(3, 400):
        field = SkyField({classId: [(crop, mask)]}, WIDTH, spacing=700, randomSeed=randomSeed)
        if len(field.galaxies) == 1:
            galaxy = field.galaxies[0]
            centerX = galaxy['left'] + galaxy['size'] // 2
            if 380 < centerX < 560 and galaxy['size'] > minSize:
                break

    half, centerY = 90, galaxy['top'] + galaxy['size'] // 2
    top, left = min(max(centerY - half, 0), HEIGHT - 2 * half), min(max(centerX - half, 0), WIDTH - 2 * half)

    return field.render(0)[top:top + 2 * half, left:left + 2 * half]

def saveCleaningFigure(fileName='cleaning.jpg', size=560):
    data = np.load(CROPS_PATH)
    index = int(np.flatnonzero(data['assetIds'] == EXAMPLE_ASSET_ID)[0])
    crop, mask, classId = data['crops'][index], data['masks'][index], int(data['labels'][index])

    largeMask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    outlined = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
    contours, _ = cv2.findContours(largeMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(outlined, contours, -1, BOX_COLORS[classId], 5)
    x, y, width, height = cv2.boundingRect(largeMask)
    cv2.rectangle(outlined, (x, y), (x + width, y + height), (255, 255, 255), 4)

    steps = [crop, cv2.cvtColor(largeMask * 255, cv2.COLOR_GRAY2BGR), outlined, _exampleSky(crop, mask, classId)]
    _saveFigure(_grid([_toPil(step, (size, size)) for step in steps], 4), fileName)

def savePanelsFigure(panels, fileName, columns=2):
    _saveFigure(_grid([_drawPanel(image, items, title) for image, items, title in panels], columns), fileName)

# First test image among the ones that improve most and among the ones that get most worse
def saveChangesFigure(comparison, before, after, fileName='phase3.jpg'):
    fixed, broken = comparison.typeChanges(before, after)
    gain = {path: sum(galaxy[0] == path for galaxy in fixed) - sum(galaxy[0] == path for galaxy in broken) for path in comparison.imagePaths['test']}
    panels = []
    for path in (max(gain, key=gain.get), min(gain, key=gain.get)):
        for name in (before, after):
            items = detectionItems(comparison.boxes(name, path), comparison.actuals[path], comparison.classNames[name], showConfidence=False, showMissed=True)
            panels.append((comparison.images[path], items, name))

    savePanelsFigure(panels, fileName)

def saveClassifierFigure(comparison, before, after, galaxies, confidence, fileName, maxGalaxies=6, size=400):
    first, second = comparison.galaxyTypes(before, confidence), comparison.galaxyTypes(after, confidence)
    patches = []
    for path, j in galaxies[:maxGalaxies]:
        patch = _toPil(cutGalaxy(comparison.images[path], comparison.actuals[path][j]), (size, size))
        patches.append(_drawTags(patch, [('detector', first[path, j][1]), ('classifier', second[path, j][1])], fontSize=31, tagHeight=60))

    if patches:
        _saveFigure(_grid(patches, maxGalaxies), fileName)

def _squarePatch(image, centerX, centerY, half=52):
    padded = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT)
    left, top = int(centerX), int(centerY)

    return padded[top:top + 2 * half, left:left + 2 * half]

# First case of each confusion in the test images and the first wrong class of the video
def saveTypeErrorsFigure(comparison, wrong, videoPath, counter, failures, fileName='typeErrors.jpg', maxConfusions=5, size=300):
    cases = []
    for actual, predicted in commonConfusions(wrong)[:maxConfusions]:
        row = next(row for row in wrong if (row['actual'], row['predicted']) == (actual, predicted))
        x1, y1, x2, y2 = comparison.actuals[row['path']][row['galaxy']][:4]
        cases.append((_squarePatch(comparison.images[row['path']], (x1 + x2) / 2, (y1 + y2) / 2), actual, predicted))

    videoErrors = sorted((failure for failure in failures if failure['failure'] == 'wrong class'), key=lambda failure: failure['frame'])
    if videoErrors:
        failure = videoErrors[0]
        event = next(event for event in counter.events if (event['line'], event['frame'], event['className']) == (failure['lineX'], failure['frame'], failure['systemClass']))
        patch = _squarePatch(readFrame(videoPath, failure['frame']), failure['lineX'], event['centerY'])
        cases.append((patch, CLASS_NAMES.index(failure['actualClass']), CLASS_NAMES.index(failure['systemClass'])))

    patches = [_drawTags(_toPil(patch, (size, size)), [('true', actual), ('predicted', predicted)], fontSize=22, tagHeight=38) for patch, actual, predicted in cases]
    _saveFigure(_grid(patches, len(patches), gap=8), fileName)

# First galaxy that changes its ID in the first counter, followed in both
def saveLostIdFigure(videoPath, counters, startLine, endLine, fileName='phase5Strip.jpg', delays=(5, 16, 24, 37)):
    lost = next((event for event in counters[0].events if event['line'] == startLine and event['trackId'] not in counters[0].countedIds[endLine]), None)
    if lost is None:
        return

    left, right, top = 185, 445, int(min(max(lost['centerY'] - 68, 0), HEIGHT - 138))
    panels = []
    for counter in counters:
        firstId = None
        for delay in delays:
            frameIndex, expectedX = lost['frame'] + delay, startLine + SPEED * delay
            items = []
            for trackId, places in counter.history.items():
                if frameIndex not in places:
                    continue
                x1, y1, x2, y2, classId = places[frameIndex]
                if abs((y1 + y2) / 2 - lost['centerY']) < 25 and abs((x1 + x2) / 2 - expectedX) < 45:
                    firstId = trackId if firstId is None else firstId
                    items.append(((x1 - left, y1 - top, x2 - left, y2 - top), f'ID {trackId}', GALAXY_COLORS[classId] if trackId == firstId else LOST_COLOR))
            panels.append(_drawPanel(readFrame(videoPath, frameIndex)[top:top + 138, left:right], items, f'frame {frameIndex}', fontSize=48, lineWidth=8))

    _saveFigure(_grid(panels, len(delays)), fileName)
