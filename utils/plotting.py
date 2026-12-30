import cv2
import matplotlib.pyplot as plt
import numpy as np
from utils.environment import OUTPUTS_DIR

def applyStyle():
    plt.style.use('default')

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10

    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    plt.rcParams['xtick.top'] = True
    plt.rcParams['ytick.right'] = True
    plt.rcParams['xtick.minor.visible'] = True
    plt.rcParams['ytick.minor.visible'] = True

    plt.rcParams['lines.linewidth'] = 1.0
    plt.rcParams['lines.markersize'] = 3

    plt.rcParams['legend.frameon'] = True
    plt.rcParams['legend.edgecolor'] = 'black'
    plt.rcParams['legend.fancybox'] = False

applyStyle()

COLOR_TARGET = "#5d54a4"
COLOR_PRED = "#9154a4"

# BGR, the channel order of OpenCV
BOX_COLORS = [(0, 215, 255), (80, 220, 80), (255, 120, 220), (255, 180, 60)]

def _outputPath(name):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    return str(OUTPUTS_DIR / name)

def _drawBox(image, corners, text, classId, thickness=2):
    x1, y1, x2, y2 = (int(value) for value in corners)
    color = BOX_COLORS[classId % len(BOX_COLORS)]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(image, text, (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

def drawBoxes(image, boxes, classNames):
    output = image.copy()
    for x1, y1, x2, y2, confidence, classId in boxes:
        _drawBox(output, (x1, y1, x2, y2), f'{classNames[classId]} {confidence:.2f}', classId)

    return output

def drawTracks(image, tracks, classNames, lineX, frameIndex, total):
    output = image.copy()
    for trackId, classId, x1, y1, x2, y2 in tracks:
        _drawBox(output, (x1, y1, x2, y2), f'{trackId} {classNames[classId]}', classId)

    cv2.line(output, (lineX, 0), (lineX, output.shape[0]), (0, 0, 255), 2)
    cv2.putText(output, f'frame {frameIndex} - total {total}', (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    return output

def buildMosaic(images):
    return np.vstack([np.hstack(images[:2]), np.hstack(images[2:4])])

def plotImage(image, title=None, width=12, fileName=None):
    if fileName:
        cv2.imwrite(_outputPath(fileName), image)

    fig, ax = plt.subplots(figsize=(width, width * image.shape[0] / image.shape[1]))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.axis('off')

    if title:
        ax.set_title(title)

    plt.show()

def plotConfidenceSweep(sweep, title=None, fileName=None):
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.plot(sweep['conf'], sweep['boxesPerFrame'], color=COLOR_TARGET, marker='o', markersize=4)

    if title:
        ax.set_title(title)

    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Boxes per Frame")
    ax.grid(True, linestyle=':', alpha=0.3)

    if fileName:
        fig.savefig(_outputPath(fileName), dpi=120, bbox_inches='tight')

    plt.show()

def plotTrainingCurves(history, fileName=None):
    fig, (lossAx, mapAx) = plt.subplots(1, 2, figsize=(12, 4))

    lossAx.plot(history['epoch'], history['train/box_loss'], color='black', marker='o', label='Train')
    lossAx.plot(history['epoch'], history['val/box_loss'], color=COLOR_PRED, marker='s', linestyle='--', label='Validation')
    lossAx.set_ylabel("Box Loss")

    mapAx.plot(history['epoch'], history['metrics/mAP50(B)'], color=COLOR_TARGET, marker='o', label='mAP50')
    mapAx.plot(history['epoch'], history['metrics/mAP50-95(B)'], color=COLOR_PRED, marker='s', linestyle='--', label='mAP50-95')
    mapAx.set_ylabel("Validation mAP")
    mapAx.set_ylim(0, 1.02)

    for ax in (lossAx, mapAx):
        ax.set_xlabel("Epoch")
        ax.legend(loc='best')
        ax.grid(True, linestyle=':', alpha=0.3)

    if fileName:
        fig.savefig(_outputPath(fileName), dpi=120, bbox_inches='tight')

    plt.show()

def saveResultsPlot(history, fileName='results.png'):
    columns = [name for name in history if 'loss' in name] + [name for name in history if 'metrics' in name]
    fig, axes = plt.subplots(2, 5, figsize=(18, 6.5))

    for ax, name in zip(axes.flat, columns):
        ax.plot(history['epoch'], history[name], color=COLOR_TARGET, marker='o')
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle=':', alpha=0.3)

    fig.tight_layout()
    fig.savefig(_outputPath(fileName), dpi=120)
    plt.close(fig)

def plotConfusion(rows, title=None, fileName=None):
    classNames = [name for name in rows[0] if name != 'actual']
    matrix = np.array([[row[name] for name in classNames] for row in rows])
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(matrix, cmap='Purples')

    for i in range(len(classNames)):
        for j in range(len(classNames)):
            ax.text(j, i, matrix[i, j], ha='center', va='center', color='white' if matrix[i, j] > matrix.max() / 2 else 'black')

    ax.set_xticks(range(len(classNames)), classNames)
    ax.set_yticks(range(len(classNames)), classNames)
    ax.tick_params(which='both', length=0)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    if title:
        ax.set_title(title)
    if fileName:
        fig.savefig(_outputPath(fileName), dpi=120, bbox_inches='tight')

    plt.show()
