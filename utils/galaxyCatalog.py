import zipfile
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

VOTES_URL = 'https://gz2hart.s3.amazonaws.com/gz2_hart16.csv.gz'
MAPPING_URL = 'https://zenodo.org/records/3565489/files/gz2_filename_mapping.csv'
IMAGES_URL = 'https://zenodo.org/records/3565489/files/images_gz2.zip'
CROPS_PATH = Path(__file__).resolve().parent.parent / "assets" / "galaxyCrops.npz"

CLASS_NAMES = ['spiral', 'elliptical', 'edgeOn']
MIN_VOTE = 0.8
CROP_SIZE = 112
MIN_SIZE = 70
# Galaxies per class, no galaxy is in two splits
SPLIT_COUNTS = {'train': 652, 'val': 36, 'video': 72, 'test': 140}

def segmentGalaxy(image, sigmas=4.0):
    gray = cv2.GaussianBlur(image.astype(np.float32).mean(axis=2), (0, 0), 1.5)
    border = np.concatenate([gray[:12].ravel(), gray[-12:].ravel(), gray[:, :12].ravel(), gray[:, -12:].ravel()])
    background = np.median(border)
    noise = 1.4826 * np.median(np.abs(border - background))
    binary = (gray > background + max(sigmas * noise, 14)).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    _, components, stats, _ = cv2.connectedComponentsWithStats(binary)

    center = gray.shape[0] // 2
    label = components[center, center]
    if label == 0:
        return None

    x, y, width, height, area = stats[label]
    touchesBorder = min(x, y) == 0 or max(x + width, y + height) >= gray.shape[0]
    if touchesBorder or max(width, height) < MIN_SIZE or area < 200:
        return None

    contours, _ = cv2.findContours((components == label).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    return cv2.drawContours(np.zeros_like(binary), contours, -1, 1, -1)

def extractCrop(image, cropSize=CROP_SIZE):
    mask = segmentGalaxy(image)
    if mask is None:
        return None

    x, y, width, height = cv2.boundingRect(mask)
    half = max(width, height) // 2 + 4
    centerX, centerY = x + width // 2, y + height // 2
    padded = [np.pad(array, [(half, half), (half, half)] + [(0, 0)] * (array.ndim - 2)) for array in (image, mask)]
    light, mask = (array[centerY:centerY + 2 * half, centerX:centerX + 2 * half] for array in padded)

    background = np.median(np.concatenate([image[:12].reshape(-1, 3), image[-12:].reshape(-1, 3)]), axis=0)
    alpha = cv2.GaussianBlur(cv2.dilate(mask, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.5)[..., None]
    light = np.clip((light - background) * alpha, 0, 255).astype(np.float32)

    light = cv2.resize(light, (cropSize, cropSize), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask.astype(np.float32), (cropSize, cropSize), interpolation=cv2.INTER_AREA)

    return light.astype(np.uint8), (mask > 0.5).astype(np.uint8)

def selectGalaxies(votesPath=VOTES_URL, mappingPath=MAPPING_URL, minVote=MIN_VOTE):
    columns = {
        'smooth': 't01_smooth_or_features_a01_smooth_debiased',
        'features': 't01_smooth_or_features_a02_features_or_disk_debiased',
        'edgeOn': 't02_edgeon_a04_yes_debiased',
        'spiral': 't04_spiral_a08_spiral_debiased',
        'cigar': 't07_rounded_a18_cigar_shaped_debiased',
        'armsUnclear': 't11_arms_number_a37_cant_tell_debiased',
        'odd': 't06_odd_a14_yes_debiased',
    }
    votes = pd.read_csv(votesPath, usecols=['dr7objid', *columns.values()]).rename(columns={column: name for name, column in columns.items()})
    votes = votes.merge(pd.read_csv(mappingPath), left_on='dr7objid', right_on='objid')
    votes = votes[votes['odd'] < 0.4]

    disk = votes['features'] >= minVote
    selected = {
        'spiral': disk & (votes['edgeOn'] < 0.2) & (votes['spiral'] >= 0.9) & (votes['armsUnclear'] < 0.3),
        'elliptical': (votes['smooth'] >= minVote) & (votes['cigar'] < 0.2),
        'edgeOn': disk & (votes['edgeOn'] >= minVote),
    }

    return {int(assetId): classId for classId, name in enumerate(CLASS_NAMES) for assetId in votes.loc[selected[name], 'asset_id']}

def buildCrops(cropsPath=CROPS_PATH, perClass=sum(SPLIT_COUNTS.values()), votesPath=VOTES_URL, mappingPath=MAPPING_URL, blockSize=2 ** 21, randomSeed=0):
    import fsspec

    galaxies = selectGalaxies(votesPath, mappingPath)
    rng = np.random.default_rng(randomSeed)
    rows, found = [], Counter()

    with fsspec.open(IMAGES_URL, block_size=blockSize) as remote, zipfile.ZipFile(remote) as images:
        blocks = {}
        for info in images.infolist():
            name = Path(info.filename)
            if name.suffix == '.jpg' and name.stem.isdigit() and int(name.stem) in galaxies:
                blocks.setdefault(info.header_offset // blockSize, []).append(info)

        for block in rng.permutation(sorted(blocks)):
            for info in blocks[block]:
                assetId = int(Path(info.filename).stem)
                classId = galaxies[assetId]
                if found[classId] == perClass:
                    continue

                crop = extractCrop(cv2.imdecode(np.frombuffer(images.read(info), np.uint8), cv2.IMREAD_COLOR))
                if crop is not None:
                    rows.append((*crop, classId, assetId))
                    found[classId] += 1
            if sum(found.values()) == perClass * len(CLASS_NAMES):
                break

    crops, masks, labels, assetIds = (np.array(column) for column in zip(*rows))
    Path(cropsPath).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cropsPath, crops=crops, masks=masks, labels=labels, assetIds=assetIds, splits=assignSplits(labels))

    return cropsPath

def assignSplits(labels, counts=SPLIT_COUNTS, randomSeed=0):
    rng = np.random.default_rng(randomSeed)
    splits = np.empty(len(labels), dtype='U5')

    for classId in range(len(CLASS_NAMES)):
        indices = rng.permutation(np.flatnonzero(labels == classId))
        splits[indices] = np.repeat(list(counts), list(counts.values()))

    return splits

# First galaxies of each class in the catalog, all of them inside the matching split of the full set
def loadSubset(perClass=360, shares=(0.7, 0.1), cropsPath=CROPS_PATH, randomSeed=0):
    data = np.load(cropsPath)
    allCrops, allMasks, labels = (data[name] for name in ('crops', 'masks', 'labels'))
    kept = np.sort(np.concatenate([np.flatnonzero(labels == classId)[:perClass] for classId in range(len(CLASS_NAMES))]))
    rng = np.random.default_rng(randomSeed)
    cuts = np.round(np.cumsum(shares) * perClass).astype(int)
    crops = {'train': {}, 'val': {}}

    for classId in range(len(CLASS_NAMES)):
        indices = kept[rng.permutation(np.flatnonzero(labels[kept] == classId))]
        for split, chosen in zip(crops, np.split(indices, cuts)):
            crops[split][classId] = [(allCrops[i], allMasks[i]) for i in chosen]

    return crops

def loadCrops(cropsPath=CROPS_PATH):
    data = np.load(cropsPath)
    allCrops, allMasks, labels, splits = (data[name] for name in ('crops', 'masks', 'labels', 'splits'))
    crops = {split: {} for split in SPLIT_COUNTS}

    for split in crops:
        for classId in range(len(CLASS_NAMES)):
            crops[split][classId] = [(allCrops[i], allMasks[i]) for i in np.flatnonzero((splits == split) & (labels == classId))]

    return crops
