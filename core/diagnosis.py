from collections import Counter

def _crossesInVideo(galaxy, line, numFrames):
    lastX = galaxy['startX'] + galaxy['speed'] * (numFrames - 1 - galaxy['startFrame'])

    return galaxy['startX'] <= line <= lastX

def realCrossings(truth, lines):
    return {line: [galaxy for galaxy in truth['galaxies'] if _crossesInVideo(galaxy, line, truth['numFrames'])] for line in lines}

def compareCounts(counter, crossings=None):
    rows = []
    for line in counter.lines:
        row = {'lineX': line, 'system': counter.total(line)}
        if crossings:
            row['actual'] = len(crossings[line])
            for className in counter.classNames.values():
                actual = sum(galaxy['className'] == className for galaxy in crossings[line])
                row[className] = f'{counter.counts[line][className]} / {actual}'
        rows.append(row)

    return rows

# Fewest wrong types that explain the counts of a line where the total is right
def minTypeErrors(counter, crossings, line):
    actual = Counter(galaxy['className'] for galaxy in crossings[line])

    return sum(max(0, actual[className] - counter.counts[line][className]) for className in actual)

def diagnoseLine(events, galaxies, line, margin=30, maxDistanceY=20):
    counted = [event for event in events if event['line'] == line]
    free = list(range(len(counted)))
    failures = []

    for galaxy in sorted(galaxies, key=lambda galaxy: galaxy['startFrame']):
        actualFrame = galaxy['startFrame'] + (line - galaxy['startX']) / galaxy['speed']
        distances = [(abs(counted[j]['frame'] - actualFrame), j) for j in free]
        nearby = [(distance, j) for distance, j in distances if distance <= margin and abs(counted[j]['centerY'] - galaxy['centerY']) <= maxDistanceY]

        if not nearby:
            failures.append({'frame': int(actualFrame), 'failure': 'missed', 'actualClass': galaxy['className'], 'systemClass': ''})
            continue

        match = min(nearby)[1]
        free.remove(match)
        if counted[match]['className'] != galaxy['className']:
            failures.append({'frame': counted[match]['frame'], 'failure': 'wrong class', 'actualClass': galaxy['className'], 'systemClass': counted[match]['className']})

    for j in free:
        failures.append({'frame': counted[j]['frame'], 'failure': 'false count', 'actualClass': '', 'systemClass': counted[j]['className']})

    return sorted(failures, key=lambda failure: failure['frame'])

def diagnoseLines(counter, crossings):
    failures = [{'lineX': line, **failure} for line in counter.lines for failure in diagnoseLine(counter.events, crossings[line], line)]

    return failures or [{'lineX': '', 'frame': '', 'failure': 'none', 'actualClass': '', 'systemClass': ''}]
