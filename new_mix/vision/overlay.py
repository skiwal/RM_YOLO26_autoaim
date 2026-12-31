"""Render a 720p image without scaling it, with a separate model view and table."""
from math import cos, pi, sin

import cv2 as cv
import numpy as np


CANVAS = (1600, 900)
AA = cv.LINE_AA
FONT = cv.FONT_HERSHEY_SIMPLEX
# BGR colours. White dot = measured corner; amber cross = future centre.
INK = (39, 30, 15)
PANEL = (48, 37, 20)
GRID = (77, 62, 40)
MUTED = (181, 163, 138)
WHITE = (249, 244, 234)
GREEN = (176, 229, 75)
BLUE = (248, 188, 93)
AMBER = (77, 185, 255)
GREY = (191, 195, 193)
DARK = (26, 19, 9)


def _xy(p):
    return round(float(p[0])), round(float(p[1]))


def _text(im, msg, x, y, colour=WHITE, scale=.54, thickness=1, align='left'):
    width, height = cv.getTextSize(msg, FONT, scale, thickness)[0]
    if align == 'right':
        x -= width
    if align == 'center':
        x -= width / 2
    cv.putText(im, msg, _xy((x, y + height / 2)), FONT, scale, colour, thickness, AA)


def _cross(im, p, radius=8):
    for colour, size in ((DARK, 4), (AMBER, 2)):
        cv.drawMarker(im, _xy(p), colour, cv.MARKER_CROSS, 2 * radius, size, AA)


def _dashed(im, a, b, colour):
    delta = b - a
    steps = min(160, max(1, round(np.linalg.norm(delta) / 10)))
    for j in range(steps):
        p, q = _xy(a + delta * (j / steps)), _xy(a + delta * ((j + .55) / steps))
        cv.line(im, p, q, DARK, 3, AA)
        cv.line(im, p, q, colour, 1, AA)


def _badge(im, letter, p, colour):
    cv.circle(im, _xy(p), 12, DARK, -1, AA)
    cv.circle(im, _xy(p), 11, colour, 1, AA)
    _text(im, letter, p[0], p[1], colour, .48, 1, 'center')


def _frame_view(image, detections, model):
    # Everything drawn here is clipped to image[0:720, 0:1280].
    measured = model['obs'] if model else {}
    for item in detections:
        if any(np.array_equal(item['q'], q) for q in measured.values()):
            continue
        q = np.rint(item['q']).astype(np.int32)
        cv.polylines(image, [q], True, GREY, 1, AA)
        x = round(float(q[:, 0].mean()))
        y = int(q[:, 1].min()) - 10
        name = str(item['name'])
        for c, thick in ((DARK, 3), (GREY, 1)):
            _text(image, name, x, y, c, .44, thick, 'center')
    if not model:
        return

    badges = []
    # The measured contour takes precedence over a projected hidden contour.
    for k in sorted(range(4), key=lambda k: str(k) in measured):
        seen = str(k) in measured
        q = np.asarray(measured[str(k)] if seen else model['q'][k], dtype=float)
        colour = GREEN if seen else BLUE
        if seen:
            for c, thickness in ((DARK, 4), (GREEN, 2)):
                cv.polylines(image, [np.rint(q).astype(np.int32)], True, c, thickness, AA)
            for p in q:
                cv.circle(image, _xy(p), 4, DARK, -1, AA)
                cv.circle(image, _xy(p), 2, WHITE, -1, AA)
        else:
            for p, r in zip(q, np.roll(q, -1, axis=0)):
                _dashed(image, p, r, colour)
        cx, cy = q.mean(axis=0)
        if 0 <= cx < image.shape[1] and 0 <= cy < image.shape[0]:
            top = float(q[:, 1].min()) - 18
            bottom = float(q[:, 1].max()) + 18
            x = min(max(cx, 14), image.shape[1] - 15)
            choices = [(x, top), (x, bottom), (q[:, 0].max()+18, cy), (q[:, 0].min()-18, cy)]
            for bx, by in choices:
                if (13 < bx < image.shape[1]-13 and 13 < by < image.shape[0]-13
                        and all((bx-i)**2+(by-j)**2 >= 26**2 for _, (i, j), _ in badges)):
                    badges.append(('ABCD'[k], (bx, by), colour))
                    break
    for letter, p, colour in badges:
        _badge(image, letter, p, colour)
    if model['future'] is not None:
        for p in model['future']:
            _cross(image, p)


def _plan(im, model):
    """Relative orientation only. The camera is below the schematic."""
    centre = np.array([1440., 304.])
    for t in range(-5, 6):
        z = t * 24
        cv.line(im, (1320, 304 + z), (1560, 304 + z), PANEL)
        cv.line(im, (1440 + z, 184), (1440 + z, 424), PANEL)
    for radius in (55, 93, 120):
        cv.circle(im, _xy(centre), radius, GRID, 1, AA)
    for a in range(0, 360, 5):
        t = a * pi / 180
        r = np.array([sin(t), cos(t)])
        cv.line(im, _xy(centre + 120*r), _xy(centre + (114 if a % 30 == 0 else 118)*r), MUTED, 1, AA)

    if model:
        phase = model['state'][3]
        # A schematic hull only. Its dimensions are deliberately uncalibrated.
        hull = []
        for k in range(4):
            t = phase + k * pi / 2
            r = np.array([sin(t), cos(t)])
            d = np.array([cos(t), -sin(t)])
            hull.extend([centre + 72*r + s*d for s in (-35, 35)])
        poly = np.rint(hull).astype(np.int32)
        cv.fillConvexPoly(im, poly, PANEL, AA)
        cv.polylines(im, [poly], True, GRID, 2, AA)
        for k in range(4):
            t = phase + k * pi / 2
            r = np.array([sin(t), cos(t)])
            d = np.array([cos(t), -sin(t)])
            c = GREEN if str(k) in model['obs'] else BLUE
            pos = centre + 93*r
            cv.line(im, _xy(centre), _xy(pos), c, 1, AA)
            plate = np.rint([pos + i*d + j*r for i,j in ((-22, -6), (22, -6), (22, 6), (-22, 6))])
            cv.fillConvexPoly(im, plate.astype(np.int32), c, AA)
            _badge(im, 'ABCD'[k], centre + 125*r, c)
            if model['future'] is not None:
                # The relative view excludes translation of the chassis.
                angle = t + .100 * model['velocity'][3]
                _cross(im, centre + 93*np.array([sin(angle), cos(angle)]), 6)
        cv.circle(im, _xy(centre), 25, INK, -1, AA)
        cv.circle(im, _xy(centre), 25, MUTED, 1, AA)
        cv.circle(im, _xy(centre), 5, WHITE, -1, AA)
    else:
        cv.rectangle(im, (1372, 284), (1508, 324), INK, -1)
        _text(im, 'NO MODEL', 1440, 304, MUTED, .56, 1, 'center')
    cv.arrowedLine(im, (1440, 466), (1440, 448), WHITE, 2, AA, tipLength=.4)
    _text(im, 'CAMERA', 1440, 482, MUTED, .44, 1, 'center')


def _sidebar(im, model, frame, seconds, mode, scene, still):
    _text(im, 'RM 2027', 1302, 30, GREEN, .62, 2)
    _text(im, mode, 1578, 30, MUTED, .54, 1, 'right')
    cv.line(im, (1302, 54), (1578, 54), GRID, 1)
    name = model['name'] if model else '--'
    if name[:1] in ('R', 'B'):
        name = ('RED  ' if name[0] == 'R' else 'BLUE  ') + name[1:]
    _text(im, name, 1302, 87, WHITE, .78, 2)
    num = len(model['obs']) if model else 0
    _text(im, f'{num}/4 OBS', 1578, 87, GREEN if num else MUTED, .56, 1, 'right')
    _text(im, 'RELATIVE ORIENTATION', 1440, 142, MUTED, .49, 1, 'center')
    _plan(im, model)
    cv.line(im, (1302, 504), (1578, 504), GRID, 1)
    for y, c, label in ((531, GREEN, 'Observed'), (563, BLUE, 'Estimated'),
                        (595, AMBER, '+100 ms forecast'), (627, GREY, 'Unassigned detection')):
        if c == BLUE:
            _dashed(im, np.array([1304, y]), np.array([1331, y]), c)
        elif c == AMBER:
            if not model or model['future'] is None:
                _text(im, '+100 ms unavailable', 1343, y, MUTED, .51)
                continue
            _cross(im, (1316, y), 7)
        else:
            cv.line(im, (1304, y), (1328, y), c, 2, AA)
        _text(im, label, 1343, y, WHITE, .51)
    cv.line(im, (1302, 652), (1578, 652), GRID, 1)
    _text(im, f'{scene} m preset', 1302, 677, MUTED, .48)
    _text(im, 'STILL' if still else f'FRAME {frame}', 1578, 677, WHITE, .48, 1, 'right')
    if not model:
        state = 'WAITING'
    elif model['gap'] > 0:
        state = f'GAP {round(model["gap"] * 1000)} ms'
    elif model['future'] is None:
        state = 'SINGLE IMAGE' if still else 'WARMING UP'
    else:
        state = f'TRACK {model["epoch"]}'
    _text(im, state, 1302, 701, GREEN if model else MUTED, .47)
    _text(im, '--' if still else f'{seconds:.3f} s', 1578, 701, WHITE, .47, 1, 'right')


def _table(im, model):
    im[720:] = PANEL
    im[720:722] = GRID
    _text(im, 'CENTRES  /  PX', 30, 755, WHITE, .59, 2)
    for y, name, c in ((796, 'Observed', GREEN), (831, 'Model now', WHITE), (866, 'Model +100 ms', AMBER)):
        _text(im, name, 30, y, c, .57)
    for k, letter in enumerate('ABCD'):
        x = 320 + k*320
        cv.line(im, (x, 743), (x, 879), GRID)
        measured = model['obs'].get(str(k)) if model else None
        c = MUTED if not model else GREEN if measured is not None else BLUE
        _text(im, 'PLATE  ' + letter, x+28, 755, WHITE, .57, 2)
        status = '--' if not model else 'OBS' if measured is not None else 'EST'
        _text(im, status, x+290, 755, c, .53, 1, 'right')
        actual = np.mean(measured, axis=0) if measured is not None else None
        current = model['current'][k] if model else None
        future = model['future'][k] if model and model['future'] is not None else None
        for y, p, colour in ((796, actual, GREEN), (831, current, WHITE), (866, future, AMBER)):
            value = '--' if p is None else f'{p[0]:.1f},  {p[1]:.1f}'
            _text(im, value, x+28, y, MUTED if p is None else colour, .59)


def draw(bgr, result, *, frame=0, seconds=0., mode='A2QG', scene=2, still=False):
    """Copy the source image at (0, 0). Preserve input image and model values."""
    if bgr.shape != (720, 1280, 3) or bgr.dtype != np.uint8:
        raise ValueError('Expected a 1280x720 uint8 BGR image.')
    canvas = np.empty((CANVAS[1], CANVAS[0], 3), dtype=np.uint8)
    canvas[:720, :1280] = bgr
    canvas[:720, 1280:] = INK
    model = result['model']
    _frame_view(canvas[:720, :1280], result['detections'], model)
    _sidebar(canvas, model, frame, seconds, mode, scene, still)
    _table(canvas, model)
    return canvas
