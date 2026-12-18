"""Guarded RGB checks for the wooden kit. All dimensions are in metres."""
import cv2
import numpy as np
from evening_grasp import HEADINGS, orient, silhouette
from wood_grasp import boxes, box, cylinder


def roof_template(x, height):
    # Triangle in XZ, extruded along Y. Close on the two parallel end faces.
    vertices = np.array([(a, b, z) for a, z in ((-x, 0), (x, 0), (0, height))
                         for b in (-.015, .015)])
    return np.array([vertices @ cv2.Rodrigues(np.r_[0., 0., np.radians(h)])[0].T for h in HEADINGS])


ROOFS = (roof_template(.020, np.sqrt(.030**2 - .020**2)), roof_template(.030, .030))
CUBE = box(.015, .015, .030)


def yellow(image, region):
    x, y, w, h = region['box_xywh_px']
    if min(w, h) < 7:
        return False
    hue, sat, value = cv2.split(cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_RGB2HSV))
    return bool(np.mean((hue >= 22) & (hue <= 31) & (sat >= 105) & (value >= 105)) >= .30)


def hue_confirmation(frame, region, colour):
    # OpenCV hue spans 0..179. Leave gaps at uncertain colour boundaries.
    bands = {'red': ((0, 5), (173, 179)), 'orange': ((8, 15),), 'yellow': ((22, 31),),
             'green': ((39, 84),), 'blue': ((99, 124),), 'purple': ((132, 158),)}
    if colour not in bands:
        return False
    x, y, w, h = region['box_xywh_px']
    if min(w, h) < 6:
        return False
    patch = frame.rgb[y:y+h, x:x+w]
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    difference = np.linalg.norm(lab - frame.background_lab[y:y+h, x:x+w], axis=-1)
    hue, saturation, light = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    pixels = (difference >= 20) & (saturation >= 100) & (light >= 70)
    if pixels.sum() < max(16, .27 * pixels.size):
        return False
    agrees = np.zeros_like(pixels)
    for low, high in bands[colour]:
        agrees |= (hue >= low) & (hue <= high)
    return bool((agrees & pixels).sum() / pixels.sum() >= .88)


def confirm_colour(frame, regions, requested, evidence):
    # One clear painted candidate with corroborating learned colour evidence.
    colour = requested.get('colour')
    if colour is None:
        return None
    colour_scores = evidence['colour']
    independent = [i for i, region in enumerate(regions) if hue_confirmation(frame, region, colour)]
    if len(independent) != 1:
        return None
    index = independent[0]
    if colour_scores[index] < .32 or any(colour_scores[j] >= .30
                                        for j in range(len(regions)) if j != index):
        return None
    if any(values[index] < .60 for name, values in evidence.items() if name != 'colour'):
        return None
    return index


def roof(prop, frame, region):
    x, y, w, h = region['box_xywh_px']
    if min(w, h) < 9 or max(w, h) > 42:
        return None
    def fit(shape):
        return silhouette(prop, frame, region, templates=shape, use_lightness=True)
    fits = [fit(t) for t in ROOFS]
    result = max((f for f in fits if f), key=lambda f:f[1], default=None)
    if not result or result[1] < .86:
        return None
    rivals = [fit(t) for t in (*boxes, CUBE)]
    half = silhouette(prop, frame, region, use_lightness=True)
    if any(f and f[1] >= result[1] - .012 for f in [*rivals, half]):
        return None
    return result


def round_column(prop, frame, region):
    fit = silhouette(prop, frame, region, templates=cylinder, headings=[0], use_lightness=True)
    if not fit or fit[1] < .85:
        return False
    for template in (CUBE, *boxes):
        rival = silhouette(prop, frame, region, templates=template, use_lightness=True)
        if rival and rival[1] + .06 >= fit[1]:
            return False
    return True


def small_box(prop, frame, region):
    result = silhouette(prop, frame, region, templates=boxes[0])
    return result if result and result[1] >= .88 else None


def approach_tilts(pose):
    # Rotate about the local closing axis, keeping the selected contact and jaw line.
    rotation = cv2.Rodrigues(np.asarray(pose[3:], dtype=float))[0]
    for degrees in (-10., 10.):
        tilt = cv2.Rodrigues(np.array([0., np.radians(degrees), 0.]))[0]
        yield [*pose[:3], *cv2.Rodrigues(rotation @ tilt)[0].ravel().tolist()]


def adjust(prediction, fit, measured):
    if not fit:
        return None
    heading, overlap, centre = fit
    original = prediction['pick']
    shift = float(np.linalg.norm(centre - original[:2]))
    if shift > .016:
        return None
    rot = orient(heading, centre)
    jaw = cv2.Rodrigues(np.array(original[3:], dtype=float))[0][:, 1]
    alignment = abs(float(jaw @ cv2.Rodrigues(rot)[0][:, 1]))
    if not measured and alignment > np.cos(np.radians(25)):
        return None
    height = .752 if measured else original[2]
    prediction['pick'] = [*centre.tolist(), height, *rot.tolist()]
    prediction['pick_fallbacks'] = [original, *prediction.get('pick_fallbacks', [])]
    return {'kind': 'measured-prism' if measured else 'small-cuboid', 'heading': heading,
            'overlap': overlap, 'shift_m': shift, 'jaw_alignment': alignment}
