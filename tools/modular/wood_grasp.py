"""RGB cuboid and cylinder refinements shared by diagnosis and evaluation."""
from __future__ import annotations

import cv2
import numpy as np

import attribute_probe as at
from evening_grasp import BASE_XY, orient, silhouette
from formal_grounding import descriptors
from regions import workspace_lab

head = np.arange(0, 180, 5)

def box(x, y, height):
    points = np.array([(a, b, z) for a in (-x, x) for b in (-y, y) for z in (0, height)])
    return np.asarray([points @ cv2.Rodrigues(np.r_[0., 0., np.radians(h)])[0].T for h in head])

boxes = (box(.015, .0075, .030), box(.030, .015, .015))
cylinder = np.array([[[.015*np.cos(t), .015*np.sin(t), z]
                      for t in np.linspace(0, 2*np.pi, 32, endpoint=False) for z in (0,.030)]])


def refine(prop, frame, vision, proposals, chosen, task, stored, *, large_only=False):
    def fit(frame, region, shape, headings=head):
        return silhouette(prop, frame, region, templates=shape, headings=headings, use_lightness=True)

    pick = stored['pick']
    option = None
    details = {}
    if pick is not None and chosen[0] is not None:
        region = proposals['pick'][chosen[0]]
        lab = workspace_lab(frame.rgb).astype('float32')
        features = [at.local_features(lab, frame.background_lab, r, 'pick') for r in proposals['pick']]
        shapes = vision['pick']['shape'].classify([f['shape'] for f in features])
        colours = vision['pick']['colour'].classify([f['colour'] for f in features])
        if large_only:
            if shapes[chosen[0]].get('cuboid', 0.) < .60 or stored.get('pick_fallbacks'):
                return stored, {'reason': 'large-cuboid gate'}
        if not large_only and descriptors(task)[0].get('shape') == 'cylinder':
            choices = []
            for index, r in enumerate(proposals['pick']):
                if colours[index].get('natural', 0.) < .60:
                    continue
                result = fit(frame, r, cylinder, np.array([0]))
                if result and result[1] >= .72:
                    score = result[1] + .15 * shapes[index].get('cylinder', 0.)
                    choices.append((score, index, result))
            if choices:
                _, index, (_, overlap, centre) = max(choices, key=lambda pair: pair[0])
                if index != chosen[0]:
                    relative = centre - BASE_XY
                    heading = np.degrees(np.arctan2(relative[1], relative[0]))
                    option = [*centre.tolist(), .7586, *orient(heading, centre).tolist()]
                    details = {'arm': 'cylinder-rgb', 'overlap': overlap, 'substituted_region': index}
        elif shapes[chosen[0]].get('cuboid', 0.) >= .60:
            fits = [(i, fit(frame, region, shape)) for i, shape in enumerate(boxes)]
            fits = [(i, result) for i, result in fits if result]
            if fits:
                index, (heading, overlap, centre) = max(fits, key=lambda pair: pair[1][1])
                if (overlap >= .80 and np.linalg.norm(centre - pick[:2]) < .022
                        and (not large_only or index == 1)):
                    option = [*pick[:3], *orient(heading, pick[:2]).tolist()]
                    details = {'arm': 'cuboid-angle', 'overlap': overlap, 'template': index}
    new = dict(stored)
    if option is not None:
        new.update(pick=option, pick_fallbacks=[pick])
    return new, details
