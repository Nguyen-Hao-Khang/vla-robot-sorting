"""Portable appearance-adapted RGB attribute heads for the live workspace."""
import numpy as np

from attribute_probe import VisualAttribute


class BlendedAttribute:
    def __init__(self, primary, adapted, weight):
        self.primary = primary
        self.adapted = adapted
        self.weight = weight

    def classify(self, values):
        original = self.primary.classify(values)
        adapted = self.adapted.classify(values)
        return [{key: (1-self.weight) * a.get(key, 0.) + self.weight * b.get(key, 0.)
                 for key in a.keys() | b.keys()} for a, b in zip(original, adapted, strict=True)]


def array_dict(learned):
    data = {}
    for stage, heads in learned.items():
        for attribute, model in heads.items():
            for key in ('scale', 'features', 'bandwidth', 'classes', 'weights'):
                data[f'{stage}.{attribute}.{key}'] = np.asarray(getattr(model, key))
    return data


def load(path):
    models = {}
    with np.load(path, allow_pickle=False) as data:
        for entry in data.files:
            if entry == 'blend_weight':
                continue
            stage, attribute, key = entry.split('.')
            if key != 'classes':
                continue
            model = VisualAttribute.__new__(VisualAttribute)
            for name in ('scale', 'features', 'bandwidth', 'classes', 'weights'):
                setattr(model, name, data[f'{stage}.{attribute}.{name}'])
            models.setdefault(stage, {})[attribute] = model
    return models


def from_file(original, path):
    with np.load(path, allow_pickle=False) as data:
        weight = float(data['blend_weight'])
    if not 0. <= weight <= 1.:
        raise ValueError('Invalid adaptation weight')
    return blend(original, load(path), weight)


def blend(original, adapted, weight=.85):
    return {stage: {attribute: BlendedAttribute(model, adapted[stage][attribute], weight)
                    if attribute in adapted.get(stage, {}) else model
                    for attribute, model in heads.items()} for stage, heads in original.items()}
