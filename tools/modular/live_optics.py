"""Bounded RGB capture perturbations with corresponding zoom calibration."""
import random

import cv2
import numpy as np


def optics_recipe(seed):
    rng = random.Random(f'{seed}/optics')
    return {'zoom': rng.uniform(.94, 1.07), 'exposure': rng.uniform(.85, 1.12),
            'white_balance': [rng.uniform(.90, 1.10), 1., rng.uniform(.88, 1.13)],
            'gamma': rng.uniform(.90, 1.10), 'blur_sigma': rng.uniform(.35, .95),
            'noise_sigma': rng.uniform(.6, 2.), 'seed': rng.randrange(1 << 31)}


def zoom_calibration(calibration, zoom):
    width, height = calibration['size']
    matrix = np.asarray(calibration['K'], dtype=float).copy()
    matrix[:2, :2] *= zoom
    centre = np.array([width, height], dtype=float) / 2. - .5
    matrix[:2, 2] = centre + zoom * (matrix[:2, 2] - centre)
    return {**calibration, 'K': matrix.tolist()}


def transform(image, recipe):
    height, width = image.shape[:2]
    centre = ((width - 1) / 2., (height - 1) / 2.)
    affine = cv2.getRotationMatrix2D(centre, 0., recipe['zoom'])
    zoomed = cv2.warpAffine(image, affine, (width, height), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    signal = np.clip(zoomed.astype(np.float32) / 255. * recipe['exposure']
                     * np.asarray(recipe['white_balance']), 0., 1.)
    signal = np.power(signal, recipe['gamma']) * 255.
    signal = cv2.GaussianBlur(signal, (3, 3), recipe['blur_sigma'])
    noise = np.random.default_rng(recipe['seed']).normal(0., recipe['noise_sigma'], image.shape)
    return np.rint(np.clip(signal + noise, 0., 255.)).astype(np.uint8)
