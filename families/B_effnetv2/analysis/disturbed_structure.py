"""Measure faint connected isophotes and spiral coherence in the challenge PNGs.

Run from the repository root with .venv/bin/python families/B_effnetv2/analysis/disturbed_structure.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import ndimage as ndi


# Work at half size to reduce pixel noise. All distance ratios below are dimensionless.
Y, X = np.indices((128, 128))
CENTRAL = (X - 63.5) ** 2 + (Y - 63.5) ** 2
BORDER = (X < 8) | (X > 119) | (Y < 8) | (Y > 119)
ANGLE = np.linspace(0, 2 * np.pi, 96, endpoint=False)
FOOTPRINT = np.ones((3, 3), dtype=bool)
RADIAL_GRID = np.geomspace(0.5, 2.5, 16)
# In log-polar coordinates constant-pitch spirals are straight lines.
PITCH = np.deg2rad([12, 20, 30, 45, 65])
SLOPE = np.r_[0, 1 / np.tan(PITCH), -1 / np.tan(PITCH)]
ANGLE_SHIFTS = np.rint(SLOPE[:, None] * np.log(RADIAL_GRID) * len(ANGLE) / (2 * np.pi)).astype(int)
TRACKS = (np.arange(len(ANGLE))[None, None, :] + ANGLE_SHIFTS[:, :, None]) % len(ANGLE)


def arm_continuity(rings, noise):
    """Look for a bright ridge that persists over many radii, with either handedness."""
    contrast = rings - np.median(rings, axis=1, keepdims=True)
    contrast /= np.sqrt(noise ** 2 + np.mean(contrast ** 2, axis=1, keepdims=True))
    tracks = contrast[np.arange(len(rings))[None, :, None], TRACKS]
    result = {}
    for region, rows in [('disk', slice(0, 12)), ('outer', slice(4, 16))]:
        # A bright knot on one ring cannot dominate the lower quartile of the track.
        arc = np.quantile(tracks[:, rows, :], 0.25, axis=1)
        plus, minus = np.split(arc[1:], 2)
        best_positive, best_negative = plus.max(), minus.max()
        result[f'arm_{region}_curved'] = max(best_positive, best_negative)
        result[f'arm_{region}_radial'] = arc[0].max()
        result[f'arm_{region}_handedness'] = abs(best_positive - best_negative)
        # Two approximately opposite ridges with the same pitch.
        opposite = np.roll(arc[1:], len(ANGLE) // 2, axis=-1)
        result[f'arm_{region}_pair'] = np.minimum(arc[1:], opposite).max()
    return result


def shifted_image(image, hue, blur):
    # Same hue quantisation and order as eda/elia/common.py in the shared split.
    if hue:
        h, s, v = image.convert('HSV').split()
        offset = round(hue * 256 / 360)
        image = Image.merge('HSV', (h.point(lambda x: (x + offset) % 256), s, v)).convert('RGB')
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(float(blur)))
    return image


def measure(image):
    # Midrange is HSV value minus half chroma, invariant to rotation of the hue.
    rgb = np.asarray(image, dtype=np.float32)
    light = 0.5 * (rgb.max(2) + rgb.min(2))
    light = light.reshape(128, 2, 128, 2).mean(axis=(1, 3))
    light = ndi.gaussian_filter(light, 1.25)
    sky = np.median(light[BORDER])
    light -= sky
    noise = max(1.0, 1.4826 * np.median(np.abs(light[BORDER])))
    core = ndi.gaussian_filter(light, 2.0) * np.exp(-CENTRAL / (2 * 12 ** 2))
    cy, cx = np.unravel_index(core.argmax(), core.shape)
    # Per-image sky noise levels with a higher isophote for the centroid and disk axes.
    peak = max(light[cy, cx], noise)
    thresholds = [max(2.0 * noise, 0.16 * peak), 3.0 * noise, 1.5 * noise]
    masks = []
    for level in thresholds:
        labels, _ = ndi.label(light >= level, structure=FOOTPRINT)
        component = labels[cy, cx]
        if component:
            masks.append(ndi.binary_fill_holes(labels == component))
        else:
            masks.append((Y - cy) ** 2 + (X - cx) ** 2 <= 2)

    inner = masks[0]
    weights = (np.maximum(light[inner], 0) + 1)
    coordinates = np.stack([Y[inner], X[inner]])
    centre = np.average(coordinates, weights=weights, axis=1)
    centered = coordinates - centre[:, None]
    cov = (centered * weights) @ centered.T / weights.sum()
    eig, axes = np.linalg.eigh(cov + np.eye(2))
    axis_ratio = np.clip(np.sqrt(eig[0] / eig[1]), 0.35, 1.0)
    result = {'axis_ratio': axis_ratio}
    for name, mask in zip(('inner', 'mid', 'outer'), masks):
        yy, xx = np.nonzero(mask)
        ry, rx = np.rint(2 * centre[:, None] - [yy, xx]).astype(int)
        inside = (ry >= 0) & (ry < 128) & (rx >= 0) & (rx < 128)
        r = np.hypot(yy - centre[0], xx - centre[1])
        radius = np.sqrt(len(r) / np.pi)
        result[f'{name}_asym'] = 1 - mask[ry[inside], rx[inside]].sum() / len(r)
        result[f'{name}_drift'] = np.hypot(yy.mean() - centre[0], xx.mean() - centre[1]) / radius
        result[f'{name}_extent'] = np.percentile(r, 98) / radius
        result[f'{name}_log_area'] = np.log(len(r))
        rim = mask & ~ndi.binary_erosion(mask)
        result[f'{name}_perimeter'] = rim.sum() / radius

    # Follow log-spaced ellipses around the bright disk. A coherent arm keeps
    # a similar change of Fourier phase between adjacent rings as it winds.
    disk_radius = np.clip(np.sqrt(inner.sum() / (np.pi * axis_ratio)), 4, 35)
    radii = RADIAL_GRID * disk_radius
    circle = axes[:, 1:] * np.cos(ANGLE) + axes[:, :1] * axis_ratio * np.sin(ANGLE)
    points = centre[:, None, None] + radii[None, :, None] * circle[:, None, :]
    rings = ndi.map_coordinates(light, points, order=1, mode='nearest')
    result.update(arm_continuity(rings, noise))
    spectrum = np.fft.rfft(rings, axis=1) / rings.shape[1]
    for m in (1, 2, 3):
        z = spectrum[:, m] / (noise + np.maximum(spectrum[:, 0].real, 0))
        for name, part in [('disk', z[:8]), ('outer', z[8:])]:
            result[f'{name}_m{m}_amplitude'] = np.mean(abs(part))
            step = part[1:] * part[:-1].conj()
            result[f'{name}_m{m}_coherence'] = abs(step.sum()) / (abs(step).sum() + 1e-8)
    return result


def extract(row, data):
    split = 'test' if row.id.startswith('test_') else 'train'
    with Image.open(data / split / f'{row.id}.png') as source:
        image = source.convert('RGB')
    clean = measure(image)
    result = [{'id': row.id, 'view': 'clean', **clean}]
    if split == 'train':
        shifted = clean
        if row.hue_deg or row.blur_sigma:
            shifted = measure(shifted_image(image, row.hue_deg, row.blur_sigma))
        result.append({'id': row.id, 'view': 'shifted', **shifted})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--shared', type=Path, default=Path('shared'))
    parser.add_argument('--out', type=Path, default=Path('outputs/B_disturbed_structure'))
    parser.add_argument('--test', action='store_true', help='extract test instead of clean and shifted validation')
    args = parser.parse_args()
    if args.test:
        table = pd.read_csv(args.data / 'sample_submission.csv')[['id']]
    else:
        folds = pd.read_csv(args.shared / 'folds.csv')
        plan = pd.read_csv(args.shared / 'val_shift_plan.csv').set_index('id')
        assert plan.index.is_unique and folds.id.is_unique
        table = plan.loc[folds.id].reset_index()
    records = []
    for row in table.itertuples():
        records.extend(extract(row, args.data))
    args.out.mkdir(parents=True, exist_ok=True)
    name = 'test_features.csv' if args.test else 'oof_features.csv'
    pd.DataFrame(records).to_csv(args.out / name, index=False)
    print(args.out / name, len(records), 'rows')


if __name__ == '__main__':
    main()
