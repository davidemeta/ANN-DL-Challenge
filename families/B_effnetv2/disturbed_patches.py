"""Frozen local EfficientNet features from the RGB image and its symmetric / residual components.

Run before eval_disturbed_patches.py. Uses generic ImageNet weights and the challenge train PNGs.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from scipy import ndimage as ndi

from disturbed_structure import BORDER, CENTRAL, X, Y, shifted_image

BACKBONE = 'tf_efficientnetv2_s.in21k_ft_in1k'


def image_pair(image):
    rgb = np.asarray(image.resize((128, 128), Image.Resampling.BOX), dtype=np.float32)
    light = 0.5 * (rgb.max(2) + rgb.min(2))
    light = ndi.gaussian_filter(light, 1.0)
    light -= np.median(light[BORDER])
    noise = max(1., 1.4826 * np.median(np.abs(light[BORDER])))
    core = ndi.gaussian_filter(light, 2.) * np.exp(-CENTRAL / (2 * 12 ** 2))
    cy, cx = np.unravel_index(core.argmax(), core.shape)
    # Refine the centre within the nucleus. This avoids artificial dipoles from
    # a one-pixel offset while preserving displacements of the outer disk.
    ramp = np.exp(-((Y - cy) ** 2 + (X - cx) ** 2) / (2 * 3 ** 2))
    weight = ramp * np.maximum(light - noise, 0)
    if weight.sum() > 0:
        cy, cx = np.sum(Y * weight) / weight.sum(), np.sum(X * weight) / weight.sum()
    offset = (63.5 - cy, 63.5 - cx)
    centred = ndi.shift(light, offset, order=1, mode='constant')
    opposite = centred[::-1, ::-1]
    symmetric = np.minimum(centred, opposite)
    excess = np.maximum(centred - opposite, 0)
    # Every channel has the same sky-referenced stretch. The third channel
    # retains the location of the brighter side of an unmatched structure.
    components = np.stack([centred, symmetric, excess], axis=-1)
    contrast = np.arcsinh(components / (2 * noise)).clip(0, 4) / 4
    rgb = ndi.shift(rgb, (*offset, 0), order=1, mode='nearest') / 255
    return np.stack([rgb, contrast]).astype(np.float32)


@torch.inference_mode()
def encode(images, encoder, device, mean, std):
    # B x 2 alternatives x 3 channels. Two orientations reduce filter direction bias.
    x = torch.from_numpy(np.stack(images)).to(device).flatten(0, 1).permute(0, 3, 1, 2)
    x = (x - mean) / std
    vectors = []
    for view in (x, x.transpose(2, 3)):
        z = encoder.bn1(encoder.conv_stem(view.contiguous(memory_format=torch.channels_last)))
        parts = []
        for stage, block in enumerate(encoder.blocks[:4]):
            z = block(z)
            if stage in (2, 3):
                h, w = z.shape[-2:]
                ys, xs = np.ogrid[:h, :w]
                radius = np.hypot((ys + 0.5) / h - 0.5, (xs + 0.5) / w - 0.5)
                for region in ((radius < 0.20), (radius >= 0.20) & (radius < 0.46)):
                    patches = z[:, :, torch.as_tensor(region, device=device)]
                    parts.extend([patches.mean(-1), patches.topk(max(1, patches.size(-1)//8)).values.mean(-1)])
        vectors.append(torch.cat(parts, 1))
    return torch.stack(vectors).mean(0).reshape(len(images), 2, -1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=Path('data'))
    ap.add_argument('--shared', type=Path, default=Path('shared'))
    ap.add_argument('--out', type=Path, default=Path('outputs/B_disturbed_structure'))
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    train = not args.test
    if train:
        ids = pd.read_csv(args.shared / 'folds.csv').id
        plan = pd.read_csv(args.shared / 'val_shift_plan.csv').set_index('id').loc[ids]
    else:
        ids = pd.read_csv(args.data / 'sample_submission.csv').id
        plan = pd.DataFrame({'hue_deg': 0, 'blur_sigma': 0}, index=ids)
    torch.set_num_threads(4)
    encoder = timm.create_model(BACKBONE, pretrained=True).eval().to(args.device, memory_format=torch.channels_last)
    cfg = encoder.pretrained_cfg
    mean, std = [torch.tensor(cfg[k], device=args.device).view(1, 3, 1, 1) for k in ('mean', 'std')]
    vectors, batch = [], []
    count = 0
    left, right = [], []
    split = 'train' if train else 'test'
    for img_id, row in plan.iterrows():
        with Image.open(args.data / split / f'{img_id}.png') as src:
            image = src.convert('RGB')
        left.append(count)
        count += 1
        batch.append(image_pair(image))
        if row.hue_deg or row.blur_sigma:
            right.append(count)
            batch.append(image_pair(shifted_image(image, row.hue_deg, row.blur_sigma)))
            count += 1
        else:
            right.append(left[-1])
        if len(batch) >= 12:
            vectors.append(encode(batch, encoder, args.device, mean, std))
            batch.clear()
    if batch:
        vectors.append(encode(batch, encoder, args.device, mean, std))
    features = np.concatenate(vectors)
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(ids=ids.to_numpy(dtype=str), clean=features[left])
    if train:
        result['shifted'] = features[right]
    destination = args.out / ('oof_patches.npz' if train else 'test_patches.npz')
    np.savez_compressed(destination, **result)
    print(destination, result['clean'].shape)


if __name__ == '__main__':
    main()
