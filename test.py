import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from datasets import create_dataset
from models import build_MixerCSeg as build_model
from main import get_args_parser
from research.damage_analysis import analyze_damage


def parse_args():
    parser = argparse.ArgumentParser(
        'MixerCSeg Research Inference', parents=[get_args_parser()]
    )
    parser.add_argument('--checkpoint', required=True, type=Path,
                        help='Path to the original pretrained checkpoint')
    parser.add_argument('--results_dir', required=True, type=Path,
                        help='Directory for predicted and ground-truth masks')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Optional limit for a short GPU smoke test')
    parser.add_argument('--damage_threshold', type=float, default=0.5,
                        help='Threshold on per-image max-normalized mask scores')
    args = parser.parse_args()
    if not math.isfinite(args.damage_threshold) or not 0 < args.damage_threshold <= 1:
        parser.error('--damage_threshold must be in (0, 1]')
    args.phase = 'test'
    args.batch_size = 1
    args.serial_batches = True
    if args.max_samples is not None and args.max_samples < 1:
        parser.error('--max_samples must be positive')
    if not Path(args.dataset_path).is_dir():
        parser.error(f'Dataset directory not found: {args.dataset_path}')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    return args


def normalize_mask(mask):
    """Preserve upstream per-image maximum scaling; handle empty masks."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError('Expected a non-empty two-dimensional mask')
    if not np.isfinite(mask).all() or np.any(mask < 0):
        raise ValueError('Mask contains non-finite or negative values')
    maximum = np.max(mask)
    if maximum == 0:
        return np.zeros(mask.shape, dtype=np.uint8)
    # OpenCV originally converted the floating-point image to uint8 on write.
    return np.rint(np.clip(255 * (mask / maximum), 0, 255)).astype(np.uint8)


def save_mask(path, mask):
    if not cv2.imwrite(str(path), normalize_mask(mask)):
        raise OSError(f'Could not write mask: {path}')


def save_damage_report(path, image_name, prediction, threshold):
    # Analyze the same 8-bit mask saved for the original evaluation.
    scores = normalize_mask(prediction).astype(np.float64) / 255.0
    report = {
        'image_id': image_name,
        'score_representation': 'per_image_max_scaled_uint8',
        'damage': analyze_damage(scores, threshold),
        'physical_scale_mm_per_pixel': None,
        'loading_conditions': None,
        'material_properties': None,
        'inspection_history': None,
    }
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('Use a CUDA device for the original MixerCSeg model')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; run on the lab GPU server')
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f'GPU {device.index} is not visible to this process')
    # Also set the current logical GPU for upstream CUDA-dependent operations.
    if device.index is not None:
        torch.cuda.set_device(device)

    test_dl = create_dataset(args)
    if len(test_dl) == 0:
        raise ValueError('No test samples found; check dataset layout')
    if args.results_dir.exists() and any(args.results_dir.iterdir()):
        raise FileExistsError(f'Use an empty results directory: {args.results_dir}')
    args.results_dir.mkdir(parents=True, exist_ok=True)

    reports_dir = args.results_dir / "damage_reports"
    reports_dir.mkdir()

    model, _ = build_model(args)
    # Load only trusted checkpoints. CPU staging avoids an extra GPU copy.
    state_dict = torch.load(str(args.checkpoint), map_location='cpu')
    model.load_state_dict(state_dict['model'], strict=True)
    del state_dict
    model.to(device)
    model.eval()
    print(f'Model loaded on {device}', flush=True)

    processed = 0
    seen = set()
    with torch.no_grad():
        for data in test_dl:
            x = data['image'].to(device)
            out = model(x)
            target = data['label'][0, 0, ...].cpu().numpy()
            prediction = out[0, 0, ...].cpu().numpy()
            root_name = Path(data['A_paths'][0]).stem
            if root_name in seen:
                raise ValueError(f'Duplicate image filename: {root_name}')
            if target.shape != prediction.shape:
                raise ValueError(f'Mask shape mismatch for {root_name}: '
                                 f'{target.shape} vs {prediction.shape}')
            save_mask(args.results_dir / f'{root_name}_lab.png', target)
            save_mask(args.results_dir / f'{root_name}_pre.png', prediction)
            save_damage_report(reports_dir / f'{root_name}.json',
                               root_name, prediction, args.damage_threshold)
            seen.add(root_name)
            processed += 1
            print(f'Processed {processed}: {root_name}', flush=True)
            if args.max_samples is not None and processed >= args.max_samples:
                break
    if processed == 0:
        raise RuntimeError('No images processed')
    print(f'Finished: {processed} images saved to {args.results_dir}')


if __name__ == '__main__':
    main()
