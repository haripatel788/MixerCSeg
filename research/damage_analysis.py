"""CPU-only geometric descriptors of a binary or probability crack mask."""
import cv2
import numpy as np


def analyze_damage(mask, threshold=0.5):
    """Describe a 2-D mask in pixel coordinates; angles are axial, modulo 180."""
    scores = np.asarray(mask, dtype=np.float64)
    if scores.ndim != 2 or not scores.size:
        raise ValueError('Expected a nonempty 2-D mask')
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError('Mask must contain finite scores in [0, 1]')
    if not 0 < threshold <= 1:
        raise ValueError('Threshold must be in (0, 1]')
    binary = (scores >= threshold).astype(np.uint8)
    y, x = np.nonzero(binary)
    count = int(x.size)
    components, _ = cv2.connectedComponents(binary, connectivity=8)
    bbox = None
    angle = None
    if count:
        bbox = {'x': int(x.min()), 'y': int(y.min()),
                'width_px': int(x.max() - x.min() + 1),
                'height_px': int(y.max() - y.min() + 1)}
    if count >= 2:
        points = np.column_stack((x, y)).astype(float)
        centered = points - points.mean(axis=0)
        values, vectors = np.linalg.eigh(centered.T @ centered / count)
        if values[-1] > 0 and (values[-1] - values[0]) / values[-1] > 0.1:
            vx, vy = vectors[:, -1]
            angle = round(float(np.degrees(np.arctan2(vy, vx)) % 180), 4) % 180
    return {'mask_width_px': int(scores.shape[1]),
            'mask_height_px': int(scores.shape[0]),
            'threshold': float(threshold), 'crack_detected': bool(count),
            'crack_pixels': count,
            'crack_area_percent': round(100 * count / scores.size, 6),
            'connected_regions_8': int(components - 1),
            'bounding_box': bbox, 'dominant_orientation_deg': angle}
