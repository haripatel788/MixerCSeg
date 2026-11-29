import json
import unittest
import numpy as np
from research.damage_analysis import analyze_damage


class DamageAnalysisTests(unittest.TestCase):
    def test_empty_damage(self):
        result = analyze_damage(np.zeros((10, 10)))
        self.assertFalse(result['crack_detected'])
        self.assertEqual(result['connected_regions_8'], 0)
        self.assertIsNone(result['bounding_box'])

    def test_horizontal(self):
        mask = np.zeros((10, 10)); mask[3, 2:7] = 1
        r = analyze_damage(mask)
        self.assertEqual(r['crack_pixels'], 5)
        self.assertEqual(r['crack_area_percent'], 5)
        self.assertEqual(r['bounding_box'], dict(x=2, y=3, width_px=5, height_px=1))
        self.assertAlmostEqual(r['dominant_orientation_deg'], 0)
        json.dumps(r, allow_nan=False)

    def test_vertical(self):
        self.assertAlmostEqual(analyze_damage(np.ones((5, 1)))['dominant_orientation_deg'], 90)

    def test_diagonal(self):
        r = analyze_damage(np.eye(5))
        self.assertEqual(r['connected_regions_8'], 1)
        self.assertAlmostEqual(r['dominant_orientation_deg'], 45)

    def test_separate_regions(self):
        mask = np.zeros((5, 5)); mask[0, 0] = mask[4, 4] = 1
        self.assertEqual(analyze_damage(mask)['connected_regions_8'], 2)

    def test_isotropic(self):
        self.assertIsNone(analyze_damage(np.ones((5, 5)))['dominant_orientation_deg'])

    def test_threshold(self):
        self.assertEqual(analyze_damage([[0.49, 0.5, 0.9]])['crack_pixels'], 2)

    def test_invalid(self):
        for mask in ([], [[np.nan]], [[255]], [[[1]]]):
            with self.assertRaises(ValueError):
                analyze_damage(mask)
        with self.assertRaises(ValueError):
            analyze_damage([[0]], threshold=0)


if __name__ == '__main__':
    unittest.main()
