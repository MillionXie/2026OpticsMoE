import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from LightGenV2.tasks.t24_continuous_spatial_routing.report_corner_offset import (
    CORNERS,
    SEEDS,
    image_examples,
    image_rows,
    explorer_page,
    paired_effect,
    summarize_shift,
    verify_predictions,
)


def predictions():
    labels = np.array([0, 1, 2, 3, 4, 5])
    before = np.array([1, 1, 2, 4, 5, 5])
    after = np.array([0, 2, 2, 5, 4, 5])
    slots = np.tile([0, 3], (6, 1))
    base = CORNERS[slots].astype(np.float32)
    pos = base.copy()
    pos[:, 0, 0] += [8, 1, 0, 16, 0.5, 4]
    power = np.tile([0.7, 0.3], (6, 1))
    capture = np.full(6, 0.08)
    return dict(
        ids=np.array(list('abcdef')),
        labels=labels,
        slots=slots,
        power=power,
        zero_power=power.copy(),
        corners=base,
        positions=pos,
        zero_positions=base.copy(),
        offsets=pos - base,
        router_capture=capture,
        zero_router_capture=capture.copy(),
        scores=np.eye(8)[after],
        zero_scores=np.eye(8)[before],
        predictions=after,
        zero_predictions=before,
    )


class TestCornerOffsetReport(unittest.TestCase):
    def test_paired_effects_thresholds_and_calibration(self):
        z = predictions()
        fixed = {**z, 'predictions': z['labels']}
        s, examples, dist, outcome = summarize_shift(z, fixed, list('ABCDEFGH'), 37)
        self.assertEqual(s['all_images']['net_correct'], 1)
        self.assertEqual(s['primary_moved_ge1']['n'], 4)
        self.assertEqual(s['primary_moved_ge1']['corrected'], 1)
        self.assertEqual(s['primary_moved_ge1']['harmed'], 1)
        self.assertEqual(s['primary_moved_ge1']['net_correct'], 0)
        self.assertEqual(s['compared_to_retrained_fixed']['net_correct'], -2)
        self.assertEqual(sum(t['n'] for t in s['displacement_bins'].values()), 6)
        self.assertEqual(s['cumulative_displacement']['ge8']['n'], 2)
        self.assertEqual(s['cumulative_displacement']['ge16']['n'], 1)
        self.assertIsNone(s['slots'][1]['dy_px'])
        self.assertGreater(s['slots'][0]['dy_px']['sd'], 0)
        self.assertEqual(s['slots'][3]['dy_px']['sd'], 0)
        self.assertEqual(
            {(e['outcome'], e['id']) for e in examples},
            {('corrected', 'a'), ('harmed', 'b'), ('both_correct', 'f'), ('both_wrong', 'd')},
        )
        rows = list(image_rows('blood', 37, 'test', z, fixed, dist, outcome, list('ABCDEFGH')))
        self.assertEqual(rows[0]['beam1_slot'], 1)
        self.assertEqual(rows[0]['max_distance_px'], 8)
        self.assertEqual(rows[1]['offset_prediction'], 2)
        self.assertIsNone(paired_effect(outcome, np.zeros(6, dtype=bool))['delta_pp'])

    def test_intervention_integrity(self):
        z = predictions()
        changes = [
            ('zero_power', (1, 0), 0.99),
            ('zero_positions', (1, 0, 0), 3),
            ('slots', (0, 0), 3),
            ('offsets', (2, 0, 0), 1),
            ('positions', (2, 0, 0), 40),
            ('scores', (3, 0), float('nan')),
        ]
        for field, index, new in changes:
            with self.subTest(field=field):
                bad = copy.deepcopy(z)
                bad[field][index] = new
                with self.assertRaises(ValueError):
                    verify_predictions(bad, 'offset', 6)
        with self.assertRaises(ValueError):
            verify_predictions(z, 'fixed', 6)

    def test_same_image_order_and_empty_examples(self):
        z = predictions()
        bad = {**z, 'ids': z['ids'][::-1]}
        with self.assertRaises(ValueError):
            summarize_shift(z, bad, list('ABCDEFGH'), 53)
        static = dict(
            z,
            positions=z['corners'],
            offsets=np.zeros_like(z['positions']),
            predictions=z['zero_predictions'],
            scores=z['zero_scores'],
        )
        self.assertTrue((verify_predictions(static, 'fixed', 6) == 0).all())
        s, e, _, _ = summarize_shift(static, static, list('ABCDEFGH'), 53)
        self.assertEqual(e, [])
        self.assertEqual(s['primary_moved_ge1']['n'], 0)

    def test_explorer_and_pictures_bind_original_ids(self):
        z = predictions()
        classes = list('ABCDEFGH')
        rows = []
        chosen = []
        for seed in SEEDS:
            s, e, dist, outcome = summarize_shift(z, z, classes, seed)
            rows.extend(image_rows('kather', seed, 'test', z, z, dist, outcome, classes))
            chosen.extend(e)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            fn = p / 'test.html'
            explorer_page('kather', rows, classes, fn, 'all.csv')
            self.assertIn('all.csv', fn.read_text(encoding='utf8'))
            self.assertIn('新增错误', fn.read_text(encoding='utf8'))
            ids = z['ids'][::-1]

            def imagepack(labels):
                np.savez(
                    p / 'kather.npz',
                    ids=ids,
                    labels=labels,
                    images=np.zeros((6, 16, 16, 3), np.uint8),
                    source_archive_sha256='47756bfdb12c48870e8738dd601c7dfe8b116050399e69f4fe8b7bf082387f44',
                )

            imagepack(z['labels'][::-1])
            data = image_examples(p, 'kather', chosen, rows, classes, p)
            self.assertEqual(len(data['figures']), 2)
            self.assertEqual(data['file_sha256'], hashlib.sha256((p / 'kather.npz').read_bytes()).hexdigest())
            imagepack(z['labels'])
            with self.assertRaises(ValueError):
                image_examples(p, 'kather', chosen, rows, classes, p)


if __name__ == '__main__':
    unittest.main()
