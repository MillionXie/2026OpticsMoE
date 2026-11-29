import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import audit_corner_offset_population as audit
from .audit_corner_offset_fields import measure_field


class TestPopulationCentroids(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.renderer = audit.model.SpatialRoutingLG('fixed').eval()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_grouped_active_beams_match_independent_entrance_replay(self):
        px = np.random.default_rng(11).integers(5, 200, size=(3, 47, 47, 3), dtype=np.uint8)
        anchors = np.tile([[0., 254.], [254., 0.]], (3, 1, 1)).astype(np.float32)
        pos = anchors.copy()
        pos[0, 0] += [1.2, -7.5]
        pos[0, 1] += [-16, 3]
        pos[2, 1] += [-.25, .6]
        delta, budget = audit.centroid_changes(self.renderer, px, pos, anchors, batch_size=2)
        self.assertEqual(budget['unit_gate_face_renders'], 6)
        self.assertEqual(budget['exact_equal_placement_beams'], 3)
        self.assertEqual(budget['original_image_encode_presentations'], 2)
        for i in range(3):
            expected = measure_field(self.renderer, audit.models.encode(torch.from_numpy(px[i:i+1])),
                                     torch.from_numpy(pos[i]), torch.from_numpy(anchors[i]), torch.tensor([.75, .25]))
            np.testing.assert_allclose(delta[i], [b['centroid_delta_yx_px'] for b in expected['beams']], atol=1e-8)
        singly, _ = audit.centroid_changes(self.renderer, px, pos, anchors, batch_size=1)
        np.testing.assert_allclose(singly, delta, atol=1e-8)
        np.testing.assert_array_equal(delta[1], 0)

    def test_identical_commands_do_not_encode_or_allocate_faces(self):
        px = np.zeros((2, 12, 12, 3), dtype=np.uint8)
        coords = np.tile([[0., 254.], [254., 254.]], (2, 1, 1)).astype(np.float32)
        with patch.object(audit.models, 'encode', side_effect=AssertionError('Static population encoded')):
            delta, budget = audit.centroid_changes(self.renderer, px, coords, coords, batch_size=1)
        np.testing.assert_array_equal(delta, 0)
        self.assertEqual(budget['unique_images_encoded'], 0)
        self.assertEqual(budget['unit_gate_face_renders'], 0)
        self.assertEqual(budget['exact_equal_placement_beams'], 4)

    def test_actual_vs_nominal_thresholds_use_unrounded_vectors_and_paired_predictions(self):
        y = np.array([1, 1, 1, 1, 1])
        z = dict(labels=y, zero_predictions=np.array([0, 1, 0, 0, 1]), predictions=np.array([1, 0, 0, 1, 1]))
        nom = np.zeros((5, 2, 2))
        act = nom.copy()
        nom[:, 0, 0] = [.99999, 1.01, 8, 16, 0]
        act[:, 1, 1] = [1., .9999999, 7.9, 16, 0]
        stats, outcome, nmax, amax = audit.statistics(z, nom, act)
        self.assertEqual(stats['commanded']['ge1']['n'], 3)
        self.assertEqual(stats['centroid']['ge1']['n'], 3)
        self.assertEqual(stats['centroid']['ge1']['corrected'], 2)
        self.assertEqual(stats['centroid']['ge1']['harmed'], 0)
        self.assertEqual(stats['actual_vs_commanded_ge1']['actual_only'], 1)
        self.assertEqual(stats['actual_vs_commanded_ge1']['commanded_only'], 1)
        self.assertEqual(stats['actual_vs_commanded_ge1']['actual_within_tolerance_of_cutoff'], 2)
        self.assertEqual(stats['centroid']['ge8']['n'], 1)
        self.assertEqual(stats['centroid']['ge16']['n'], 1)
        z.update(ids=np.array(list('abcde')), slots=np.tile([0, 3], (5, 1)),
                 corners=np.tile([[0, 0], [254, 254]], (5, 1, 1)), power=np.tile([.75, .25], (5, 1)))
        rows = list(audit.csv_rows('blood', 37, dict(hashes=np.array(list('12345'))), z, z, nom, act,
                                   outcome, nmax, amax))
        self.assertEqual(len(rows), len(z['ids']))
        self.assertEqual(rows[1]['beam2_centroid_dx_px'], act[1, 1, 1])
        self.assertEqual(rows[1]['beam2_slot_1based'], 4)
        self.assertEqual(rows[1]['centroid_ge1_px'], 0)
        self.assertEqual(rows[1]['outcome'], 'harmed')


if __name__ == '__main__':
    unittest.main()
