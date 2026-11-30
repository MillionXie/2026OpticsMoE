"""Regression checks on the paired route and displacement audit."""
import unittest

import numpy as np
import torch

from .audit_fourier_experts import (CORNERS, PAIRS, evaluate, evaluate_test, evaluate_val,
                                     permutation, shifted_positions)


class StubModel:
    def forward_with_route(self, amplitude, positions, power, capture, *, slots, diagnostics):
        # The predicted class reveals which first slot was actually applied.
        logits = torch.nn.functional.one_hot(slots[:, 0], num_classes=4).float()
        pre = torch.zeros(len(amplitude), 4).scatter(1, slots, power)
        return dict(logits=logits, positions=positions, power=power, router_capture=capture,
                    selected_slots=slots, pre_expert_power=pre, transmitted_power=pre * .9)


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.model = StubModel()
        self.fields = torch.zeros(8, 1)
        slots = np.array([[0, 2], [1, 3], [2, 3], [0, 3], [2, 1], [3, 1], [1, 0], [2, 0]])
        powers = np.linspace(.51, .89, len(slots), dtype=np.float32)
        weights = np.stack((powers, 1. - powers), axis=-1)
        capture = np.arange(len(slots), dtype=np.float32)
        labels = np.arange(len(slots)) % 4
        self.cfg = {'seed': 53, 'batch': 3}
        self.device = torch.device('cpu')
        self.metrics, result = evaluate(self.model, self.fields, labels, slots, weights, capture, 0, 3, self.device)
        self.route = dict(result, labels=labels, slot_indices=slots, router_capture=capture)

    def test_shuffle_preserves_joint_pair_and_power(self):
        delta, cases, order = evaluate_val(self.model, self.fields, self.route, self.cfg, self.metrics, self.device)
        natural, shuffled = cases['natural'], cases['shuffled']
        np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
        np.testing.assert_array_equal(order, permutation(len(order), self.cfg['seed']))
        self.assertTrue(delta['shuffle']['no_fixed_rows'])
        for feature in ('slots', 'power', 'positions'):
            np.testing.assert_array_equal(shuffled[feature], natural[feature][order])
        for slot_a, slot_b in PAIRS:
            row = cases[f'E{slot_a+1}+E{slot_b+1}']
            self.assertTrue((row['slots'] == (slot_a, slot_b)).all())
            self.assertTrue((row['power'] == .5).all())
            self.assertTrue((row['predictions'] == slot_a).all())
        self.assertEqual(delta['natural_vs_shuffled']['net'], delta['shuffled']['correct'] - delta['natural']['correct'])

    def test_challenge_only_moves_selected_slots(self):
        result, cases = evaluate_test(self.model, self.fields, self.route, self.cfg, self.metrics, self.device)
        self.assertEqual(result['zero_equivalence']['prediction_mismatches'], 0)
        slots = self.route['slot_indices']
        for shift in (0, 3, 8):
            row = cases[str(shift)]
            np.testing.assert_array_equal(row['positions'], shifted_positions(slots, shift))
            self.assertTrue((np.abs(row['positions'] - CORNERS[slots]) == shift).all())
            np.testing.assert_array_equal(row['power'], self.route['power'])
            np.testing.assert_array_equal(row['predictions'], self.route['predictions'])


if __name__ == '__main__':
    unittest.main()
