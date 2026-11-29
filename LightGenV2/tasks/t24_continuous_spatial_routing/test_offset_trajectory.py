"""Ensure boundary and motion telemetry cannot silently perturb or miscount optical training."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import train_corner_offset as worker
from .corner_offset import CornerOffsetLG
from .train_offset_trajectory import Trajectory, movement


class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, self.threads)
        fields = torch.rand(4, 224, 224, generator=torch.Generator().manual_seed(91))
        split = fields, torch.tensor([1, 0, 3, 2]), np.array(['a', 'b', 'c', 'd'])
        self.inputs = dict.fromkeys(worker.SPLITS, split)
        self.cfg = worker.configuration('kather', 37, 'offset')
        self.cfg.update(expected_counts=dict.fromkeys(worker.SPLITS, 4), batch=2)
        self.dev = torch.device('cpu')

    @staticmethod
    def model(mode):
        torch.manual_seed(37)
        return CornerOffsetLG(mode, 8)

    def test_legacy_observer_preserves_full_optical_update_and_optimizer(self):
        ordinary = self.model('offset')
        watched = self.model('offset')
        original_opt, trace_opt = [worker.optimizer_for(m, self.cfg) for m in (ordinary, watched)]
        plain = worker.train_epoch(ordinary, original_opt, self.inputs, self.cfg, np.random.default_rng(37), self.dev)
        row = Trajectory.epoch(watched, trace_opt, self.inputs, self.cfg, np.random.default_rng(37), self.dev, 1)
        trace = row.pop('offset_trajectory')
        self.assertEqual(plain, row)
        self.assertTrue(all(torch.equal(p, watched.state_dict()[n]) for n, p in ordinary.state_dict().items()))
        for before, after in zip(original_opt.state.values(), trace_opt.state.values()):
            self.assertTrue(all(torch.equal(before[k], after[k]) for k in before))
        self.assertEqual(trace['images'], 4)
        self.assertEqual(trace['batches'], 2)
        self.assertEqual(sum(x['beams'] for x in trace['by_slot']), 8)
        self.assertEqual(trace['minibatches'][0]['moving_images'], 0)
        self.assertGreater(trace['first_batch_gradient_norms']['offsets'], 0.)
        self.assertEqual(trace['first_gradient_batch'], 1)
        self.assertEqual(trace['parameters_end'], trace['minibatches'][-1]['parameters_after'])
        self.assertEqual(Trajectory.evaluate(watched, self.inputs['val'], 2, self.dev)['frozen_movement']['images'], 4)

    def test_same_real_fields_show_inward_pressure_even_when_legacy_gradient_dead(self):
        traces = {}
        for mode in ('offset', 'recoverable_offset'):
            model = self.model(mode)
            with torch.no_grad():
                model.offset_bias.fill_(-.05)
            cfg = dict(self.cfg, mode=mode)
            row = Trajectory.epoch(model, worker.optimizer_for(model,cfg), self.inputs, cfg,
                                   np.random.default_rng(37), self.dev, 1)
            traces[mode] = row['offset_trajectory']
        for r in traces.values():
            self.assertEqual(r['moving_images'], 0)
            self.assertEqual(r['below_lower_axes'], 16)
            self.assertGreater(r['blocked_lower_axes_with_inward_descent'], 0)
        self.assertEqual(traces['offset']['zero_offset_gradient_batches'], 2)
        self.assertIsNone(traces['offset']['last_gradient_batch'])
        self.assertEqual(traces['offset']['parameters_start'], traces['offset']['parameters_end'])
        self.assertGreater(traces['recoverable_offset']['max_offset_gradient_l2'], 0.)
        self.assertNotEqual(traces['recoverable_offset']['parameters_start'], traces['recoverable_offset']['parameters_end'])
        self.assertEqual(traces['offset']['minibatches'][0]['blocked_lower_axes_with_inward_descent'],
                         traces['recoverable_offset']['minibatches'][0]['blocked_lower_axes_with_inward_descent'])

    def test_final_locked_archive_and_resumed_trajectories(self):
        cfg = dict(self.cfg, mode='recoverable_offset', fixed_epochs=2)
        with TemporaryDirectory() as tmp:
            left, right = Path(tmp)/'left', Path(tmp)/'right'
            left.mkdir()
            right.mkdir()
            for directory, target in ((left,2), (right,1), (right,2)):
                worker.fit_and_finalize(Namespace(out=directory, to_epoch=target, finalize=False),
                                        self.model(cfg['mode']), cfg, self.inputs, 'test', self.dev, Trajectory)
            states = [worker.load_pt(d/'last_checkpoint.pt') for d in (left,right)]
            for epoch in range(2):
                r1, r2 = [s['history'][epoch] for s in states]
                self.assertEqual(r1['offset_trajectory'], r2['offset_trajectory'])
                self.assertEqual(r1['validation']['frozen_movement'], r2['validation']['frozen_movement'])
                self.assertEqual('minibatches' in r1['offset_trajectory'], epoch==0)
            self.assertTrue(all(torch.equal(p, states[1]['model'][k]) for k,p in states[0]['model'].items()))
            worker.train.write(right/'metadata.json', {'test':True})
            worker.train.write(right/'config.json', cfg)
            worker.fit_and_finalize(Namespace(out=right, finalize=True), self.model(cfg['mode']),
                                    cfg, self.inputs, 'test', self.dev, Trajectory)
            self.assertEqual(worker.read(right/'selection_lock.json')['TEST_selection_calls'], 0)
            self.assertTrue((right/'predictions_test.npz').is_file())
            self.assertEqual(worker.read(right/'manifest.json')['history.json'], worker.train.sha256(right/'history.json'))

    def test_euclidean_image_cutoff_not_beam_count(self):
        offsets = np.array([[[0.,0.],[0.,0.]], [[.8,.8],[1.,0.]], [[.2,0.],[0.,0.]]])
        m = movement(offsets)
        self.assertEqual((m['images'],m['moving_images'],m['images_ge1']), (3,2,1))
        self.assertAlmostEqual(m['max_px'], np.hypot(.8,.8))


if __name__ == '__main__':
    unittest.main()
