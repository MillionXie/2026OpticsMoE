"""Real CPU optical forward, exact zero replay and restart checks for the offset cohort."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import train
from . import train_corner_offset as worker
from .corner_offset import CornerOffsetLG


class OpticalWorkerTest(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, self.old_threads)
        gen = torch.Generator().manual_seed(8)
        self.split = (
            torch.rand(3, 224, 224, generator=gen),
            torch.tensor([0, 2, 1]),
            np.array(['a', 'b', 'c']),
        )
        self.data = {s: self.split for s in worker.SPLITS}
        self.dev = torch.device('cpu')

    def make(self, mode='offset'):
        torch.manual_seed(37)
        return CornerOffsetLG(mode, 8)

    def test_original_model_and_two_zero_offset_paths(self):
        cfg = worker.configuration('kather', 37, 'offset')
        model = self.make()
        torch.manual_seed(37)
        ref = train.build_model('fixed', 8)
        for k, p in ref.named_parameters():
            self.assertTrue(torch.equal(model.state_dict()[k], p))
        with TemporaryDirectory() as d:
            target = Path(d) / 'orig.npz'
            train.evaluate(ref, self.split, 2, self.dev, target)
            q = worker.verify_exact_zero(ref, model, self.split, 2, self.dev, target)
            self.assertTrue(q['archived_reference_replay']['probabilities_bitwise_equal'])
            self.assertTrue(all(q['current_same_device_bitwise'].values()))
            with torch.no_grad():
                model.offset_bias.fill_(0.03)
            with self.assertRaisesRegex(ValueError, 'Zero displacement changed'):
                worker.verify_exact_zero(ref, model, self.split, 2, self.dev, target)
            a, b = worker.final_split(model, self.split, cfg, self.dev, Path(d), 'test')
            self.assertEqual(a['n'], b['n'])
            with np.load(Path(d) / 'predictions_test.npz') as f:
                self.assertTrue(np.array_equal(f['zero_positions'], f['corners']))
                self.assertTrue(np.array_equal(f['zero_power'], f['power']))
                self.assertTrue(np.any(f['scores'] != f['zero_scores']))

    def test_checkpoint_restores_learned_offsets_history_and_rng(self):
        cfg = worker.configuration('kather', 37, 'offset')
        cfg.update(expected_counts=dict.fromkeys(worker.SPLITS, 3), batch=2)
        with TemporaryDirectory() as d:
            left, right = Path(d) / 'left', Path(d) / 'right'
            left.mkdir()
            right.mkdir()
            for dest, epoch in ((left, 2), (right, 1), (right, 2)):
                worker.fit_and_finalize(
                    Namespace(out=dest, to_epoch=epoch, finalize=False),
                    self.make(),
                    cfg,
                    self.data,
                    'cpu_trial',
                    self.dev,
                )
                self.assertEqual(worker.read(dest / 'status.json')['state'], 'stage_complete')
            a, b = [worker.load_pt(x / 'last_checkpoint.pt') for x in (left, right)]
            self.assertEqual(a['shuffle_rng_state'], b['shuffle_rng_state'])
            self.assertEqual(len(a['optimizer']['param_groups']), 3)
            self.assertEqual([x['train_steps'] for x in b['history']], [2, 2])
            self.assertTrue(all(torch.equal(v, b['model'][k]) for k, v in a['model'].items()))
            self.assertGreater(
                sum(v.abs().max().item() for k, v in a['model'].items() if k not in worker.COMMON), 0.0
            )
            self.assertEqual(a['selected_best']['epoch'], b['selected_best']['epoch'])
            for dest in (left, right):
                # Match the config/metadata sidecars normally committed in run().
                train.write(dest / 'config.json', cfg)
                train.write(dest / 'metadata.json', {'cpu_test': True})
                worker.fit_and_finalize(
                    Namespace(out=dest, finalize=True), self.make(), cfg, self.data, 'cpu_trial', self.dev
                )
                hashes = worker.read(dest / 'manifest.json')
                self.assertTrue(all(train.sha256(dest / n) == s for n, s in hashes.items()))
            with np.load(left / 'predictions_test.npz') as x, np.load(right / 'predictions_test.npz') as y:
                self.assertTrue(all(np.array_equal(x[k], y[k]) for k in x.files))


if __name__ == '__main__':
    unittest.main()
