"""Exercise pairing audit independently of an available GPU run."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from LightGenV2.tasks.t24_continuous_spatial_routing.report_position_alignment import (
    analyze, page, read_json, sha, write_json,
)


SOURCE = '9' * 40
LABELS = np.array([0, 1, 0, 1])
IDS = np.array(['first', 'second', 'third', 'fourth'])
CORNERS = np.broadcast_to(np.array([[0, 0], [254, 254]], np.float32), (4, 2, 2))
SLOTS = np.broadcast_to([0, 3], (4, 2))
NORMAL = CORNERS + np.where(CORNERS == 0, np.float32(0.5), np.float32(-0.5))
POWER = np.broadcast_to(np.array([.65, .35], np.float32), (4, 2))


def metric(prediction):
    correct = int((LABELS == prediction).sum())
    confusion = np.bincount(2 * LABELS + prediction, minlength=4).reshape(2, 2)
    return dict(n=4, correct=correct, accuracy=correct/4, confusion=confusion.tolist(),
                cross_entropy=.4, prediction_disagreements_from_parent=0, max_probability_delta_from_parent=0.)


def seal(folder):
    files = {p.name: sha(p) for p in folder.iterdir() if p.name not in {'manifest.json', 'status.json'}}
    write_json(folder / 'manifest.json', files)
    return files


def fixture(tmp):
    runs = tmp / 'study'
    parent = tmp / 'original' / 'kather_s37_recoverable_offset'
    runs.mkdir()
    parent.mkdir(parents=True)
    profile = dict(parent_cohort='original', parent_source=SOURCE, fixed_epochs=1, datasets=['kather'], seeds=[37],
                   modes=['absolute', 'local'], gpu_uuids={'37': 'GPU-example'}, test_inward_shifts_px_per_axis=[0, 3, 8],
                   training=dict(batch=2, jitter_probability=.5, jitter_max_px_per_axis=4.))
    write_json(tmp / 'config.json', profile)
    write_json(runs / 'cohort_status.json', dict(state='complete', epoch=1, source_commit=SOURCE))
    data_identity = dict(raw_cache='test')
    parent_test = metric(LABELS)
    write_json(parent / 'config.json', dict(seed=37, mode='recoverable_offset', num_classes=2,
                                           expected_counts=dict(train=4, val=4, test=4)))
    write_json(parent / 'metadata.json', dict(source_commit=SOURCE, gpu_uuid='GPU-example', data=data_identity))
    (parent / 'best_checkpoint.pt').write_bytes(b'original checkpoint')
    parent_sha = sha(parent / 'best_checkpoint.pt')
    lock = dict(source_commit=SOURCE, selected_epoch=180, best_checkpoint_sha256=parent_sha, TEST_selection_calls=0)
    write_json(parent / 'selection_lock.json', lock)
    write_json(parent / 'result.json', dict(lock, test=parent_test))
    for split in ('train', 'val', 'test'):
        np.savez_compressed(parent / f'predictions_{split}.npz', ids=IDS, labels=LABELS,
                            positions=NORMAL, corners=CORNERS, slots=SLOTS, power=POWER)
    manifest = seal(parent)
    root_metadata = dict(parent_sha256=parent_sha, parent_manifest_sha256=sha(parent / 'manifest.json'),
                         parent_source=SOURCE, parent_epoch=180, parent_test=parent_test,
                         gpu_uuid='GPU-example', data=data_identity, dataset='kather', seed=37, source_commit=SOURCE,
                         profile_sha256=sha(tmp / 'config.json'),
                         parent_prediction_sha256={s: manifest[f'predictions_{s}.npz'] for s in ('train', 'val', 'test')})
    rng = np.random.default_rng(37)
    order = rng.permutation(4)
    shifts = rng.uniform(0., 4., size=(4, 1, 2)).astype(np.float32)
    shifted = rng.random(4) < .5
    shifts[~shifted] = 0.
    history = [dict(epoch=0, validation=metric(LABELS)),
               dict(epoch=1, validation=dict(metric(LABELS), cross_entropy=.2), train_n=4, train_steps=2,
                    online_train_correct=3, train_loss=.35, jittered_samples=int(shifted.sum()),
                    order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                    jitter_sha256=hashlib.sha256(shifts.tobytes()).hexdigest())]
    for mode in ('absolute', 'local'):
        folder = runs / f'kather_s37_{mode}'
        folder.mkdir()
        write_json(folder / 'config.json', dict(profile, dataset='kather', seed=37, mode=mode, actual_command=['fixture']))
        write_json(folder / 'metadata.json', dict(root_metadata, mode=mode))
        write_json(folder / 'history.json', history)
        write_json(folder / 'status.json', dict(state='complete', epoch=1, selected_epoch=1))
        hashes = {}
        for kind in ('best', 'last'):
            file = folder / f'{kind}_checkpoint.pt'
            file.write_bytes(mode.encode())
            hashes[f'{kind}_sha256'] = sha(file)
        lock = dict(hashes, source_commit=SOURCE, selected_epoch=1, TEST_selection_calls=0)
        write_json(folder / 'selection_lock.json', lock)
        tests = {}
        for endpoint in ('last', 'selected'):
            tests[endpoint] = {}
            for shift in (0, 3, 8):
                positions = NORMAL + np.where(CORNERS == 0, np.float32(shift), np.float32(-shift))
                pred = np.array([0, 1, 1, 1]) if (mode == 'local' or shift == 0) else np.array([0, 1, 1, 0])
                scores = np.eye(2, dtype=np.float32)[pred]
                path = folder / f'{endpoint}_test_inward{shift}.npz'
                np.savez_compressed(path, ids=IDS, labels=LABELS, positions=positions, power=POWER,
                                    slots=SLOTS, predictions=pred, scores=scores)
                tests[endpoint][str(shift)] = metric(pred)
        write_json(folder / 'result.json', dict(lock, epoch=1, optimizer_steps=2, test=tests,
                                               train=history[1]['validation'], val=history[1]['validation']))
        seal(folder)
    return runs


class PositionAlignmentReportTest(TestCase):
    def test_paired_accuracy_and_render(self):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            report = analyze(fixture(tmp), tmp / 'config.json')
            scores = report['datasets']['kather'][37]['comparisons']['selected']['8']
            self.assertEqual(scores['local_minus_absolute']['corrected'], 1)
            self.assertEqual(scores['local_minus_absolute']['new_errors'], 0)
            self.assertEqual(scores['difference_in_differences_pp'], 25.)
            self.assertIn('配准多保留', page(report, tmp))
            self.assertTrue((tmp / 'kather_curves.svg').is_file())

    def test_reject_changed_schedule_even_if_resealed(self):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            runs = fixture(tmp)
            folder = runs / 'kather_s37_local'
            history = read_json(folder / 'history.json')
            history[-1]['jitter_sha256'] = '0' * 64
            write_json(folder / 'history.json', history)
            seal(folder)
            with self.assertRaisesRegex(ValueError, 'TRAIN order'):
                analyze(runs, tmp / 'config.json')

    def test_reject_changed_placement_even_if_resealed(self):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            runs = fixture(tmp)
            folder = runs / 'kather_s37_local'
            file = folder / 'selected_test_inward8.npz'
            with np.load(file, allow_pickle=False) as archive:
                contents = dict(archive)
            contents['positions'][0, 0, 0] -= 1.
            np.savez_compressed(file, **contents)
            seal(folder)
            with self.assertRaisesRegex(ValueError, 'wrong physical placement'):
                analyze(runs, tmp / 'config.json')
