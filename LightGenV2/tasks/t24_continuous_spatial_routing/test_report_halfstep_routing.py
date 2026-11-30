import hashlib
from pathlib import Path
import tempfile

import numpy as np
import pytest

from .report_corner_offset import sha, write_json
from .report_halfstep_routing import analyze, check_placement, page, swap_plan


PROFILE = dict(expert_size=224, stride=112, active_size=560, canvas_size=600,
               modes=['fixed', 'half_step'], seed=37, epochs=2, gpu_uuid='device',
               dataset_config='kather2016.json', training={'batch': 2})
DATA_CONFIG = dict(dataset='kather2016', expected_counts={'train': 4, 'val': 4, 'test': 4},
                   manifest_sha256='3'*64, index_sha256='5'*64,
                   source_archive_sha256='6'*64, raw_cache_sha256='7'*64)
POSITIONS = np.array([[[0, 0], [336, 336]], [[112, 0], [336, 224]],
                      [[0, 112], [336, 224]], [[0, 0], [336, 336]]], dtype=np.float32)
CORNERS = np.where(POSITIONS > 168, 336, 0)


def archive(path, mode, positions, predictions, **extra):
    labels = np.array([0, 1, 2, 3])
    scores = np.eye(8, dtype=np.float32)[predictions]
    np.savez_compressed(path, ids=np.array(['a', 'b', 'c', 'd']), labels=labels, positions=positions,
                        power=np.repeat([[.6, .4]], 4, axis=0), router_capture=np.ones(4),
                        scores=scores, predictions=np.asarray(predictions), **extra)
    correct = int((labels == predictions).sum())
    return dict(n=4, correct=correct, accuracy=correct/4, cross_entropy=.5 if mode == 'fixed' else .4)


def sealed_run(root, mode, profile_path, invalid_donor=False):
    folder = root / mode
    folder.mkdir()
    data_path = profile_path.parent / PROFILE['dataset_config']
    cfg = dict(DATA_CONFIG, epochs=2, seed=37, batch=2, num_classes=8, mode=mode,
               protocol_sha256=sha(profile_path), data_config_sha256=sha(data_path))
    data = dict(counts=cfg['expected_counts'], manifest_sha256=cfg['manifest_sha256'],
                index_sha256=cfg['index_sha256'], archive_sha256=cfg['source_archive_sha256'],
                raw_cache_sha256=cfg['raw_cache_sha256'])
    metadata = dict(mode=mode, config=cfg, source_commit='1'*40, source_sha256={'model.py': '2'*64},
                    data=data, dataset=cfg['dataset'],
                    gpu_uuid='device', parameter_count=683648, initial_state_sha256='4'*64)
    write_json(folder / 'config.json', cfg)
    write_json(folder / 'metadata.json', metadata)
    write_json(folder / 'status.json', dict(state='complete', epoch=2))
    for file in ('best_checkpoint.pt', 'last_checkpoint.pt'):
        (folder / file).write_text('mock weight identity')
    lock = dict(mode=mode, seed=37, selected_epoch=1, source_commit=metadata['source_commit'],
                target_epoch=2, TEST_selection_calls=0,
                best_checkpoint_sha256=sha(folder / 'best_checkpoint.pt'),
                last_checkpoint_sha256=sha(folder / 'last_checkpoint.pt'))
    write_json(folder / 'selection_lock.json', lock)
    result = dict(lock, optimizer_steps=4)
    pos = CORNERS if mode == 'fixed' else POSITIONS
    for split in ('train', 'val', 'test', 'last_test'):
        count = 2 if mode == 'fixed' else 3
        pred = list(range(count)) + [7] * (4 - count)
        result[split] = archive(folder / f'predictions_{split}.npz', mode, pos, pred)
    if mode == 'half_step':
        donor, _ = swap_plan(pos, 336, 149)
        if invalid_donor:
            donor = np.arange(4)
        result['interventions'] = {
            'snap': archive(folder / 'predictions_snap_test.npz', mode, CORNERS, [0, 7, 7, 7]),
            'swap': archive(folder / 'predictions_swap_test.npz', mode, pos[donor], [0, 1, 7, 7],
                            swap_source_indices=donor),
        }
    rng = np.random.default_rng(37)
    history = []
    for epoch in (1, 2):
        order_hash = hashlib.sha256(rng.permutation(4).astype(np.int64).tobytes()).hexdigest()
        history.append(dict(epoch=epoch, train_loss=.8 / epoch, train_steps=2,
                            minibatch_order_sha256=order_hash, validation=result['val']))
    write_json(folder / 'history.json', history)
    write_json(folder / 'result.json', result)
    write_json(folder / 'manifest.json', {p.name: sha(p) for p in folder.iterdir() if p.name != 'status.json'})


def fixture_profile(root):
    profile = root / 'profile.json'
    write_json(profile, PROFILE)
    write_json(root / PROFILE['dataset_config'], DATA_CONFIG)
    return profile


def test_paired_report_recounts_routes_and_wins():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        profile = fixture_profile(root)
        sealed_run(root, 'fixed', profile)
        sealed_run(root, 'half_step', profile)
        report = analyze(root, profile)
    assert report['paired_effects']['half_step_minus_fixed']['corrected'] == 1
    assert report['paired_effects']['natural_minus_snap']['delta_pp'] == 50
    assert report['paired_effects']['natural_minus_swap']['delta_pp'] == 25
    assert report['interventions']['snap_changed_images'] == 2
    assert report['matched_runs']['half_step']['mask_windows']['test']['distinct_windows'] == 5
    assert report['matched_runs']['fixed']['mask_windows']['test']['distinct_windows'] == 2
    assert '半窗步长的空间路由' in page(report)


def test_wrong_swap_is_rejected_even_with_fresh_hashes():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        profile = fixture_profile(root)
        sealed_run(root, 'fixed', profile)
        sealed_run(root, 'half_step', profile, invalid_donor=True)
        with pytest.raises(ValueError, match='matched donor permutation'):
            analyze(root, profile)


def test_overlap_is_two_axis_intersection():
    check_placement(POSITIONS, 4, PROFILE, False)
    with pytest.raises(ValueError, match='overlap'):
        check_placement(np.array([[[112, 112], [224, 224]]]), 1, PROFILE, False)
