"""Validate the matched Fourier expert cohort and render a paired experiment report."""

import argparse
import hashlib
import json
from itertools import combinations, product
from math import ceil, isclose
from pathlib import Path
import re

import numpy as np

from LightGenV2.tasks.t24_continuous_spatial_routing.stability import assess_run
from .report import CORNERS, DATASETS, SPLITS, plt, read_json, require, save, sha, source_matches, table, verified_gpu


TASK = Path(__file__).resolve().parent
PROFILE = TASK / 'configs' / 'matched_fourier_20261130.json'
ARMS = {
    'diffraction': ('四衍射', 'All diffraction', ('diffraction',) * 4),
    'fourier_shared': ('两衍射＋同频 4f', 'Shared 4f', ('fourier_shared', 'fourier_shared', 'diffraction', 'diffraction')),
    'fourier_diverse': ('两衍射＋低通／带通', 'Low / band', ('fourier_low', 'fourier_band', 'diffraction', 'diffraction')),
    'fourier_diverse_swap': ('两衍射＋带通／低通', 'Band / low', ('fourier_band', 'fourier_low', 'diffraction', 'diffraction')),
}
CONTRASTS = (
    ('fourier_shared', 'diffraction'),
    ('fourier_diverse', 'fourier_shared'),
    ('fourier_diverse_swap', 'fourier_shared'),
    ('fourier_diverse_swap', 'fourier_diverse'),
)
SLOT_LABEL = {'diffraction': '衍射', 'fourier_shared': '同频', 'fourier_low': '低通', 'fourier_band': '带通'}
MODEL_FILES = {'config.json', 'metadata.json', 'history.json', 'selection_lock.json', 'result.json',
               'best_checkpoint.pt', 'last_checkpoint.pt'} | {
                   f'predictions_{split}.npz' for split in (*SPLITS, 'last_test')
               }
PAIRS = np.array(list(combinations(range(4), 2)), dtype=np.int64)
PAIR_NAMES = [f'E{a+1}+E{b+1}' for a,b in PAIRS]


def checked_manifest(directory, expected):
    manifest = read_json(directory/'manifest.json')
    require(expected <= manifest.keys(), f'{directory.name}: incomplete manifest')
    for filename, digest in manifest.items():
        require(Path(filename).name == filename and sha(directory/filename) == digest,
                f'{directory.name}/{filename}: SHA mismatch')
    return manifest


def metric(record, n):
    correct = record['correct']
    require(record['n'] == n and isinstance(correct, int) and 0 <= correct <= n
            and isclose(record['accuracy'], correct/n, abs_tol=1e-10)
            and np.isfinite(record['cross_entropy']) and record['cross_entropy'] >= 0.,
            'Invalid accuracy, denominator, or cross entropy')
    return {k: record[k] for k in ('n', 'correct', 'accuracy', 'cross_entropy')}


def route_power(arrays, expert_types):
    slots, positions, selected = (arrays[k] for k in ('slot_indices', 'positions', 'power'))
    n = len(slots)
    require(slots.shape == (n, 2) and np.issubdtype(slots.dtype, np.integer)
            and ((slots >= 0) & (slots < 4)).all() and (slots[:, 0] != slots[:, 1]).all()
            and np.array_equal(positions, CORNERS[slots]), 'Expected two distinct physical corners per image')
    raw, dense, gate, before, after = (arrays[k] for k in ('router_port_energy', 'dense_power', 'selected_gate_power',
                                                          'pre_expert_power', 'transmitted_power'))
    for x in (raw, dense, gate, before, after):
        require(x.shape == (n, 4) and np.isfinite(x).all() and (x >= 0).all(),
                'Malformed slot optical powers')
    require(selected.shape == (n, 2) and (selected > 0).all() and np.allclose(selected.sum(1), 1., atol=1e-5),
            'Two selected optical powers must sum to one')
    chosen = np.zeros((n, 4), dtype=bool)
    np.put_along_axis(chosen, slots, True, axis=1)
    require((gate[~chosen] == 0).all() and np.allclose(np.take_along_axis(gate, slots, axis=1), selected, atol=1e-6),
            'Gate powers disagree with selected slots')
    expected_dense = (raw+1e-12)/(raw.sum(1, keepdims=True)+4e-12)
    ranked_dense = np.take_along_axis(dense, slots, axis=1)
    require(np.allclose(dense, expected_dense, atol=3e-7, rtol=2e-5)
            and (ranked_dense[:, 0] >= ranked_dense[:, 1]).all()
            and (ranked_dense[:, 1] >= np.where(chosen, -1., dense).max(1)).all(), 'Expected natural CCD Top-2')
    rank_raw = np.take_along_axis(raw, slots, axis=1)
    capture = arrays['router_capture']
    require(capture.shape == (n,) and np.allclose(capture, rank_raw.sum(1), atol=2e-5, rtol=2e-5)
            and np.allclose(selected, (rank_raw+1e-12)/(capture[:, None]+2e-12), atol=2e-5),
            'Router capture or selected weights disagree with detector readings')
    total = before.sum(1, keepdims=True)
    direct = [i for i, kind in enumerate(expert_types) if kind == 'diffraction']
    require(np.all(np.isclose(total, 1., atol=2e-4) | (total == 0.))
            and np.allclose(before, gate*total, atol=3e-6, rtol=2e-4)
            and (after <= before+2e-5).all() and (after[~chosen] <= 2e-5).all()
            and np.allclose(after[:, direct], before[:, direct], atol=2e-5),
            'Unphysical gain or inconsistent incident power at an expert')
    counts = chosen.sum(0)
    incident, transmitted = before.mean(axis=0, dtype=float), after.mean(axis=0, dtype=float)
    pairs, frequencies = np.unique(np.sort(slots, axis=1), axis=0, return_counts=True)
    return {'selection_count': counts.tolist(), 'image_inclusion_fraction': (counts/n).tolist(),
            'selected_share': (counts/(2*n)).tolist(), 'incident_power': incident.tolist(),
            'transmitted_power': transmitted.tolist(),
            'conditional_transmittance': [float(y/x) if x else None for x,y in zip(incident, transmitted)],
            'aggregate_transmittance': float(transmitted.sum()/incident.sum()) if incident.sum() else None,
            'routes': {f'E{a+1}+E{b+1}': int(count) for (a,b), count in zip(pairs, frequencies)},
            'zero_input_images': int((total == 0).sum())}


def read_predictions(path, result, n, num_classes, expert_types):
    with np.load(path, allow_pickle=False) as arrays:
        ids, labels, predictions, scores = (arrays[k] for k in ('ids', 'labels', 'predictions', 'scores'))
        require(ids.shape == labels.shape == predictions.shape == (n,) and np.unique(ids).size == n
                and np.issubdtype(labels.dtype, np.integer) and ((labels >= 0) & (labels < num_classes)).all(),
                f'{path}: wrong or duplicate sample identities')
        require(scores.shape == (n, num_classes) and np.isfinite(scores).all() and (scores >= 0).all()
                and np.allclose(scores.sum(1), 1., atol=1e-6) and np.array_equal(scores.argmax(1), predictions),
                f'{path}: invalid predictions')
        usage = route_power(arrays, expert_types)
    correct = labels == predictions
    require(metric(result, n)['correct'] == int(correct.sum()), f'{path}: predicted count mismatch')
    return (ids, labels, correct), usage


def check_history(history, config, seed):
    n = config['expected_counts']['train']
    steps = ceil(n/config['batch'])
    require([r['epoch'] for r in history] == list(range(1, config['epochs']+1)), 'Missing epoch results')
    rng = np.random.default_rng(seed)
    for r in history:
        order = rng.permutation(n).astype(np.int64)
        require(r['minibatch_order_sha256'] == hashlib.sha256(order.tobytes()).hexdigest()
                and r['train_steps'] == steps and r['train_n'] == n and 0 <= r['online_train_correct'] <= n
                and np.isfinite(r['train_loss']) and r['train_loss'] >= 0., 'Wrong TRAIN order, budget, or accuracy')
        routes = np.full((n, 2), -1, dtype=np.int64)
        active = np.array([], dtype=np.int64)
        if r['epoch'] <= config['exploration_epochs']:
            interval = config['exploration_every_n_images']
            rows = np.arange(interval-1, n, interval)
            active = (np.arange(len(rows))+r['epoch']-1) % len(PAIRS)
            routes[rows] = PAIRS[active]
        counts = np.bincount(active,minlength=len(PAIRS))
        require(r['forced_pair_counts'] == counts.tolist() and r['forced_route_count'] == len(active)
                and r['forced_route_sha256'] == hashlib.sha256(routes.tobytes()).hexdigest(),
                'Wrong class-blind route exposure')
        metric(r['validation'], config['expected_counts']['val'])
    return len(history)*steps


def checked_run(runs, profile, profile_path, dataset, seed, arm):
    directory = runs/f'{dataset}_s{seed}_{arm}'
    manifest = checked_manifest(directory, MODEL_FILES)
    config, metadata, history, lock, result, status = [read_json(directory/f'{name}.json') for name in
          ('config', 'metadata', 'history', 'selection_lock', 'result', 'status')]
    title, expected = DATASETS[dataset]
    n = dict(zip(SPLITS, expected))
    require(config == metadata['config'] and config['dataset'] == title.lower()
            and config['seed'] == seed and config['arm'] == metadata['arm'] == lock['arm'] == arm
            and config['epochs'] == profile['epochs'] == lock['target_epoch'] == status['target_epoch']
            and tuple(config['expert_types']) == ARMS[arm][2]
            and config['expert_types'] == profile['expert_types'][arm]
            and config['fourier_slots'] == profile['fourier_slots'][arm]
            and config['expected_counts'] == metadata['data']['counts'] == n and config['num_classes'] == 8
            and not metadata.get('smoke') and status['state'] == 'complete'
            and status['epoch'] == profile['epochs'], f'{directory.name}: run identity or completion differs')
    source = metadata['source_commit']
    require(re.fullmatch('[a-f0-9]{40}', source) and source == lock['source_commit']
            and source_matches(profile_path, config['protocol_sha256'])
            and all(result[k] == v for k,v in lock.items()) and lock['TEST_selection_calls'] == 0
            and lock['seed'] == seed and lock['best_checkpoint_sha256'] == manifest['best_checkpoint.pt']
            and lock['last_checkpoint_sha256'] == manifest['last_checkpoint.pt'],
            f'{directory.name}: invalid source, profile, or VAL selection lock')
    gpu = verified_gpu(metadata, config, profile, seed)
    require(all(config[k] == v for k,v in profile['training'].items()),
            f'{directory.name}: unmatched optimizer')
    for configured, executed in [('manifest_sha256', 'manifest_sha256'), ('index_sha256', 'index_sha256'),
                                 ('source_archive_sha256', 'archive_sha256')]:
        require(config[configured] == metadata['data'][executed], 'Original dataset SHA differs')
    steps = check_history(history, config, seed)
    best = max(history, key=lambda r: (r['validation']['correct'], -r['validation']['cross_entropy']))
    require(result['optimizer_steps'] == steps and lock['selected_epoch'] == status['selected_epoch'] == best['epoch']
            and result['val']['correct'] == best['validation']['correct'],
            f'{directory.name}: budget or selected VAL metric mismatch')
    predictions, usage = {}, {}
    for split in (*SPLITS, 'last_test'):
        predictions[split], usage[split] = read_predictions(directory/f'predictions_{split}.npz', result[split],
            n['test' if split == 'last_test' else split], config['num_classes'], config['expert_types'])
    record = {'run': directory.name, 'dataset': config['dataset'], 'seed': seed, 'arm': arm, 'expert_types': config['expert_types'],
              'source_commit': source, 'source_sha256': metadata['source_sha256'],
              'data': metadata['data'], 'gpu_uuid': gpu, 'optimizer': metadata['optimizer'],
              'parameter_count': metadata['parameter_count'], 'optimizer_steps': steps,
              'initial_state_sha256': metadata['initial_state_sha256'], 'selected_epoch': best['epoch'],
              'manifest_sha256': sha(directory/'manifest.json'), 'artifact_sha256': manifest,
              'selected': {s: metric(result[s], n[s]) for s in SPLITS},
              'last': {'val': metric(history[-1]['validation'], n['val']), 'test': metric(result['last_test'], n['test'])},
              'history': history, 'optics': usage, 'last_val_stability': assess_run(history)}
    return record, predictions


def pair(before, after):
    require(all(np.array_equal(a,b) for a,b in zip(before[:2], after[:2])),
            'Paired predictions must use the same ordered IDs and labels')
    a,b = before[2], after[2]
    better, worse = ~a & b, a & ~b
    wins, losses = int(better.sum()), int(worse.sum())
    y = before[1]
    return {'n': len(y), 'corrected': wins, 'new_errors': losses, 'net_correct': wins-losses,
            'delta_pp': 100*(wins-losses)/len(y),
            'by_label': {int(c): {'n': int((y == c).sum()), 'corrected': int((better & (y == c)).sum()),
                                  'new_errors': int((worse & (y == c)).sum())} for c in np.unique(y)}}


def matched_summary(runs, predictions, seeds):
    first = next(iter(predictions.values()))
    for records in predictions.values():
        for split in (*SPLITS, 'last_test'):
            require(all(np.array_equal(a,b) for a,b in zip(records[split][:2], first[split][:2])),
                    'Dataset sample identity differs across runs')
    require(all(all(r[key] == runs[0][key] for key in ('data','source_commit','source_sha256','optimizer',
                                                      'parameter_count','optimizer_steps')) for r in runs),
            'Dataset cohort resource, data or source identity differs')
    grouped = {(r['seed'], r['arm']): r for r in runs}
    require(len(grouped) == len(runs) and set(grouped) == set(product(seeds, ARMS)),
            'Missing or duplicate arms per seed')
    for seed in seeds:
        rows = [grouped[seed, arm] for arm in ARMS]
        require(all(all(r[k] == rows[0][k] for k in ('gpu_uuid', 'initial_state_sha256')) for r in rows),
                'Unmatched seed initialization or training GPU')
        for name in ('minibatch_order_sha256','forced_route_sha256','forced_route_count','forced_pair_counts'):
            snapshots = [[epoch[name] for epoch in r['history']] for r in rows]
            require(all(v == snapshots[0] for v in snapshots), f'Unmatched schedule field {name}')
    effects = []
    for candidate, reference in CONTRASTS:
        by_seed = {}
        for seed in seeds:
            a,b = (predictions[grouped[seed, k]['run']] for k in (reference,candidate))
            by_seed[seed] = {split: pair(a[split], b[split]) for split in ('val','test','last_test')}
        effects.append({'candidate': candidate, 'reference': reference, 'seeds': by_seed,
                        'mean_delta_pp': {s: float(np.mean([p[s]['delta_pp'] for p in by_seed.values()]))
                                          for s in ('val','test','last_test')}})
    return effects


def checked_audit_predictions(directory, parent, split, result):
    with np.load(parent/f'predictions_{split}.npz', allow_pickle=False) as original, \
         np.load(directory/f'{split}_predictions.npz', allow_pickle=False) as audit:
        ids, labels = audit['ids'], audit['labels']
        require(np.array_equal(ids, original['ids']) and np.array_equal(labels, original['labels']),
                f'{directory.name}: audit identities differ')
        scores, pred = audit['scores'], audit['predictions']
        slots, positions, power = audit['slots'], audit['positions'], audit['power']
        if split == 'val':
            cases = ('natural', 'shuffled', *PAIR_NAMES)
            measurements = {k: result[k] for k in ('natural','shuffled')} | result['forced_pairs']
        else:
            cases = ('0','3','8')
            measurements = result['shifts']
        require(audit['case_order'].tolist() == list(cases) and set(measurements) == set(cases)
                and scores.shape == (len(cases),len(labels),original['scores'].shape[1])
                and pred.shape == (len(cases),len(labels)) and np.isfinite(scores).all()
                and (scores >= 0).all() and np.allclose(scores.sum(axis=-1),1.,atol=1e-6)
                and np.array_equal(scores.argmax(axis=-1),pred)
                and np.array_equal(pred[0],original['predictions'])
                and np.allclose(scores[0], original['scores'],atol=2e-5,rtol=0.),
                f'{directory.name}: audit cases or natural replay differ')
        hit = pred == labels
        for i, name in enumerate(cases):
            require(metric(measurements[name],len(labels))['correct'] == int(hit[i].sum()),
                    f'{directory.name}: incorrect diagnostic accuracy')
        require(np.array_equal(slots[0], original['slot_indices']) and np.array_equal(power[0], original['power']),
                f'{directory.name}: audit natural routing differs')
        if split == 'val':
            order = audit['permutation']
            require(np.array_equal(np.sort(order), np.arange(len(labels))) and (order != np.arange(len(labels))).all()
                    and np.array_equal(slots[1],slots[0,order]) and np.array_equal(power[1],power[0,order])
                    and (slots[2:] == PAIRS[:,None,:]).all() and (power[2:] == .5).all()
                    and np.array_equal(positions, CORNERS[slots]), f'{directory.name}: expert-pair intervention differs')
        else:
            corners = original['positions']
            shift = np.array((0.,3.,8.))[:,None,None,None]
            require((slots == slots[0]).all() and (power == power[0]).all()
                    and np.array_equal(positions, corners+np.where(corners == 0,1.,-1.)*shift),
                    f'{directory.name}: frozen route or movement differs')


def checked_audit(root, run, parent):
    directory = root/run['run']
    if not (directory/'manifest.json').exists():
        return None
    manifest = checked_manifest(directory, {'result.json','val_predictions.npz','test_predictions.npz'})
    result = read_json(directory/'result.json')
    require(result['checkpoint_sha256'] == run['artifact_sha256']['best_checkpoint.pt']
            and result['parent_manifest_sha256'] == run['manifest_sha256']
            and result['selection_lock_sha256'] == run['artifact_sha256']['selection_lock.json']
            and result['selected_epoch'] == run['selected_epoch']
            and result['training_source_commit'] == run['source_commit']
            and all(result['prediction_sha256'][s] == run['artifact_sha256'][f'predictions_{s}.npz']
                    for s in ('val','test')),
            f'{directory.name}: audit does not belong to the selected checkpoint')
    require(metric(result['val']['natural'], run['selected']['val']['n'])['correct'] == run['selected']['val']['correct']
            and metric(result['test']['shifts']['0'], run['selected']['test']['n'])['correct'] == run['selected']['test']['correct'],
            f'{directory.name}: audit natural replay differs')
    for s in ('val','test'):
        checked_audit_predictions(directory, parent, s, result[s])
    return dict(result, audit_artifact_sha256=manifest)


def checked_offset_predictions(folder, parent, result, limit):
    effects = {}
    with np.load(parent/'predictions_test.npz', allow_pickle=False) as reference:
        ids, labels, slots, power = (reference[k] for k in ('ids','labels','slot_indices','power'))
        corners = reference['positions']
        sign = np.where(corners == 0, 1., -1.)
        n = len(ids)
        for shift in (0,3,8):
            hits = {}
            for mode in ('zero','learned'):
                expected = result['test'][mode][str(shift)]
                with np.load(folder/f'test_{mode}_{shift}px.npz', allow_pickle=False) as saved:
                    require(np.array_equal(saved['ids'],ids) and np.array_equal(saved['labels'],labels)
                            and np.array_equal(saved['slots'],slots) and np.array_equal(saved['power'],power),
                            'Continuous calibration changed a sample, expert, or gate power')
                    positions, scores, pred = (saved[k] for k in ('positions','scores','predictions'))
                require(positions.shape == corners.shape and np.isfinite(positions).all()
                        and ((positions >= 0.) & (positions <= 254.)).all()
                        and (np.abs(positions[:,0]-positions[:,1]).max(1) >= 225.).all(),
                        'Continuous calibration placed a copy outside the aperture or created overlap')
                nominal = corners + sign*shift
                offset = sign*(positions-nominal)
                distance = np.linalg.norm(offset,axis=-1).max(1)
                require((offset >= -2e-5).all() and (offset <= limit+2e-5).all()
                        and expected['moved_images'] == int((distance > 0.).sum())
                        and (distance >= 1.+1e-7).sum() <= expected['moved_ge1px'] <= (distance >= 1.-1e-7).sum()
                        and isclose(expected['max_displacement_px'],float(distance.max()),abs_tol=1e-5),
                        'Continuous offset magnitude differs')
                if mode == 'zero':
                    require(np.array_equal(positions,nominal), 'Zero calibration changed the forced location')
                    if shift == 0:
                        require(np.array_equal(pred,reference['predictions'])
                                and np.allclose(scores,reference['scores'],atol=2e-5,rtol=0.),
                                'Zero calibration differs from the archived parent')
                require(scores.shape == reference['scores'].shape and np.isfinite(scores).all()
                        and (scores >= 0).all() and np.allclose(scores.sum(1),1.,atol=1e-6)
                        and np.array_equal(scores.argmax(1),pred)
                        and metric(expected,n)['correct'] == int((pred == labels).sum()),
                        'Continuous calibration TEST predictions differ')
                hits[mode] = (ids, labels, pred == labels)
            effects[str(shift)] = pair(hits['zero'],hits['learned'])
    return effects


def checked_offsets(root, run, parent, profile):
    folder = root/run['run']
    if run['arm'] not in profile.get('offset_calibration_arms', ()) or not (folder/'manifest.json').exists():
        return None
    manifest = checked_manifest(folder, {'metadata.json','history.json','selection_lock.json','result.json',
                                        'best_offsets.pt','last_offsets.pt'} |
                                      {f'test_{mode}_{shift}px.npz' for mode in ('learned','zero') for shift in (0,3,8)})
    metadata, history, lock, result, status = [read_json(folder/f'{name}.json') for name in
                                              ('metadata','history','selection_lock','result','status')]
    epochs = profile['offset_calibration_epochs']
    require(metadata['parent_source'] == run['source_commit']
            and metadata['parent_best_sha256'] == run['artifact_sha256']['best_checkpoint.pt']
            and metadata['parent_epoch'] == run['selected_epoch'] and metadata['dataset'] == run['dataset']
            and metadata['arm'] == run['arm'] and metadata['seed'] == run['seed']
            and metadata['gpu_uuid'] == run['gpu_uuid'] and metadata['train_only_parameter_count'] == 16
            and metadata['training'] == profile['offset_calibration']
            and status['state'] == 'complete' and status['epoch'] == epochs == result['epochs']
            and lock['backbone_frozen'] and lock['TEST_selection_calls'] == 0
            and all(lock[k] == v for k,v in metadata.items()) and all(result[k] == v for k,v in lock.items())
            and lock['best_offsets_sha256'] == manifest['best_offsets.pt'],
            f'{folder.name}: calibration parent or selection identity differs')
    require([r['epoch'] for r in history] == list(range(epochs+1)), 'Continuous calibration did not finish')
    val_n, train_n = (run['selected'][s]['n'] for s in ('val','train'))
    rng = np.random.default_rng(run['seed'])
    steps = ceil(train_n/profile['training']['batch'])
    for row in history[1:]:
        digest = hashlib.sha256(rng.permutation(train_n).astype(np.int64).tobytes()).hexdigest()
        require(row['steps'] == steps and row['order_sha256'] == digest, 'Continuous calibration order differs')
    require(result['updates'] == steps*epochs and history[0]['validation']['correct'] == run['selected']['val']['correct']
            and history[0]['validation']['moved_images'] == 0, 'Continuous calibration budget or E0 replay differs')
    for row in history:
        metric(row['validation'],val_n)
    chosen = max(history,key=lambda row:(row['validation']['correct'],-row['validation']['cross_entropy']))
    require(chosen['epoch'] == lock['selected_epoch'] == status['selected_epoch']
            and chosen['validation'] == result['validation'], 'Continuous calibration VAL selection differs')
    limit = profile['offset_calibration']['max_inward_px_per_axis']
    paired_effects = checked_offset_predictions(folder,parent,result,limit)
    return dict(result,history=history,paired_effects=paired_effects,offset_artifact_sha256=manifest)


def analyze(runs, profile_path=PROFILE, audit=None, offsets=None):
    profile = read_json(profile_path)
    require(set(profile['arms']) == set(ARMS) and set(profile['datasets']) == set(DATASETS),
            'Wrong Fourier experiment profile')
    datasets = {}
    for dataset in profile['datasets']:
        records, predictions = [], {}
        for seed, arm in product(profile['seeds'], ARMS):
            record, sample_predictions = checked_run(runs, profile, profile_path, dataset, seed, arm)
            records.append(record)
            predictions[record['run']] = sample_predictions
        comparisons = matched_summary(records, predictions, profile['seeds'])
        audits, calibrated = {}, {}
        for r in records:
            if audit is not None:
                receipt = checked_audit(audit, r, runs/r['run'])
                if receipt is not None:
                    audits[r['run']] = receipt
            if offsets is not None:
                receipt = checked_offsets(offsets,r,runs/r['run'],profile)
                if receipt is not None:
                    calibrated[r['run']] = receipt
        datasets[dataset] = {'runs': records, 'comparisons': comparisons, 'audits': audits, 'calibrated': calibrated}
    return {'profile': profile, 'profile_sha256': sha(profile_path),
            'source_sha256': sha(Path(__file__)), 'datasets': datasets}


def curves(title, records, seeds, target):
    color = ('#235789','#5c7786','#b95b21','#85609c')
    fig, axes = plt.subplots(2, len(seeds), figsize=(10,6), sharex=True, squeeze=False, layout='constrained')
    for column, seed in enumerate(seeds):
        for arm, ink in zip(ARMS, color):
            r = next(row for row in records if row['seed'] == seed and row['arm'] == arm)
            history = r['history']
            epochs = [h['epoch'] for h in history]
            val = [100*h['validation']['accuracy'] for h in history]
            axes[0,column].plot(epochs, val, color=ink, lw=1., label=ARMS[arm][1])
            i = r['selected_epoch'] - 1
            axes[0,column].scatter(epochs[i], val[i], color=ink, s=20, zorder=4)
            axes[1,column].plot(epochs, [h['train_loss'] for h in history], color=ink, lw=1.)
        for ax in axes[:,column]:
            ax.axvspan(1,10, color='#e1e6e8',alpha=.4, zorder=0)
            ax.grid(axis='y',alpha=.18)
        axes[0,column].set_title(f'{title} · seed {seed}')
        axes[1,column].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Natural VAL accuracy (%)')
    axes[1,0].set_ylabel('TRAIN online cross entropy')
    axes[0,0].legend(frameon=False, fontsize=8)
    save(fig, target)


def accuracy(row):
    return f'{row["accuracy"]:.2%}（{row["correct"]:,}/{row["n"]:,}）'


def percent(v):
    return '—' if v is None else f'{v:.2%}'


def html_report(report):
    css = ('body{font:15px/1.6 system-ui,sans-serif;color:#243139;margin:26px auto;max-width:1160px;padding:0 16px}'
           'h1,h2,h3{line-height:1.25}h2{border-top:1px solid #ccd6da;padding-top:14px}'
           'table{border-collapse:collapse}th,td{padding:6px 10px;text-align:right;white-space:nowrap;'
           'border-bottom:1px solid #e0e7e9}td:first-child,th:first-child{text-align:left}th{background:#eef4f7}'
           '.scroll{overflow:auto}img{width:100%;height:auto}nav a{margin-right:18px}p{max-width:94ch}'
           'summary{cursor:pointer;font-weight:600}a{color:#245e7b}')
    epochs = report['profile']['epochs']
    chunks = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
              'content="width=device-width,initial-scale=1"><title>T25 4f 频域专家对照</title>',
              f'<style>{css}</style><main><h1>4f 频域专家的同预算对照</h1>',
              f'<p>四组均从头训练 {epochs} 轮。训练第 1–10 轮约四分之一的样本按六种专家对轮流分配，'
              '两路平分功率与标签无关。训练第 11 轮起、验证和测试均由光学 Top‑2 路由。'
              '同频对照的频率逐点功率透过率等于低通和带通的均值。'
              '同一随机种子交换低通与带通所在的两个物理槽位。</p>',
              '<p>VAL 按正确数、交叉熵和较早轮次选权重。'
              '同时给出共同末轮的实际权重。原 TEST 曾用于开发。Blood 原划分存在少量跨集合相同像素。'
              '4f 使用局部 224² 周期离散傅里叶仿真，各支路的透过损失保留到第一次 OEO 前。'
              '训练样本和更新次数相等，额外光学器件、运行时间和硬件损耗另行测量。</p>',
              '<nav><a href="#kather">Kather2016</a><a href="#blood">BloodMNIST128</a>'
              '<a href="results.json">逐轮记录和校验清单</a></nav>']
    for dataset, pack in report['datasets'].items():
        records = pack['runs']
        chunks.append(f'<section id="{dataset}"><h2>{DATASETS[dataset][0]}</h2><h3>自然落点准确率</h3>')
        chunks.append(table(['专家组','种子','选轮','获选 VAL','获选 TEST',f'E{epochs} VAL',f'E{epochs} TEST','末轮 VAL 平台'],
            [[ARMS[r['arm']][0],r['seed'],r['selected_epoch'],accuracy(r['selected']['val']),
              accuracy(r['selected']['test']),accuracy(r['last']['val']),accuracy(r['last']['test']),
              '满足' if r['last_val_stability']['plateau'] else '未满足'] for r in records]))
        means = []
        for arm in ARMS:
            group = [r for r in records if r['arm'] == arm]
            means.append([ARMS[arm][0], *[percent(float(np.mean([r[stage]['test']['accuracy'] for r in group])))
                                         for stage in ('selected','last')],
                          percent(float(np.mean([r['optics']['test']['aggregate_transmittance'] for r in group])))])
        chunks.append(table(['专家组','获选 TEST 种子均值',f'E{epochs} TEST 种子均值','获选 TEST 总通光率种子均值'],means))
        chunks.append('<h3>同一张图的正确与错误变化</h3>')
        effects = []
        for d in pack['comparisons']:
            label = f'{ARMS[d["candidate"]][0]} 相对 {ARMS[d["reference"]][0]}'
            for seed, splits in d['seeds'].items():
                for name, caption in [('test','各自选轮'),('last_test',f'共同 E{epochs}')]:
                    p = splits[name]
                    effects.append([label,seed,caption,p['n'],p['corrected'],p['new_errors'],p['net_correct'],
                                    f'{p["delta_pp"]:+.2f}'])
        chunks.extend([table(['对照','种子','权重','TEST 张数','纠错','新增错误','净正确数','增益（百分点）'],effects),
            f'<img src="{dataset}_curves.svg" alt="{DATASETS[dataset][0]} 的训练损失及自然落点验证曲线。'
            '圆点标出各自获选轮次，阴影表示含均衡分配的训练阶段。">',
            '<h3>四槽实际入选与功率</h3><p>每张图选两个槽，四项入选频率合计 200%。'
            '入射和透过功率以总入射功率归一。槽位零入射时，条件通光率以破折号表示。'
            '表中数值来自 VAL 选中权重的完整 TEST。</p>'])
        load_rows = []
        for r in records:
            o = r['optics']['test']
            for slot, kind in enumerate(r['expert_types']):
                load_rows.append([ARMS[r['arm']][0],r['seed'],f'E{slot+1} {SLOT_LABEL[kind]}',
                                  *[percent(o[k][slot]) for k in ('image_inclusion_fraction','incident_power',
                                                                 'transmitted_power','conditional_transmittance')]])
        chunks.append(table(['专家组','种子','物理槽','入选频率','入射功率','透过功率','槽内通光率'],load_rows))
        if pack['audits']:
            chunks.extend(audit_section(pack))
        if pack['calibrated']:
            chunks.extend(offset_section(pack))
        chunks.append('</section>')
    return '\n'.join([*chunks,'</main></html>'])+'\n'


def audit_section(pack):
    val_rows, test_rows, forced_rows = [], [], []
    for r in pack['runs']:
        audit = pack['audits'].get(r['run'])
        if audit is None:
            continue
        label = ARMS[r['arm']][0]
        val = audit['val']
        best = max(val['forced_pairs'], key=lambda p: val['forced_pairs'][p]['correct'])
        val_rows.append([label,r['seed'],accuracy(val['natural']),accuracy(val['shuffled']),
                         val['shuffle']['unordered_pairs_changed'],val['shuffle']['powers_changed'],best,
                         accuracy(val['forced_pairs'][best]),val['oracle']['natural_wrong_potentially_corrected']])
        forced_rows.append([label,r['seed'],*[accuracy(val['forced_pairs'][pair]) for pair in PAIR_NAMES]])
        shift = audit['test']['shifts']
        test_rows.append([label,r['seed'],*[accuracy(shift[k]) for k in ('0','3','8')],
                          f'{100*(shift["8"]["accuracy"]-shift["0"]["accuracy"]):+.2f}'])
    return ['<h3>固定权重的路由与位移干预</h3><p>验证集上交换不同图像的专家对和门控权重，'
            '保持它们在整个数据集上的分布。六个强制专家对用相等门功率。'
            '“可被某对纠错”逐图使用了实际标签，用于诊断现有专家对的覆盖范围。'
            '最佳固定对是同一验证集上的探索性结果。TEST 中只改变每轴朝中心的整数位移。</p>',
            table(['专家组','种子','VAL 自然路由','VAL 交换路由','换专家对张数','换权重张数',
                   'VAL 最佳固定对','VAL 固定对准确率','自然路由错、可被某对纠正张数'],val_rows),
            '<details><summary>六个固定专家对的完整 VAL 准确率</summary>',
            table(['专家组','种子',*PAIR_NAMES],forced_rows),'</details>',
            table(['专家组','种子','TEST 0 px','TEST 3 px','TEST 8 px','8 px 变化（百分点）'],test_rows)]


def offset_section(pack):
    rows = []
    for r in pack['runs']:
        fit = pack['calibrated'].get(r['run'])
        if fit is None:
            continue
        for k in ('0','3','8'):
            sh = fit['test']['learned'][k]
            base = fit['test']['zero'][k]
            outcome = fit['paired_effects'][k]
            rows.append([ARMS[r['arm']][0],r['seed'],f'E{fit["selected_epoch"]}/{fit["epochs"]}',f'{k} px',
                        accuracy(base),accuracy(sh),sh['moved_images'],sh['moved_ge1px'],
                        outcome['corrected'],outcome['new_errors'],f'{outcome["delta_pp"]:+.2f}'])
    return ['<h3>冻结骨干的连续偏移校准</h3><p>从对应的获选四角模型出发，仅拟合 16 个连续定位参数。'
            '光学掩膜、分类读出、专家组合与门功率全程冻结，允许 E0 参与 VAL 选轮。'
            '下表将所学偏移关闭或开启，并用相同额外内移评估每一对。移动张数以相同扰动下的零偏移位置为参照。</p>',
            table(['专家组','种子','获选轮／训练轮','额外内移','零偏移 TEST','学习偏移 TEST','发生位移张数',
                   '位移至少 1 px 张数','纠错','新增错误','偏移增益（百分点）'],rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, default=PROFILE)
    parser.add_argument('--runs', type=Path, default=TASK/'runs'/'simulation'/PROFILE.stem)
    parser.add_argument('--audit', type=Path, default=TASK/'runs'/'smoke'/'matched_fourier_audit_20261130')
    parser.add_argument('--offsets', type=Path, default=TASK/'runs'/'simulation'/'fourier_offsets_20261130')
    parser.add_argument('--out', type=Path, default=TASK/'reports'/PROFILE.stem)
    args = parser.parse_args()
    report = analyze(args.runs, profile_path=args.profile, audit=args.audit, offsets=args.offsets)
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'svg.hashsalt':args.profile.stem,'svg.fonttype':'none'})
    for dataset, pack in report['datasets'].items():
        curves(DATASETS[dataset][0],pack['runs'],report['profile']['seeds'],args.out/f'{dataset}_curves')
    (args.out/'results.html').write_bytes(html_report(report).encode('utf-8'))
    (args.out/'results.json').write_bytes((json.dumps(report,indent=2,allow_nan=False)+'\n').encode('utf-8'))


if __name__ == '__main__':
    main()
