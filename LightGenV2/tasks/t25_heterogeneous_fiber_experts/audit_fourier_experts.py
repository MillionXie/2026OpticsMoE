"""Replay every legal expert pair on VAL and test placement shifts on frozen 4f models."""
import argparse
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from LightGenV2.tasks.t24_continuous_spatial_routing import train as paired
from LightGenV2.tasks.t24_continuous_spatial_routing.continue_matched import load_pt, writer
from LightGenV2.tasks.t24_continuous_spatial_routing.replay_epoch_curves import check, read
from .fourier_experts import FourierExpertsLG


TASK = Path(__file__).resolve().parent
PAIRS = tuple(combinations(range(4), 2))
SHIFTS = (0, 3, 8)
CORNERS = np.array([[0, 0], [0, 254], [254, 0], [254, 254]], dtype=np.float32)


def same_identity(archive, part):
    check(np.array_equal(part['ids'].astype(str), archive['ids'])
          and np.array_equal(part['labels'], archive['labels']), 'Archived sample ID or label changed')


def parent_run(run):
    manifest = read(run / 'manifest.json')
    names = ('config.json', 'metadata.json', 'selection_lock.json', 'result.json',
             'best_checkpoint.pt', 'predictions_val.npz', 'predictions_test.npz')
    hashes = {}
    for name in names:
        hashes[name] = paired.sha256(run / name)
        check(hashes[name] == manifest[name], f'{run.name}: manifest does not match {name}')
    cfg, metadata, lock, result, status = [read(run / f'{name}.json') for name in
                                           ('config', 'metadata', 'selection_lock', 'result', 'status')]
    check(status['state'] == 'complete' and status['epoch'] == cfg['epochs'] == lock['target_epoch']
          and cfg == metadata['config'] and not lock['TEST_selection_calls']
          and lock['best_checkpoint_sha256'] == result['best_checkpoint_sha256'] == hashes['best_checkpoint.pt']
          and lock['selected_epoch'] == result['selected_epoch'] == status['selected_epoch']
          and lock['source_commit'] == metadata['source_commit'] == result['source_commit']
          and cfg['arm'] == lock['arm'] == metadata['arm'], 'Wrong trained optical model or selection')
    source = TASK / 'fourier_experts.py'
    key = source.relative_to(paired.REPO).as_posix()
    check(metadata['source_sha256'][key] == paired.sha256(source), 'Fourier expert source changed')
    payload = load_pt(run / 'best_checkpoint.pt')
    check(payload['epoch'] == lock['selected_epoch'] and payload['source_commit'] == lock['source_commit']
          and payload['config'] == cfg, 'Checkpoint does not match locked selection')
    return cfg, metadata, lock, result, payload, hashes


def load_routes(run, split, part):
    with np.load(run / f'predictions_{split}.npz', allow_pickle=False) as archived:
        same_identity(archived, part)
        features = ('ids', 'labels', 'scores', 'predictions', 'positions', 'power', 'router_capture', 'slot_indices')
        route = {name: archived[name] for name in features}
        route['pre_expert_power'] = archived['pre_expert_power' if 'pre_expert_power' in archived else 'pre_fiber_power']
        route['transmitted_power'] = archived['transmitted_power']
    n = len(route['ids'])
    slots, power, capture = route['slot_indices'], route['power'], route['router_capture']
    check(slots.shape == (n, 2) and np.issubdtype(slots.dtype, np.integer)
          and ((slots >= 0) & (slots < 4)).all() and (slots[:, 0] != slots[:, 1]).all()
          and np.array_equal(route['positions'], CORNERS[slots]), 'Archived hard Top-2 geometry differs')
    check(np.isfinite(power).all() and power.shape == (n, 2) and (power > 0).all()
          and np.allclose(power.sum(1), 1., atol=1e-6)
          and capture.shape == (n,) and np.isfinite(capture).all() and (capture >= 0.).all(), 'Invalid gate powers')
    check(np.isfinite(route['scores']).all() and np.array_equal(route['scores'].argmax(1), route['predictions']),
          'Archived probabilities and predictions disagree')
    return route


def permutation(n, seed):
    """Assign each row another row's complete ordered pair and power vector."""
    if n < 2:
        raise ValueError('Route permutation requires at least two samples')
    members = np.random.default_rng(73091 + seed).permutation(n)
    order = np.empty(n, dtype=np.int64)
    order[members] = np.roll(members, 1)
    return order


def shifted_positions(slots, shift):
    corners = CORNERS[slots]
    pos = corners + np.where(corners == 0, np.float32(shift), -np.float32(shift))
    # The 225 px placement footprint includes one interpolation fringe pixel.
    check((pos >= 0.).all() and (pos <= 254.).all()
          and (np.abs(pos[:, 0] - pos[:, 1]).max(1) >= 225).all(),
          'Aperture challenge exceeds the plane or introduces overlap')
    slot_from_pos = 2 * (pos[..., 0] > 127) + (pos[..., 1] > 127)
    check(np.array_equal(slot_from_pos, slots), 'Challenge changed the expert identity')
    return pos


@torch.inference_mode()
def evaluate(model, fields, labels, slots, power, capture, shift, batch, device):
    pos = shifted_positions(slots, shift)
    outputs = {name: [] for name in ('logits', 'pre_expert_power', 'transmitted_power')}
    for start in range(0, len(fields), batch):
        sl = slice(start, start + batch)
        args = [torch.from_numpy(item[sl]).to(device) for item in (pos, power, capture, slots)]
        row = model.forward_with_route(fields[sl].to(device), *args[:3], slots=args[3], diagnostics=True)
        for index, name in enumerate(('positions', 'power', 'router_capture', 'selected_slots')):
            check(torch.equal(row[name], args[index]), f'Forward changed supplied {name}')
        for name in outputs:
            outputs[name].append(row[name].cpu())
    logits, before, after = [torch.cat(outputs[k]) for k in outputs]
    scores = logits.softmax(1).numpy()
    pred = scores.argmax(1)
    hit = pred == labels
    check(np.isfinite(scores).all() and torch.isfinite(before).all() and torch.isfinite(after).all()
          and (before >= 0.).all() and (after >= 0.).all() and (after <= before + 3e-6).all(),
          'Invalid prediction or passive branch power')
    class_count = scores.shape[1]
    confusion = np.bincount(labels * class_count + pred, minlength=class_count**2).reshape(class_count, class_count)
    mean_before, mean_after = before.mean(0).tolist(), after.mean(0).tolist()
    n = len(labels)
    result = dict(n=n, correct=int(hit.sum()), accuracy=float(hit.mean()),
                  cross_entropy=F.cross_entropy(logits, torch.from_numpy(labels)).item(),
                  confusion_matrix=confusion.tolist(), slot_frequency=(np.bincount(slots.ravel(), minlength=4)/n).tolist(),
                  input_power_mean_by_slot=mean_before, output_power_mean_by_slot=mean_after,
                  transmission=sum(mean_after)/sum(mean_before) if sum(mean_before) else 0.)
    arrays = dict(predictions=pred, positions=pos, slots=slots, power=power, scores=scores,
                  pre_expert_power=before.numpy(), transmitted_power=after.numpy())
    return result, arrays


def natural_replay(natural, route, expected):
    recorded_hit = route['predictions'] == route['labels']
    checks = dict(n=len(recorded_hit), correct=int(recorded_hit.sum()),
                  max_probability_delta=float(np.max(np.abs(natural['scores'] - route['scores']))),
                  max_input_power_delta=float(np.max(np.abs(natural['pre_expert_power']-route['pre_expert_power']))),
                  max_output_power_delta=float(np.max(np.abs(natural['transmitted_power']-route['transmitted_power']))),
                  prediction_mismatches=int(np.count_nonzero(natural['predictions'] != route['predictions'])))
    check(checks['correct'] == expected['correct'] and checks['prediction_mismatches'] == 0
          and max(checks['max_probability_delta'], checks['max_input_power_delta'], checks['max_output_power_delta']) <= 2e-5,
          'Frozen natural forward does not match VAL-locked archive')
    return checks


def compare(reference, alternative):
    corrected = int((~reference & alternative).sum())
    new_errors = int((reference & ~alternative).sum())
    return dict(n=int(len(reference)), corrected=corrected, new_errors=new_errors, net=corrected-new_errors,
                before_correct=int(reference.sum()), after_correct=int(alternative.sum()),
                delta_pp=100.*(corrected-new_errors)/len(reference))


def evaluate_val(model, fields, route, cfg, expected, device):
    labels, slots, power, capture = [route[k] for k in ('labels', 'slot_indices', 'power', 'router_capture')]
    batch = cfg['batch']
    natural, normal_arrays = evaluate(model, fields, labels, slots, power, capture, 0, batch, device)
    replay = natural_replay(normal_arrays, route, expected)
    order = permutation(len(labels), cfg['seed'])
    shuffled, shuffled_arrays = evaluate(model, fields, labels, slots[order], power[order], capture[order], 0, batch, device)
    hit = normal_arrays['predictions'] == labels
    alternative = shuffled_arrays['predictions'] == labels
    cases = {'natural': normal_arrays, 'shuffled': shuffled_arrays}
    metrics = {}
    for a, b in PAIRS:
        name = f'E{a+1}+E{b+1}'
        forced = np.broadcast_to(np.array((a, b), dtype=slots.dtype), slots.shape).copy()
        weights = np.full_like(power, .5)
        metrics[name], cases[name] = evaluate(model, fields, labels, forced, weights, capture, 0, batch, device)
    all_pairs_hit = np.stack([cases[name]['predictions'] == labels for name in metrics])
    oracle = all_pairs_hit.any(0)
    unordered_changed = np.any(np.sort(slots, axis=1) != np.sort(slots[order], axis=1), axis=1)
    diagnostics = dict(natural=natural, shuffled=shuffled, forced_pairs=metrics,
                       archive_replay=replay, natural_vs_shuffled=compare(hit, alternative),
                       shuffle=dict(ordered_pairs_changed=int(np.any(slots != slots[order], axis=1).sum()),
                                    unordered_pairs_changed=int(unordered_changed.sum()),
                                    powers_changed=int(np.any(power != power[order], axis=1).sum()),
                                    no_fixed_rows=not np.any(order == np.arange(len(order)))),
                       oracle=dict(forced_pairs_correct=int(oracle.sum()), natural_or_forced_correct=int((oracle | hit).sum()),
                                   natural_wrong_potentially_corrected=int((~hit & oracle).sum()),
                                   examples_with_at_least_one_correct_and_one_incorrect_forced_pair=int(
                                        (oracle & ~all_pairs_hit.all(0)).sum())),
                       forced_pair_power_per_slot=.5)
    return diagnostics, cases, order


def evaluate_test(model, fields, route, cfg, expected, device):
    labels, slots, power, capture = [route[k] for k in ('labels', 'slot_indices', 'power', 'router_capture')]
    metrics, cases = {}, {}
    for shift in SHIFTS:
        metrics[str(shift)], cases[str(shift)] = evaluate(model, fields, labels, slots, power, capture,
                                                         shift, cfg['batch'], device)
    replay = natural_replay(cases['0'], route, expected)
    hit = cases['0']['predictions'] == labels
    return dict(shifts=metrics, shift_vs_natural={str(s): compare(hit, cases[str(s)]['predictions'] == labels)
                                                 for s in SHIFTS if s}, zero_equivalence=replay), cases


def save_cases(path, route, cases, **extras):
    values = {feature: np.stack([case[feature] for case in cases.values()]) for feature in next(iter(cases.values()))}
    scratch = path.with_suffix('.tmp.npz')
    np.savez_compressed(scratch, ids=route['ids'], labels=route['labels'], case_order=np.array(list(cases)), **values, **extras)
    scratch.replace(path)


@torch.inference_mode()
def encode_split(part, device):
    images = part['images']
    fields = torch.empty((len(images), 224, 224), dtype=torch.float32)
    for start in range(0, len(images), 64):
        sl = slice(start, start + 64)
        fields[sl] = paired.encode(torch.from_numpy(images[sl]).to(device)).cpu()
    return fields


def run(args):
    cfg, metadata, lock, result, payload, hashes = parent_run(args.run)
    device = torch.device(args.device)
    device_uuid = paired.require_authorized_gpu(cfg['authorized_gpu_uuids']) if args.device == 'cuda' else None
    if device_uuid:
        check(device_uuid == metadata['gpu_uuid'] == cfg['assigned_gpu_uuid'], 'Audit is on a different seed GPU')
    model = FourierExpertsLG(cfg['model_arm'], cfg['num_classes'], fourier_slots=tuple(cfg['fourier_slots']))
    model.load_state_dict(payload['model'], strict=True)
    model.to(device).eval()
    del payload
    raw, identity = paired.load_raw(Path(cfg['data_root']), cfg)
    check(identity == metadata['data'], 'Audit data does not match original split and pixels')
    del raw['train']
    summary = dict(config={k: cfg[k] for k in ('dataset', 'arm', 'seed', 'model_arm', 'fourier_slots')},
                   run=args.run.relative_to(TASK).as_posix(),
                   checkpoint_sha256=hashes['best_checkpoint.pt'], parent_manifest_sha256=paired.sha256(args.run / 'manifest.json'),
                   prediction_sha256={s: hashes[f'predictions_{s}.npz'] for s in ('val','test')},
                   selection_lock_sha256=hashes['selection_lock.json'], selected_epoch=lock['selected_epoch'],
                   training_source_commit=lock['source_commit'], gpu_uuid=device_uuid, data=identity,
                   protocol={'val': 'Natural replay, route permutation, and all six forced uniform pairs',
                             'test': 'Natural slots and powers at zero or additional inward placement per axis, same checkpoint',
                             'oracle': 'VAL-only diagnostic given frozen heads and forced uniform pairs, uses true labels',
                             'selection': 'Original VAL-locked checkpoint only', 'gradient_steps': 0})
    for split in ('val', 'test'):
        part = raw.pop(split)
        route = load_routes(args.run, split, part)
        fields = encode_split(part, device)
        del part
        if split == 'val':
            summary[split], cases, order = evaluate_val(model, fields, route, cfg, result[split], device)
            save_cases(args.out / 'val_predictions.npz', route, cases, permutation=order)
        else:
            summary[split], cases = evaluate_test(model, fields, route, cfg, result[split], device)
            save_cases(args.out / 'test_predictions.npz', route, cases)
    summary['source_commit'] = os.environ.get('T25_SOURCE_COMMIT') or subprocess.check_output(
        ['git', '-C', str(paired.REPO), 'rev-parse', 'HEAD'], text=True).strip()
    summary['source_sha256'] = paired.source_files()
    summary['command'] = [sys.executable, '-m', __spec__.name, *sys.argv[1:]]
    paired.write(args.out / 'result.json', summary)
    names = ('result.json', 'val_predictions.npz', 'test_predictions.npz')
    paired.write(args.out / 'manifest.json', {p: paired.sha256(args.out / p) for p in names})
    print(args.run.name, 'six VAL pairs and 0 / 3 / 8 px TEST replay complete', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = cli.parse_args()
    args.run, args.out = args.run.resolve(), args.out.resolve()
    if not args.run.is_relative_to(TASK/'runs'/'simulation') or not args.out.is_relative_to(TASK/'runs'/'smoke') \
            or args.run.name != args.out.name:
        cli.error('Pair each complete T25 simulation model with a same-named audit under runs/smoke')
    args.out.mkdir(parents=True, exist_ok=True)
    with writer(args.out):
        check(not (args.out/'manifest.json').exists(), 'Audit is already sealed')
        torch.set_num_threads(4)
        run(args)


if __name__ == '__main__':
    main()
