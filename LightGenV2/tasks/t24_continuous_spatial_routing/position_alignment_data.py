"""Verify archived continuous routes and extract the frozen CCD readout input."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import train
from .audit_recovery_slot_means import checked_run
from .continue_matched import load_pt, writer
from .corner_offset import CornerOffsetLG
from .replay_epoch_curves import SPLITS, check, read


PROFILE = train.TASK / 'configs' / 'position_alignment_20261130.json'
ROUTE = ('positions', 'power', 'router_capture', 'corners', 'slots')


def archived_inputs(dataset, seed, device):
    profile = read(PROFILE)
    root = train.TASK / 'runs' / 'simulation' / profile['parent_cohort'] / f'{dataset}_s{seed}_recoverable_offset'
    cfg, meta, lock, result, files = checked_run(root, dataset, seed)
    check(meta['source_commit'] == profile['parent_source'], 'Wrong original training source')
    if device.type == 'cuda':
        gpu = train.require_authorized_gpu(cfg['authorized_gpu_uuids'])
        check(gpu == profile['gpu_uuids'][str(seed)] == meta['gpu_uuid'], 'Use the original seed GPU')
    else:
        gpu = None
    inputs, identity = train.load_inputs(cfg, device)
    check(identity == meta['data'], 'Original data identity changed')
    payload = load_pt(root / 'best_checkpoint.pt')
    check(payload['source_commit'] == lock['source_commit'] and payload['config'] == cfg
          and payload['epoch'] == lock['selected_epoch'], 'Wrong VAL-selected original weights')
    routes = {}
    for split in SPLITS:
        name = f'predictions_{split}.npz'
        check(train.sha256(root / name) == files[name], f'Archived {split} routes differ')
        with np.load(root / name, allow_pickle=False) as data:
            fields, labels, ids = inputs[split]
            check(np.array_equal(ids, data['ids']) and np.array_equal(labels.numpy(), data['labels']),
                  f'Archived {split} order differs')
            routes[split] = {name: torch.from_numpy(data[name]) for name in (*ROUTE, 'scores', 'predictions')}
    identity = dict(dataset=dataset, seed=seed, parent_sha256=files['best_checkpoint.pt'],
                    parent_manifest_sha256=train.sha256(root / 'manifest.json'),
                    parent_prediction_sha256={s: files[f'predictions_{s}.npz'] for s in SPLITS},
                    parent_source=meta['source_commit'], parent_epoch=lock['selected_epoch'],
                    parent_test=result['test'], gpu_uuid=gpu, data=identity)
    return inputs, routes, payload['model'], cfg, identity


@torch.inference_mode()
def export_features(dataset, seed, destination, device, source):
    inputs, routes, state, cfg, identity = archived_inputs(dataset, seed, device)
    model = CornerOffsetLG('recoverable_offset', cfg['num_classes']).to(device).eval()
    model.load_state_dict(state, strict=True)
    comparisons = {}
    for split, (fields, labels, ids) in inputs.items():
        route = routes[split]
        blocks = []
        max_score_error = 0.
        for start in range(0, len(labels), cfg['batch']):
            rows = slice(start, start + cfg['batch'])
            z = model(fields[rows].to(device))
            for k in ROUTE:
                check(torch.equal(z[k].cpu(), route[k][rows]), f'Different {split} route {k}')
            scores = z['logits'].cpu().softmax(1)
            error = (scores - route['scores'][rows]).abs().max().item()
            max_score_error = max(max_score_error, error)
            check(error <= 1e-5 and torch.equal(scores.argmax(1), route['predictions'][rows]),
                  f'Archived {split} CCD replay differs')
            blocks.append(z['ccd_features'].cpu())
        features = torch.cat(blocks).numpy()
        check(features.shape == (len(ids), 784) and np.isfinite(features).all(), 'Invalid CCD features')
        np.savez_compressed(destination / f'features_{split}.npz', ids=ids, labels=labels.numpy(),
                            ccd_features=features)
        comparisons[split] = dict(n=len(ids), max_probability_abs_delta=max_score_error, predictions_equal=True)
    train.write(destination / 'metadata.json', dict(identity, source_commit=source, source_sha256=train.source_files(),
                                                     replay=comparisons, command=sys.argv, optimization_steps=0))
    files = ['metadata.json', *(f'features_{s}.npz' for s in SPLITS)]
    train.write(destination / 'manifest.json', {k: train.sha256(destination / k) for k in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('kather', 'blood'), required=True)
    parser.add_argument('--seed', type=int, choices=(37, 53), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = train.TASK / 'runs' / 'smoke' / PROFILE.stem
    out = args.out.resolve()
    check(out == root / f'{args.dataset}_s{args.seed}_features', 'Wrong feature output directory')
    out.mkdir(parents=True, exist_ok=True)
    with writer(out):
        check(not (out / 'manifest.json').exists(), 'Features are already sealed')
        torch.set_num_threads(4)
        export_features(args.dataset, args.seed, out, torch.device('cuda'), os.environ['T24_ALIGNMENT_SOURCE'])
    print(args.dataset, args.seed, 'frozen CCD features sealed', flush=True)


if __name__ == '__main__':
    main()
