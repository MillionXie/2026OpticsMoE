"""Matched fixed/offset training with stagewise restart and same-checkpoint displacement ablation."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import train
from .continue_matched import key, load_pt, materialize_best, train_epoch, writer
from .corner_offset import CornerOffsetLG
from .replay_epoch_curves import SPLITS, check, metrics, read


PROFILE = train.TASK / 'configs' / 'corner_offset_matched_20261129.json'
REFERENCE_COHORT = 'longrun_matched_20261128'
BASE_CONFIGS = {'kather': 'kather2016.json', 'blood': 'bloodmnist128.json'}
COMMON = ('first_phase', 'global_phase', 'router_phase', 'shared_head.weight')
ROUTE_FIELDS = ('positions', 'power', 'router_capture')
FINAL_FILES = (
    'config.json',
    'metadata.json',
    'best_checkpoint.pt',
    'last_checkpoint.pt',
    'history.json',
    'result.json',
    'selection_lock.json',
    *(f'predictions_{s}.npz' for s in SPLITS),
)


def configuration(dataset, seed, mode, profile_path=PROFILE):
    profile = read(profile_path)
    check(
        dataset in profile['datasets'] and seed in profile['seeds'] and mode in profile['modes'],
        'Run is not in the specified cohort',
    )
    base = train.TASK / 'configs' / BASE_CONFIGS[dataset]
    data = read(base)
    check(
        all(data[k] == profile['training'][k] for k in ('batch', 'phase_lr', 'head_lr', 'label_smoothing'))
        and profile['offset_lr'] == profile['training']['offset_lr']
        and profile['max_offset_px'] == CornerOffsetLG.max_offset_px,
        'Training profile differs from optical/data settings',
    )
    # Original epoch limit is a property of its eight-epoch pilot. Here each stage
    # shares a fixed configuration and stores its actual target in its own receipt.
    data.pop('epochs')
    return {
        **data,
        'seed': seed,
        'mode': mode,
        'offset_lr': profile['offset_lr'],
        'offset_limit_px': profile['max_offset_px'],
        'data_config_sha256': train.sha256(base),
        'protocol_sha256': train.sha256(profile_path),
        'assigned_gpu_uuid': profile['gpu_uuids'][str(seed)],
    }


def optimizer_for(model, config):
    params = dict(model.named_parameters())
    groups = [
        {'params': [params[name] for name in COMMON[:3]], 'lr': config['phase_lr']},
        {'params': [params['shared_head.weight']], 'lr': config['head_lr']},
    ]
    extra = [v for n, v in params.items() if n not in COMMON]
    check(
        sum(p.numel() for p in extra) == (0 if config['mode'] == 'fixed' else 16),
        'Unexpected number of offset degrees of freedom',
    )
    if extra:
        groups.append({'params': extra, 'lr': config['offset_lr']})
    return torch.optim.Adam(groups)


def anchored_reference(dataset, seed, cohort=REFERENCE_COHORT, source=None):
    name = f'{dataset}_s{seed}_fixed'
    root = train.TASK / 'runs' / 'simulation' / cohort / name
    transfer = read(train.TASK / 'reports' / cohort / 'transfer.json')
    if cohort == REFERENCE_COHORT:
        known = transfer['verified'][name]['sha256']
    else:
        files = transfer['transfers']['train']['files']
        check(source and transfer['source'] == source and
              train.sha256(root/'manifest.json') == files[name+'/manifest.json'], 'Archived cohort identity mismatch')
        known = read(root/'manifest.json')
        check(all(files[name+'/'+n] == digest for n, digest in known.items()), 'Transferred fixed reference differs')
    check(
        read(root / 'manifest.json') == known and read(root / 'status.json')['state'] == 'complete',
        'Reference manifest or completion state differs from the archived transfer',
    )
    for n in (
        'best_checkpoint.pt',
        'config.json',
        'metadata.json',
        'selection_lock.json',
        'predictions_test.npz',
        'result.json',
    ):
        check(train.sha256(root / n) == known[n], f'Reference file differs from archive: {n}')
    lock = read(root / 'selection_lock.json')
    check(
        lock['mode'] == 'fixed'
        and lock['seed'] == seed
        and lock['target_epoch'] == 180
        and lock['TEST_selection_calls'] == 0
        and (source is None or source == lock['source_commit'])
        and lock['best_checkpoint_sha256'] == known['best_checkpoint.pt'],
        'Wrong archived fixed model',
    )
    return root, lock, known


@torch.inference_mode()
def verify_exact_zero(ref, model, split, batch, device, archived_file):
    fields, labels, ids = split
    scores = []
    route = {k: [] for k in ROUTE_FIELDS}
    ref.eval()
    model.eval()
    for start in range(0, len(ids), batch):
        fields_batch = fields[start : start + batch].to(device)
        old = ref(fields_batch)
        for force in (False, True):
            current = model(fields_batch, force_zero=force)
            for field in ('logits', 'ccd_features', *ROUTE_FIELDS):
                check(
                    torch.equal(old[field], current[field]), f'Zero displacement changed {field} at row {start}'
                )
            check(
                torch.equal(current['positions'], current['corners'])
                and not current['offsets'].count_nonzero(),
                'Reference replay has nonzero displacement',
            )
        scores.append(old['logits'].cpu())
        for k in route:
            route[k].append(old[k].cpu())
    prob = torch.cat(scores).softmax(1).numpy()
    with np.load(archived_file, allow_pickle=False) as z:
        check(
            np.array_equal(z['ids'], ids) and np.array_equal(z['labels'], labels.numpy()),
            'Reference test rows differ',
        )
        pred = prob.argmax(1)
        archived = {
            'max_abs_probability_delta': float(np.abs(prob - z['scores']).max()),
            'prediction_disagreements': int(np.count_nonzero(pred != z['predictions'])),
            'probabilities_bitwise_equal': bool(np.array_equal(prob, z['scores'])),
            'route_max_abs_delta': {k: float(np.abs(torch.cat(route[k]).numpy() - z[k]).max()) for k in route},
        }
    return {
        'n': len(ids),
        'current_same_device_bitwise': dict.fromkeys(('logits', 'ccd_features', *ROUTE_FIELDS), True),
        'natural_zero_and_force_zero_verified': True,
        'archived_reference_replay': archived,
    }


def admission(model, cfg, dataset, inputs, identity, device):
    root, lock, known = anchored_reference(dataset, cfg['seed'], cfg.get('reference_cohort', REFERENCE_COHORT),
                                          cfg.get('reference_source'))
    original_meta = read(root / 'metadata.json')
    check(
        original_meta['data'] == identity
        and (device.type == 'cpu' or original_meta['gpu_uuid'] == cfg['assigned_gpu_uuid']),
        'Archived data or GPU assignment differs',
    )
    payload = load_pt(root / 'best_checkpoint.pt')
    check(
        payload['epoch'] == lock['selected_epoch']
        and payload['mode'] == 'fixed'
        and set(payload['model']) == set(COMMON),
        'Wrong reference tensors',
    )
    reference = train.build_model('fixed', cfg['num_classes']).to(device)
    reference.load_state_dict(payload['model'], strict=True)
    model.load_fixed_state_dict(payload['model'])
    test = verify_exact_zero(
        reference, model, inputs['test'], cfg['batch'], device, root / 'predictions_test.npz'
    )
    del reference
    fields, labels, ids = inputs['train']
    chosen = np.array([np.flatnonzero(labels.numpy() == k)[0] for k in range(cfg['num_classes'])])
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = optimizer_for(model, cfg)
    model.train()
    loss = F.cross_entropy(
        model(fields[chosen].to(device))['logits'],
        labels[chosen].to(device),
        label_smoothing=cfg['label_smoothing'],
    )
    loss.backward()
    grads = {n: p.grad.norm().item() for n, p in model.named_parameters()}
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    opt.step()
    updates = {n: (p.detach() - initial[n]).abs().max().item() for n, p in model.named_parameters()}
    check(
        np.isfinite(loss.item())
        and all(np.isfinite(v) for v in (*grads.values(), *updates.values()))
        and all(updates[n] > 0 for n in COMMON),
        'Expected finite live optical/router/readout update',
    )
    if cfg['mode'] in ('offset', 'recoverable_offset'):
        check(any(updates[n] > 0 for n in updates if n not in COMMON), 'No offset gradient update at zero')
    return {
        'original_run': root.relative_to(train.TASK).as_posix(),
        'reference_best_sha256': known['best_checkpoint.pt'],
        'reference_predictions_sha256': known['predictions_test.npz'],
        'reference_selected_epoch': lock['selected_epoch'],
        'test_equivalence': test,
        'TRAIN_ids': ids[chosen].tolist(),
        'TRAIN_probe_loss': loss.item(),
        'gradient_L2': grads,
        'max_abs_update': updates,
        'formal_initialization': 'fresh common seeded initialization',
    }


class PairedOutput(torch.nn.Module):
    """Use the standard T24 evaluator while capturing auxiliary fields at its exact batches."""

    def __init__(self, model, force_zero):
        super().__init__()
        self.model = model
        self.force_zero = force_zero
        self.extra = {k: [] for k in ('corners', 'offsets', 'slots')}

    def forward(self, fields):
        z = self.model(fields, force_zero=self.force_zero)
        for k in self.extra:
            self.extra[k].append(z[k].cpu())
        return z


def final_split(model, data, cfg, device, out, split):
    views, results = [], []
    scratch = out / f'{split}.pass.tmp.npz'
    packed = out / f'{split}.paired.tmp.npz'
    try:
        for force in (False, True):
            view = PairedOutput(model, force)
            results.append(train.evaluate(view, data, cfg['batch'], device, scratch))
            with np.load(scratch, allow_pickle=False) as f:
                views.append({k: f[k] for k in f.files})
            views[-1].update({k: torch.cat(v).numpy() for k, v in view.extra.items()})
        on, off = views
        check(
            all(
                np.array_equal(on[k], off[k])
                for k in ('ids', 'labels', 'corners', 'slots', 'power', 'router_capture')
            ),
            'Position intervention changed routing, gate weight or sample identity',
        )
        check(
            np.array_equal(off['positions'], on['corners'])
            and not np.any(off['offsets'])
            and np.array_equal(on['offsets'], on['positions'] - on['corners']),
            'Inconsistent offset counterfactual',
        )
        if cfg['mode'] == 'fixed':
            check(
                np.array_equal(on['scores'], off['scores']) and not np.any(on['offsets']),
                'Fixed intervention differs',
            )
        for k in ('positions', 'power', 'router_capture', 'scores', 'predictions'):
            on['zero_' + k] = off[k]
        np.savez_compressed(packed, **on)
        packed.replace(out / f'predictions_{split}.npz')
    finally:
        packed.unlink(missing_ok=True)
        scratch.unlink(missing_ok=True)
    return results


def restore(state, model, opt, cfg, commit):
    check(state['config'] == cfg and state['source_commit'] == commit, 'Wrong resume identity')
    hist, best = state['history'], state['selected_best']
    check(
        state['epoch'] == len(hist)
        and state['validation'] == hist[-1]['validation']
        and best['epoch'] == max(hist, key=lambda row: key(row['validation']))['epoch']
        and best['validation'] == hist[best['epoch'] - 1]['validation'],
        'Wrong resume history or VAL-best identity',
    )
    rng = np.random.default_rng(cfg['seed'])
    n, batch = cfg['expected_counts']['train'], cfg['batch']
    steps = (n + batch - 1) // batch
    for e, row in enumerate(hist, 1):
        order = rng.permutation(n).astype(np.int64)
        check(
            row['epoch'] == e
            and row['train_steps'] == steps
            and hashlib.sha256(order.tobytes()).hexdigest() == row['minibatch_order_sha256'],
            'Invalid epoch order/budget',
        )
    check(rng.bit_generator.state == state['shuffle_rng_state'], 'Invalid shuffle state')
    check(
        opt.state_dict()['param_groups'] == state['optimizer']['param_groups'],
        'Optimizer configuration changed',
    )
    model.load_state_dict(state['model'], strict=True)
    opt.load_state_dict(state['optimizer'])
    check(
        len(opt.state) == len(tuple(model.parameters()))
        and all(s['step'].item() == len(hist) * steps for s in opt.state.values()),
        'Invalid Adam update counts',
    )
    torch.set_rng_state(state['torch_rng_state'])
    if next(model.parameters()).is_cuda:
        torch.cuda.set_rng_state(state['cuda_rng_state'], next(model.parameters()).device)
    return rng, hist, best


def metadata(args, cfg, model, device, gpu):
    # Hash the common four tensors using the same name/dtype/shape schema as the original baseline.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg['seed'])
        ref = train.build_model('fixed', cfg['num_classes'])
    check(
        all(torch.equal(model.state_dict()[n], v) for n, v in ref.state_dict().items()),
        'Paired initialization differs',
    )
    check(
        all(not p.count_nonzero() for n, p in model.named_parameters() if n not in COMMON),
        'Nonzero starting offsets',
    )
    return {
        'dataset': cfg['dataset'],
        'mode': cfg['mode'],
        'seed': cfg['seed'],
        'config': cfg,
        'source_commit': os.environ.get('T24_OFFSET_SOURCE_COMMIT')
        or subprocess.check_output(['git', '-C', str(train.REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        'source_sha256': train.source_files(),
        'initial_common_state_sha256': train.state_digest(ref),
        'initial_state_sha256': train.state_digest(model),
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'gpu_uuid': gpu,
        'gpu_model': torch.cuda.get_device_name(device) if gpu else None,
        'device': str(device),
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'python': platform.python_version(),
        'admission': args.admission,
        'selection': 'highest VAL correct, then lowest CE, then earliest exact tie',
        'TEST_use': 'diagnostic only; original TEST previously exposed during T17 development',
        'optimizer': {
            'name': 'Adam',
            'phase_lr': cfg['phase_lr'],
            'head_lr': cfg['head_lr'],
            'offset_lr': cfg['offset_lr'] if cfg['mode'] != 'fixed' else None,
            'clip_gradient_norm': 5.0,
            'weight_decay': 0.0,
            'schedule': 'constant',
        },
    }


def fit_and_finalize(args, model, cfg, inputs, commit, device, observer=None):
    out = args.out
    opt = optimizer_for(model, cfg)
    last = out / 'last_checkpoint.pt'
    hist, best = [], None
    rng = np.random.default_rng(cfg['seed'])
    if last.exists():
        state = load_pt(last)
        rng, hist, best = restore(state, model, opt, cfg, commit)
        materialize_best(out, best)
        train.write(out / 'history.json', hist)
        del state
    if args.finalize:
        check(best is not None, 'Finalize requires a committed epoch')
        if 'fixed_epochs' in cfg:
            check(len(hist) == cfg['fixed_epochs'], 'Finalize requires the complete preregistered budget')
        model.load_state_dict(best['model'], strict=True)
        lock = {
            'mode': cfg['mode'],
            'seed': cfg['seed'],
            'source_commit': commit,
            'selected_epoch': best['epoch'],
            'target_epoch': len(hist),
            'best_checkpoint_sha256': train.sha256(out / 'best_checkpoint.pt'),
            'TEST_selection_calls': 0,
        }
        train.write(out / 'selection_lock.json', lock)
        zero = {}
        result = {**lock, 'force_zero': zero, 'diagnostic_TEST_calls': len(hist)}
        for s in SPLITS:
            result[s], zero[s] = final_split(model, inputs[s], cfg, device, out, s)
            row = hist[best['epoch'] - 1]['validation' if s == 'val' else s]
            check(result[s]['correct'] == row['correct'], f'Locked {s} count changed')
        train.write(out / 'result.json', result)
        train.write(out / 'manifest.json', {n: train.sha256(out / n) for n in FINAL_FILES})
        train.write(
            out / 'status.json',
            dict(state='complete', epoch=len(hist), selected_epoch=best['epoch'], pid=os.getpid()),
        )
        return
    target = args.to_epoch
    check(target >= len(hist), 'Cannot lower an already committed epoch')
    for e in range(len(hist) + 1, target + 1):
        started = time.monotonic()
        if observer is None:
            row = train_epoch(model, opt, inputs, cfg, rng, device)
            evaluate = train.evaluate
        else:
            row = observer.epoch(model, opt, inputs, cfg, rng, device, e)
            evaluate = observer.evaluate
        val = evaluate(model, inputs['val'], cfg['batch'], device)
        snap = {
            'config': cfg,
            'model': model.state_dict(),
            'epoch': e,
            'mode': cfg['mode'],
            'source_commit': commit,
            'validation': val,
        }
        won = best is None or key(val) > key(best['validation'])
        if won:
            best = {**snap, 'model': {n: p.detach().cpu().clone() for n, p in snap['model'].items()}}
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == 'cuda' else []):
            for s in ('train', 'test'):
                measurement = evaluate(model, inputs[s], cfg['batch'], device)
                row[s] = metrics(measurement)
                if observer is not None:
                    row[s]['frozen_movement'] = measurement['frozen_movement']
        row.update(epoch=e, validation=val, elapsed_seconds=time.monotonic() - started)
        hist.append(row)
        payload = {
            **snap,
            'history': hist,
            'selected_best': best,
            'optimizer': opt.state_dict(),
            'shuffle_rng_state': rng.bit_generator.state,
            'torch_rng_state': torch.get_rng_state(),
        }
        if device.type == 'cuda':
            payload['cuda_rng_state'] = torch.cuda.get_rng_state(device)
        train.save_checkpoint(last, payload)
        if won:
            train.save_checkpoint(out / 'best_checkpoint.pt', best)
        train.write(out / 'history.json', hist)
        train.write(
            out / 'status.json',
            dict(state='training', epoch=e, target_epoch=target, selected_epoch=best['epoch'], pid=os.getpid()),
        )
        print(f"E{e} VAL {val['correct']}/{val['n']} best E{best['epoch']}", flush=True)
    train.write(
        out / 'status.json',
        dict(
            state='stage_complete',
            epoch=target,
            target_epoch=target,
            selected_epoch=best['epoch'],
            pid=os.getpid(),
        ),
    )


def run(args, cfg=None, observer=None, entry_module=None):
    out, device = args.out, torch.device(args.device)
    if cfg is None:
        cfg = configuration(args.dataset, args.seed, args.mode)
    gpu = train.require_authorized_gpu(cfg['authorized_gpu_uuids']) if device.type == 'cuda' else None
    check(gpu is None or gpu == cfg['assigned_gpu_uuid'], 'Unexpected physical GPU for this paired seed')
    torch.set_num_threads(4)
    torch.manual_seed(cfg['seed'])
    model = CornerOffsetLG(mode=cfg['mode'], num_classes=cfg['num_classes'])
    meta = metadata(args, cfg, model, device, gpu)
    mpath = out / 'metadata.json'
    if mpath.exists():
        old = read(mpath)
        check(all(old[k] == v for k, v in meta.items()), 'Run identity, source, configuration or GPU changed')
        if (
            (out / 'manifest.json').exists()
            and (out / 'status.json').exists()
            and read(out / 'status.json')['state'] == 'complete'
        ):
            check(args.finalize or args.admission, 'Formal run already finalized')
            check(
                all(train.sha256(out / n) == s for n, s in read(out / 'manifest.json').items()),
                'Finalized archive SHA changed',
            )
            return
    else:
        check(not any(p.name != '.writer.lock' for p in out.iterdir()), 'Output contains unrelated files')
    train.write(out / 'config.json', cfg)
    meta.update(
        config_file_sha256=train.sha256(out / 'config.json'),
        pid=os.getpid(),
        command=[sys.executable, '-m', entry_module or __spec__.name, *sys.argv[1:]],
    )
    train.write(mpath, meta)
    train.write(out / 'status.json', dict(state='loading', pid=os.getpid(), target_epoch=args.to_epoch))
    inputs, identity = train.load_inputs(cfg, device)
    meta['data'] = identity
    train.write(mpath, meta)
    model.to(device)
    if args.admission:
        evidence = admission(model, cfg, args.dataset, inputs, identity, device)
        train.write(
            out / 'admission.json',
            {**evidence, 'source_commit': meta['source_commit'], 'gpu_uuid': gpu, 'mode': cfg['mode']},
        )
        train.write(
            out / 'manifest.json',
            {n: train.sha256(out / n) for n in ('config.json', 'metadata.json', 'admission.json')},
        )
        train.write(out / 'status.json', dict(state='complete', admission=True, pid=os.getpid()))
    else:
        fit_and_finalize(args, model, cfg, inputs, meta['source_commit'], device, observer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=BASE_CONFIGS, required=True)
    p.add_argument('--seed', type=int, choices=(37, 53), required=True)
    p.add_argument('--mode', choices=('fixed', 'offset'), required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--out', type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--admission', action='store_true')
    g.add_argument('--finalize', action='store_true')
    g.add_argument('--to-epoch', type=int)
    args = p.parse_args()
    args.out = args.out.resolve()
    base = train.TASK / 'runs' / ('smoke' if args.admission else 'simulation')
    if not args.out.is_relative_to(base) or args.out == base or args.to_epoch is not None and args.to_epoch < 1:
        p.error('Use a task-local run and a positive epoch target')
    args.out.mkdir(parents=True, exist_ok=True)
    with writer(args.out):
        run(args)


if __name__ == '__main__':
    main()
