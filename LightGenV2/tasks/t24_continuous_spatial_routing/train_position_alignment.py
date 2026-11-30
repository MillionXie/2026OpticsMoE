"""Fine-tune absolute and registered masks with identical frozen Top-2 routes."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import train
from .continue_matched import key, load_pt, materialize_best, writer
from .position_alignment_data import PROFILE, archived_inputs
from .position_registered_mask import PositionRegisteredMaskLG
from .replay_epoch_curves import SPLITS, check, read
from .run_corner_offset_cohort import dispatch


FIT = ('first_phase', 'global_phase', 'shared_head.weight')
FROZEN = ('router_phase', 'offset_bias', 'offset_slope')


def relocate(route, rows, inward_shift, device):
    coords = route['positions'][rows].to(device)
    if isinstance(inward_shift, np.ndarray) or inward_shift != 0:
        corners = route['corners'][rows].to(device)
        signs = torch.where(corners == 0, 1., -1.)
        coords = coords + signs * torch.as_tensor(inward_shift, device=device, dtype=coords.dtype)
    return coords, route['power'][rows].to(device), route['router_capture'][rows].to(device)


def geometry(routes, shifts):
    overview = {}
    for split, route in routes.items():
        overview[split] = {}
        for shift in shifts:
            coords = relocate(route, slice(None), shift, 'cpu')[0]
            boxes = (coords[:, 0] - coords[:, 1]).abs()
            check((coords >= 0).all() and (coords <= 254).all() and (boxes.amax(1) >= 225).all(),
                  'Registered optical intervention went beyond the plane or overlapped')
            bottom, right = (coords > 127).long().unbind(-1)
            check(torch.equal(2 * bottom + right, route['slots']), 'Placement changed an optical slot')
            overview[split][str(shift)] = float(boxes.amax(1).min())
    return overview


def schedule(rng, count, cfg):
    order = rng.permutation(count)
    shifts = rng.uniform(0., cfg['jitter_max_px_per_axis'], size=(count, 1, 2)).astype(np.float32)
    shifted = rng.random(count) < cfg['jitter_probability']
    shifts[~shifted] = 0.
    return order, shifts, int(shifted.sum())


@torch.inference_mode()
def evaluate(model, split, route, batch, device, shift=0, path=None):
    model.eval()
    fields, labels, ids = split
    values = []
    for start in range(0, len(ids), batch):
        rows = slice(start, start + batch)
        z = model.forward_with_route(fields[rows].to(device), *relocate(route, rows, shift, device))
        values.append(z['logits'].cpu())
    logits = torch.cat(values)
    scores = logits.softmax(1)
    predictions = scores.argmax(1)
    check(torch.isfinite(scores).all(), 'Nonfinite optical evaluation')
    n = len(ids)
    correct = (predictions == labels).sum().item()
    if path:
        coords = relocate(route, slice(None), shift, 'cpu')[0]
        np.savez_compressed(path, ids=ids, labels=labels.numpy(), scores=scores.numpy(),
                            predictions=predictions.numpy(), positions=coords.numpy(),
                            slots=route['slots'].numpy(), power=route['power'].numpy())
    n_classes = logits.shape[1]
    confusion = torch.bincount(labels * n_classes + predictions, minlength=n_classes**2)
    disagreements = (predictions != route['predictions']).sum().item()
    return dict(n=n, correct=correct, accuracy=correct/n, cross_entropy=F.cross_entropy(logits, labels).item(),
                confusion=confusion.reshape(n_classes, n_classes).tolist(),
                max_probability_delta_from_parent=(scores-route['scores']).abs().max().item(),
                prediction_disagreements_from_parent=disagreements)


def optimize_epoch(model, optimizer, split, route, cfg, rng, device):
    fields, labels, _ = split
    order, shifts, shifted = schedule(rng, len(labels), cfg)
    running_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    model.train()
    batch = cfg['batch']
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        optimizer.zero_grad(set_to_none=True)
        coords = relocate(route, rows, shifts[rows], device)
        logits = model.forward_with_route(fields[rows].to(device), *coords)['logits']
        target = labels[rows].to(device)
        loss = F.cross_entropy(logits, target, label_smoothing=cfg['label_smoothing'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        running_loss += loss.detach() * len(rows)
        correct += (logits.detach().argmax(1) == target).sum()
    return dict(train_n=len(order), online_train_correct=correct.item(), train_loss=running_loss.item()/len(order),
                train_steps=(len(order)+batch-1)//batch, jittered_samples=shifted,
                order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                jitter_sha256=hashlib.sha256(shifts.tobytes()).hexdigest())


def model_and_optimizer(state, num_classes, registration, cfg, device):
    model = PositionRegisteredMaskLG(num_classes=num_classes, registration=registration).to(device)
    model.load_state_dict(state, strict=True)
    named = dict(model.named_parameters())
    check(set(named) == set(FIT+FROZEN), 'Wrong parameter identity')
    for name in FROZEN:
        named[name].requires_grad_(False)
    optimizer = torch.optim.Adam([{'params': [named[k] for k in FIT[:2]], 'lr': cfg['phase_lr']},
                                  {'params': [named[FIT[2]]], 'lr': cfg['head_lr']}])
    return model, optimizer


def audit_frozen(model, parent):
    named = dict(model.named_parameters())
    check(all(torch.equal(named[n].detach().cpu(), parent[n]) and named[n].grad is None for n in FROZEN),
          'Frozen router changed')


def admit(model, optimizer, inputs, routes, state, cfg, device):
    fields, labels, ids = inputs['train']
    rows = np.array([np.flatnonzero(labels.numpy() == k)[0] for k in range(model.shared_head.out_features)])
    images = fields[rows].to(device)
    coords, power, capture = relocate(routes['train'], rows, 0, device)
    corners = routes['train']['corners'][rows].to(device)
    comparison = PositionRegisteredMaskLG(num_classes=model.shared_head.out_features, registration='absolute').to(device)
    comparison.load_state_dict(state, strict=True)
    with torch.no_grad():
        absolute = comparison.forward_with_route(images, corners, power, capture)
        current = model.forward_with_route(images, corners, power, capture)
        current_natural = model.forward_with_route(images, coords, power, capture)
        absolute_probs = comparison.forward_with_route(images, coords, power, capture)['logits'].cpu().softmax(1)
        score_delta = (absolute_probs-routes['train']['scores'][rows]).abs().max().item()
        check(score_delta <= 1e-5, 'Absolute optical route differs from archive')
        zero_ccd_delta = (current['ccd_features']-absolute['ccd_features']).abs().max().item()
        zero_logit_delta = (current['logits']-absolute['logits']).abs().max().item()
        check(zero_ccd_delta <= 2e-5 and zero_logit_delta <= 2e-5, 'Zero-offset forward differs')
        field = model.first_mask_field(model._normalize_amplitude(images), coords, power)
        reference = comparison.first_mask_field(comparison._normalize_amplitude(images), coords, power)
        amplitude_delta = (field.abs()-reference.abs()).abs().max().item()
        check(amplitude_delta <= 1e-6 and torch.equal(current_natural['slots'], routes['train']['slots'][rows].to(device)),
              'Registered first-mask changed amplitude or hard routing')
    loss = F.cross_entropy(model.forward_with_route(images, coords, power, capture)['logits'], labels[rows].to(device))
    loss.backward()
    gradients = {name:p.grad.norm().item() for name,p in model.named_parameters() if name in FIT}
    check(all(np.isfinite(v) and v > 0 for v in gradients.values()), 'Expected live optical/readout gradients')
    optimizer.step()
    changed = {n: (model.state_dict()[n].cpu()-state[n]).abs().max().item() for n in FIT}
    check(all(v > 0 for v in changed.values()), 'Expected actual optical/readout parameter updates')
    audit_frozen(model, state)
    return dict(TRAIN_ids=ids[rows].tolist(), zero_CCD_delta=zero_ccd_delta, zero_logit_delta=zero_logit_delta,
                absolute_probability_delta=score_delta, incident_amplitude_delta=amplitude_delta,
                grad_l2=gradients, changed=changed)


def checkpoint(model, metadata, epoch, val):
    return dict(model=model.state_dict(), epoch=epoch, mode=metadata['mode'],
                source_commit=metadata['source_commit'], validation=val, parent_sha256=metadata['parent_sha256'])


def fit(model, optimizer, out, inputs, routes, cfg, metadata, parent, target, device, status):
    rng = np.random.default_rng(metadata['seed'])
    history = []
    last = out / 'last_checkpoint.pt'
    if last.exists():
        old = load_pt(last)
        check(old['metadata'] == metadata, 'Run metadata changed on resume')
        model.load_state_dict(old['model'], strict=True)
        optimizer.load_state_dict(old['optimizer'])
        history = old['history']
        rng.bit_generator.state = old['rng']
        best = old['best']
        materialize_best(out, best)
    else:
        val = evaluate(model, inputs['val'], routes['val'], cfg['batch'], device)
        if metadata['mode'] == 'absolute':
            check(val['prediction_disagreements_from_parent'] == 0 and val['max_probability_delta_from_parent'] <= 1e-5,
                  'Absolute E0 failed the full frozen VAL replay')
        history.append(dict(epoch=0, validation=val))
        best = load_initial(model, metadata, val)
    check(history[-1]['epoch'] <= target, 'Resume epoch exceeds budget')
    for epoch in range(history[-1]['epoch']+1, target+1):
        started = time.monotonic()
        row = optimize_epoch(model, optimizer, inputs['train'], routes['train'], cfg, rng, device)
        val = evaluate(model, inputs['val'], routes['val'], cfg['batch'], device)
        audit_frozen(model, parent)
        history.append(dict(row, epoch=epoch, validation=val, seconds=time.monotonic()-started))
        current = checkpoint(model, metadata, epoch, val)
        if key(val) > key(best['validation']):
            best = dict(current, model={n:v.detach().cpu().clone() for n,v in current['model'].items()})
        train.save_checkpoint(last, dict(current, optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                                         metadata=metadata, best=best, history=history))
        materialize_best(out, best)
        train.write(out/'history.json', history)
        train.write(out/'status.json', dict(status, state='training', epoch=epoch, selected_epoch=best['epoch']))
        print(f"E{epoch} VAL {val['correct']}/{val['n']} best E{best['epoch']} {history[-1]['seconds']:.1f}s",flush=True)
    train.write(out/'history.json', history)
    train.write(out/'status.json', dict(status, state='stage_complete', epoch=target, selected_epoch=best['epoch']))


def load_initial(model, metadata, val):
    initial = checkpoint(model, metadata, 0, val)
    initial['model'] = {n:p.detach().cpu().clone() for n,p in initial['model'].items()}
    return initial


def seal(model, out, inputs, routes, cfg, metadata, parent, profile, device, status):
    best_file, last_file = (out / f'{name}_checkpoint.pt' for name in ('best', 'last'))
    best, last = (load_pt(path) for path in (best_file, last_file))
    check(last['metadata'] == metadata and last['epoch'] == profile['fixed_epochs'] and
          best['epoch'] == last['best']['epoch'], 'Wrong sealed training budget')
    check(all(torch.equal(v,last['best']['model'][n]) for n,v in best['model'].items()), 'Wrong best weights')
    lock = dict(best_sha256=train.sha256(best_file), last_sha256=train.sha256(last_file),
                selected_epoch=best['epoch'], TEST_selection_calls=0, source_commit=metadata['source_commit'])
    train.write(out/'selection_lock.json', lock)
    results = {}
    for label, saved in (('selected', best), ('last', last)):
        model.load_state_dict(saved['model'], strict=True)
        audit_frozen(model, parent)
        result = {}
        for shift in profile['test_inward_shifts_px_per_axis']:
            prediction = out / f'{label}_test_inward{shift}.npz'
            result[str(shift)] = evaluate(model, inputs['test'], routes['test'], cfg['batch'], device, shift, prediction)
        results[label] = result
    model.load_state_dict(best['model'], strict=True)
    selected_train = evaluate(model, inputs['train'], routes['train'], cfg['batch'], device)
    selected_val = evaluate(model, inputs['val'], routes['val'], cfg['batch'], device)
    check(selected_val['correct'] == best['validation']['correct'] and
          abs(selected_val['cross_entropy'] - best['validation']['cross_entropy']) <= 1e-6,
          'Selected VAL replay differs')
    train.write(out/'result.json', dict(lock, epoch=last['epoch'], train=selected_train, val=selected_val,
                                       test=results, optimizer_steps=sum(r['train_steps'] for r in last['history'][1:])))
    names = ('result.json','history.json','config.json','metadata.json','selection_lock.json',
             'best_checkpoint.pt','last_checkpoint.pt')
    train.write(out/'manifest.json', {p.name:train.sha256(p) for p in
                [*(out/f for f in names), *sorted(out.glob('*_test_inward*.npz'))]})
    train.write(out/'status.json', dict(status, state='complete', epoch=last['epoch'], selected_epoch=best['epoch']))


def worker(args, profile, source):
    folder = 'smoke' if args.admission else 'simulation'
    root = train.TASK/'runs'/folder/PROFILE.stem
    out = args.out.resolve()
    check(out == root/f'{args.dataset}_s{args.seed}_{args.mode}', 'Wrong run directory')
    out.mkdir(parents=True, exist_ok=True)
    with writer(out):
        status = dict(pid=os.getpid(), target_epoch=profile['fixed_epochs'])
        train.write(out/'status.json', dict(status, state='loading'))
        device = torch.device('cuda')
        inputs, routes, state, original, identity = archived_inputs(args.dataset,args.seed,device)
        cfg = profile['training']
        metadata = dict(identity, source_commit=source, source_sha256=train.source_files(), torch=str(torch.__version__),
                        cuda=torch.version.cuda, python=platform.python_version(), mode=args.mode,
                        profile_sha256=train.sha256(PROFILE),
                        geometry=geometry(routes, profile['test_inward_shifts_px_per_axis']))
        files = out/'metadata.json'
        if files.exists():
            check(read(files) == metadata, 'Cannot overwrite a different run')
        else:
            train.write(files, metadata)
            train.write(out/'config.json', dict(profile, dataset=args.dataset, seed=args.seed, mode=args.mode,
                                               actual_command=sys.argv))
        model, optimizer = model_and_optimizer(state, original['num_classes'], args.mode, cfg, device)
        if args.admission:
            train.write(out/'admission.json', admit(model,optimizer,inputs,routes,state,cfg,device))
            train.write(out/'status.json', dict(status,state='complete'))
        elif args.finalize:
            seal(model,out,inputs,routes,cfg,metadata,state,profile,device,status)
        else:
            check(args.to_epoch == profile['fixed_epochs'], 'Wrong matched epoch budget')
            fit(model,optimizer,out,inputs,routes,cfg,metadata,state,args.to_epoch,device,status)


def cohort(profile, source):
    sim = train.TASK/'runs'/'simulation'/PROFILE.stem
    smoke = train.TASK/'runs'/'smoke'/PROFILE.stem
    for folder in (sim,smoke):
        folder.mkdir(parents=True,exist_ok=True)
    state = dict(pid=os.getpid(), source_commit=source, target_epoch=profile['fixed_epochs'])
    with writer(sim):
        try:
            train.write(sim/'cohort_status.json',dict(state,state='running',stage='admission'))
            dispatch('admission',smoke,profile,worker_module=Path(__file__).stem)
            train.write(smoke/'cohort_status.json',dict(state,state='complete',stage='admission'))
            for stage in ('train','finalize'):
                train.write(sim/'cohort_status.json',dict(state,state='running',stage=stage))
                dispatch(stage,sim,profile,profile['fixed_epochs'],worker_module=Path(__file__).stem)
            train.write(sim/'cohort_status.json',dict(state,state='complete',stage='finalize',epoch=profile['fixed_epochs']))
        except BaseException as exc:
            train.write(sim/'cohort_status.json',dict(state,state='failed',error=str(exc)))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('kather','blood'))
    p.add_argument('--seed',type=int,choices=(37,53))
    p.add_argument('--mode',choices=('absolute','local'))
    p.add_argument('--out',type=Path)
    p.add_argument('--device',choices=('cuda',),default='cuda')
    group = p.add_mutually_exclusive_group(required=True)
    for flag in ('admission','finalize','cohort'):
        group.add_argument('--'+flag,action='store_true')
    group.add_argument('--to-epoch',type=int)
    args = p.parse_args()
    profile = read(PROFILE)
    source = os.environ['T24_ALIGNMENT_SOURCE']
    check(re.fullmatch('[a-f0-9]{40}',source) is not None,'Missing pinned Git training source')
    torch.set_num_threads(4)
    if args.cohort:
        cohort(profile,source)
    else:
        worker(args,profile,source)


if __name__ == '__main__':
    main()
