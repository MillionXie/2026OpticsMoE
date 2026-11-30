"""Train the matched four-corner T25 Fourier expert cohort."""
import argparse
import hashlib
from itertools import combinations
import os
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from LightGenV2.tasks.t24_continuous_spatial_routing import train as paired
from LightGenV2.tasks.t24_continuous_spatial_routing.continue_matched import key, load_pt, materialize_best, writer
from LightGenV2.tasks.t24_continuous_spatial_routing.replay_epoch_curves import SPLITS, check, read
from .fourier_experts import FourierExpertsLG
from .train import DIAGNOSTIC_FIELDS, check_power, optimizer_for


TASK = Path(__file__).resolve().parent
PROFILE = TASK / 'configs' / 'matched_fourier_20261130.json'
PAIRS = np.array(list(combinations(range(4), 2)), dtype=np.int64)


def configuration(dataset, seed, arm, profile):
    parent = TASK.parent / profile['base_configs'][dataset]
    base = read(parent)
    check(all(base[k] == profile['training'][k] for k in ('phase_lr', 'head_lr', 'batch', 'label_smoothing')),
          'Matched optimizer differs from the historical data profile')
    return dict(base, seed=seed, arm=arm, model_arm='fourier_diverse' if arm == 'fourier_diverse_swap' else arm,
                fourier_slots=profile['fourier_slots'][arm], expert_types=profile['expert_types'][arm],
                **{k:profile['training'][k] for k in ('clip_grad_norm','exploration_epochs','exploration_every_n_images')},
                epochs=profile['epochs'], training_filters=profile['filters'], protocol_sha256=paired.sha256(PROFILE),
                data_config_sha256=paired.sha256(parent), assigned_gpu_uuid=profile['gpu_uuids'][str(seed)])


def make_model(cfg):
    return FourierExpertsLG(cfg['model_arm'], cfg['num_classes'], fourier_slots=tuple(cfg['fourier_slots']))


def forced_schedule(epoch, n, cfg):
    routes = np.full((n, 2), -1, dtype=np.int64)
    counts = np.zeros(len(PAIRS), dtype=np.int64)
    if epoch <= cfg['exploration_epochs']:
        rows = np.arange(cfg['exploration_every_n_images']-1, n, cfg['exploration_every_n_images'])
        pair = (np.arange(len(rows)) + epoch-1) % len(PAIRS)
        routes[rows] = PAIRS[pair]
        counts = np.bincount(pair, minlength=len(PAIRS))
    return routes, counts


def forward_training(model, fields, forced, device):
    forced_mask = forced[:, 0] >= 0
    if not forced_mask.any():
        return model(fields)
    slots = torch.from_numpy(np.where(forced_mask[:, None], forced, PAIRS[0])).to(device)
    return model(fields, forced_slots=slots, forced_mask=torch.from_numpy(forced_mask).to(device))


def train_epoch(model, optimizer, split, epoch, cfg, rng, device):
    fields, labels, _ = split
    order = rng.permutation(len(labels)).astype(np.int64)
    forced, counts = forced_schedule(epoch, len(order), cfg)
    correct = torch.zeros((), device=device, dtype=torch.int64)
    total_loss = torch.zeros((), device=device)
    batch = cfg['batch']
    model.train()
    for start in range(0,len(order),batch):
        sl = slice(start,start+batch)
        rows = order[sl]
        optimizer.zero_grad(set_to_none=True)
        logits = forward_training(model, fields[rows].to(device), forced[sl], device)['logits']
        target = labels[rows].to(device)
        loss = F.cross_entropy(logits, target, label_smoothing=cfg['label_smoothing'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        correct += (logits.detach().argmax(1) == target).sum()
        total_loss += loss.detach() * len(rows)
    return dict(epoch=epoch, train_steps=(len(order)+batch-1)//batch, train_n=len(order),
                train_loss=total_loss.item()/len(order), online_train_correct=correct.item(),
                minibatch_order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                forced_route_sha256=hashlib.sha256(forced.tobytes()).hexdigest(),
                forced_route_count=int(counts.sum()), forced_pair_counts=counts.tolist())


class OpticalOutputs(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.fields = dict(DIAGNOSTIC_FIELDS, pre_expert_power='pre_expert_power',
                           post_filter_power='post_filter_power')
        self.values = {k:[] for k in self.fields}

    def forward(self, fields):
        row = self.model(fields, diagnostics=True)
        for name, src in self.fields.items():
            self.values[name].append(row[src].detach().cpu())
        return row


def evaluation_archive(model, split, cfg, device, out, stem):
    view = OpticalOutputs(model)
    temp = out / f'{stem}.temporary.npz'
    packed = out / f'{stem}.pack.npz'
    try:
        result = paired.evaluate(view, split, cfg['batch'], device, temp)
        with np.load(temp, allow_pickle=False) as data:
            fields = dict(data)
        fields.update({k:torch.cat(v).numpy() for k,v in view.values.items()})
        check(np.array_equal(fields['pre_fiber_power'],fields['pre_expert_power'])
              and np.allclose(fields['post_filter_power'],fields['transmitted_power'],atol=3e-6,rtol=2e-5),
              'Fixed-corner expert ledger disagrees')
        check_power(fields,cfg['fourier_slots'])
        np.savez_compressed(packed, **fields)
        packed.replace(out/f'{stem}.npz')
    finally:
        temp.unlink(missing_ok=True)
        packed.unlink(missing_ok=True)
    return result


def admission(model, cfg, device):
    raw, data = paired.load_raw(Path(cfg['data_root']), cfg)
    part = raw['train']
    rows = np.array([np.flatnonzero(part['labels'] == k)[0] for k in range(cfg['num_classes'])])
    fields = paired.encode(torch.from_numpy(part['images'][rows]).to(device))
    labels = torch.as_tensor(part['labels'][rows], device=device, dtype=torch.long)
    reference = paired.build_model('fixed', cfg['num_classes']).to(device)
    reference.load_state_dict(model.state_dict(),strict=True)
    with torch.no_grad():
        original, current = reference(fields), model(fields,diagnostics=True)
        for name in ('positions','power','router_capture'):
            check(torch.equal(current[name], original[name]), f'Learned router changed with expert: {name}')
        if cfg['arm'] == 'diffraction':
            check(torch.equal(original['logits'],current['logits']), 'Diffraction forward differs from T24')
        check((current['transmitted_power'] <= current['pre_expert_power'] + 3e-6).all(), 'Expert creates power')
    schedule, _ = forced_schedule(1,len(rows),cfg)
    initial = {name:p.detach().clone() for name,p in model.named_parameters()}
    opt = optimizer_for(model,cfg)
    loss = F.cross_entropy(forward_training(model,fields,schedule,device)['logits'],labels)
    loss.backward()
    gradient = {n:p.grad.norm().item() for n,p in model.named_parameters()}
    opt.step()
    updates = {n:(p.detach()-initial[n]).abs().max().item() for n,p in model.named_parameters()}
    check(all(np.isfinite(x) and x > 0. for x in (*gradient.values(),*updates.values())), 'Invalid GPU update')
    return dict(data=data, TRAIN_ids=part['ids'][rows].astype(str).tolist(), shared_router_bitwise=True,
                gradient_l2=gradient, update_max_abs=updates,
                max_transmitted_power_ratio=(current['transmitted_power'].sum(1) /
                                             current['pre_expert_power'].sum(1)).max().item(),
                diffraction_bitwise=(cfg['arm']=='diffraction'))


def run(args, profile, source):
    cfg = configuration(args.dataset,args.seed,args.arm,profile)
    device = torch.device(args.device)
    gpu = paired.require_authorized_gpu(cfg['authorized_gpu_uuids']) if device.type=='cuda' else None
    check(gpu is None or gpu == cfg['assigned_gpu_uuid'], 'Seed is on the wrong GPU')
    torch.manual_seed(args.seed)
    model = make_model(cfg)
    check(list(model.expert_types)==cfg['expert_types'] and len(model.state_dict())==4
          and sum(p.numel() for p in model.parameters())==513416, 'Wrong optical model')
    initial = paired.state_digest(model)
    meta = dict(config=cfg, dataset=cfg['dataset'], arm=cfg['arm'], mode=cfg['arm'], seed=cfg['seed'],
                initial_state_sha256=initial, parameter_count=513416, source_commit=source,
                source_sha256=paired.source_files(), gpu_uuid=gpu, device=str(device),
                torch=str(torch.__version__), cuda=torch.version.cuda, python=platform.python_version(),
                optimizer=dict(name='Adam',phase_lr=cfg['phase_lr'],head_lr=cfg['head_lr'],
                               gradient_clip_norm=cfg['clip_grad_norm'],weight_decay=0.),
                command=[sys.executable, '-m', __spec__.name, *sys.argv[1:]], smoke=args.smoke)
    out = args.out
    previous = out/'metadata.json'
    if previous.exists():
        old = read(previous)
        check(all(old[k]==v for k,v in meta.items()), 'Resume identity changed')
    status = dict(pid=os.getpid(), target_epoch=cfg['epochs'])
    paired.write(out/'status.json',dict(status,state='loading'))
    model.to(device)
    if args.smoke:
        evidence = admission(model,cfg,device)
        paired.write(out/'config.json',cfg)
        paired.write(out/'metadata.json',dict(meta,data=evidence['data']))
        paired.write(out/'admission.json',evidence)
        seal(out,['config.json','metadata.json','admission.json'])
        paired.write(out/'status.json',dict(status,state='complete'))
        return
    inputs, identity = paired.load_inputs(cfg,device)
    meta['data'] = identity
    paired.write(out/'config.json',cfg)
    paired.write(out/'metadata.json',meta)
    opt = optimizer_for(model,cfg)
    rng = np.random.default_rng(args.seed)
    history, best = [], None
    last_path = out/'last_checkpoint.pt'
    if last_path.exists():
        last = load_pt(last_path)
        check(last['metadata']==meta and last['epoch']==len(last['history']), 'Resume checkpoint differs')
        model.load_state_dict(last['model'],strict=True)
        opt.load_state_dict(last['optimizer'])
        rng.bit_generator.state = last['shuffle_rng_state']
        history,best = last['history'],last['selected_best']
        materialize_best(out,best)
    for ep in range(len(history)+1,cfg['epochs']+1):
        now = time.monotonic()
        update = train_epoch(model,opt,inputs['train'],ep,cfg,rng,device)
        val = paired.evaluate(model,inputs['val'],cfg['batch'],device)
        history.append(dict(update,validation=val,elapsed_seconds=time.monotonic()-now))
        current = dict(model=model.state_dict(),epoch=ep,mode=cfg['arm'],arm=cfg['arm'],config=cfg,
                       source_commit=source,validation=val)
        improved = best is None or key(val)>key(best['validation'])
        if improved:
            best = dict(current,model={n:v.detach().cpu().clone() for n,v in current['model'].items()})
        paired.save_checkpoint(last_path,dict(current,optimizer=opt.state_dict(),metadata=meta,
            history=history,selected_best=best,shuffle_rng_state=rng.bit_generator.state))
        if improved:
            materialize_best(out,best)
        paired.write(out/'history.json',history)
        paired.write(out/'status.json',dict(status,state='training',epoch=ep,selected_epoch=best['epoch']))
        print(f"E{ep} VAL {val['correct']}/{val['n']} best E{best['epoch']} {history[-1]['elapsed_seconds']:.1f}s",flush=True)
    paired.write(out/'history.json',history)
    lock = dict(arm=cfg['arm'],mode=cfg['arm'],seed=cfg['seed'],source_commit=source,
                selected_epoch=best['epoch'],target_epoch=cfg['epochs'],TEST_selection_calls=0,
                best_checkpoint_sha256=paired.sha256(out/'best_checkpoint.pt'),
                last_checkpoint_sha256=paired.sha256(last_path))
    paired.write(out/'selection_lock.json',lock)
    last_test = evaluation_archive(model,inputs['test'],cfg,device,out,'predictions_last_test')
    model.load_state_dict(best['model'],strict=True)
    result = {s:evaluation_archive(model,inputs[s],cfg,device,out,f'predictions_{s}') for s in SPLITS}
    check(result['val']['correct']==best['validation']['correct'], 'Selected VAL replay differs')
    paired.write(out/'result.json',dict(lock,**result,last_test=last_test,optimizer_steps=sum(r['train_steps'] for r in history)))
    seal(out,['config.json','metadata.json','history.json','selection_lock.json','result.json','best_checkpoint.pt',
              'last_checkpoint.pt','predictions_last_test.npz',*(f'predictions_{s}.npz' for s in SPLITS)])
    paired.write(out/'status.json',dict(status,state='complete',epoch=cfg['epochs'],selected_epoch=best['epoch']))


def seal(out, names):
    paired.write(out/'manifest.json',{name:paired.sha256(out/name) for name in names})


def main():
    profile = read(PROFILE)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=profile['datasets'],required=True)
    parser.add_argument('--seed',choices=profile['seeds'],type=int,required=True)
    parser.add_argument('--arm',choices=profile['arms'],required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    root = TASK/'runs'/('smoke' if args.smoke else 'simulation')/PROFILE.stem
    args.out = args.out.resolve()
    check(args.out == root/f'{args.dataset}_s{args.seed}_{args.arm}', 'Wrong cohort directory')
    source = os.environ['T25_FOURIER_SOURCE']
    check(re.fullmatch('[a-f0-9]{40}',source) is not None, 'Expected pinned Git source')
    torch.set_num_threads(4)
    args.out.mkdir(parents=True,exist_ok=True)
    with writer(args.out):
        run(args,profile,source)


if __name__=='__main__':
    main()
