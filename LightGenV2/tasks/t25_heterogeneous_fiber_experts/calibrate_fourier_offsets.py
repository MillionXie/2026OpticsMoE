"""Fit only continuous placement on frozen four-corner diffraction and 4f networks."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from LightGenV2.tasks.t24_continuous_spatial_routing import train as paired
from LightGenV2.tasks.t24_continuous_spatial_routing.continue_matched import key, load_pt, writer
from LightGenV2.tasks.t24_continuous_spatial_routing.corner_offset import CornerOffsetLG, _RecoverableClamp
from LightGenV2.tasks.t24_continuous_spatial_routing.replay_epoch_curves import SPLITS, check, read
from .audit_fourier_experts import parent_run, load_routes
from .train_fourier import PROFILE, TASK, make_model, seal


class ContinuousPlacement(nn.Module):
    def __init__(self, backbone, limit):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.limit = float(limit)
        self.bias = nn.Parameter(torch.zeros(4, 2))
        self.slope = nn.Parameter(torch.zeros(4, 2))

    def forward(self, images, coords, power, capture, slots, moments, *, shift=0, force_zero=False):
        sign = torch.where(coords == 0, 1., -1.)
        raw = self.bias[slots] + self.slope[slots] * moments
        if force_zero:
            fraction = torch.zeros_like(raw)
        elif self.training:
            fraction = _RecoverableClamp.apply(raw)
        else:
            fraction = raw.clamp(0.,1.)
        positions = coords + sign * (fraction * self.limit + shift)
        return self.backbone.forward_with_route(images, positions,power,capture,slots=slots)


@torch.inference_mode()
def collect_moments(router, split, original, cfg, device):
    blocks = []
    fields, labels, ids = split
    check(np.array_equal(labels.numpy(),original['labels']) and np.array_equal(ids,original['ids']),
          'Wrong learned offset split')
    with router.capture_offset_trace() as cache:
        for start in range(0,len(ids),cfg['batch']):
            rows = slice(start,start+cfg['batch'])
            batch = fields[rows].to(device)
            batch = batch / batch.flatten(1).norm(dim=1)[:,None,None].clamp_min(1e-12)
            position,power,capture = router.locate(batch)
            expected = (original['positions'],original['power'],original['router_capture'],original['slot_indices'])
            measured = (position,power,capture,cache['selected_slots'])
            check(all(np.array_equal(v.cpu().numpy(), e[rows]) for v,e in zip(measured,expected)),
                  'Router moment replay changed fixed gate or coordinate')
            blocks.append(cache['inward_moments'].cpu())
    return torch.cat(blocks), {k:torch.from_numpy(original[k]) for k in
                             ('positions','power','router_capture','slot_indices')}


def batch_inputs(split, routing, rows, device):
    moments, route = routing
    specs = ('positions','power','router_capture','slot_indices')
    return (split[0][rows].to(device), *(route[k][rows].to(device) for k in specs), moments[rows].to(device))


@torch.inference_mode()
def evaluate(model, split, routing, cfg, device, *, shift=0, force_zero=False, path=None):
    model.eval()
    fields, labels, ids = split
    logits, coords = [], []
    for start in range(0,len(ids),cfg['batch']):
        rows = slice(start,start+cfg['batch'])
        measured = model(*batch_inputs(split,routing,rows,device),shift=shift,force_zero=force_zero)
        logits.append(measured['logits'].cpu())
        coords.append(measured['positions'].cpu())
    logits = torch.cat(logits)
    scores = logits.softmax(1)
    pred = scores.argmax(1)
    position = torch.cat(coords)
    route = routing[1]
    natural = route['positions'] + torch.where(route['positions']==0,1.,-1.) * shift
    distance = (position-natural).norm(dim=-1).amax(1)
    check((position>=0).all() and (position<=254).all() and
          ((position[:,0]-position[:,1]).abs().amax(1)>=225).all(), 'Moved inputs overlap or leave aperture')
    n = len(ids)
    correct = (pred==labels).sum().item()
    check(torch.isfinite(scores).all(),'Nonfinite moved optical scores')
    if path:
        np.savez_compressed(path,ids=ids,labels=labels.numpy(),scores=scores.numpy(),predictions=pred.numpy(),
                            positions=position.numpy(),slots=route['slot_indices'].numpy(),power=route['power'].numpy())
    return dict(n=n,correct=correct,accuracy=correct/n,cross_entropy=F.cross_entropy(logits,labels).item(),
                moved_images=(distance>0).sum().item(),moved_ge1px=(distance>=1).sum().item(),
                max_displacement_px=distance.max().item())


def fit(model, opt, inputs, routes, cfg, profile, device, out, state):
    rng = np.random.default_rng(cfg['seed'])
    first = evaluate(model,inputs['val'],routes['val'],cfg,device)
    history = [dict(epoch=0, validation=first)]
    check(first['correct']==state['parent_val']['correct']
          and abs(first['cross_entropy']-state['parent_val']['cross_entropy'])<=1e-5,
          'Zero displacement fails parent VAL replay')
    best, best_state = history[0], offset_state(model)
    before = paired.state_digest(model.backbone)
    train_size = len(inputs['train'][1])
    for epoch in range(1,profile['offset_calibration_epochs']+1):
        model.train()
        order = rng.permutation(train_size)
        largest_gradient = 0.
        total = torch.zeros((),device=device)
        for start in range(0,train_size,cfg['batch']):
            batch = order[start:start+cfg['batch']]
            opt.zero_grad(set_to_none=True)
            pred = model(*batch_inputs(inputs['train'],routes['train'],batch,device))['logits']
            labels = inputs['train'][1][batch].to(device)
            loss = F.cross_entropy(pred,labels,label_smoothing=cfg['label_smoothing'])
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_((model.bias,model.slope),5.,error_if_nonfinite=True)
            largest_gradient = max(largest_gradient,grad.item())
            opt.step()
            total += loss.detach()*len(batch)
        if epoch==1:
            check(largest_gradient>0., 'Zero initialization has no offset gradient')
        val = evaluate(model,inputs['val'],routes['val'],cfg,device)
        row = dict(epoch=epoch,train_loss=total.item()/train_size, validation=val, max_offset_gradient_l2=largest_gradient,
                   order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                   steps=(train_size+cfg['batch']-1)//cfg['batch'])
        history.append(row)
        if key(val)>key(best['validation']):
            best,best_state = row,offset_state(model)
        paired.save_checkpoint(out/'best_offsets.pt',dict(model=best_state,epoch=best['epoch'],metadata=state))
        paired.save_checkpoint(out/'last_offsets.pt',dict(model=offset_state(model),epoch=epoch,metadata=state,
                                                         optimizer=opt.state_dict(),rng=rng.bit_generator.state))
        paired.write(out/'history.json',history)
        paired.write(out/'status.json',dict(state='training',pid=os.getpid(),epoch=epoch,selected_epoch=best['epoch']))
        print(f'E{epoch} VAL {val["correct"]}/{val["n"]}, moved {val["moved_images"]}, best E{best["epoch"]}',flush=True)
    check(paired.state_digest(model.backbone)==before
          and all(p.grad is None for p in model.backbone.parameters()),'Frozen expert/backbone changed')
    return history,best


def offset_state(model):
    return {n:getattr(model,n).detach().cpu().clone() for n in ('bias','slope')}


def run(args,profile,source):
    cfg, meta, lock, result, payload, hashes = parent_run(args.run)
    check(meta['source_commit']==read(args.run.parent/'cohort_status.json')['source_commit']
          and cfg['arm'] in profile['offset_calibration_arms'],'Wrong continuous calibration parent')
    device = torch.device(args.device)
    gpu = paired.require_authorized_gpu(cfg['authorized_gpu_uuids'])
    check(device.type=='cuda' and gpu==cfg['assigned_gpu_uuid'],'Incorrect seed device')
    state = dict(source_commit=source, parent_source=meta['source_commit'], parent_best_sha256=hashes['best_checkpoint.pt'],
                 parent_epoch=lock['selected_epoch'],parent_val=result['val'],dataset=cfg['dataset'],
                 seed=cfg['seed'],arm=cfg['arm'],gpu_uuid=gpu,training=profile['offset_calibration'],
                 command=sys.argv,source_sha256=paired.source_files(),train_only_parameter_count=16)
    dest = args.out
    paired.write(dest/'metadata.json',state)
    paired.write(dest/'status.json',dict(state='loading',pid=os.getpid()))
    inputs, identity = paired.load_inputs(cfg,device)
    check(identity==meta['data'],'Original calibration data differs')
    router = CornerOffsetLG('recoverable_offset',cfg['num_classes']).to(device).eval()
    router.load_fixed_state_dict(payload['model'])
    routes = {}
    for s in SPLITS:
        split = inputs[s]
        check(paired.sha256(args.run/f'predictions_{s}.npz')==read(args.run/'manifest.json')[f'predictions_{s}.npz'],
              'Archive route identity changed')
        routes[s] = collect_moments(router,split,load_routes(args.run,s,dict(ids=split[2],labels=split[1].numpy())),
                                  cfg,device)
    del router
    optical = make_model(cfg).to(device)
    optical.load_state_dict(payload['model'],strict=True)
    model = ContinuousPlacement(optical,profile['offset_calibration']['max_inward_px_per_axis']).to(device)
    opt = torch.optim.Adam((model.bias,model.slope),lr=profile['offset_calibration']['lr'])
    history,best = fit(model,opt,inputs,routes,cfg,profile,device,dest,state)
    chosen = load_pt(dest/'best_offsets.pt')
    with torch.no_grad():
        for n,v in chosen['model'].items():
            getattr(model,n).copy_(v)
    selection = dict(selected_epoch=best['epoch'],TEST_selection_calls=0,backbone_frozen=True,
                     best_offsets_sha256=paired.sha256(dest/'best_offsets.pt'),**state)
    paired.write(dest/'selection_lock.json',selection)
    predictions = []
    results = {}
    for method in ('learned','zero'):
        results[method] = {}
        for offset in (0,3,8):
            name = f'test_{method}_{offset}px.npz'
            results[method][str(offset)] = evaluate(model,inputs['test'],routes['test'],cfg,device,
                                                   shift=offset,force_zero=method=='zero',path=dest/name)
            predictions.append(name)
    check(results['zero']['0']['correct']==result['test']['correct'],'Zero calibration changed archived TEST')
    paired.write(dest/'result.json',dict(selection,test=results,epochs=profile['offset_calibration_epochs'],
                                         updates=sum(h['steps'] for h in history[1:]),validation=best['validation']))
    seal(dest,['metadata.json','history.json','selection_lock.json','result.json','best_offsets.pt','last_offsets.pt',
               *predictions])
    paired.write(dest/'status.json',dict(state='complete',pid=os.getpid(),epoch=profile['offset_calibration_epochs'],
                                       selected_epoch=best['epoch']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cuda',),default='cuda')
    args = p.parse_args()
    args.run,args.out = args.run.resolve(),args.out.resolve()
    args.run.relative_to(TASK/'runs'/'simulation'/PROFILE.stem)
    check(args.out==TASK/'runs'/'simulation'/'fourier_offsets_20261130'/args.run.name,'Wrong offset run location')
    source = os.environ['T25_FOURIER_SOURCE']
    check(re.fullmatch('[a-f0-9]{40}',source) is not None,'Missing pinned calibration source')
    torch.set_num_threads(4)
    args.out.mkdir(parents=True,exist_ok=True)
    with writer(args.out):
        check(not (args.out/'manifest.json').exists(),'Offset calibration already sealed')
        run(args,read(PROFILE),source)


if __name__=='__main__':
    main()
