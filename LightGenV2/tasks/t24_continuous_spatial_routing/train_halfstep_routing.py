"""Matched single-seed 112-pixel routing versus four fixed anchors."""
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
from .continue_matched import key, load_pt, materialize_best, train_epoch, verify_training_state, writer
from .halfstep_routing import ACTIVE_SIZE, CANVAS_SIZE, EXPERT_SIZE, STRIDE, HalfStepRoutingLG
from .replay_epoch_curves import SPLITS, check, read


PROFILE = train.TASK / 'configs' / 'halfstep_112_20261130.json'
EXTENT = ACTIVE_SIZE - EXPERT_SIZE
ROUTE = ('positions','power','router_capture')


def configuration(profile, mode):
    base = train.TASK/'configs'/profile['dataset_config']
    for k,v in dict(expert_size=EXPERT_SIZE,stride=STRIDE,active_size=ACTIVE_SIZE,canvas_size=CANVAS_SIZE).items():
        check(profile[k]==v,f'Wrong configured {k}')
    cfg = read(base)
    check(all(cfg[k]==profile['training'][k] for k in ('batch','phase_lr','head_lr','label_smoothing')),
          'Changed original training hyperparameters')
    return dict(cfg, mode=mode, seed=profile['seed'], epochs=profile['epochs'],
                assigned_gpu_uuid=profile['gpu_uuid'], protocol_sha256=train.sha256(PROFILE),
                data_config_sha256=train.sha256(base), geometry=profile['geometry'])


def snap_to_corners(positions):
    return np.where(positions > EXTENT / 2, EXTENT, 0).astype(positions.dtype)


def swap_in_corner_pair(positions, seed):
    high = positions > EXTENT / 2
    coarse = 2 * high[...,0] + high[...,1]
    group = 4 * coarse[:,0] + coarse[:,1]
    rng = np.random.default_rng(seed + STRIDE)
    donors = np.arange(len(positions),dtype=np.int64)
    for g in np.unique(group):
        subset = rng.permutation(np.flatnonzero(group==g))
        donors[subset] = np.roll(subset,1)
    return positions[donors], donors


def valid_geometry(positions):
    return (positions.ndim==3 and positions.shape[1:]==(2,2) and np.isfinite(positions).all()
            and (positions>=0).all() and (positions<=EXTENT).all()
            and (positions % STRIDE==0).all()
            and (np.abs(positions[:,0]-positions[:,1]).max(1)>=EXPERT_SIZE).all())


@torch.inference_mode()
def evaluate(model, split, cfg, device, route=None, destination=None, donors=None):
    model.eval()
    images, labels, ids = split
    fields = {k:[] for k in ('logits',*ROUTE)}
    for start in range(0,len(ids),cfg['batch']):
        sl=slice(start,start+cfg['batch'])
        batch=images[sl].to(device)
        if route is None:
            output=model(batch)
        else:
            output=model.forward_with_route(batch,*(torch.from_numpy(route[k][sl]).to(device) for k in ROUTE))
        for k in fields:
            fields[k].append(output[k].cpu())
    logits=torch.cat(fields.pop('logits'))
    arrays={k:torch.cat(v).numpy() for k,v in fields.items()}
    check(valid_geometry(arrays['positions']),'Returned overlapping or out-of-grid windows')
    check(np.isfinite(arrays['router_capture']).all() and (arrays['router_capture']>=0).all()
          and np.isfinite(arrays['power']).all() and (arrays['power']>0).all()
          and np.allclose(arrays['power'].sum(1),1.,atol=1e-6),'Wrong gate power or capture')
    if route is not None:
        check(all(np.array_equal(arrays[k],route[k]) for k in ROUTE),'Route intervention changed supplied values')
    else:
        if cfg['mode']=='fixed':
            check(np.array_equal(arrays['positions'],snap_to_corners(arrays['positions'])),'Fixed control used interior')
    scores=logits.softmax(1).numpy()
    check(np.isfinite(scores).all(),'Nonfinite model output')
    pred=scores.argmax(1)
    if destination:
        if donors is not None:
            arrays['swap_source_indices']=donors
        np.savez_compressed(destination,ids=ids,labels=labels.numpy(),scores=scores,predictions=pred,**arrays)
    count=int((pred==labels.numpy()).sum())
    return dict(n=len(ids),correct=count,accuracy=count/len(ids),cross_entropy=F.cross_entropy(logits,labels).item())


def optimizer_for(model,cfg):
    groups=[
        dict(params=[p for name,p in model.named_parameters() if name!='shared_head.weight'],lr=cfg['phase_lr']),
        dict(params=model.shared_head.parameters(),lr=cfg['head_lr'])]
    return torch.optim.Adam(groups)


def check_admission(model,cfg,device):
    raw,identity=train.load_raw(Path(cfg['data_root']),cfg)
    data=raw['train']
    rows=np.array([np.flatnonzero(data['labels']==c)[0] for c in range(cfg['num_classes'])])
    images=train.encode(torch.from_numpy(data['images'][rows]).to(device))
    labels=torch.from_numpy(data['labels'][rows]).long().to(device)
    model.eval()
    with torch.no_grad():
        original=model(images)
        reproduced=model.forward_with_route(images,*(original[k] for k in ROUTE))
        check(valid_geometry(original['positions'].cpu().numpy()),'Bad admission route')
        check(torch.equal(original['logits'],reproduced['logits']) and all(
            torch.equal(original[k],reproduced[k]) for k in ROUTE),'Explicit gate replay differs from natural')
        if cfg['mode']=='half_step':
            snapped=snap_to_corners(original['positions'].cpu().numpy())
            check(valid_geometry(snapped),'Snap masks overlap')
            forced=model.forward_with_route(images,torch.from_numpy(snapped).to(device),
                                            original['power'],original['router_capture'])
            check(torch.isfinite(forced['logits']).all(),'Forced route produces nonfinite output')
    reference={n:p.detach().clone() for n,p in model.named_parameters()}
    opt=optimizer_for(model,cfg)
    model.train()
    loss=F.cross_entropy(model(images)['logits'],labels)
    loss.backward()
    gradient={n:p.grad.norm().item() for n,p in model.named_parameters()}
    opt.step()
    updates={n:(p.detach()-reference[n]).abs().max().item() for n,p in model.named_parameters()}
    check(all(np.isfinite(x) and x>0. for x in (*gradient.values(),*updates.values())),
           'Expected finite nonzero gradient and update for all four parameter tensors')
    return dict(TRAIN_ids=data['ids'][rows].astype(str).tolist(), data=identity,
                gradient_l2=gradient,max_parameter_change=updates,bitwise_route_replay=True)


def archive(out,names):
    train.write(out/'manifest.json',{name:train.sha256(out/name) for name in names})


def experiment(args,profile,source):
    out=args.out
    cfg=configuration(profile,args.mode)
    device=torch.device(args.device)
    gpu=train.require_authorized_gpu(cfg['authorized_gpu_uuids'])
    check(gpu==cfg['assigned_gpu_uuid'],'Use the registered Kather experiment GPU')
    torch.manual_seed(cfg['seed'])
    model=HalfStepRoutingLG(args.mode,cfg['num_classes'])
    check(len(model.state_dict())==4 and sum(p.numel() for p in model.parameters())==683648,
          'Unexpected model parameterization')
    meta=dict(config=cfg,mode=args.mode,seed=cfg['seed'],dataset=cfg['dataset'],
              gpu_uuid=gpu,device='cuda',source_commit=source,source_sha256=train.source_files(),
              initial_state_sha256=train.state_digest(model),parameter_count=683648,
              command=sys.argv,torch=str(torch.__version__),cuda=torch.version.cuda,python=platform.python_version(),
              optimizer=dict(name='Adam',phase_lr=cfg['phase_lr'],head_lr=cfg['head_lr'],
                             gradient_clip_norm=5.,weight_decay=0.),smoke=args.smoke)
    base_status=dict(pid=os.getpid(),target_epoch=cfg['epochs'])
    if (out/'metadata.json').exists():
        old=read(out/'metadata.json')
        check(all(old[k]==v for k,v in meta.items()),'Attempt to overwrite another run')
    train.write(out/'status.json',dict(base_status,state='loading'))
    model.to(device)
    train.write(out/'config.json',cfg)
    if args.smoke:
        result=check_admission(model,cfg,device)
        train.write(out/'metadata.json',dict(meta,data=result['data']))
        train.write(out/'admission.json',result)
        archive(out,('config.json','metadata.json','admission.json'))
        train.write(out/'status.json',dict(base_status,state='complete'))
        return
    inputs,identity=train.load_inputs(cfg,device)
    meta['data']=identity
    train.write(out/'metadata.json',meta)
    opt=optimizer_for(model,cfg)
    rng=np.random.default_rng(cfg['seed'])
    history,best=[],None
    last_path=out/'last_checkpoint.pt'
    if last_path.exists():
        last=load_pt(last_path)
        check(last['metadata']==meta,'Invalid resume metadata')
        history,best=last['history'],last['selected_best']
        rng=verify_training_state(last,history,cfg,model,opt)
        materialize_best(out,best)
    for epoch in range(len(history)+1,cfg['epochs']+1):
        start=time.monotonic()
        update=train_epoch(model,opt,inputs,cfg,rng,device)
        val=evaluate(model,inputs['val'],cfg,device)
        history.append(dict(epoch=epoch,validation=val,**update,elapsed_seconds=time.monotonic()-start))
        current=dict(model=model.state_dict(),epoch=epoch,mode=cfg['mode'],source_commit=source,
                     config=cfg,validation=val)
        improved=best is None or key(val)>key(best['validation'])
        if improved:
            best=dict(current,model={n:v.detach().cpu().clone() for n,v in current['model'].items()})
        train.save_checkpoint(last_path,dict(current,metadata=meta,history=history,selected_best=best,
            optimizer=opt.state_dict(),shuffle_rng_state=rng.bit_generator.state,torch_rng_state=torch.get_rng_state()))
        if improved:
            materialize_best(out,best)
        train.write(out/'history.json',history)
        train.write(out/'status.json',dict(base_status,state='training',epoch=epoch,selected_epoch=best['epoch']))
        print(f"E{epoch} VAL {val['correct']}/{val['n']} selected E{best['epoch']} {history[-1]['elapsed_seconds']:.1f}s",flush=True)
    train.write(out/'history.json',history)
    lock=dict(mode=cfg['mode'],seed=cfg['seed'],source_commit=source,selected_epoch=best['epoch'],
              best_checkpoint_sha256=train.sha256(out/'best_checkpoint.pt'),last_checkpoint_sha256=train.sha256(last_path),
              target_epoch=cfg['epochs'],TEST_selection_calls=0)
    train.write(out/'selection_lock.json',lock)
    last_test=evaluate(model,inputs['test'],cfg,device,destination=out/'predictions_last_test.npz')
    model.load_state_dict(best['model'],strict=True)
    results={s:evaluate(model,inputs[s],cfg,device,destination=out/f'predictions_{s}.npz') for s in SPLITS}
    check(results['val']['correct']==best['validation']['correct'],'Selected VAL did not replay')
    interventions={}
    if cfg['mode']=='half_step':
        with np.load(out/'predictions_test.npz',allow_pickle=False) as saved:
            route={k:saved[k] for k in ROUTE}
        snapped=dict(route,positions=snap_to_corners(route['positions']))
        moved,donors=swap_in_corner_pair(route['positions'],cfg['seed'])
        swapped=dict(route,positions=moved)
        interventions['snap']=evaluate(model,inputs['test'],cfg,device,snapped,out/'predictions_snap_test.npz')
        interventions['swap']=evaluate(model,inputs['test'],cfg,device,swapped,out/'predictions_swap_test.npz',donors)
    train.write(out/'result.json',dict(lock,**results,last_test=last_test,interventions=interventions,
                                     optimizer_steps=sum(row['train_steps'] for row in history)))
    archive(out,['config.json','metadata.json','history.json','selection_lock.json','result.json',
                 'best_checkpoint.pt','last_checkpoint.pt','predictions_last_test.npz',
                 *(f'predictions_{s}.npz' for s in SPLITS),*(f'predictions_{x}_test.npz' for x in interventions)])
    train.write(out/'status.json',dict(base_status,state='complete',epoch=cfg['epochs'],selected_epoch=best['epoch']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    profile=read(PROFILE)
    p.add_argument('--mode',choices=profile['modes'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cuda',),default='cuda')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    root=train.TASK/'runs'/('smoke' if args.smoke else 'simulation')/PROFILE.stem
    args.out=args.out.resolve()
    check(args.out==root/args.mode,'Run directory is outside the owned cohort')
    source=os.environ['T24_HALFSTEP_SOURCE']
    check(re.fullmatch('[a-f0-9]{40}',source) is not None,'Use exact published source')
    torch.set_num_threads(4)
    args.out.mkdir(parents=True,exist_ok=True)
    with writer(args.out):
        experiment(args,profile,source)


if __name__=='__main__':
    main()
