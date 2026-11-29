"""Run the paired zero-offset check, training, common VAL stop and frozen intervention."""
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .run_longrun_cohort import available_memory, read, write
from .stability import assess_run


TASK = Path(__file__).resolve().parent
PROFILE = TASK / 'configs' / 'corner_offset_matched_20261129.json'


def key(job):
    dataset, seed, mode = job
    return f'{dataset}_s{seed}_{mode}'


def jobs_for(profile):
    return [(ds, seed, mode) for ds in ('blood', 'kather') for seed in profile['seeds']
            for mode in (profile['modes'] if seed == 37 else reversed(profile['modes']))]


def decision_at(histories, profile, epoch):
    expected = {key(j) for j in jobs_for(profile)}
    if set(histories) != expected or any(len(h) != epoch for h in histories.values()):
        raise ValueError('Incomplete histories at common VAL checkpoint')
    # assess_run also supports capped studies. Here the actual common epoch is its input horizon.
    cfg = dict(profile, max_epochs=epoch)
    measured = {name: assess_run(h, cfg, epoch=epoch) for name,h in histories.items()}
    missing = [name for name,summary in measured.items() if not summary['plateau']]
    return dict(epoch=epoch, decision='continue' if missing else 'stop_plateau',
                next_epoch=epoch + profile['decision_interval'] if missing else None,
                all_plateau=not missing, runs_without_plateau=missing, runs=measured)


def finished(out, stage, epoch):
    status_path = out / 'status.json'
    if not status_path.exists():
        return False
    status = read(status_path)
    if stage == 'train':
        return status['state'] in ('stage_complete', 'complete') and status.get('epoch') == epoch
    if stage == 'admission':
        return status['state'] == 'complete' and (out / 'admission.json').exists()
    return status['state'] == 'complete' and (out / 'manifest.json').exists()


def dispatch(stage, root, profile, epoch=0, *, worker_module='train_corner_offset'):
    waiting = [j for j in jobs_for(profile) if not finished(root/key(j), stage, epoch)]
    active, retries, errors = {}, {}, []
    serial_gpus = set()
    while waiting or active:
        for name,(proc, gpu, log, job) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            del active[name]
            if code == 0 and finished(root/name, stage, epoch):
                continue
            tail = log.read_text(encoding='utf8',errors='replace')[-5500:]
            if 'out of memory' in tail.lower() and job not in retries:
                retries[job] = True
                serial_gpus.add(gpu)
                waiting.append(job)
                print(f'{name} OOM; retry as sole task worker on {gpu}, same batch and budget.', flush=True)
            else:
                errors.append(f'{name} exit={code} {tail[-2000:]}')
        if errors and not active:
            raise RuntimeError('\n'.join(errors))
        if waiting and not errors:
            free = available_memory()
            for job in waiting.copy():
                ds,seed,mode = job
                name = key(job)
                gpu = profile['gpu_uuids'][str(seed)]
                peers = [(n,v[0].pid) for n,v in active.items() if v[1] == gpu]
                permitted = 1 if stage != 'train' or gpu in serial_gpus else 2
                if len(peers) >= permitted or free[gpu] < (3000 if peers else 2150):
                    continue
                if peers:
                    # An initializing worker has not yet allocated its peak FFT/Adam workspace.
                    path = root / peers[0][0] / 'status.json'
                    sibling = read(path) if path.exists() else {}
                    if sibling.get('pid') != peers[0][1] or sibling.get('state') != 'training':
                        continue
                command = [sys.executable, '-m', __package__+'.'+worker_module,
                           '--dataset', ds, '--seed', str(seed), '--mode', mode, '--out', str(root/name), '--device','cuda']
                command += ['--to-epoch',str(epoch)] if stage == 'train' else ['--'+stage]
                env = {**os.environ, 'CUDA_VISIBLE_DEVICES':gpu, 'OMP_NUM_THREADS':'4', 'PYTHONUNBUFFERED':'1'}
                log = root / f'{stage}_{epoch}_{name}.log'
                with log.open('a',encoding='utf8') as output:
                    proc = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
                active[name] = proc,gpu,log,job
                waiting.remove(job)
                free[gpu] = 0
                print(f'{stage} E{epoch} {name} pid={proc.pid} gpu={gpu}',flush=True)
        if waiting or active:
            time.sleep(8)


def run(source):
    import fcntl
    profile = read(PROFILE)
    sim = TASK/'runs'/'simulation'/PROFILE.stem
    smoke = TASK/'runs'/'smoke'/PROFILE.stem
    for p in sim,smoke:
        p.mkdir(parents=True,exist_ok=True)
    fields = dict(source_commit=source, scheduler_commit=os.environ.get('T24_OFFSET_SCHEDULER_COMMIT',source),
                  pid=os.getpid())
    with (sim/'.cohort.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write(sim/'cohort_status.json',dict(fields,state='running',stage='admission'))
            dispatch('admission',smoke,profile)
            write(smoke/'cohort_status.json',dict(fields,state='complete',stage='admission'))
            epoch = profile['min_epochs']
            while True:
                path = sim/f'VAL_decision_E{epoch}.json'
                if path.exists():
                    decision = read(path)
                else:
                    write(sim/'cohort_status.json',dict(fields,state='running',stage='train',target_epoch=epoch))
                    dispatch('train',sim,profile,epoch)
                    histories = {key(j):read(sim/key(j)/'history.json') for j in jobs_for(profile)}
                    decision = decision_at(histories,profile,epoch)
                    write(path,decision)
                print(f"E{epoch} {decision['decision']} {decision['runs_without_plateau']}",flush=True)
                if decision['all_plateau']:
                    break
                epoch=decision['next_epoch']
            write(sim/'cohort_status.json',dict(fields,state='running',stage='finalize',epoch=epoch))
            dispatch('finalize',sim,profile,epoch)
            write(sim/'cohort_status.json',dict(fields,state='complete',stage='finalize',epoch=epoch,decision='stop_plateau'))
        except BaseException as exc:
            write(sim/'cohort_status.json',dict(fields,state='failed',error=str(exc)))
            raise


if __name__ == '__main__':
    source=os.environ['T24_OFFSET_SOURCE_COMMIT']
    if not re.fullmatch('[a-f0-9]{40}',source):
        raise ValueError('Missing exact training source')
    run(source)
