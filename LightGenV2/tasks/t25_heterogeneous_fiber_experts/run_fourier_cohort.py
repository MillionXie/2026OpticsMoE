"""Dispatch the Fourier comparison on the two assigned laboratory GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from LightGenV2.tasks.t24_continuous_spatial_routing.continue_matched import writer
from LightGenV2.tasks.t24_continuous_spatial_routing.run_longrun_cohort import available_memory, read, write


TASK = Path(__file__).resolve().parent
PROFILE = TASK / 'configs' / 'matched_fourier_20261130.json'


def start_worker(module, arguments, output, gpu):
    """Wait for room on the specified card and verify the child exit code."""
    while available_memory()[gpu] < 5500:
        time.sleep(15)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    with output.open('a',encoding='utf8') as log:
        offset = log.tell()
        p = subprocess.Popen([sys.executable,'-m',f'{__package__}.{module}',*arguments],
                             env=env,stdout=log,stderr=subprocess.STDOUT)
        print(f'{module} {output.stem} pid={p.pid} gpu={gpu}',flush=True)
        code = p.wait()
    if code:
        with output.open(encoding='utf8',errors='replace') as log:
            log.seek(offset)
            raise RuntimeError(f'{output.stem} exit {code}: {log.read()[-4500:]}')


def run_seed(seed, stage, root, successors, profile, parallel):
    arms = profile['arms'] if stage!='calibrate' else profile['offset_calibration_arms']
    if seed!=profile['seeds'][0]:
        arms = list(reversed(arms))
    jobs = [(dataset,arm) for dataset in ('blood','kather') for arm in arms]
    gpu = profile['gpu_uuids'][str(seed)]
    supported = {'admission':'train_fourier','train':'train_fourier',
                 'audit':'audit_fourier_experts','calibrate':'calibrate_fourier_offsets'}
    def job(dataset, arm):
        name = f'{dataset}_s{seed}_{arm}'
        destination = root/name
        status = destination/'status.json'
        if (destination/'manifest.json').exists() and (
                (stage=='audit') or (status.exists() and read(status)['state']=='complete')):
            return
        args = ['--out',str(destination),'--device','cuda']
        if stage in ('audit','calibrate'):
            args += ['--run',str(successors/name)]
        else:
            args += ['--dataset',dataset,'--seed',str(seed),'--arm',arm]
            if stage=='admission':
                args += ['--smoke']
        start_worker(supported[stage],args,root/f'{stage}_{name}.log',gpu)
        if not (destination/'manifest.json').is_file():
            raise RuntimeError('Worker did not seal '+name)
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        results = [pool.submit(job,dataset,arm) for dataset,arm in jobs]
        for item in results:
            item.result()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('train','audit','calibrate'),required=True)
    p.add_argument('--serial',action='store_true')
    args = p.parse_args()
    profile = read(PROFILE)
    source = os.environ['T25_FOURIER_SOURCE']
    if not re.fullmatch(r'[a-f0-9]{40}',source):
        p.error('Expected a pinned source commit')
    sim = TASK/'runs'/'simulation'/PROFILE.stem
    smoke = TASK/'runs'/'smoke'/PROFILE.stem
    others = {'audit':TASK/'runs'/'smoke'/'matched_fourier_audit_20261130',
              'calibrate':TASK/'runs'/'simulation'/'fourier_offsets_20261130'}
    root = sim if args.stage=='train' else others[args.stage]
    root.mkdir(parents=True,exist_ok=True)
    if args.stage=='train':
        smoke.mkdir(parents=True,exist_ok=True)
    else:
        if read(sim/'cohort_status.json')['state']!='complete':
            p.error('Require complete fixed-corner training')
    identity = dict(source_commit=source,pid=os.getpid(),epochs=profile['epochs'])
    with writer(root):
        stage = 'admission' if args.stage=='train' else args.stage
        try:
            if args.stage=='train':
                write(root/'cohort_status.json',dict(identity,stage=stage,state='running'))
                with ThreadPoolExecutor(max_workers=2) as pool:
                    items = [pool.submit(run_seed,s,stage,smoke,None,profile,1) for s in profile['seeds']]
                    for item in items:
                        item.result()
                write(smoke/'cohort_status.json',dict(identity,stage=stage,state='complete'))
                stage = 'train'
            write(root/'cohort_status.json',dict(identity,stage=stage,state='running'))
            maximum = 1 if args.serial or stage in ('audit','calibrate') else 2
            with ThreadPoolExecutor(max_workers=2) as pool:
                items = [pool.submit(run_seed,s,stage,root,sim,profile,maximum) for s in profile['seeds']]
                for item in items:
                    item.result()
            write(root/'cohort_status.json',dict(identity,stage=stage,state='complete',epoch=profile['epochs']))
        except BaseException as exc:
            write(root/'cohort_status.json',dict(identity,stage=stage,state='failed',error=str(exc)))
            raise


if __name__=='__main__':
    main()
