"""Run both matched routing modes on one physical GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import re
import subprocess
import sys
import time

from .continue_matched import writer
from .run_longrun_cohort import available_memory, read, write
from .train_halfstep_routing import PROFILE


def dispatch(stage, root, profile, serial):
    gpu = profile['gpu_uuid']

    def launch(mode):
        folder = root/mode
        status = folder/'status.json'
        if status.is_file() and read(status)['state']=='complete' and (folder/'manifest.json').is_file():
            return
        while available_memory()[gpu] < 4200:
            time.sleep(15)
        args = [sys.executable,'-m',f'{__package__}.train_halfstep_routing','--mode',mode,'--out',str(folder)]
        if stage=='admission':
            args.append('--smoke')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
        with (root/f'{stage}_{mode}.log').open('a',encoding='utf8') as output:
            start=output.tell()
            worker=subprocess.Popen(args,env=env,stdout=output,stderr=subprocess.STDOUT)
            print(f'{stage} {mode} pid={worker.pid} gpu={gpu}',flush=True)
            code=worker.wait()
        if code:
            with (root/f'{stage}_{mode}.log').open(encoding='utf8',errors='replace') as log:
                log.seek(start)
                raise RuntimeError(log.read()[-4000:])
        if read(status)['state']!='complete' or not (folder/'manifest.json').is_file():
            raise RuntimeError(f'{stage} {mode} result missing')

    with ThreadPoolExecutor(max_workers=1 if serial or stage=='admission' else 2) as pool:
        pending = [pool.submit(launch,mode) for mode in profile['modes']]
        for future in pending:
            future.result()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial',action='store_true')
    args=parser.parse_args()
    source=os.environ['T24_HALFSTEP_SOURCE']
    if not re.fullmatch('[a-f0-9]{40}',source):
        parser.error('Use exact published source')
    profile=read(PROFILE)
    runs=PROFILE.parent.parent/'runs'
    smoke=runs/'smoke'/PROFILE.stem
    sim=runs/'simulation'/PROFILE.stem
    for p in (smoke,sim):
        p.mkdir(parents=True,exist_ok=True)
    common=dict(source_commit=source,pid=os.getpid(),target_epoch=profile['epochs'])
    with writer(sim):
        stage='admission'
        try:
            write(sim/'cohort_status.json',dict(common,stage=stage,state='running'))
            dispatch(stage,smoke,profile,args.serial)
            write(smoke/'cohort_status.json',dict(common,stage=stage,state='complete'))
            stage='train'
            write(sim/'cohort_status.json',dict(common,stage=stage,state='running'))
            dispatch(stage,sim,profile,args.serial)
            write(sim/'cohort_status.json',dict(common,stage=stage,state='complete',epoch=profile['epochs']))
        except BaseException as exc:
            write(sim/'cohort_status.json',dict(common,stage=stage,state='failed',error=str(exc)))
            raise


if __name__=='__main__':
    main()
