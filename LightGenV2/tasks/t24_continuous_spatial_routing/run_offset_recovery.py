"""Run the boundary-gradient comparison at the completed fixed-control budget."""
import fcntl
import os
from pathlib import Path
import re

from .run_corner_offset_cohort import TASK, decision_at, dispatch, jobs_for, key, read, write


PROFILE = TASK / 'configs/corner_offset_recovery_20261129.json'


def run():
    profile = read(PROFILE)
    source = os.environ['T24_OFFSET_SOURCE_COMMIT']
    if not re.fullmatch('[a-f0-9]{40}', source):
        raise ValueError('Exact training source required')
    root = TASK/'runs/simulation'/PROFILE.stem
    admission = TASK/'runs/smoke'/PROFILE.stem
    root.mkdir(parents=True, exist_ok=True)
    admission.mkdir(parents=True, exist_ok=True)
    epoch = profile['fixed_epochs']
    reference = read(root.parent/profile['reference_cohort']/'cohort_status.json')
    if reference['state'] != 'complete' or reference['epoch'] != epoch or reference['source_commit'] != profile['reference_source']:
        raise ValueError('Control weights, source or budget are unavailable')
    identity = dict(source_commit=source, pid=os.getpid(), target_epoch=epoch)
    status_file = root/'cohort_status.json'
    with (root/'.cohort.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if status_file.exists():
            prior = read(status_file)
            if prior['source_commit'] != source:
                raise ValueError('Cannot reuse an output root with different training source')
            if prior['state'] == 'complete':
                return
        try:
            for stage, directory in [('admission', admission), ('train', root), ('finalize', root)]:
                write(status_file, dict(identity, state='running', stage=stage))
                dispatch(stage, directory, profile, epoch=0 if stage == 'admission' else epoch,
                         worker_module='train_offset_trajectory')
                if stage == 'admission':
                    write(admission/'cohort_status.json', dict(identity, state='complete', stage=stage))
                if stage == 'train':
                    histories = {key(j): read(root/key(j)/'history.json') for j in jobs_for(profile)}
                    measured = decision_at(histories, profile, epoch)
                    measured.update(decision='stop_fixed_budget', next_epoch=None)
                    write(root/f'VAL_decision_E{epoch}.json', measured)
            write(status_file, dict(identity, state='complete', stage='finalize', epoch=epoch, decision='stop_fixed_budget'))
        except Exception as exc:
            write(status_file, dict(identity, state='failed', error=str(exc)))
            raise


if __name__ == '__main__':
    run()
