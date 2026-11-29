"""Exercise the real dispatch loop with simulated memory snapshots and child processes."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from LightGenV2.tasks.t24_continuous_spatial_routing import run_corner_offset_cohort as cohort


def test_shared_gpu_starts_and_recovers_second_worker_without_changing_budget(tmp_path, monkeypatch):
    profile = cohort.read(cohort.PROFILE)
    gpu = profile['gpu_uuids']['37']
    jobs = [('blood', 37, 'fixed'), ('blood', 37, 'offset')]
    monkeypatch.setattr(cohort, 'jobs_for', lambda _: jobs)
    # Rows 1-7 allow the first worker to initialize, then expose the second worker's OOM.
    # Rows 8-9 model other GPU users holding most of the device after the first worker exits.
    free_mib = [2100, 6000, 6000, 6000, 2999, 4000, 4100, 4100, 2100, 2300, 2300]
    tick = 0
    launches = []
    first_path = tmp_path / cohort.key(jobs[0]) / 'status.json'

    def advance(_):
        nonlocal tick
        tick += 1
        assert tick < len(free_mib), 'Waiting for more GPU memory cannot recover the queued job'
        if tick in (2, 3, 4):
            # Free memory alone is insufficient while the current sibling is initializing,
            # or while an earlier process's training status is still visible.
            state, pid = {2: ('loading', 7001), 3: ('training', 42), 4: ('training', 7001)}[tick]
            cohort.write(first_path, dict(state=state, pid=pid))

    def launch(cmd, env, stdout, stderr):
        mode = cmd[cmd.index('--mode') + 1]
        output = Path(cmd[cmd.index('--out') + 1])
        output.mkdir(exist_ok=True)
        log = Path(stdout.name)
        pid = 7001 + len(launches)
        attempt = 1 + sum(record[1] == mode for record in launches)
        launches.append((tick, mode, tuple(cmd)))
        assert env['CUDA_VISIBLE_DEVICES'] == gpu
        assert cmd[cmd.index('--to-epoch') + 1] == '220'
        # Even with a matching PID/ready receipt already published at launch, the same
        # memory snapshot must never admit two new subprocesses.
        cohort.write(output / 'status.json', dict(state='training', pid=pid))
        exit_tick = 8 if mode == 'fixed' else (6 if attempt == 1 else 10)

        def poll():
            if tick < exit_tick:
                return None
            if mode == 'offset' and attempt == 1:
                log.write_text('torch.OutOfMemoryError: CUDA out of memory\n', encoding='utf8')
                return 1
            cohort.write(output / 'status.json', dict(state='stage_complete', epoch=220, pid=pid))
            return 0

        return SimpleNamespace(pid=pid, poll=poll)

    monkeypatch.setattr(cohort, 'available_memory', lambda: {gpu: free_mib[tick]})
    monkeypatch.setattr(cohort.time, 'sleep', advance)
    monkeypatch.setattr(cohort.subprocess, 'Popen', launch)
    cohort.dispatch('train', tmp_path, profile, epoch=220)
    assert [(t, mode) for t, mode, _ in launches] == [(1, 'fixed'), (5, 'offset'), (9, 'offset')]
    assert launches[1][2] == launches[2][2]
    assert all(cohort.finished(tmp_path / cohort.key(j), 'train', 220) for j in jobs)


def test_all_eight_validation_histories_must_reach_plateau_even_after_epoch_200():
    profile = cohort.read(cohort.PROFILE)
    names = [cohort.key(j) for j in cohort.jobs_for(profile)]
    assert len(names) == len(set(names)) == 8
    lagging = names[-1]
    histories = {name: [] for name in names}
    for epoch in range(1, 261):
        for name in names:
            accuracy = .68
            if name == lagging:
                accuracy += min(max(epoch - 180, 0), 40) * .003
            histories[name].append(dict(epoch=epoch, validation=dict(accuracy=accuracy, cross_entropy=.8)))
        if epoch in (200, 220, 260):
            decision = cohort.decision_at(histories, profile, epoch)
            assert decision['runs'][lagging]['plateau'] == (epoch == 260)
            if epoch < 260:
                assert decision['runs_without_plateau'] == [lagging]
                assert decision['decision'] == 'continue'
                assert decision['next_epoch'] == epoch + 20
            else:
                assert decision['all_plateau'] and decision['decision'] == 'stop_plateau'
                assert decision['next_epoch'] is None
    with pytest.raises(ValueError, match='Incomplete histories'):
        cohort.decision_at(dict(histories, **{lagging: histories[lagging][:-1]}), profile, 260)
