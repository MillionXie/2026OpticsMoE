"""Measure single-copy entrance intensity centroid motion on every locked TEST image, CPU only."""
import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
import torch

from LightGenV2.tasks.t17_router_classification.readout_data import load_raw
from . import model
from .audit_corner_offset_fields import DATA_CONFIG, REPO, intensity_centroids, models
from .report_corner_offset import (SEEDS, TASK, audit_split, check_run, outcomes, paired_effect,
                                   read_json, require, sha, write_json)


TOL_PX = 1e-6


@torch.inference_mode()
def centroid_changes(renderer, pixels, positions, zero_positions, batch_size):
    """Render both states of each actually translated beam; identical optical inputs cancel exactly."""
    n = len(pixels)
    require(batch_size >= 1 and positions.shape == zero_positions.shape == (n, 2, 2)
            and np.isfinite(positions).all() and np.isfinite(zero_positions).all(), 'Invalid population input')
    active = np.argwhere(np.any(positions != zero_positions, axis=-1))
    delta = np.zeros((n, 2, 2), dtype=np.float64)
    encoded_presentations = 0
    for start in range(0, len(active), batch_size):
        image, rank = active[start:start+batch_size].T
        unique, reverse = np.unique(image, return_inverse=True)
        a = models.encode(torch.from_numpy(np.ascontiguousarray(pixels[unique])))
        a = a / a.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12)
        a = a[torch.from_numpy(reverse)]
        gate = torch.nn.functional.one_hot(torch.from_numpy(rank), 2).to(dtype=a.dtype)
        # Keep each copy's original rank and top-left coordinates. The other
        # copy has exactly zero gate and adds no field, including where footprints overlap.
        centers = []
        for yx in (zero_positions[image], positions[image]):
            face = renderer.multiplex(a, torch.from_numpy(yx).to(a.dtype), gate)
            centers.append(intensity_centroids(face.double().square()))
        delta[image, rank] = (centers[1] - centers[0]).numpy()
        encoded_presentations += len(unique)
    require(np.isfinite(delta).all(), 'Invalid entrance intensity centroid')
    budget = dict(total_test_images=n, total_beams=2*n, exact_equal_placement_beams=2*n-len(active),
                  nonzero_command_beams=len(active), unique_images_encoded=len(np.unique(active[:, 0])),
                  original_image_encode_presentations=encoded_presentations,
                  unit_gate_face_renders=2*len(active), classification_forwards=0, optimizer_steps=0)
    return delta, budget


def masks(maximum):
    return dict(all=np.ones(len(maximum), dtype=bool), nonzero=maximum > 0, gt_tolerance=maximum > TOL_PX,
                ge1=maximum >= 1., ge8=maximum >= 8., ge16=maximum >= 16.)


def statistics(z, commanded, actual):
    commanded_distances = np.linalg.norm(commanded, axis=-1)
    actual_distances = np.linalg.norm(actual, axis=-1)
    commanded_image = commanded_distances.max(axis=1)
    actual_image = actual_distances.max(axis=1)
    outcome = outcomes(z['labels'], z['zero_predictions'], z['predictions'])
    result = {}
    for name, per_image, per_beam in (('commanded', commanded_image, commanded_distances),
                                     ('centroid', actual_image, actual_distances)):
        result[name] = {key: paired_effect(outcome, inside) for key, inside in masks(per_image).items()}
        result[name]['beam_counts'] = {k: int(m.sum()) for k, m in masks(per_beam.ravel()).items()}
        result[name]['maximum_image_distance_px'] = float(per_image.max())
    result['actual_vs_commanded_ge1'] = {
        'both_ge1': int(((actual_image >= 1) & (commanded_image >= 1)).sum()),
        'actual_only': int(((actual_image >= 1) & (commanded_image < 1)).sum()),
        'commanded_only': int(((actual_image < 1) & (commanded_image >= 1)).sum()),
        'neither_ge1': int(((actual_image < 1) & (commanded_image < 1)).sum()),
        'actual_within_tolerance_of_cutoff': int((np.abs(actual_image - 1) <= TOL_PX).sum()),
        'maximum_vector_disagreement_px': float(np.linalg.norm(commanded - actual, axis=2).max()),
    }
    return result, outcome, commanded_image, actual_image


def csv_rows(dataset, seed, data, z, fixed, nominal, actual, outcome, commanded_max, actual_max):
    for i, iid in enumerate(z['ids']):
        row = dict(dataset=dataset, seed=seed, test_index=i, id=str(iid), label=int(z['labels'][i]),
                   pixel_sha256=str(data['hashes'][i]), independent_fixed_prediction=int(fixed['predictions'][i]),
                   offset_on_prediction=int(z['predictions'][i]), same_pt_zero_prediction=int(z['zero_predictions'][i]),
                   outcome=outcome[i], commanded_max_px=commanded_max[i], centroid_max_px=actual_max[i],
                   centroid_ge1_px=int(actual_max[i] >= 1.))
        for rank in (0, 1):
            prefix = f'beam{rank+1}_'
            row[prefix+'slot_1based'] = int(z['slots'][i, rank])+1
            row[prefix+'gate_power'] = float(z['power'][i, rank])
            for axis, letter in enumerate(('y', 'x')):
                row[prefix+'anchor_'+letter] = int(z['corners'][i, rank, axis])
                row[prefix+'command_d'+letter+'_px'] = nominal[i, rank, axis]
                row[prefix+'centroid_d'+letter+'_px'] = actual[i, rank, axis]
        yield row


def run(runs, out, batch_size):
    if out.exists():
        raise FileExistsError(f'Use a new output directory: {out}')
    cohort = read_json(runs / 'cohort_status.json')
    epoch = cohort['epoch']
    decision = read_json(runs / f'VAL_decision_E{epoch}.json')
    require(cohort['state'] == 'complete' and cohort['decision'] == decision['decision'] == 'stop_plateau'
            and decision['all_plateau'], 'Common completed VAL plateau required')
    source = cohort['source_commit']
    sources = {Path(m.__file__).resolve().relative_to(REPO).as_posix(): sha(Path(m.__file__))
               for m in (model, models)}
    result = dict(
        source_commit=source, common_epoch=epoch, split='test', cpu=True, torch=str(torch.__version__),
        geometry='Unit-power single-copy intensity on the simulated first phase plane; y down, x right, in pixels.',
        measurement='ON minus same-checkpoint forced-zero centroid. Exactly equal placements give identical unit-gate fields.',
        threshold='Per-image maximum Euclidean distance of the two individual intensity centroids; >= is inclusive.',
        tolerance_px=TOL_PX, tolerance_use='Sensitivity count only. No rounding or tolerance changes >=1, >=8 or >=16.',
        labels='Labels used after field measurement solely for identity checks and classification counts.',
        fixed_control='Independently trained VAL-selected fixed checkpoint, evaluated on the same original TEST IDs.',
        cohort_status_sha256=sha(runs/'cohort_status.json'), decision_sha256=sha(runs/f'VAL_decision_E{epoch}.json'),
        render_source_sha256=sources, audit_sha256=sha(Path(__file__)), datasets={},
    )
    renderer = model.SpatialRoutingLG('fixed').cpu().eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        staging = Path(temporary)/'data'
        staging.mkdir()
        count = expected = 0
        with (staging/'population_test.csv').open('w', newline='', encoding='utf-8') as f:
            writer = None
            for ds, cfgname in DATA_CONFIG.items():
                cfg = read_json(TASK/'configs'/(cfgname+'.json'))
                raw, identity = load_raw(Path(cfg['data_root']), cfg)
                data = raw.pop('test')
                del raw
                label_reference = data['ids'].astype(str), data['labels']
                stats = result['datasets'][ds] = dict(data=identity, seeds={})
                for seed in SEEDS:
                    info, z = {}, {}
                    for mode in ('fixed', 'offset'):
                        name = f'{ds}_s{seed}_{mode}'
                        info[mode], metrics = check_run(runs/name, ds, seed, mode, epoch, source)
                        current = info[mode]
                        require(current['data'] == identity and current['plateau']['plateau']
                                and current['plateau'] == decision['runs'][name]
                                and all(current['source_sha256'].get(k) == v for k,v in sources.items()),
                                f'{name}: different data, sources or stop decision')
                        z[mode] = audit_split(runs/name, current, metrics, 'test', label_reference)
                    require(info['fixed']['optimizer_steps'] == info['offset']['optimizer_steps']
                            and info['fixed']['shared_initial_sha'] == info['offset']['shared_initial_sha'],
                            f'{ds}/{seed}: training budgets or initial weights differ')
                    offset = z['offset']
                    nominal = offset['positions'].astype(np.float64) - offset['zero_positions']
                    actual, budget = centroid_changes(renderer, data['images'], offset['positions'],
                                                       offset['zero_positions'], batch_size)
                    summary, outcome, commanded_max, actual_max = statistics(offset, nominal, actual)
                    for row in csv_rows(ds, seed, data, offset, z['fixed'], nominal, actual,
                                        outcome, commanded_max, actual_max):
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        count += 1
                    expected += identity['counts']['test']
                    runs_used = {m:dict(epoch=v['selected_epoch'], optimizer_steps=v['optimizer_steps'],
                                        best_sha256=v['artifact_sha256']['best_checkpoint.pt'],
                                        test_sha256=v['artifact_sha256']['predictions_test.npz'])
                                 for m,v in info.items()}
                    stats['seeds'][seed] = dict(artifacts=runs_used, budget=budget, **summary)
                    print(f"{ds} s{seed}: {len(actual)} TEST rows, {budget['unit_gate_face_renders']} "
                          f"single-beam renders, {summary['centroid']['ge1']['n']} images >=1 pixel", flush=True)
                del data
        require(count == expected, 'Incomplete TEST row count')
        result['csv_rows'] = count
        result['csv_sha256'] = sha(staging/'population_test.csv')
        write_json(staging/'summary.json', result)
        write_json(staging/'manifest.json', {k:sha(staging/k) for k in ('summary.json', 'population_test.csv')})
        staging.rename(out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--runs', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path, help='New, nonexisting directory for summary, CSV and manifest')
    cli.add_argument('--batch', default=12, type=int, help='Nonzero rays per CPU rendering batch')
    cli.add_argument('--threads', default=2, type=int)
    args = cli.parse_args()
    require(args.batch > 0 and args.threads > 0, 'Positive CPU batch and thread count required')
    torch.set_num_threads(args.threads)
    run(args.runs, args.out, args.batch)
