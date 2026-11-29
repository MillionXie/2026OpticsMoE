"""Replay entrance intensity from original TEST pixels and locked two-ray placements on CPU."""
import argparse
import hashlib
from pathlib import Path
from textwrap import wrap

import numpy as np
import torch

from LightGenV2.demo_check.pure_optical import models
from . import model
from .report_corner_offset import SEEDS, TASK, read_json, require, sha, verify_predictions, write_json


DATA_CONFIG = {'kather': 'kather2016', 'blood': 'bloodmnist128'}
REPO = TASK.parents[2]


def intensity_centroids(intensity):
    """Use detector pixel centres at integer y,x on the first 478-square phase plane."""
    total = intensity.sum(dim=(-2, -1))
    if not torch.isfinite(total).all() or (total <= 0).any():
        raise ValueError('Entrance intensity must have positive finite power')
    h, w = intensity.shape[-2:]
    y = intensity.sum(-1) @ torch.arange(h, dtype=intensity.dtype)
    x = intensity.sum(-2) @ torch.arange(w, dtype=intensity.dtype)
    return torch.stack((y, x), dim=-1) / total[:, None]


@torch.inference_mode()
def measure_field(renderer, amplitude, positions, corners, power, *, return_pair=False):
    """Counterfactual unit-power beams and the actual coherent two-beam superposition."""
    # Match SpatialRoutingLG.forward before calling its unmodified multiplex.
    a = amplitude / amplitude.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12)
    require(a.shape == (1, 224, 224) and a.device.type == 'cpu', 'Expected one encoded CPU field')
    ray_power = torch.cat((torch.eye(2, dtype=power.dtype), power.reshape(1, 2))).repeat(2, 1)
    paired_yx = torch.stack((corners, positions)).repeat_interleave(3, dim=0)
    faces = renderer.multiplex(a.expand(6, -1, -1), paired_yx, ray_power)
    intensity = faces.double().abs().square()
    # multiplex normalizes the face. Renormalize the float32 output in double
    # solely for distribution statistics so that TV is a fraction of unit power.
    centroids = intensity_centroids(intensity).reshape(2, 3, 2)
    maps = (intensity / intensity.sum((-1, -2), keepdim=True)).reshape(2, 3, 478, 478)
    tv = (maps[1] - maps[0]).abs().sum((-2, -1)) * .5
    delta = centroids[1] - centroids[0]
    commanded = (positions - corners).double()
    beams = []
    for r in range(2):
        beams.append(dict(
            selected_rank=r + 1,
            gate_power=float(power[r]),
            anchor_yx_px=corners[r].tolist(),
            position_yx_px=positions[r].tolist(),
            commanded_delta_yx_px=commanded[r].tolist(),
            centroid_zero_yx_px=centroids[0, r].tolist(),
            centroid_on_yx_px=centroids[1, r].tolist(),
            centroid_delta_yx_px=delta[r].tolist(),
            commanded_distance_px=float(commanded[r].norm()),
            centroid_distance_px=float(delta[r].norm()),
            centroid_minus_commanded_yx_px=(delta[r] - commanded[r]).tolist(),
            intensity_total_variation=float(tv[r]),
        ))
    measured = dict(beams=beams, coherent_pair=dict(
        centroid_zero_yx_px=centroids[0, 2].tolist(),
        centroid_on_yx_px=centroids[1, 2].tolist(),
        centroid_delta_yx_px=delta[2].tolist(),
        intensity_total_variation=float(tv[2]),
    ))
    return (measured, maps[:, 2].contiguous().numpy()) if return_pair else measured


def figure_examples(selected):
    """Choose up to two existing outcome-stratified examples per seed, without new screening."""
    keep = []
    for seed in SEEDS:
        existing = [e for e in selected if e['seed'] == seed]
        preferred = [e for e in existing if e['outcome'] in ('corrected', 'harmed')]
        keep.extend(preferred or existing[:1])
    return {(e['seed'], e['id']) for e in keep}


def entrance_figure(dataset, plots, directory):
    """Display the same coherent pair used for numerical comparison; OFF/ON share a linear scale."""
    from matplotlib import pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    outfile = directory / f'entrance_fields_{dataset}.svg'
    title = {'kather': 'Kather2016', 'blood': 'BloodMNIST128'}[dataset]
    plots = sorted(plots, key=lambda p: (p[0]['seed'], p[0]['outcome']))
    shown = [(r['seed'], r['id']) for r, _, _ in plots]
    missing = [s for s in SEEDS if not any(seed == s for seed, _ in shown)]
    with plt.rc_context({'svg.hashsalt': 't24-corner-entrance', 'svg.fonttype': 'none', 'font.size': 9}):
        if not plots:
            fig, ax = plt.subplots(figsize=(8, 2.4), constrained_layout=True)
            ax.axis('off')
            ax.text(.5, .5, 'No selected TEST image had a commanded displacement of at least 1 pixel.',
                    ha='center', va='center', transform=ax.transAxes)
        else:
            fig = plt.figure(figsize=(14, 4.1 * len(plots) + 1.4), constrained_layout=True)
            grid = fig.add_gridspec(len(plots), 6, width_ratios=[1.25, 1, 1, .045, 1, .045])
            for i, (r, raw_pixels, pair) in enumerate(plots):
                before, after = pair
                az, ao, cb, ad, cd = [fig.add_subplot(grid[i, j]) for j in (1, 2, 3, 4, 5)]
                raw = fig.add_subplot(grid[i, 0])
                raw.imshow(raw_pixels, interpolation='nearest')
                raw.set_xticks([])
                raw.set_yticks([])
                raw.set_title(f"Seed {r['seed']} · {r['outcome'].replace('_', ' ')}")
                identifier = '\n'.join(wrap(r['id'], width=40, break_on_hyphens=False))
                raw.set_xlabel(f"{identifier}\nTrue: {r['class_name']}"
                               f"\nOFF: {r['predicted_class_zero']}  |  ON: {r['predicted_class_on']}")
                peak = float(max(before.max(), after.max()))
                require(np.isfinite(peak) and peak > 0, 'Missing coherent intensity')
                for ax, intensity, state in ((az, before, 'OFF'), (ao, after, 'ON')):
                    im = ax.imshow(intensity, origin='upper', interpolation='none',
                                   cmap='magma', vmin=0, vmax=peak)
                    ax.set_title(f'{state} · entrance intensity')
                fig.colorbar(im, cax=cb, ticks=[0, peak/2, peak], format='%.1e')
                # Labels use the separately rendered one-beam centroids, whose
                # signed motions can be masked by a small joint-centroid shift.
                text = []
                for beam in r['beams']:
                    dy, dx = beam['centroid_delta_yx_px']
                    text.append(f"slot {beam['corner_slot_1based']}: ({dy:+.3g}, {dx:+.3g})")
                ao.set_xlabel('Single-copy centroid shifts (dy, dx), px\n' + '\n'.join(text))
                diff = after - before
                limit = float(np.abs(diff).max())
                if limit > 0:
                    dm = ad.imshow(diff, origin='upper', interpolation='none', cmap='RdBu_r',
                                   vmin=-limit, vmax=limit)
                    fig.colorbar(dm, cax=cd, ticks=[-limit, 0, limit], format='%.1e')
                else:
                    ad.imshow(np.ones_like(diff), origin='upper', cmap='gray', vmin=0, vmax=1)
                    ad.text(.5, .5, 'Identical intensities', ha='center', va='center', transform=ad.transAxes)
                    cd.set_axis_off()
                ad.set_title('ON − OFF · intensity difference')
                ad.set_xlabel(f"Fraction of power redistributed: {r['coherent_pair']['intensity_total_variation']:.3g}")
                for ax in (az, ao, ad):
                    ax.set_xticks([0, 254, 477])
                    ax.set_yticks([0, 254, 477])
                az.set_xlabel('x (px, rightward)')
                az.set_ylabel('y (px, downward)')
            footer = ('Intensity units: fraction of total entrance power per pixel. Each row uses one linear scale '
                      'for ON and OFF. Differences have a separate symmetric scale; red = gain, blue = loss.')
            if missing:
                footer += '\nNo moved TEST example selected for seed ' + ', '.join(map(str, missing)) + '.'
            fig.supxlabel(footer, fontsize=10)
        fig.suptitle(f'{title} · simulated two-copy entrance intensity before the first phase plane', fontsize=15)
        fig.savefig(outfile, format='svg', dpi=140, metadata={'Date': None})
        plt.close(fig)
    return dict(file=outfile.name, sha256=sha(outfile), seed_id_pairs=shown, seeds_without_moved_example=missing)


def checked_images(images_dir, dataset, info, selected):
    config = read_json(TASK / 'configs' / (DATA_CONFIG[dataset] + '.json'))
    for key, cfgkey in (
        ('source_archive_sha256', 'source_archive_sha256'), ('raw_cache_sha256', 'raw_cache_sha256'),
        ('index_sha256', 'index_sha256'), ('data_manifest_sha256', 'manifest_sha256'),
    ):
        require(info[key] == config[cfgkey], f'{dataset}: {key} mismatch')
    path = images_dir / f'{dataset}.npz'
    require(info['file'] == path.name and sha(path) == info['file_sha256'], 'Raw image pack SHA mismatch')
    images = {}
    with np.load(path, allow_pickle=False) as pack:
        require(str(pack['source_archive_sha256'].item()) == info['source_archive_sha256'], 'Archive mismatch')
        pixels, ids, labels, idx, hashes = (
            pack[k] for k in ('images', 'ids', 'labels', 'split_indices', 'pixel_sha256')
        )
        require(pixels.dtype == np.uint8 and pixels.ndim == 4 and pixels.shape[-1] == 3
                and list(pixels.shape) == info['image_shape'] and len(pixels) == len(info['rows'])
                and idx.shape == ids.shape == hashes.shape == labels.shape == (len(pixels),),
                'Invalid original pixel pack')
        for i, row in enumerate(info['rows']):
            key = int(idx[i]), str(ids[i]), int(labels[i])
            digest = hashlib.sha256(pixels[i].tobytes()).hexdigest()
            require(key == (row['split_index'], row['id'], row['label']) and key not in images
                    and str(hashes[i]) == row['pixel_sha256'] == digest, 'Image identity or pixels differ')
            images[key] = pixels[i], digest
    require(set(images) == {(e['split_index'], e['id'], e['label']) for e in selected},
            'Collected pixels and selected IDs differ')
    return images


def check_example(e, archive, max_distance):
    i = e['split_index']
    require(type(i) is int and 0 <= i < len(archive['ids']) and max_distance[i] >= 1,
            'Invalid moved TEST row')
    label = int(archive['labels'][i])
    on, zero = int(archive['predictions'][i]), int(archive['zero_predictions'][i])
    require(label == e['label'] and str(archive['ids'][i]) == e['id'], 'Selected TEST ID or label differs')
    outcome = {(False, True): 'corrected', (True, False): 'harmed',
               (True, True): 'both_correct', (False, False): 'both_wrong'}[zero == label, on == label]
    require(outcome == e['outcome'], 'Example ON/zero classification differs')
    return on, zero


def run_audit(report_dir, runs_dir, images_dir, figures_dir=None):
    selected_file = report_dir / 'example_selection.json'
    selected, results = read_json(selected_file), read_json(report_dir / 'results.json')
    raw = read_json(images_dir / 'manifest.json')
    transfer = read_json(report_dir / 'examples_transfer.json')
    require(raw['split'] == 'test' and transfer['selection_sha256'] == raw['selection_sha256'] == sha(selected_file)
            and transfer['remote_local_manifest_sha256'] == sha(images_dir / 'manifest.json')
            and set(selected) == set(DATA_CONFIG), 'Raw pack transfer or selection identity differs')
    renderer = model.SpatialRoutingLG('fixed').cpu().eval()
    sources = {Path(m.__file__).resolve().relative_to(REPO).as_posix(): sha(Path(m.__file__))
               for m in (model, models)}
    report = dict(
        plane='Numerically rendered incident intensity on the first 478x478 phase plane, before propagation.',
        units='Pixel-centre coordinates (y,x), positive down/right; ON minus same-checkpoint force-zero.',
        per_beam='Render one selected input copy at unit power with the other set to zero.',
        coherent_pair='Render both copies together with their archived gate powers before squaring.',
        intensity_total_variation='Half the L1 distance between the two unit-integral intensity maps, range [0,1].',
        scope='Selected moved TEST examples only. These simulations do not measure laboratory or downstream CCD motion.',
        selection_sha256=sha(selected_file), source_commit=results['source_commit'], rendering_sources=sources,
        audit_script_sha256=sha(Path(__file__)), examples=[],
    )
    for ds, examples in selected.items():
        rows = results['datasets'][ds]['runs']
        images = checked_images(images_dir, ds, raw['datasets'][ds], examples)
        draw = figure_examples(examples) if figures_dir is not None else set()
        plots = []
        for seed in SEEDS:
            group = [v for v in rows if v['mode'] == 'offset' and v['seed'] == seed]
            require(len(group) == 1, 'Missing offset-run identity')
            rec = group[0]
            name = f'{ds}_s{seed}_offset'
            require(rec['directory'] == name and rec['source_commit'] == results['source_commit']
                    and all(rec['source_sha256'].get(k) == v for k, v in sources.items()), 'Source mismatch')
            run = runs_dir / name
            hashes = read_json(run / 'manifest.json')
            require(rec['artifact_sha256'] == hashes and sha(run / 'predictions_test.npz') == hashes['predictions_test.npz']
                    and sha(run / 'best_checkpoint.pt') == hashes['best_checkpoint.pt'], 'VAL-locked artifacts differ')
            with np.load(run / 'predictions_test.npz', allow_pickle=False) as z:
                archive = {k: z[k] for k in z.files}
            distances = verify_predictions(archive, 'offset', rec['data']['counts']['test']).max(1)
            for e in (e for e in examples if e['seed'] == seed):
                i, label = e['split_index'], e['label']
                on, zero = check_example(e, archive, distances)
                pixels, digest = images[i, e['id'], label]
                positions, corners, power = (torch.from_numpy(archive[k][i]).float()
                                             for k in ('positions', 'zero_positions', 'power'))
                want_maps = (seed, e['id']) in draw
                measured = measure_field(renderer, models.encode(torch.from_numpy(pixels[None])), positions,
                                         corners, power, return_pair=want_maps)
                if want_maps:
                    measured, pair = measured
                for beam, slot in zip(measured['beams'], archive['slots'][i]):
                    beam['corner_slot_1based'] = int(slot) + 1
                classes = rec['data']['classes']
                row = dict(dataset=ds, **e, class_name=classes[label],
                    pixel_sha256=digest, checkpoint_sha256=hashes['best_checkpoint.pt'],
                    predictions_sha256=hashes['predictions_test.npz'],
                    predicted_class_on=classes[on], predicted_class_zero=classes[zero],
                    prediction_on=on, prediction_zero=zero, p_true_on=float(archive['scores'][i, label]),
                    p_true_zero=float(archive['zero_scores'][i, label]), **measured)
                report['examples'].append(row)
                if want_maps:
                    plots.append((row, pixels, pair))
        if figures_dir is not None:
            report.setdefault('figures', {})[ds] = entrance_figure(ds, plots, figures_dir)
    require(len(report['examples']) == sum(map(len, selected.values())), 'Unrecognized seed in example selection')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('report', 'runs', 'images', 'out'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--figures', type=Path, help='Directory for one entrance-field SVG per dataset')
    args = parser.parse_args()
    torch.set_num_threads(1)
    write_json(args.out, run_audit(args.report, args.runs, args.images, args.figures))
