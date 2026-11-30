"""Check paired frozen routes and report position-registration experiments."""

import argparse
import hashlib
from math import ceil, isclose
from pathlib import Path
import re

import numpy as np

from .report_corner_offset import STYLE, read_json, require, save_fig, sha, table, write_json
import matplotlib.pyplot as plt


TASK = Path(__file__).resolve().parent
PROFILE = TASK / 'configs/position_alignment_20261130.json'
DATASETS = {'kather': 'Kather2016', 'blood': 'BloodMNIST128'}
MODES = {'absolute': '固定掩膜', 'local': '配准掩膜'}
ENDPOINTS = {'selected': '各自按验证集选轮', 'last': '共同末轮'}
RUN_FILES = {
    'result.json', 'history.json', 'config.json', 'metadata.json',
    'selection_lock.json', 'best_checkpoint.pt', 'last_checkpoint.pt',
}


def verify_files(folder, manifest, names):
    require(set(names) <= manifest.keys(), f'{folder.name}: incomplete manifest')
    for name in names:
        require(sha(folder / name) == manifest[name], f'{folder.name}: wrong SHA256 for {name}')


def parent_evidence(runs, profile, dataset, seed):
    folder = runs.parent / profile['parent_cohort'] / f'{dataset}_s{seed}_recoverable_offset'
    manifest_path = folder / 'manifest.json'
    manifest = read_json(manifest_path)
    files = RUN_FILES - {'history.json', 'last_checkpoint.pt'}
    verify_files(folder, manifest, files | {f'predictions_{s}.npz' for s in ('train', 'val', 'test')})
    config, metadata, lock, result = [
        read_json(folder / f'{name}.json') for name in ('config', 'metadata', 'selection_lock', 'result')
    ]
    require(metadata['source_commit'] == profile['parent_source'] == lock['source_commit']
            and metadata['gpu_uuid'] == profile['gpu_uuids'][str(seed)]
            and config['seed'] == seed and config['mode'] == 'recoverable_offset'
            and lock['best_checkpoint_sha256'] == manifest['best_checkpoint.pt']
            and result['best_checkpoint_sha256'] == lock['best_checkpoint_sha256']
            and lock['selected_epoch'] == result['selected_epoch']
            and lock['TEST_selection_calls'] == 0, f'{folder.name}: wrong VAL-locked parent')
    identity = dict(parent_sha256=manifest['best_checkpoint.pt'],
                    parent_manifest_sha256=sha(manifest_path), parent_source=metadata['source_commit'],
                    parent_epoch=lock['selected_epoch'], parent_test=result['test'],
                    gpu_uuid=metadata['gpu_uuid'], data=metadata['data'],
                    parent_prediction_sha256={s: manifest[f'predictions_{s}.npz'] for s in ('train', 'val', 'test')})
    with np.load(folder / 'predictions_test.npz', allow_pickle=False) as data:
        route = {name: data[name] for name in ('ids', 'labels', 'positions', 'slots', 'power', 'corners')}
    return identity, config['expected_counts'], route, config['num_classes']


def replay_schedule(history, epochs, count, training, seed):
    """Restore the exact TRAIN order and label-free placement augmentation."""
    require([row['epoch'] for row in history] == list(range(epochs + 1)), 'Incomplete epoch history')
    rng = np.random.default_rng(seed)
    steps = ceil(count / training['batch'])
    for row in history[1:]:
        order = rng.permutation(count)
        shifts = rng.uniform(0., training['jitter_max_px_per_axis'], size=(count, 1, 2)).astype(np.float32)
        shifted = rng.random(count) < training['jitter_probability']
        shifts[~shifted] = 0.
        require(row['train_n'] == count and row['train_steps'] == steps
                and row['jittered_samples'] == int(shifted.sum())
                and 0 <= row['online_train_correct'] <= count
                and np.isfinite(row['train_loss']) and row['train_loss'] >= 0
                and row['order_sha256'] == hashlib.sha256(order.tobytes()).hexdigest()
                and row['jitter_sha256'] == hashlib.sha256(shifts.tobytes()).hexdigest(),
                f'E{row["epoch"]}: TRAIN order, augmentation or update count differs')
    return epochs * steps


def valid_accuracy(metric, count):
    return (metric['n'] == count and isinstance(metric['correct'], int)
            and 0 <= metric['correct'] <= count
            and isclose(metric['accuracy'], metric['correct'] / count, abs_tol=1e-12)
            and np.isfinite(metric['cross_entropy']) and metric['cross_entropy'] >= 0)


def read_predictions(path, route, shift, reported, n_classes):
    """Compare every prediction's identity, optical controls and geometry to the parent."""
    expected = route['positions']
    if shift:
        sign = np.where(route['corners'] == 0, np.float32(1), np.float32(-1))
        expected = expected + sign * np.float32(shift)
    with np.load(path, allow_pickle=False) as data:
        require(all(np.array_equal(data[name], route[name]) for name in ('ids', 'labels', 'slots', 'power')),
                f'{path.name}: samples, experts or gate power changed')
        positions, scores, predictions = (data[k] for k in ('positions', 'scores', 'predictions'))
        require(np.array_equal(positions, expected), f'{path.name}: wrong physical placement')
    n = len(route['ids'])
    require(positions.shape == (n, 2, 2) and len(np.unique(route['ids'])) == n
            and (positions >= 0).all() and (positions <= 254).all()
            and (np.abs(positions[:, 0] - positions[:, 1]).max(1) >= 225).all()
            and np.array_equal(2 * (positions[..., 0] > 127) + (positions[..., 1] > 127), route['slots']),
            f'{path.name}: invalid geometry')
    require(scores.shape == (n, n_classes) and np.isfinite(scores).all()
            and (scores >= 0).all() and np.allclose(scores.sum(1), 1, atol=1e-6)
            and np.array_equal(scores.argmax(1), predictions), f'{path.name}: invalid predictions')
    labels = route['labels']
    require(labels.shape == (n,) and np.issubdtype(labels.dtype, np.integer)
            and ((labels >= 0) & (labels < n_classes)).all(), f'{path.name}: invalid labels')
    correct = predictions == labels
    confusion = np.bincount(labels * n_classes + predictions, minlength=n_classes**2)
    require(valid_accuracy(reported, n) and reported['correct'] == int(correct.sum())
            and np.array_equal(confusion.reshape(n_classes, n_classes), reported['confusion']),
            f'{path.name}: wrong TEST metrics')
    return correct


def check_run(runs, profile, profile_sha256, source, dataset, seed, mode, parent):
    folder = runs / f'{dataset}_s{seed}_{mode}'
    identity, counts, route, n_classes = parent
    epochs = profile['fixed_epochs']
    shifts = profile['test_inward_shifts_px_per_axis']
    names = {f'{stage}_test_inward{v}.npz' for stage in ENDPOINTS for v in shifts}
    manifest = read_json(folder / 'manifest.json')
    verify_files(folder, manifest, RUN_FILES | names)
    cfg, metadata, history, result, lock, status = [
        read_json(folder / f'{name}.json')
        for name in ('config', 'metadata', 'history', 'result', 'selection_lock', 'status')
    ]
    require(cfg == dict(profile, dataset=dataset, seed=seed, mode=mode, actual_command=cfg['actual_command'])
            and metadata['source_commit'] == lock['source_commit'] == source
            and metadata['profile_sha256'] == profile_sha256
            and metadata['dataset'] == dataset and metadata['mode'] == mode and metadata['seed'] == seed
            and all(metadata[k] == v for k, v in identity.items()),
            f'{folder.name}: analysis identity differs')
    steps = replay_schedule(history, epochs, counts['train'], profile['training'], seed)
    require(all(valid_accuracy(row['validation'], counts['val']) for row in history),
            f'{folder.name}: invalid VAL curve')
    chosen = max(history, key=lambda row: (row['validation']['correct'], -row['validation']['cross_entropy']))
    selected = chosen['epoch']
    require(status['state'] == 'complete' and status['epoch'] == result['epoch'] == epochs
            and status['selected_epoch'] == result['selected_epoch'] == lock['selected_epoch'] == selected
            and result['optimizer_steps'] == steps
            and lock['TEST_selection_calls'] == result['TEST_selection_calls'] == 0
            and lock['best_sha256'] == result['best_sha256'] == manifest['best_checkpoint.pt']
            and lock['last_sha256'] == result['last_sha256'] == manifest['last_checkpoint.pt']
            and result['source_commit'] == source,
            f'{folder.name}: wrong budget, checkpoint, or VAL selection')
    require((mode != 'absolute' or (history[0]['validation']['prediction_disagreements_from_parent'] == 0
                                   and history[0]['validation']['max_probability_delta_from_parent'] <= 1e-5))
            and valid_accuracy(result['train'], counts['train'])
            and valid_accuracy(result['val'], counts['val'])
            and result['val']['correct'] == chosen['validation']['correct']
            and isclose(result['val']['cross_entropy'], chosen['validation']['cross_entropy'], abs_tol=1e-6),
            f'{folder.name}: parent or selected checkpoint did not replay')
    require(len(route['ids']) == counts['test'], f'{folder.name}: wrong TEST count')
    predictions = {}
    for endpoint in ENDPOINTS:
        require(set(result['test'][endpoint]) == {str(v) for v in shifts}, 'Wrong TEST perturbations')
        predictions[endpoint] = {
            str(shift): read_predictions(folder / f'{endpoint}_test_inward{shift}.npz', route, shift,
                                         result['test'][endpoint][str(shift)], n_classes)
            for shift in shifts
        }
    return dict(run_id=folder.name, metadata=metadata, manifest=manifest, history=history, result=result), predictions


def paired(correct_a, correct_b):
    better = int((~correct_a & correct_b).sum())
    worse = int((correct_a & ~correct_b).sum())
    return dict(n=len(correct_a), corrected=better, new_errors=worse, net=better-worse,
                delta_pp=100 * (better-worse) / len(correct_a))


def comparison(predictions, shifts):
    records = {}
    for endpoint in ENDPOINTS:
        a = predictions['absolute'][endpoint]
        b = predictions['local'][endpoint]
        records[endpoint] = {}
        for shift in map(str, shifts):
            direct = paired(a[shift], b[shift])
            absolute_change = paired(a['0'], a[shift])
            local_change = paired(b['0'], b[shift])
            records[endpoint][shift] = dict(local_minus_absolute=direct, absolute_minus_natural=absolute_change,
                                            local_minus_natural=local_change,
                                            difference_in_differences_pp=local_change['delta_pp']-absolute_change['delta_pp'])
    return records


def analyze(runs, profile_path=PROFILE):
    profile = read_json(profile_path)
    profile_sha256 = sha(profile_path)
    status = read_json(runs / 'cohort_status.json')
    source = status['source_commit']
    require(status['state'] == 'complete' and status['epoch'] == profile['fixed_epochs']
            and re.fullmatch('[a-f0-9]{40}', source), 'Incomplete or unidentified optical cohort')
    cases = {}
    for dataset in profile['datasets']:
        cases[dataset] = {}
        for seed in profile['seeds']:
            parent = parent_evidence(runs, profile, dataset, seed)
            arms, predictions = {}, {}
            for mode in MODES:
                arms[mode], predictions[mode] = check_run(
                    runs, profile, profile_sha256, source, dataset, seed, mode, parent
                )
            a, b = (arms[mode] for mode in MODES)
            require({k: v for k, v in a['metadata'].items() if k != 'mode'}
                    == {k: v for k, v in b['metadata'].items() if k != 'mode'},
                    'Optical modes used different data, route, calibration or device')
            for key in ('order_sha256', 'jitter_sha256', 'train_steps', 'jittered_samples'):
                require([row[key] for row in a['history'][1:]] == [row[key] for row in b['history'][1:]],
                        f'{key}: optical modes are not paired')
            cases[dataset][seed] = dict(
                arms=arms, comparisons=comparison(predictions, profile['test_inward_shifts_px_per_axis'])
            )
    return dict(source_commit=source, profile_sha256=profile_sha256, profile=profile, datasets=cases)


def render_curves(name, cases, out):
    fig, axes = plt.subplots(2, len(cases), figsize=(10, 5), sharex=True, squeeze=False, layout='constrained')
    for col, (seed, case) in enumerate(cases.items()):
        loss, val = axes[:, col]
        loss.set_title(f'{DATASETS[name]} · seed {seed}')
        for (mode, label, color) in [('absolute', 'Absolute mask', '#315e8e'), ('local', 'Registered mask', '#aa5020')]:
            arm = case['arms'][mode]
            history = arm['history']
            epochs = [row['epoch'] for row in history]
            loss.plot(epochs[1:], [row['train_loss'] for row in history[1:]], color=color, label=label)
            accuracies = [row['validation']['accuracy'] * 100 for row in history]
            val.plot(epochs, accuracies, color=color)
            selected = arm['result']['selected_epoch']
            val.scatter(selected, accuracies[selected], color=color, s=23, zorder=3)
        for ax in (loss, val):
            ax.grid(axis='y', alpha=.25)
        val.set_xlabel('Epoch')
    axes[0, 0].set_ylabel('TRAIN online loss')
    axes[1, 0].set_ylabel('Natural VAL accuracy (%)')
    axes[0, 0].legend(fontsize=8)
    save_fig(fig, out)
    plt.close(fig)


def accuracy(metric):
    return f'{metric["accuracy"]:.2%} ({metric["correct"]:,}/{metric["n"]:,})'


def page(report, out):
    profile = report['profile']
    epochs = profile['fixed_epochs']
    shifts = profile['test_inward_shifts_px_per_axis']
    training = profile['training']
    rows = []
    for name, cases in report['datasets'].items():
        for seed, case in cases.items():
            a, b = (case['arms'][mode]['result'] for mode in MODES)
            start = [case['arms'][mode]['history'][0]['validation'] for mode in MODES]
            rows.append([DATASETS[name], seed, a['optimizer_steps'], a['selected_epoch'], b['selected_epoch'],
                         accuracy(start[0]), accuracy(start[1]), accuracy(a['val']), accuracy(b['val'])])
    sections = [
        f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f'<title>掩膜坐标配准实验</title><style>{STYLE}</style><main>',
        '<h1>让相位掩膜与输入落点一起移动</h1>',
        f'<p>从同一份验证集获选权重出发，两组都微调 {epochs} 轮。四个实验配对使用逐图相同的 Top-2 专家、'
        '落点、门控功率、训练样本顺序和训练扰动。固定掩膜组使用平面的绝对位置，'
        '配准掩膜组按输入所在位置移动相应专家的第一层相位图样。后续相位面在两组中都按绝对坐标微调。</p>',
        f'<p>训练时以 {training["jitter_probability"]:.0%} 概率施加每轴至多 {training["jitter_max_px_per_axis"]:g} 像素的向内扰动。'
        '验证集保留原落点，按准确率和交叉熵选轮，'
        '两项均相同时选较早轮次，第 0 轮同样参与。原 TEST 用于开发，表中结果来自数值仿真。</p>',
        '<p>起始权重由固定掩膜训练得来。直接换用配准改变了同一权重的前向响应，'
        '因此列出两组 E0 结果。本实验范围是复用旧权重后的配对微调。</p>',
        table(['数据集', '种子', '每组更新数', '固定选轮', '配准选轮', '固定 E0 VAL', '配准 E0 VAL',
               '固定获选 VAL', '配准获选 VAL'], rows),
    ]
    for name, cases in report['datasets'].items():
        sections.append(f'<h2>{DATASETS[name]}</h2>')
        for endpoint, caption in ENDPOINTS.items():
            rows = []
            for seed, case in cases.items():
                for shift in map(str, shifts):
                    pair = case['comparisons'][endpoint][shift]
                    values = [accuracy(case['arms'][mode]['result']['test'][endpoint][shift]) for mode in MODES]
                    rows.append([seed, f'{shift} px', *values,
                                 f'{pair["local_minus_absolute"]["delta_pp"]:+.2f}',
                                 f'{pair["absolute_minus_natural"]["delta_pp"]:+.2f}',
                                 f'{pair["local_minus_natural"]["delta_pp"]:+.2f}',
                                 f'{pair["difference_in_differences_pp"]:+.2f}'])
            sections.extend([
                f'<h3>{caption}的 TEST</h3>',
                table(['种子', '每轴内移', '固定掩膜', '配准掩膜', '配准增益（百分点）',
                       '固定偏离自然（百分点）', '配准偏离自然（百分点）', '配准多保留（百分点）'], rows),
            ])
        sections.extend(['<p>0 像素表示原来的逐图落点。配准多保留＝配准组相对各自自然落点的变化，'
                         '减去固定掩膜组相对各自自然落点的变化。正数表示配准组的准确率净变化相对更有利。</p>',
                         f'<img src="{name}_curves.svg" alt="{DATASETS[name]} 的训练损失及自然落点验证准确率。'
                         '圆点标出各自获选轮次。">'])
        render_curves(name, cases, out / f'{name}_curves.svg')
    sections.append('<p><a href="results.json">逐轮记录、配对纠错数与校验清单</a> · '
                    '<a href="../position_token_probe_20261130/results.html">冻结光学特征后的电子位置读出实验</a>'
                    '</p></main></html>')
    return '\n'.join(sections) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=TASK / 'runs' / 'simulation' / PROFILE.stem)
    parser.add_argument('--out', type=Path, default=TASK / 'reports' / PROFILE.stem)
    args = parser.parse_args()
    result = analyze(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'svg.hashsalt': PROFILE.stem, 'svg.fonttype': 'none'})
    (args.out / 'results.html').write_bytes(page(result, args.out).encode())
    write_json(args.out / 'results.json', result)


if __name__ == '__main__':
    main()
