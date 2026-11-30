"""Audit half-step mask routing and render the seed-matched comparison."""

import argparse
import hashlib
from math import ceil
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from .report_corner_offset import STYLE, read_json, require, save_fig, sha, table, write_json
from .report_position_alignment import paired, valid_accuracy, verify_files


TASK = Path(__file__).resolve().parent
PROFILE = TASK / 'configs' / 'halfstep_112_20261130.json'
MODE_NAMES = {'fixed': '固定四角', 'half_step': '半窗步长'}
NPZ_FIELDS = ('ids', 'labels', 'positions', 'power', 'router_capture', 'scores', 'predictions')
BASE_SPLITS = ('train', 'val', 'test', 'last_test')
RECORDS = {'config.json', 'metadata.json', 'history.json', 'selection_lock.json', 'result.json',
           'best_checkpoint.pt', 'last_checkpoint.pt'}
LOCK_FIELDS = ('mode', 'seed', 'selected_epoch', 'source_commit', 'best_checkpoint_sha256', 'last_checkpoint_sha256',
               'target_epoch', 'TEST_selection_calls')


def geometry(profile):
    side, stride, active, canvas = [profile[k] for k in
                                    ('expert_size', 'stride', 'active_size', 'canvas_size')]
    require(side == 2 * stride and active == side + 3 * stride and canvas >= active,
            'Expected four half-window anchors per axis')
    return side, stride, active - side


def replay_training(history, count, batch, seed, epochs):
    steps = ceil(count / batch)
    require([r['epoch'] for r in history] == list(range(1, epochs + 1)), 'Incomplete epoch history')
    rng = np.random.default_rng(seed)
    for row in history:
        order = rng.permutation(count).astype(np.int64)
        expect = hashlib.sha256(order.tobytes()).hexdigest()
        require(row['minibatch_order_sha256'] == expect and row['train_steps'] == steps
                and np.isfinite(row['train_loss']) and row['train_loss'] >= 0,
                f'E{row["epoch"]}: train order, loss, or budget differs')
    return epochs * steps


def check_placement(positions, n, profile, require_corners):
    side, stride, extent = geometry(profile)
    require(positions.shape == (n, 2, 2) and np.isfinite(positions).all()
            and (positions >= 0).all() and (positions <= extent).all()
            and (positions % stride == 0).all(), 'Invalid half-window grid placement')
    if require_corners:
        require(((positions == 0) | (positions == extent)).all(), 'Expected four-corner placement')
    require((np.abs(positions[:, 0] - positions[:, 1]).max(1) >= side).all(),
            'The two expert windows overlap')


def read_predictions(path, metric, count, classes, profile, *, require_corners=False, source=False):
    with np.load(path, allow_pickle=False) as archive:
        columns = NPZ_FIELDS + (('swap_source_indices',) if source else ())
        arrays = {name: archive[name] for name in columns}
    labels, ids, predictions = (arrays[k] for k in ('labels', 'ids', 'predictions'))
    require(labels.shape == ids.shape == predictions.shape == (count,) and np.unique(ids).size == count
            and np.issubdtype(labels.dtype, np.integer) and ((labels >= 0) & (labels < classes)).all(),
            f'{path.name}: malformed sample identity or labels')
    check_placement(arrays['positions'], count, profile, require_corners)
    power, capture = (arrays[k] for k in ('power', 'router_capture'))
    require(power.shape == (count, 2) and np.isfinite(power).all() and (power > 0).all()
            and np.allclose(power.sum(1), 1., atol=1e-5)
            and capture.shape == (count,) and np.isfinite(capture).all() and (capture >= 0).all(),
            f'{path.name}: malformed router power')
    scores = arrays['scores']
    require(scores.shape == (count, classes) and np.isfinite(scores).all() and (scores >= 0).all()
            and np.allclose(scores.sum(1), 1., atol=1e-5) and np.array_equal(scores.argmax(1), predictions),
            f'{path.name}: malformed predictions')
    correct = predictions == labels
    require(valid_accuracy(metric, count) and metric['correct'] == int(correct.sum()),
            f'{path.name}: accuracy differs from sample predictions')
    if 'confusion_matrix' in metric:
        confusion = np.bincount(labels * classes + predictions, minlength=classes**2)
        require(np.array_equal(confusion.reshape(classes, classes), metric['confusion_matrix']),
                f'{path.name}: confusion matrix differs')
    return dict(arrays, correct=correct)


def nearest_corners(positions, extent):
    return np.where(positions > extent / 2, extent, 0)


def ordered_corner_groups(positions, extent):
    high = (positions > extent / 2).astype(np.int64)
    corner = 2 * high[..., 0] + high[..., 1]
    return 4 * corner[:, 0] + corner[:, 1]


def swap_plan(positions, extent, seed):
    """Independently reconstruct the within-ordered-corner-pair donor permutation."""
    groups = ordered_corner_groups(positions, extent)
    order = np.arange(len(groups), dtype=np.int64)
    eligible = np.zeros(len(groups), dtype=bool)
    rng = np.random.default_rng(seed)
    for group in np.unique(groups):
        members = rng.permutation(np.flatnonzero(groups == group))
        order[members] = np.roll(members, 1)
        eligible[members] = len(members) > 1
    return order, eligible


def same_rows(a, b, *fields):
    require(all(np.array_equal(a[k], b[k]) for k in fields), 'Sample identity or matched optical powers differ')


def verify_interventions(natural, snap, swap, profile):
    _, stride, extent = geometry(profile)
    donor, eligible = swap_plan(natural['positions'], extent, profile['seed'] + stride)
    for rebuilt in (snap, swap):
        same_rows(natural, rebuilt, 'ids', 'labels', 'power', 'router_capture')
    require(np.array_equal(snap['positions'], nearest_corners(natural['positions'], extent)),
            'Snap did not retain the nearest ordered corner pair')
    require(np.array_equal(swap['swap_source_indices'], donor)
            and np.array_equal(swap['positions'], natural['positions'][donor]),
            'Swap does not replay the matched donor permutation')
    return {
        'eligible_images': int(eligible.sum()),
        'snap_changed_images': int(np.any(natural['positions'] != snap['positions'], axis=(1, 2)).sum()),
        'swap_changed_images': int(np.any(natural['positions'] != swap['positions'], axis=(1, 2)).sum()),
        'swap_changed_unordered_pairs': int(np.any(
            sorted_pairs(natural['positions'], stride) != sorted_pairs(swap['positions'], stride), axis=1
        ).sum()),
    }


def window_indices(positions, stride):
    addresses = (positions // stride).astype(np.int64)
    return 4 * addresses[..., 0] + addresses[..., 1]


def sorted_pairs(positions, stride):
    return np.sort(window_indices(positions, stride), axis=1)


def window_usage(archive, profile):
    _, stride, extent = geometry(profile)
    pos, power = archive['positions'], archive['power']
    ids = window_indices(pos, stride)
    counts = np.bincount(ids.ravel(), minlength=16)
    power_sums = np.bincount(ids.ravel(), weights=power.ravel(), minlength=16)
    pairs, frequency = np.unique(sorted_pairs(pos, stride), axis=0, return_counts=True)
    occurrences = np.zeros((16, 8), dtype=np.int64)
    np.add.at(occurrences, (ids.ravel(), np.repeat(archive['labels'], 2)), 1)
    tile_usage = np.zeros((5, 5), dtype=np.int64)
    for window, hits in enumerate(counts):
        row, col = divmod(window, 4)
        tile_usage[row:row + 2, col:col + 2] += hits
    return dict(
        distinct_windows=int(np.count_nonzero(counts)),
        used_window_ids=np.flatnonzero(counts).tolist(),
        noncorner_images=int(np.any(pos != nearest_corners(pos, extent), axis=(1, 2)).sum()),
        distinct_pairs=len(pairs),
        images_using_most_common_pair=int(frequency.max()),
        mean_distance_to_corner_px=float(np.linalg.norm(pos - nearest_corners(pos, extent), axis=2).mean()),
        first_mask_geometric_area_covered_fraction=float(np.count_nonzero(tile_usage) / tile_usage.size),
        first_mask_tile_exposures=tile_usage.tolist(),
        by_window=[dict(index=i, row=i // 4 * stride, col=i % 4 * stride, images=int(counts[i]),
                        image_frequency=float(counts[i] / len(pos)), input_power_fraction=float(power_sums[i] / len(pos)),
                        class_image_counts=occurrences[i].tolist()) for i in range(16)],
        unordered_pairs=[dict(indices=[int(i) for i in pair], images=int(n))
                         for pair, n in zip(pairs, frequency)],
    )


def config_digests(path):
    raw = path.read_bytes()
    return {hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()}


def inspect_run(folder, mode, profile, profile_path):
    names = {s: f'predictions_{s}.npz' for s in ('train', 'val', 'test')}
    names['last_test'] = 'predictions_last_test.npz'
    if mode == 'half_step':
        names.update(snap='predictions_snap_test.npz', swap='predictions_swap_test.npz')
    manifest = read_json(folder / 'manifest.json')
    verify_files(folder, manifest, RECORDS | set(names.values()))
    cfg, metadata, history, lock, result, status = [read_json(folder / f'{name}.json') for name in
                                                    ('config', 'metadata', 'history', 'selection_lock', 'result', 'status')]
    n = cfg['expected_counts']
    seed, epochs = profile['seed'], profile['epochs']
    require(metadata['mode'] == cfg['mode'] == lock['mode'] == mode
            and metadata['config'] == cfg and cfg['seed'] == lock['seed'] == seed
            and cfg['epochs'] == epochs and cfg['num_classes'] == 8
            and metadata['gpu_uuid'] == profile['gpu_uuid']
            and status['state'] == 'complete' and status['epoch'] == epochs,
            f'{mode}: wrong matched data, budget or device')
    require(cfg['protocol_sha256'] in config_digests(profile_path), f'{mode}: wrong predeclared experiment profile')
    base_path = profile_path.parent / profile['dataset_config']
    base = read_json(base_path)
    require(cfg['data_config_sha256'] in config_digests(base_path)
            and cfg['dataset'] == metadata['dataset'] == base['dataset']
            and n == metadata['data']['counts'] == base['expected_counts'],
            f'{mode}: original data config differs')
    data = metadata['data']
    for conf, identity in (('manifest_sha256', 'manifest_sha256'), ('index_sha256', 'index_sha256'),
                           ('source_archive_sha256', 'archive_sha256'), ('raw_cache_sha256', 'raw_cache_sha256')):
        require(cfg[conf] == base[conf] == data[identity], f'{mode}: original data hash differs: {conf}')
    require(re.fullmatch('[a-f0-9]{40}', metadata['source_commit'])
            and metadata['source_commit'] == lock['source_commit']
            and lock['best_checkpoint_sha256'] == manifest['best_checkpoint.pt']
            and lock['last_checkpoint_sha256'] == manifest['last_checkpoint.pt']
            and lock['target_epoch'] == epochs and lock['TEST_selection_calls'] == 0
            and all(result[k] == lock[k] for k in LOCK_FIELDS), f'{mode}: invalid checkpoint or VAL lock')
    steps = replay_training(history, n['train'], cfg['batch'], seed, epochs)
    require(all(valid_accuracy(row['validation'], n['val']) for row in history), f'{mode}: invalid VAL curve')
    best = max(history, key=lambda r: (r['validation']['correct'], -r['validation']['cross_entropy']))
    require(best['epoch'] == lock['selected_epoch'] and result['optimizer_steps'] == steps
            and result['val']['correct'] == best['validation']['correct']
            and abs(result['val']['cross_entropy'] - best['validation']['cross_entropy']) <= 1e-6,
            f'{mode}: incorrect winner or budget')
    arrays = {
        split: read_predictions(folder / file, result['interventions'][split] if split in ('snap', 'swap') else result[split],
                                n['test' if split in ('last_test', 'snap', 'swap') else split],
                                cfg['num_classes'], profile, require_corners=mode == 'fixed' or split == 'snap',
                                source=split == 'swap') for split, file in names.items()
    }
    same_rows(arrays['test'], arrays['last_test'], 'ids', 'labels')
    usage = {s: window_usage(a, profile) for s, a in arrays.items() if s in BASE_SPLITS}
    record = dict(metadata=metadata, result=result, history=history, artifacts=manifest, mask_windows=usage)
    return record, arrays


def analyze(runs, profile_path=PROFILE):
    profile = read_json(profile_path)
    geometry(profile)
    require(set(profile['modes']) == set(MODE_NAMES), 'Require both matched routing conditions')
    arms, rows = {}, {}
    for mode in MODE_NAMES:
        arms[mode], rows[mode] = inspect_run(runs / mode, mode, profile, profile_path)
    left, right = (arms[m]['metadata'] for m in MODE_NAMES)
    for key in ('data', 'gpu_uuid', 'initial_state_sha256', 'parameter_count', 'source_commit', 'source_sha256'):
        require(left[key] == right[key], f'Unmatched model metadata: {key}')
    for k, v in profile['training'].items():
        if k in left['config'] or k in right['config']:
            require(left['config'][k] == right['config'][k] == v, f'Unmatched training hyperparameter: {k}')
    shape = profile['active_size']
    expected = 2 * shape**2 + profile['expert_size']**2 + 784 * left['config']['num_classes']
    require(left['parameter_count'] == expected, 'Unexpected optical or electronic capacity')
    require(left['config']['expected_counts'] == right['config']['expected_counts']
            and left['config']['batch'] == right['config']['batch'], 'Unmatched training budget')
    for s in BASE_SPLITS:
        same_rows(rows['fixed'][s], rows['half_step'][s], 'ids', 'labels')
    half = rows['half_step']
    interventions = verify_interventions(half['test'], half['snap'], half['swap'], profile)
    effects = {'half_step_minus_fixed': paired(rows['fixed']['test']['correct'], half['test']['correct']),
               'half_step_minus_fixed_last': paired(rows['fixed']['last_test']['correct'], half['last_test']['correct']),
               'natural_minus_snap': paired(half['snap']['correct'], half['test']['correct']),
               'natural_minus_swap': paired(half['swap']['correct'], half['test']['correct'])}
    return dict(profile=profile, profile_sha256=left['config']['protocol_sha256'], source_commit=left['source_commit'],
                matched_runs=arms, paired_effects=effects, interventions=interventions)


def curves(report, output):
    fig, (loss, val) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout='constrained')
    for mode, color, name in (('fixed', '#315e8e', 'Four corners'), ('half_step', '#aa5020', 'Half-step grid')):
        record = report['matched_runs'][mode]
        history = record['history']
        epochs = [r['epoch'] for r in history]
        accuracy = [r['validation']['accuracy'] * 100 for r in history]
        loss.plot(epochs, [r['train_loss'] for r in history], color=color, label=name)
        val.plot(epochs, accuracy, color=color)
        at = record['result']['selected_epoch']
        val.scatter(at, accuracy[at - 1], color=color, s=25, zorder=3)
    loss.legend()
    loss.set_ylabel('TRAIN online loss')
    val.set_ylabel('Natural VAL accuracy (%)')
    val.set_xlabel('Epoch')
    for axis in (loss, val):
        axis.grid(axis='y', alpha=.25)
    save_fig(fig, output)


def coverage(report, output):
    stride = report['profile']['stride']
    both = report['matched_runs']
    mats = [np.asarray(both[mode]['mask_windows']['test']['first_mask_tile_exposures']) /
            both[mode]['result']['test']['n'] for mode in MODE_NAMES]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.7), layout='constrained')
    vmax = max(float(m.max()) for m in mats)
    for axis, matrix, label in zip(axes, mats, ('Four corners', 'Half-step grid')):
        image = axis.imshow(matrix, cmap='Blues', vmin=0, vmax=vmax)
        axis.set_title(label)
        axis.set_xticks(range(5), [i * stride for i in range(5)])
        axis.set_yticks(range(5), [i * stride for i in range(5)])
        axis.set_xlabel('Tile left edge (px)')
        axis.set_ylabel('Tile top edge (px)')
        for row in range(5):
            for col in range(5):
                v = matrix[row, col]
                axis.text(col, row, f'{v:.0%}', ha='center', va='center',
                          color='white' if v > .58 * vmax else '#1f2f39')
    fig.colorbar(image, ax=axes, label='Fraction of TEST images')
    save_fig(fig, output)


def accuracy(metric):
    return f'{metric["accuracy"]:.2%} ({metric["correct"]:,}/{metric["n"]:,})'


def page(report):
    profile, arms = report['profile'], report['matched_runs']
    side, stride, _ = geometry(profile)
    ep = profile['epochs']
    rows = [
        [MODE_NAMES[mode], r['result']['selected_epoch'], r['result']['optimizer_steps'],
         *[accuracy(r['result'][k]) for k in BASE_SPLITS]]
        for mode, r in arms.items()
    ]
    outcomes = report['paired_effects']
    half = arms['half_step']['result']
    counts = report['interventions']
    rival = [
        ['半窗步长相对固定四角，获选权重', accuracy(arms['fixed']['result']['test']),
         accuracy(half['test']), outcomes['half_step_minus_fixed']],
        [f'半窗步长相对固定四角，第 {ep} 轮', accuracy(arms['fixed']['result']['last_test']),
         accuracy(half['last_test']), outcomes['half_step_minus_fixed_last']],
        ['自然路由相对吸附四角', accuracy(half['interventions']['snap']),
         accuracy(half['test']), outcomes['natural_minus_snap']],
        ['自然路由相对同角对交换落点', accuracy(half['interventions']['swap']),
         accuracy(half['test']), outcomes['natural_minus_swap']],
    ]
    pairs = [[
        label, a, b, gain['corrected'], gain['new_errors'], f'{gain["delta_pp"]:+.2f}'
    ] for label, a, b, gain in rival]
    window_rows = [[MODE_NAMES[m], u['distinct_windows'], u['noncorner_images'], u['distinct_pairs'],
                    u['images_using_most_common_pair'], f'{u["first_mask_geometric_area_covered_fraction"]:.0%}']
                   for m, r in arms.items() for u in (r['mask_windows']['test'],)]
    frequencies = [
        [f'{x["index"] + 1:02d}', x['row'], x['col'], x['images'],
         f'{x["image_frequency"]:.2%}', f'{x["input_power_fraction"]:.2%}']
        for x in arms['half_step']['mask_windows']['test']['by_window']
    ]
    return '\n'.join([
        '<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
        f'<title>半窗步长的空间路由</title><style>{STYLE}</style><main>',
        '<h1>半窗步长的空间路由</h1>',
        f'<p>Kather2016 种子 {profile["seed"]}。两组使用相同的 {profile["active_size"]}² 掩膜、'
        f'{side}² 输入窗口、初始权重和 TRAIN 更新预算，共 {ep} 轮。固定组有四个候选，半窗组有以 '
        f'{stride} px 为步长的 16 个候选，每张图选两个互不重叠的位置。VAL 依次按正确数、交叉熵和较早轮次选权重。</p>',
        table(['组别', '获选轮', '更新数', '获选 TRAIN', '获选 VAL', '获选 TEST', f'第 {ep} 轮 TEST'], rows),
        '<img src="training_curves.svg" alt="两组在线训练损失和验证准确率，圆点表示获选轮次">',
        '<h2>冻结掩膜后改变落点</h2>',
        '<p>吸附将两个位置分别移到各自最近的角。交换在同一有序角对内重排落点，'
        '图像、门功率和捕获功率由接收样本保留。</p>',
        (f'<p>吸附实际改变 {counts["snap_changed_images"]} 张图的落点。交换在 '
         f'{counts["eligible_images"]} 张可配对的图上进行，{counts["swap_changed_images"]} 张的有序落点实际发生变化。</p>'),
        table(['比较', '甲组', '乙组', '乙纠错', '乙新增错误', '乙减甲（百分点）'], pairs),
        '<h2>哪些掩膜区域收到输入</h2>',
        table(['组别', '用过的窗口', '至少用一个非角点的图数', '用过的无序窗对', '最常见窗对图数', '覆盖几何面积'],
              window_rows),
        '<p>图中每格为 112² 掩膜子区。数值表示其几何范围被输入窗口覆盖的 TEST 图像比例。</p>',
        '<img src="mask_coverage.svg" alt="实际输入窗口在两组首层掩膜上的测试覆盖频率">',
        table(['半窗编号', '上边缘 y (px)', '左边缘 x (px)', '图数', '图像选择率', '分配的输入功率份额'], frequencies),
        '<p>窗口之间共享部分掩膜像素。采样率和冻结后的落点干预衡量位置使用与依赖，'
        '独立的专家语义和跨种子复现仍需单独验证。原测试集曾用于历史开发。</p>',
        '<p><a href="results.json">逐轮数值、路由统计和文件校验</a></p></main></html>',
    ]) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, default=PROFILE)
    parser.add_argument('--runs', type=Path, default=TASK / 'runs' / 'simulation' / PROFILE.stem)
    parser.add_argument('--out', type=Path, default=TASK / 'reports' / PROFILE.stem)
    args = parser.parse_args()
    report = analyze(args.runs, args.profile)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'svg.hashsalt': args.profile.stem, 'svg.fonttype': 'none'})
    curves(report, args.out / 'training_curves.svg')
    coverage(report, args.out / 'mask_coverage.svg')
    (args.out / 'results.html').write_text(page(report), encoding='utf8')
    write_json(args.out / 'results.json', report)


if __name__ == '__main__':
    main()
