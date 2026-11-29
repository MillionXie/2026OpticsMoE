"""Audit matched four-corner/offset runs and compare actual vs zero shifts on each image."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .compare import DATASETS, SPLITS, read_json, require
from .stability import assess_run


TASK = Path(__file__).resolve().parent
PROFILE = TASK / 'configs/corner_offset_matched_20261129.json'
PRIOR = TASK / 'runs/simulation/longrun_matched_20261128'
SEEDS = (37, 53)
MODES = ('fixed', 'offset')
CORNERS = np.array([[0, 0], [0, 254], [254, 0], [254, 254]])
OUTCOMES = {'corrected': '纠错', 'harmed': '新增错误', 'both_correct': '两次均正确', 'both_wrong': '两次均错误'}
PRIMARY_PX = 1.0


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def verify_predictions(z, mode, n):
    y, pred, off = (z[k] for k in ('labels', 'predictions', 'zero_predictions'))
    require(
        y.shape == pred.shape == off.shape == z['ids'].shape == (n,)
        and np.unique(z['ids']).size == n
        and np.issubdtype(y.dtype, np.integer)
        and ((y >= 0) & (y < 8)).all(),
        'Invalid labels or IDs',
    )
    for name, predictions in [('scores', pred), ('zero_scores', off)]:
        s = z[name]
        require(
            s.shape == (n, 8)
            and np.isfinite(s).all()
            and (s >= 0).all()
            and np.allclose(s.sum(1), 1.0, rtol=0, atol=3e-6)
            and np.array_equal(s.argmax(1), predictions),
            f'Invalid probabilities in {name}',
        )
    rank = z['slots']
    require(
        rank.shape == (n, 2)
        and np.issubdtype(rank.dtype, np.integer)
        and ((rank >= 0) & (rank < 4)).all()
        and (rank[:, 0] != rank[:, 1]).all(),
        'Need two distinct original corner slots',
    )
    anchors, positions, offsets = (z[k] for k in ('corners', 'positions', 'offsets'))
    require(
        np.array_equal(anchors, CORNERS[rank]) and np.array_equal(z['zero_positions'], anchors),
        'Switched-off model did not return its selected ordered corners',
    )
    actual = positions.astype(np.float64) - anchors
    require(
        actual.shape == offsets.shape == (n, 2, 2)
        and np.isfinite(positions).all()
        and np.all((positions >= 0) & (positions <= 254))
        and np.allclose(offsets, actual, atol=2e-5, rtol=0)
        and (np.abs(actual) <= 32.00002).all(),
        'Invalid displacement on expert face',
    )
    power, capture = z['power'], z['router_capture']
    require(
        power.shape == (n, 2)
        and capture.shape == (n,)
        and np.isfinite(power).all()
        and np.isfinite(capture).all()
        and (power >= 0).all()
        and (capture >= 0).all()
        and np.allclose(power.sum(1), 1.0, atol=3e-6, rtol=0)
        and np.array_equal(power, z['zero_power'])
        and np.array_equal(capture, z['zero_router_capture']),
        'Intervention changed gate power or capture',
    )
    distance = np.linalg.norm(actual, axis=2)
    stationary = distance.max(1) == 0
    require(
        np.array_equal(pred[stationary], off[stationary]),
        'Classification changed at exactly zero displacement',
    )
    if mode == 'fixed':
        require(stationary.all() and np.array_equal(z['scores'], z['zero_scores']), 'Fixed control changed')
    return distance


def outcomes(labels, before, after):
    a, b = before == labels, after == labels
    return np.where(a, np.where(b, 'both_correct', 'harmed'), np.where(b, 'corrected', 'both_wrong'))


def paired_effect(outcome, mask=None):
    selected = outcome if mask is None else outcome[mask]
    counts = {k: int(np.count_nonzero(selected == k)) for k in OUTCOMES}
    total = len(selected)
    net = counts['corrected'] - counts['harmed']
    return dict(
        n=total,
        **counts,
        net_correct=net,
        delta_pp=100 * net / total if total else None,
        correct_before=counts['both_correct'] + counts['harmed'],
        correct_after=counts['both_correct'] + counts['corrected'],
    )


def summarize_shift(z, fixed, classes, seed):
    dist = verify_predictions(z, 'offset', len(z['ids']))
    require(
        np.array_equal(z['ids'], fixed['ids']) and np.array_equal(z['labels'], fixed['labels']),
        'Mismatched fixed comparison image IDs or labels',
    )
    largest = dist.max(1)
    moving = largest >= PRIMARY_PX
    y = z['labels']
    effect = outcomes(y, z['zero_predictions'], z['predictions'])
    against_fixed = outcomes(y, fixed['predictions'], z['predictions'])
    cutoffs = {
        'zero': largest == 0,
        'positive': largest > 0,
        'ge1': moving,
        'ge8': largest >= 8,
        'ge16': largest >= 16,
    }
    bins = {
        '0': largest == 0,
        '(0,1)': (largest > 0) & (largest < 1),
        '[1,8)': moving & (largest < 8),
        '[8,16)': (largest >= 8) & (largest < 16),
        '[16,inf)': largest >= 16,
    }
    per_class = {}
    for label, cls in enumerate(classes):
        mask = y == label
        per_class[cls] = dict(
            original_label=label,
            all_images=paired_effect(effect, mask),
            moved_ge1=paired_effect(effect, mask & moving),
            compared_to_fixed=paired_effect(against_fixed, mask),
        )
    slots = []
    for i, (cy, cx) in enumerate(CORNERS):
        active = z['slots'] == i
        d = dist[active]
        dv = (z['positions'] - z['corners'])[active]
        axes = {
            axis: dict(
                mean=float(v.mean()),
                sd=float(v.std()),
                p10=float(np.quantile(v, 0.1)),
                p90=float(np.quantile(v, 0.9)),
            )
            if len(v)
            else None
            for axis, v in zip(('dy_px', 'dx_px'), dv.astype(np.float64).T)
        }
        slots.append(
            dict(
                slot=i + 1,
                anchor_yx=[int(cy), int(cx)],
                selected=len(d),
                inclusion_percent=100 * len(d) / len(y),
                moved_ge1=int(np.sum(d >= 1)),
                mean_distance_px=float(d.mean()) if len(d) else None,
                mean_power_per_image=float(np.where(active, z['power'], 0).sum() / len(y)),
                **axes,
            )
        )
    examples = []
    for key in OUTCOMES:
        eligible = np.flatnonzero((effect == key) & moving)
        if len(eligible):
            idx = min(eligible, key=lambda i: hashlib.sha256(str(z['ids'][i]).encode()).digest())
            examples.append(
                dict(seed=seed, id=str(z['ids'][idx]), label=int(y[idx]), split_index=int(idx), outcome=key)
            )
    summary = dict(
        all_images=paired_effect(effect),
        primary_moved_ge1=paired_effect(effect, moving),
        compared_to_retrained_fixed=paired_effect(against_fixed),
        cumulative_displacement={k: paired_effect(effect, m) for k, m in cutoffs.items()},
        displacement_bins={k: paired_effect(effect, m) for k, m in bins.items()},
        fractions_of_images_ge1=float(moving.mean()),
        maximum_of_two_distances_px=dict(
            mean=float(largest.mean()),
            median=float(np.median(largest)),
            p90=float(np.quantile(largest, 0.9)),
            max=float(largest.max()),
        ),
        beams_moved_ge1=int(np.sum(dist >= 1)),
        beams_total=int(dist.size),
        slots=slots,
        classes=per_class,
    )
    return summary, examples, dist, effect


def check_run(directory, dataset, seed, mode, epoch, source, profile_path=PROFILE):
    manifest = read_json(directory / 'manifest.json')
    names = {
        'config.json',
        'metadata.json',
        'history.json',
        'best_checkpoint.pt',
        'last_checkpoint.pt',
        'selection_lock.json',
        'result.json',
        *(f'predictions_{s}.npz' for s in SPLITS),
    }
    require(
        names <= manifest.keys()
        and all(Path(k).name == k and sha(directory / k) == v for k, v in manifest.items()),
        f'{directory.name}: completed artifact checksum mismatch',
    )
    cfg, meta, lock, result, hist = (
        read_json(directory / k)
        for k in ('config.json', 'metadata.json', 'selection_lock.json', 'result.json', 'history.json')
    )
    status = read_json(directory / 'status.json')
    base_file = TASK / 'configs' / ('kather2016.json' if dataset == 'kather' else 'bloodmnist128.json')
    base = read_json(base_file)
    profile = read_json(profile_path)
    identity = meta['data']
    require(
        status['state'] == 'complete'
        and meta['source_commit'] == lock['source_commit'] == source
        and len(source) == 40
        and cfg['seed'] == lock['seed'] == seed
        and meta['mode'] == lock['mode'] == mode
        and lock['best_checkpoint_sha256'] == manifest['best_checkpoint.pt']
        and lock['TEST_selection_calls'] == 0
        and lock['target_epoch'] == result['diagnostic_TEST_calls'] == epoch
        and len(hist) == epoch
        and meta['config'] == cfg
        and not meta['admission']
        and mode in profile['modes']
        and meta['parameter_count'] == (513416 if mode == 'fixed' else 513432)
        and meta['gpu_uuid'] == cfg['assigned_gpu_uuid'] == profile['gpu_uuids'][str(seed)]
        and all(result.get(k) == v for k, v in lock.items())
        and meta['config_file_sha256'] == manifest['config.json'],
        f'{directory.name}: selection identity or budget mismatch',
    )
    for path, field in [(base_file, 'data_config_sha256'), (profile_path, 'protocol_sha256')]:
        raw = path.read_bytes()
        require(
            cfg[field]
            in {hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()},
            f'{directory.name}: {field} differs from published profile',
        )
    for k in (
        'dataset',
        'expected_counts',
        'batch',
        'phase_lr',
        'head_lr',
        'label_smoothing',
        'manifest_sha256',
        'index_sha256',
        'raw_cache_sha256',
        'source_archive_sha256',
    ):
        require(cfg[k] == base[k], f'{directory.name}: base protocol mismatch {k}')
    require(
        identity['counts'] == base['expected_counts']
        and identity['classes']
        and len(identity['classes']) == 8
        and identity['manifest_sha256'] == base['manifest_sha256']
        and identity['index_sha256'] == base['index_sha256']
        and identity['archive_sha256'] == base['source_archive_sha256']
        and meta['source_sha256']
        and identity['raw_cache_sha256'] == base['raw_cache_sha256']
        and identity['raw_pixel_and_label_alignment_checked']
        and meta['gpu_uuid'] in base['authorized_gpu_uuids'],
        f'{directory.name}: dataset or environment differs',
    )
    require(
        cfg['offset_lr'] == profile['offset_lr']
        and cfg['offset_limit_px'] == profile['max_offset_px']
        and meta['optimizer']['offset_lr'] == (None if mode == 'fixed' else cfg['offset_lr']),
        f'{directory.name}: position calibration optimizer differs from the published protocol',
    )
    ntrain = identity['counts']['train']
    rng = np.random.default_rng(seed)
    epochs = []
    for e, row in enumerate(hist, 1):
        order = rng.permutation(ntrain).astype(np.int64)
        require(
            row['epoch'] == e
            and row['train_steps'] == (ntrain + cfg['batch'] - 1) // cfg['batch']
            and row['minibatch_order_sha256'] == hashlib.sha256(order.tobytes()).hexdigest(),
            f'{directory.name}/E{e}: optimizer steps/order differ',
        )
        metrics = {}
        for s in SPLITS:
            m = row['validation' if s == 'val' else s]
            n = identity['counts'][s]
            require(
                m['n'] == n
                and 0 <= m['correct'] <= n
                and abs(m['accuracy'] - m['correct'] / n) < 1e-5
                and np.isfinite(m['cross_entropy'])
                and m['cross_entropy'] >= 0,
                f'{directory.name}/{s} invalid history',
            )
            metrics[s] = dict(
                correct=m['correct'],
                accuracy_percent=100 * m['correct'] / n,
                cross_entropy=m['cross_entropy'],
            )
        epochs.append(metrics)
    best = max(range(epoch), key=lambda i: (epochs[i]['val']['correct'], -epochs[i]['val']['cross_entropy']))
    require(
        lock['selected_epoch'] == result['selected_epoch'] == best + 1, 'VAL checkpoint selection differs'
    )
    return (
        dict(
            directory=directory.name,
            seed=seed,
            mode=mode,
            selected_epoch=best + 1,
            epoch=epoch,
            source_commit=source,
            source_sha256=meta['source_sha256'],
            shared_initial_sha=meta['initial_common_state_sha256'],
            gpu_uuid=meta['gpu_uuid'],
            parameter_count=meta['parameter_count'],
            artifact_sha256=manifest,
            data=identity,
            epochs=epochs,
            locked=epochs[best],
            final=epochs[-1],
            optimizer_steps=sum(row['train_steps'] for row in hist),
            plateau=assess_run(hist, dict(read_json(PROFILE), max_epochs=epoch)),
        ),
        result,
    )


def audit_split(directory, run, result, split, reference):
    with np.load(directory / f'predictions_{split}.npz', allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    n = run['data']['counts'][split]
    verify_predictions(z, run['mode'], n)
    require(
        np.array_equal(z['ids'], reference[0]) and np.array_equal(z['labels'], reference[1]),
        f'{directory.name}/{split}: original sample ID or label changed',
    )
    for field, saved in [('predictions', result[split]), ('zero_predictions', result['force_zero'][split])]:
        require(
            saved['n'] == n and saved['correct'] == int(np.count_nonzero(z[field] == z['labels'])),
            f'{directory.name}/{split}: recorded correct count differs for {field}',
        )
    require(
        run['locked'][split]['correct'] == result[split]['correct'],
        f'{directory.name}/{split}: selected checkpoint differs from recorded history',
    )
    return z


def references(dataset):
    path = PRIOR / f'{dataset}_s37_fixed'
    manifest = read_json(path / 'manifest.json')
    anchors = {}
    for s in SPLITS:
        file = path / f'predictions_{s}.npz'
        require(sha(file) == manifest[file.name], f'{dataset}: reference SHA differs')
        with np.load(file, allow_pickle=False) as data:
            anchors[s] = (data['ids'], data['labels'])
    return anchors


FIELDS = (
    'dataset',
    'seed',
    'split',
    'split_index',
    'id',
    'label',
    'class_name',
    'fixed_prediction',
    'zero_prediction',
    'offset_prediction',
    'outcome',
    'beam1_slot',
    'beam1_power',
    'beam1_corner_y',
    'beam1_corner_x',
    'beam1_y',
    'beam1_x',
    'beam1_dy',
    'beam1_dx',
    'beam1_distance_px',
    'beam2_slot',
    'beam2_power',
    'beam2_corner_y',
    'beam2_corner_x',
    'beam2_y',
    'beam2_x',
    'beam2_dy',
    'beam2_dx',
    'beam2_distance_px',
    'max_distance_px',
    'moved_ge1',
    'true_class_probability_zero',
    'true_class_probability_offset',
)


def image_rows(dataset, seed, split, z, fixed, dist, effect, classes):
    for i, label in enumerate(z['labels']):
        y = int(label)
        r = dict(
            dataset=dataset,
            seed=seed,
            split=split,
            split_index=i,
            id=str(z['ids'][i]),
            label=y,
            class_name=classes[y],
            fixed_prediction=int(fixed['predictions'][i]),
            zero_prediction=int(z['zero_predictions'][i]),
            offset_prediction=int(z['predictions'][i]),
            outcome=str(effect[i]),
        )
        for j in range(2):
            a = z['corners'][i, j]
            p = z['positions'][i, j]
            keys = ('slot', 'power', 'corner_y', 'corner_x', 'y', 'x', 'dy', 'dx', 'distance_px')
            values = (
                int(z['slots'][i, j]) + 1,
                float(z['power'][i, j]),
                *map(int, a),
                *map(float, p),
                *map(float, p - a),
                float(dist[i, j]),
            )
            r.update({f'beam{j+1}_{k}': v for k, v in zip(keys, values)})
        maximum = float(max(dist[i]))
        yield dict(
            r,
            max_distance_px=maximum,
            moved_ge1=int(maximum >= PRIMARY_PX),
            true_class_probability_zero=float(z['zero_scores'][i, y]),
            true_class_probability_offset=float(z['scores'][i, y]),
        )


def save_fig(fig, file):
    fig.savefig(file, metadata={'Date': None})
    file.write_bytes(
        ('\n'.join(v.rstrip() for v in file.read_text(encoding='utf8').splitlines()) + '\n').encode()
    )
    plt.close(fig)


def curves(rows, dataset, path):
    plt.rcParams.update(
        {
            'svg.fonttype': 'none',
            'svg.hashsalt': 'T24-offset-curves',
            'font.family': 'DejaVu Sans',
            'font.size': 9,
            'axes.spines.top': False,
            'axes.spines.right': False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6), constrained_layout=True, sharex=True, sharey=True)
    palette = {'train': '#087d74', 'val': '#485888', 'test': '#ba5816'}
    for r in rows:
        ax = axes[SEEDS.index(r['seed']), MODES.index(r['mode'])]
        x = np.arange(1, r['epoch'] + 1)
        for s in SPLITS:
            ax.plot(
                x,
                [v[s]['accuracy_percent'] for v in r['epochs']],
                '--' if s == 'val' else '-',
                color=palette[s],
                label=s.upper(),
                linewidth=1.1,
            )
        ax.scatter(
            r['selected_epoch'],
            r['locked']['val']['accuracy_percent'],
            marker='*',
            s=65,
            color=palette['val'],
            zorder=5,
            label='VAL selection',
        )
        ax.set(
            title=f"{'Fixed corners' if r['mode']=='fixed' else 'Corners + offsets'} · seed {r['seed']}",
            ylim=(0, 101),
            ylabel='Accuracy (%)',
            xlabel='Epoch',
        )
        ax.grid(axis='y', alpha=0.18)
    axes[0, 0].legend(frameon=False, ncol=4, fontsize=8, loc='lower right')
    fig.suptitle(f'{DATASETS[dataset][0]} · end-of-epoch accuracy')
    save_fig(fig, path)


def image_examples(images, dataset, selected, test_records, classes, out):
    from PIL import Image

    file = images / f'{dataset}.npz'
    base = read_json(TASK / 'configs' / ('kather2016.json' if dataset == 'kather' else 'bloodmnist128.json'))
    with np.load(file, allow_pickle=False) as pack:
        require(
            str(pack['source_archive_sha256'].item()) == base['source_archive_sha256'],
            f'{dataset}: example image source archive differs',
        )
        ids = pack['ids'].astype(str)
        labels = pack['labels'].reshape(-1)
        pixels = pack['images'] if 'images' in pack.files else pack['thumbnails']
        require(
            len(set(ids)) == len(ids) == len(labels) == len(pixels)
            and pixels.dtype == np.uint8
            and pixels.ndim == 4
            and pixels.shape[-1] == 3,
            f'{dataset}: invalid example images',
        )
    index = {k: i for i, k in enumerate(ids)}
    pictures = {}
    for e in selected:
        iid = e['id']
        require(iid in index and labels[index[iid]] == e['label'], 'Example photo identity mismatch')
        pictures[iid] = pixels[index[iid]]
    by_pair = {(r['seed'], r['id']): r for r in test_records}
    outputs = []
    for seed in SEEDS:
        found = [v for v in selected if v['seed'] == seed]
        if not found:
            continue
        fig, axes = plt.subplots(
            2, len(found), squeeze=False, figsize=(2.8 * len(found), 5.15), constrained_layout=True
        )
        for col, e in enumerate(found):
            r = by_pair[seed, e['id']]
            ax = axes[0, col]
            image = Image.fromarray(pictures[e['id']]).copy()
            image.thumbnail((150, 150))
            ax.imshow(image)
            ax.axis('off')
            ax.set_title(f"{e['outcome'].replace('_',' ')}\n{e['id']}\n{classes[e['label']]}", fontsize=9)
            ax = axes[1, col]
            for j, color in [(1, '#c75613'), (2, '#14599d')]:
                start = (r[f'beam{j}_corner_x'], r[f'beam{j}_corner_y'])
                stop = (r[f'beam{j}_x'], r[f'beam{j}_y'])
                ax.scatter(*start, s=50, facecolors='none', edgecolors=color)
                ax.annotate(
                    '',
                    xy=stop,
                    xytext=start,
                    arrowprops=dict(arrowstyle='->', color=color, linewidth=1.35, shrinkA=0, shrinkB=0),
                )
                ax.scatter(*stop, s=14, color=color)
            ax.set(
                xlim=(-13, 267),
                ylim=(267, -13),
                aspect='equal',
                xticks=[0, 127, 254],
                yticks=[0, 127, 254],
                xlabel='x (px)',
                ylabel='y (px)' if col == 0 else '',
            )
            ax.set_title(
                f"zero {r['zero_prediction']} → on {r['offset_prediction']}  ·  true {r['label']}\n"
                f"max shift {r['max_distance_px']:.2f} px",
                fontsize=8,
            )
        fig.suptitle(f'{DATASETS[dataset][0]} · seed {seed} · placement on expert plane', fontsize=12)
        name = f'examples_{dataset}_s{seed}.svg'
        save_fig(fig, out / name)
        outputs.append(name)
    return {
        'file_sha256': sha(file),
        'source_archive_sha256': base['source_archive_sha256'],
        'figures': outputs,
    }


STYLE = """body{font:15px/1.55 system-ui,sans-serif;color:#1f2f39;max-width:1160px;margin:auto;padding:20px}
h1,h2,h3{line-height:1.3}h2{margin-top:2em}table{border-collapse:collapse;margin:12px 0;white-space:nowrap}
th,td{padding:5px 9px;text-align:right;border-bottom:1px solid #dae0e3}th{background:#f2f5f6}th:first-child,td:first-child{text-align:left}
.scroll{overflow-x:auto}a{color:#075b79}img{max-width:100%;height:auto}code{overflow-wrap:anywhere}
label{display:inline-block;margin:0 12px 8px 0}input,select,button{font:inherit;padding:4px 7px}button{margin-right:6px}"""


def table(columns, rows):
    def tr(cells, tag):
        return '<tr>' + ''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in cells) + '</tr>'

    return (
        '<div class="scroll"><table><thead>'
        + tr(columns, 'th')
        + '</thead><tbody>'
        + ''.join(tr(r, 'td') for r in rows)
        + '</tbody></table></div>'
    )


def explorer_page(dataset, rows, classes, page, csv_file):
    # Embed data in its own local document so file:// viewing does not need an HTTP fetch.
    visible = (
        'id',
        'class_name',
        'seed',
        'outcome',
        'max_distance_px',
        'beam1_slot',
        'beam1_distance_px',
        'beam2_slot',
        'beam2_distance_px',
        'fixed_prediction',
        'zero_prediction',
        'offset_prediction',
    )
    data = [[r[k] for k in visible] for r in rows]
    title = DATASETS[dataset][0] + ' · TEST 图像查询'
    escape = lambda v: json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace(
        '<', '\\u003c'
    )
    body = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title}</title><style>{STYLE}</style><main><h1>{title}</h1>
<p>每行是一个原图 ID 在某个种子下的结果。两个光斑在专家面上的较大欧氏位移达到 1 像素即计为移动。纠错与新增错误由同一权重关闭、开启偏移的结果确定。
<a href="{csv_file}">下载含完整坐标和门功率的 CSV</a></p>
<label>图像 ID <input id="query" type="search"></label><label>类别 <select id="cls"></select></label>
<label>种子 <select id="seed"><option value="">全部</option><option>37</option><option>53</option></select></label>
<label>偏移效果 <select id="outcome"></select></label><label>最小位移 (px) <input id="min" type="number" step="any" min="0" value="0"></label>
<p id="count"></p><button id="prev">上一页</button><button id="next">下一页</button>
<div class="scroll"><table><thead><tr>"""
    headings = [
        '原图 ID',
        '真实类别',
        '种子',
        '偏移效果',
        '较大位移 px',
        '光斑1角点',
        '光斑1位移 px',
        '光斑2角点',
        '光斑2位移 px',
        '独立四角预测',
        '同权重零偏移',
        '同权重开偏移',
    ]
    body += (
        ''.join('<th>' + s + '</th>' for s in headings)
        + '</tr></thead><tbody id="rows"></tbody></table></div></main>'
    )
    body += f'<script>const data={escape(data)},classNames={escape(classes)},outcomes={escape(OUTCOMES)};'
    body += """
const el=id=>document.getElementById(id), select=(id,entries)=>{el(id).add(new Option("全部",""));for(const [k,v] of entries)el(id).add(new Option(v,k));};
select("cls",classNames.map(x=>[x,x]));select("outcome",Object.entries(outcomes));let page=0;const pageSize=60;
function draw(){const found=data.filter(r=>r[0].toLowerCase().includes(el("query").value.trim().toLowerCase())&&
(!el("cls").value||r[1]===el("cls").value)&&(!el("seed").value||r[2]===Number(el("seed").value))&&
(!el("outcome").value||r[3]===el("outcome").value)&&r[4]>=Number(el("min").value||0));
const pages=Math.max(1,Math.ceil(found.length/pageSize));page=Math.max(0,Math.min(page,pages-1));
el("count").textContent=found.length+" 条匹配， 第 "+(page+1)+" / "+pages+" 页";el("prev").disabled=page===0;el("next").disabled=page+1>=pages;
const target=el("rows");target.replaceChildren();for(const r of found.slice(page*pageSize,(page+1)*pageSize)){const tr=target.insertRow();
for(const v of [r[0],r[1],r[2],outcomes[r[3]],r[4].toFixed(3),"E"+r[5],r[6].toFixed(3),"E"+r[7],r[8].toFixed(3),...r.slice(9).map(k=>classNames[k])])
tr.insertCell().textContent=String(v)}}
for(const id of ["query","cls","seed","outcome","min"])el(id).addEventListener("input",()=>{page=0;draw()});
el("prev").onclick=()=>{page--;draw()};el("next").onclick=()=>{page++;draw()};draw();</script></html>"""
    page.write_bytes(body.encode())


def dataset_report(dataset, runs, out, epoch, source, images):
    refs = references(dataset)
    all_runs = []
    effects = {}
    selected = []
    explorer = out / 'explorer'
    explorer.mkdir(exist_ok=True)
    test_rows = []
    dataset_source = None
    for seed in SEEDS:
        pair = {}
        for mode in MODES:
            directory = runs / f'{dataset}_s{seed}_{mode}'
            info, result = check_run(directory, dataset, seed, mode, epoch, source)
            if dataset_source is None:
                dataset_source = info['source_sha256']
            require(info['source_sha256'] == dataset_source, 'Training source identity differs among runs')
            all_runs.append(info)
            pair[mode] = (directory, info, result)
        fixed, offset = pair['fixed'][1], pair['offset'][1]
        require(
            fixed['shared_initial_sha'] == offset['shared_initial_sha']
            and fixed['gpu_uuid'] == offset['gpu_uuid']
            and fixed['data'] == offset['data']
            and fixed['optimizer_steps'] == offset['optimizer_steps'],
            f'{dataset} seed {seed}: independently trained controls are unpaired',
        )
        classes = offset['data']['classes']
        effects[seed] = {}
        for split in SPLITS:
            values = {m: audit_split(*pair[m], split, reference=refs[split]) for m in MODES}
            z, baseline = values['offset'], values['fixed']
            summary, examples, dist, outcome = summarize_shift(z, baseline, classes, seed)
            effects[seed][split] = summary
            rows = image_rows(dataset, seed, split, z, baseline, dist, outcome, classes)
            if split == 'test':
                selected.extend(examples)
                test_rows.extend(rows)
            else:
                csv_path = explorer / f'{dataset}_s{seed}_{split}.csv'
                with csv_path.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
    test_csv = explorer / f'{dataset}_test.csv'
    with test_csv.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(test_rows)
    explorer_page(dataset, test_rows, classes, explorer / f'{dataset}_test.html', test_csv.name)
    curves(all_runs, dataset, out / f'{dataset}_curves.svg')
    image_info = image_examples(images, dataset, selected, test_rows, classes, explorer) if images else None
    means = {}
    for mode in MODES:
        group = [r for r in all_runs if r['mode'] == mode]
        means[mode] = {
            stage: {s: float(np.mean([r[stage][s]['accuracy_percent'] for r in group])) for s in SPLITS}
            for stage in ('locked', 'final')
        }
    return (
        dict(
            runs=all_runs,
            classes=classes,
            paired_effects=effects,
            equal_seed_means_percent=means,
            example_image_source=image_info,
        ),
        selected,
    )


def percent(v):
    return '—' if v is None else f'{v:.2f}'


def results_page(report):
    parts = [
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f'<title>四角加连续偏移 · 配对实验</title><style>{STYLE}</style><main>'
        f'<h1>四角 Top‑2 加连续偏移</h1><p>Kather2016、BloodMNIST128；种子 37 和 53。八个模型在第 '
        f'<b>{report["common_validation_plateau_epoch"]}</b> 轮共同满足验证准确率平台判据。'
        '每个种子内两组使用同一物理 GPU、初始光学参数、样本顺序和更新轮数。'
        '偏移组新增 16 个位置校准参数。每次按最佳 VAL 正确数、最低 VAL 交叉熵和最早轮次选权重。</p>'
    ]
    for dataset, d in report['datasets'].items():
        parts.append(f'<h2>{DATASETS[dataset][0]}</h2><h3>独立训练的两种路由</h3>' '<p>各种子单独选模，然后等权计算准确率（%）。</p>')
        headings = ['路由', '获选 TRAIN', '获选 VAL', '获选 TEST', '末轮 TRAIN', '末轮 VAL', '末轮 TEST']
        parts.append(
            table(
                headings,
                [
                    [{'fixed': '固定四角', 'offset': '四角＋偏移'}[m]]
                    + [
                        percent(d['equal_seed_means_percent'][m][stage][s])
                        for stage in ('locked', 'final')
                        for s in SPLITS
                    ]
                    for m in MODES
                ],
            )
        )
        parts.append(
            '<details><summary>逐个种子的成绩</summary>'
            + table(
                ['路由', '种子', '获选轮次', 'TRAIN', 'VAL', 'TEST', '末轮 TEST'],
                [
                    [
                        r['mode'],
                        r['seed'],
                        r['selected_epoch'],
                        *[percent(r['locked'][s]['accuracy_percent']) for s in SPLITS],
                        percent(r['final']['test']['accuracy_percent']),
                    ]
                    for r in d['runs']
                ],
            )
            + '</details>'
        )
        parts.append(f'<img src="{dataset}_curves.svg" alt="两个种子固定四角与偏移组的逐轮准确率">')
        parts.append(
            '<h3>同一获选偏移模型的逐图干预</h3><p>逐图固定模型权重、输入图像、两个角点的身份和门功率。'
            '关闭偏移时两份输入回到原角点；开启时采用该图的预测位置。位移在 478×478 专家面上测量，'
            '以两束光中较大的欧氏位移为该图的位移。1 像素作为主要移动阈值。净多判对 = 纠错 − 新增错误。</p>'
        )
        paired = []
        for seed in SEEDS:
            z = d['paired_effects'][seed]['test']
            for scope, v in [('全部 TEST', z['all_images']), ('≥1 px', z['primary_moved_ge1'])]:
                paired.append(
                    [
                        seed,
                        scope,
                        v['n'],
                        percent(100 * v['correct_before'] / v['n'] if v['n'] else None),
                        percent(100 * v['correct_after'] / v['n'] if v['n'] else None),
                        v['corrected'],
                        v['harmed'],
                        f"{v['net_correct']:+d}",
                        percent(v['delta_pp']),
                    ]
                )
        parts.append(
            table(['种子', '范围', '图像数', '关偏移准确率 %', '开偏移准确率 %', '纠错', '新增错误', '净多判对', '差值 pp'], paired)
        )
        bins = []
        classes = []
        slot_rows = []
        for seed in SEEDS:
            z = d['paired_effects'][seed]['test']
            for label, v in z['displacement_bins'].items():
                bins.append(
                    [
                        seed,
                        label,
                        v['n'],
                        v['corrected'],
                        v['harmed'],
                        v['net_correct'],
                        percent(v['delta_pp']),
                    ]
                )
            for label, v in z['classes'].items():
                m = v['moved_ge1']
                w = v['all_images']
                classes.append(
                    [
                        seed,
                        label,
                        w['n'],
                        m['n'],
                        w['corrected'],
                        w['harmed'],
                        w['net_correct'],
                        m['corrected'],
                        m['harmed'],
                        m['net_correct'],
                    ]
                )
            for v in z['slots']:

                def axis(col):
                    x = v[col]
                    return f"{x['mean']:+.2f} ± {x['sd']:.2f}" if x else '无入选图像'

                slot_rows.append(
                    [
                        seed,
                        'E' + str(v['slot']),
                        v['selected'],
                        percent(v['inclusion_percent']),
                        v['moved_ge1'],
                        percent(v['mean_distance_px']),
                        axis('dy_px'),
                        axis('dx_px'),
                    ]
                )
        parts += [
            '<details><summary>按位移幅度和真实类别查看</summary>',
            table(['种子', '位移区间 px', '图像数', '纠错', '新增错误', '净多判对', '差值 pp'], bins),
            table(['种子', '类别', '全部', '≥1 px', '全部纠错', '全部新增错', '全部净变化', '移动纠错', '移动新增错', '移动净变化'], classes),
            '</details><details><summary>各角点的入选频率和图像间位移分布</summary>'
            '<p>同一角点汇总所有入选图像。带符号坐标以 y 向下、x 向右为正；均值 ± 标准差的单位为像素。'
            '比较本角点内的标准差可检查位移是随图变化，还是多数样本共享近似相同的校准量。</p>',
            table(['种子', '角点', '入选图像数', '入选频率 %', '位移≥1', '平均距离', 'Δy', 'Δx'], slot_rows),
            '</details>',
            f'<p><a href="explorer/{dataset}_test.html">按原始 ID、真实类别和纠错结果查询全部 TEST 图像</a> · '
            f'<a href="explorer/{dataset}_test.csv">下载逐测试图的两束坐标、功率及三种预测</a></p>',
        ]
        pictures = d['example_image_source']
        if pictures and pictures['figures']:
            parts.append(
                '<h3>实际图像与光斑落点</h3><p>每个种子在“位移≥1 像素”的纠错、新增错误、两次均正确、两次均错误组内，'
                '各展示原图 ID 的 SHA256 最小的一个样本。空组没有示例。下排为空间复用时两份 224×224 输入的左上角地址，'
                '空心圈为固定角点，实心点为移动后位置。源图在上排显示。</p>'
            )
            for name in pictures['figures']:
                parts.append(f'<img src="explorer/{name}" alt="真实 TEST 图像与两束输入的位移">')
        if 'entrance_field_figure' in d:
            name = d['entrance_field_figure']
            parts.append('<h3>偏移前后的入口光强</h3><p>两幅光强图使用同一色标。差图单列色标，红色表示局部光强增加，蓝色表示减少。图中每束的位移来自第一相位面入口光强的质心。</p>')
            parts.append(f'<a href="explorer/{name}"><img src="explorer/{name}" alt="原图、固定与偏移入口光强、光强差值和两束质心位移"></a>')
        if 'centroid_ge1' in d:
            rows = [[seed, v['n'], v['corrected'], v['harmed'], v['net_correct']]
                    for seed, v in d['centroid_ge1'].items()]
            parts.extend(['<h3>完整 TEST 上的实际质心位移</h3><p>逐图比较两束光各自在第一相位面入口的强度质心。下表纳入至少一束质心位移达到 1 像素的图像。</p>',
                          table(['种子', '图像数', '纠错', '新增错误', '净多判对'], rows),
                          '<p><a href="entrance_population/population_test.csv">下载全部测试 ID、两束质心位移、路由坐标及预测</a></p>'])
    parts.append(
        '<p>同权重开关比较给出该次推理改变落点的实际结果。独立四角和偏移模型的权重分别受各自完整训练过程影响。'
        '两个种子内评估的图像相同，计数按种子分别列出。TEST 曾用于先前 T17 开发；Blood 原划分有 5 个 TRAIN/TEST、'
        '1 个 VAL/TEST 重复像素哈希。落点和位移来自数值光学仿真。</p></main></html>'
    )
    return '\n'.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--with-fields', action='store_true', help='Include the verified same-checkpoint entrance-field audit and figures')
    parser.add_argument(
        '--images',
        type=Path,
        help='Optional matched original TEST image packs named kather.npz and blood.npz',
    )
    args = parser.parse_args()
    cfg = read_json(PROFILE)
    cohort = read_json(args.runs / 'cohort_status.json')
    epoch = cohort['epoch']
    require(
        cohort['state'] == 'complete' and cohort['decision'] == 'stop_plateau' and epoch >= cfg['min_epochs'],
        'Complete common validation plateau is required',
    )
    decision = read_json(args.runs / f'VAL_decision_E{epoch}.json')
    require(
        decision['all_plateau'] and decision['decision'] == 'stop_plateau' and decision['epoch'] == epoch,
        'Cohort validation decision mismatch',
    )
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(
        common_validation_plateau_epoch=epoch,
        source_commit=cohort['source_commit'],
        selection='Highest validation count, then lowest CE, then earliest exact tie; TEST diagnostic only.',
        primary_image_movement_threshold_px=PRIMARY_PX,
        datasets={},
    )
    chosen = {}
    for ds in DATASETS:
        report['datasets'][ds], chosen[ds] = dataset_report(
            ds, args.runs, args.out, epoch, cohort['source_commit'], args.images
        )
        for r in report['datasets'][ds]['runs']:
            require(
                r['plateau']['plateau'] and r['plateau'] == decision['runs'][r['directory']],
                'Recomputed actual endpoint VAL plateau disagrees with cohort controller',
            )
    write_json(args.out / 'example_selection.json', chosen)
    if args.with_fields:
        fields = read_json(args.out / 'entrance_fields.json')
        require(fields['source_commit'] == report['source_commit'] and
                fields['selection_sha256'] == sha(args.out / 'example_selection.json'), 'Entrance field examples or source differ')
        for ds in DATASETS:
            fig = fields['figures'][ds]
            name = f'entrance_fields_{ds}.svg'
            require(fig['file'] == name and sha(args.out / 'explorer' / name) == fig['sha256'], 'Entrance field figure differs')
            report['datasets'][ds]['entrance_field_figure'] = name
        pop_dir = args.out / 'entrance_population'
        if (pop_dir / 'summary.json').is_file():
            pop = read_json(pop_dir / 'summary.json')
            require(pop['source_commit'] == report['source_commit'] and pop['common_epoch'] == epoch and
                    sha(pop_dir / 'population_test.csv') == pop['csv_sha256'], 'Full entrance-field audit differs')
            for ds, d in report['datasets'].items():
                groups = pop['datasets'][ds]['seeds']
                for rec in d['runs']:
                    identity = groups[str(rec['seed'])]['artifacts'][rec['mode']]
                    require(identity['best_sha256'] == rec['artifact_sha256']['best_checkpoint.pt'] and
                            identity['test_sha256'] == rec['artifact_sha256']['predictions_test.npz'], 'Full entrance audit uses a different checkpoint or sample archive')
                d['centroid_ge1'] = {seed: v['centroid']['ge1'] for seed, v in groups.items()}
    (args.out / 'results.html').write_bytes((results_page(report) + '\n').encode())
    report['non_git_explorer_files'] = {
        v.name: sha(v) for v in sorted((args.out / 'explorer').iterdir()) if v.is_file()
    }
    write_json(args.out / 'results.json', report)
    write_json(args.out / 'explorer_manifest.json', {'sha256': report['non_git_explorer_files']})


if __name__ == '__main__':
    main()
