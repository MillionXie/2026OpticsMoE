"""Audit epoch selection, actual optimization forwards and same-weight displacement effects."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .continue_matched import load_pt
from .report_corner_offset import (
    DATASETS, PROFILE, SEEDS, SPLITS, STYLE, TASK, audit_split, check_run, read_json,
    references, require, save_fig, summarize_shift, table, write_json,
)


OLD = TASK / 'runs/simulation' / PROFILE.stem
NEW_PROFILE = TASK / 'configs/corner_offset_recovery_20261129.json'
ARMS = ('offset', 'recoverable_offset')
EPOCHS = 180


def selection_breakdown(fixed, offset, f, o):
    """Hold one epoch fixed at a time. Both paths telescope to the observed difference."""
    def row(e):
        return [int(h[e-1]['test']['correct']) for h in (fixed, offset)]
    ff, of = row(f)
    fo, oo = row(o)
    return dict(fixed_epoch=f, offset_epoch=o, test_at_fixed_epoch=[ff, of], test_at_offset_epoch=[fo, oo],
                test_last=row(len(fixed)), selected_offset_minus_fixed=oo-ff,
                offset_epoch_anchor=dict(change_fixed_epoch=fo-ff, change_arm=oo-fo),
                fixed_epoch_anchor=dict(change_arm=of-ff, change_offset_epoch=oo-of))


def state_diff(old, new, common_only=False):
    x, y = (load_pt(p)['model'] for p in (old, new))
    if common_only:
        keys = ('router_phase', 'global_phase', 'first_phase', 'shared_head.weight')
    else:
        require(set(x) == set(y), 'Replay tensor names differ')
        keys = sorted(x)
    result = {}
    for k in keys:
        require(x[k].shape == y[k].shape and x[k].dtype == y[k].dtype, 'Incompatible tensors')
        result[k] = dict(bitwise=torch.equal(x[k], y[k]), max_abs=float((x[k] - y[k]).abs().max()))
    return result


def endpoint_distance(history):
    return [h['validation']['position_diagnostics']['mean_distance_to_nearest_corner_px'] for h in history]


def historical(data, seed):
    dirs = [OLD / f'{data}_s{seed}_{m}' for m in ('fixed', 'offset')]
    cohort = read_json(OLD / 'cohort_status.json')
    pair = [check_run(p, data, seed, m, EPOCHS, cohort['source_commit'])[0]
            for p, m in zip(dirs, ('fixed', 'offset'))]
    fh, oh = (read_json(p / 'history.json') for p in dirs)
    require(pair[0]['shared_initial_sha'] == pair[1]['shared_initial_sha'], 'Legacy initialization differs')
    gap = selection_breakdown(fh, oh, *(r['selected_epoch'] for r in pair))
    distances = endpoint_distance(oh)
    require(np.isfinite(distances).all() and min(distances) >= 0, 'Invalid archived distance')
    identified = {p.name:state_diff(dirs[0]/p.name, p, common_only=True)
                  for p in (dirs[1]/'best_checkpoint.pt', dirs[1]/'last_checkpoint.pt')}
    return dict(selection=gap, mean_val_distance_px=distances, common_tensors=identified,
                nonzero_val_epochs=[i for i, v in enumerate(distances, 1) if v > 0])


def reproduction(old, new, h0, h1):
    point = {}
    for name in ('train', 'validation', 'test'):
        a, b = ([h[name]['correct'] for h in rows] for rows in (h0, h1))
        ce = [abs(x[name]['cross_entropy']-y[name]['cross_entropy']) for x, y in zip(h0,h1)]
        deviations = np.abs(np.array(a)-b)
        point[name] = dict(exact_correct_counts=int(sum(deviations == 0)), max_abs_correct_count=int(max(deviations)),
                           max_abs_ce=max(ce))
    old_selected, new_selected = (read_json(p/'selection_lock.json')['selected_epoch'] for p in (old, new))
    best, last = [state_diff(old / k, new / k) for k in ('best_checkpoint.pt', 'last_checkpoint.pt')]
    diag_delta = np.abs(np.asarray(endpoint_distance(h0)) - endpoint_distance(h1))
    loss_delta = [abs(a['train_loss'] - b['train_loss']) for a,b in zip(h0,h1)]
    split_replay = {}
    for s in SPLITS:
        with np.load(old/f'predictions_{s}.npz') as a, np.load(new/f'predictions_{s}.npz') as b:
            require(np.array_equal(a['ids'], b['ids']) and np.array_equal(a['labels'], b['labels']), 'Different IDs')
            split_replay[s] = dict(mismatched_predictions=int(np.count_nonzero(a['predictions'] != b['predictions'])),
                                   max_abs_probability=float(np.max(np.abs(a['scores']-b['scores']))),
                                   exact_positions=np.array_equal(a['positions'],b['positions']),
                                   max_abs_position_px=float(np.max(np.abs(a['positions']-b['positions']))))
    return dict(old_selected=old_selected, new_selected=new_selected, epoch_metrics=point, selected_replay=split_replay,
                max_abs_train_loss=max(loss_delta), max_abs_val_mean_displacement_px=float(max(diag_delta)),
                best_tensors=best, last_tensors=last)


def batch_time(h, field, last=False):
    source = reversed(h) if last else h
    for r in source:
        b = r['offset_trajectory'][field]
        if b is not None:
            return [r['epoch'], b]
    return None


def trace_summary(h, n):
    steps = [r['offset_trajectory'] for r in h]
    keys = ('moving_images','images','images_ge1','batches','zero_movement_batches','zero_offset_gradient_batches',
            'below_lower_axes','blocked_lower_axes_with_inward_descent')
    for r, t in zip(h, steps):
        require(t['images'] == n and t['batches'] == r['train_steps'] and
                0 <= t['images_ge1'] <= t['moving_images'] <= n and
                0 <= t['zero_movement_batches'] <= t['batches'] and
                0 <= t['zero_offset_gradient_batches'] <= t['batches'] and
                0 <= t['blocked_lower_axes_with_inward_descent'] <= t['below_lower_axes'] <= 4*n and
                (t['max_px'] > 0) == (t['moving_images'] > 0), 'Incomplete or invalid TRAIN trace')
    totals = {k:sum(t[k] for t in steps) for k in keys}
    first_batch = steps[0]['minibatches'][0]
    require(len(steps[0]['minibatches']) == steps[0]['batches'] and
            first_batch['step'] == 1 and first_batch['max_px'] == 0, 'E1 history or exact zero start differs')
    epochs = [dict(epoch=r['epoch'], gradient=t['mean_offset_gradient_l2'], max_px=t['max_px'],
                   moving_images=t['moving_images'], ge1_images=t['images_ge1'], gradient_batches=t['batches']-t['zero_offset_gradient_batches'],
                   below_inward=t['blocked_lower_axes_with_inward_descent'],
                   split_frozen={s:r['validation' if s=='val' else s]['frozen_movement'] for s in SPLITS})
              for r,t in zip(h,steps)]
    return dict(total=totals, max_px=max(t['max_px'] for t in steps),
                first_move=batch_time(h,'first_moving_batch'), last_move=batch_time(h,'last_moving_batch',True),
                first_gradient=batch_time(h,'first_gradient_batch'), last_gradient=batch_time(h,'last_gradient_batch',True),
                first_batch=first_batch, clips_changed_max=max(t['max_shared_only_minus_total_clip_scale'] for t in steps),
                post_e1_lower_inward=sum(t['blocked_lower_axes_with_inward_descent'] for t in steps[1:]),
                post_e1_zero_grad_inward_epochs=[r['epoch'] for r,t in zip(h[1:],steps[1:])
                                                  if t['zero_offset_gradient_batches']==t['batches'] and
                                                  t['blocked_lower_axes_with_inward_descent']>0],
                frozen_val_nonzero_epochs=[r['epoch'] for r in epochs if r['split_frozen']['val']['moving_images']],
                epochs=epochs)


def analyze(run_root):
    config = read_json(NEW_PROFILE)
    old_status = read_json(OLD/'cohort_status.json')
    require(old_status['state']=='complete' and old_status['source_commit']==config['reference_source'] and
            OLD.name==config['reference_cohort'] and config['fixed_epochs']==EPOCHS, 'Wrong original cohort')
    if run_root is not None:
        current = read_json(run_root/'cohort_status.json')
        require(current['state']=='complete' and current['epoch']==EPOCHS, 'New cohort has not completed')
        decision = read_json(run_root/f'VAL_decision_E{EPOCHS}.json')
    result = {}
    for ds in DATASETS:
        refs = references(ds)
        result[ds] = {}
        for seed in SEEDS:
            legacy = historical(ds, seed)
            result[ds][seed] = record = dict(original=legacy)
            if run_root is None:
                continue
            old = OLD / f'{ds}_s{seed}_offset'
            fixed = OLD / f'{ds}_s{seed}_fixed'
            orig = read_json(old/'history.json')
            f = read_json(fixed/'result.json')
            fixedmeta = read_json(fixed/'metadata.json')
            baseline = {}
            for s in SPLITS:
                with np.load(fixed/f'predictions_{s}.npz', allow_pickle=False) as a:
                    baseline[s] = {k:a[k] for k in ('ids','labels','predictions')}
            record['fixed'] = dict(epoch=f['selected_epoch'], correct={s:f[s]['correct'] for s in SPLITS})
            for arm in ARMS:
                folder = run_root / f'{ds}_s{seed}_{arm}'
                h = read_json(folder/'history.json')
                source = current['source_commit']
                info, metrics = check_run(folder,ds,seed,arm,EPOCHS,source,NEW_PROFILE)
                require(info['shared_initial_sha']==fixedmeta['initial_common_state_sha256']
                        and info['data']==fixedmeta['data'] and info['gpu_uuid']==fixedmeta['gpu_uuid']
                        and info['plateau']==decision['runs'][folder.name]
                        and all(a['minibatch_order_sha256']==b['minibatch_order_sha256'] for a,b in zip(orig,h)),
                        'Not matched to archived control')
                record[arm] = dict(selected_epoch=info['selected_epoch'], epochs=info['epochs'], plateau=info['plateau'],
                                   trace=trace_summary(h, info['data']['counts']['train']), artifacts=info['artifact_sha256'],
                                   source=source, steps=info['optimizer_steps'], splits={})
                for s in SPLITS:
                    z = audit_split(folder,info,metrics,s,refs[s])
                    stats, examples, distances, _ = summarize_shift(z, baseline[s], info['data']['classes'], seed)
                    for example in examples:
                        i = example['split_index']
                        example.update(slots=(z['slots'][i]+1).tolist(), offset_yx_px=z['offsets'][i].tolist(),
                                       max_distance_px=float(distances[i].max()),
                                       predicted_class_at_corners=int(z['zero_predictions'][i]),
                                       predicted_class_at_learned_positions=int(z['predictions'][i]))
                    stats['example_ids_moved_ge1'] = examples
                    record[arm]['splits'][s] = stats
                if arm == 'offset':
                    record['reproduction'] = reproduction(old,folder,orig,h)
    return result


def attach_slot_means(data, receipt):
    """Bind the separately replayed static placements to each VAL-selected recovery model."""
    expected = {f'{ds}_s{seed}_recoverable_offset' for ds, seeds in data.items() for seed in seeds}
    require(set(receipt['runs']) == expected, 'Static slot audit does not cover the current recovery models')
    for ds, seeds in data.items():
        for seed, record in seeds.items():
            name = f'{ds}_s{seed}_recoverable_offset'
            row = receipt['runs'][name]
            run = record['recoverable_offset']
            files = run['artifacts']
            digest_fields = {'best_sha256': 'best_checkpoint.pt', 'locked_selection_sha256': 'selection_lock.json',
                             'archived_metadata_sha256': 'metadata.json', 'TRAIN_npz_sha256': 'predictions_train.npz',
                             'TEST_npz_sha256': 'predictions_test.npz'}
            require(row['run'] == name and row['dataset'] == ds and row['seed'] == seed
                    and row['training_source'] == run['source'] and row['selected_epoch'] == run['selected_epoch']
                    and all(row[key] == files[file] for key, file in digest_fields.items())
                    and row['source_sha256'] == receipt['exit']['source_file_sha256']
                    and row['TEST_optimization_steps'] == 0, 'Static audit checkpoint or prediction identity differs')
            n = row['n']
            counts = row['correct']
            locked = run['splits']['test']['all_images']
            require(n == locked['n'] and counts['on'] == locked['correct_after']
                    and counts['zero'] == locked['correct_before'] and row['zero_to_on'] == locked,
                    'Static audit original TEST outcomes differ')
            for before, after in [('static','on'), ('zero','static')]:
                effect = row[f'{before}_to_{after}']
                joint = [effect[key] for key in ('both_correct', 'harmed', 'corrected', 'both_wrong')]
                require(effect['n'] == n == sum(joint) and all(isinstance(v,int) and v >= 0 for v in joint)
                        and joint[0]+joint[1] == effect['correct_before'] == counts[before]
                        and joint[0]+joint[2] == effect['correct_after'] == counts[after]
                        and joint[2]-joint[1] == effect['net_correct'] == counts[after]-counts[before],
                        'Static audit paired TEST correct counts disagree')
            record['static_slot_comparison'] = row


def figures(ds, seeds, out):
    plt.rcParams.update({'svg.hashsalt':'T24-boundary', 'svg.fonttype':'none', 'font.size':9})
    fig, axes = plt.subplots(5,2,figsize=(10,11),sharex=True,constrained_layout=True)
    for col, seed in enumerate(SEEDS):
        record = seeds[seed]
        fixed = read_json(OLD/f'{ds}_s{seed}_fixed'/'history.json')
        axes[0,col].set_title(f'{DATASETS[ds][0]} · seed {seed}')
        es=np.arange(1,EPOCHS+1)
        axes[0,col].plot(es,[r['test']['accuracy']*100 for r in fixed],color='0.5',lw=1,label='Fixed corners')
        chosen = record['original']['selection']['fixed_epoch']
        axes[0,col].scatter(chosen, fixed[chosen-1]['test']['accuracy']*100, s=25, color='0.5', zorder=4)
        for arm,label,color in zip(ARMS,('Original offset','Recoverable offset'),('#0d73a7','#c55112')):
            a=record[arm]
            steps=a['trace']['epochs']
            axes[0,col].plot(es,[r['test']['accuracy_percent'] for r in a['epochs']],c=color,lw=1,label=label)
            chosen = a['selected_epoch']
            axes[0,col].scatter(chosen, a['epochs'][chosen-1]['test']['accuracy_percent'], s=25, color=color, zorder=4)
            axes[1,col].plot(es,[r['val']['accuracy_percent'] for r in a['epochs']],c=color,lw=1)
            axes[2,col].plot(es,[r['train']['accuracy_percent'] for r in a['epochs']],c=color,lw=1)
            axes[3,col].plot(es,[r['moving_images']*100/r['split_frozen']['train']['images'] for r in steps],c=color,lw=1)
            axes[4,col].plot(es,[r['gradient_batches']*100/(a['steps']/EPOCHS) for r in steps],c=color,lw=1)
        axes[1,col].plot(es,[r['validation']['accuracy']*100 for r in fixed],c='0.5',lw=1)
        axes[2,col].plot(es,[r['train']['accuracy']*100 for r in fixed],c='0.5',lw=1)
        axes[4,col].set_xlabel('Epoch')
        for ax in axes[3:,col]:
            ax.set_ylim(-2,102)
            ax.set_yticks([0,25,50,75,100])
        for ax in axes[:,col]:
            ax.grid(axis='y',alpha=.28)
    for ax,title in zip(axes[:,0],('TEST accuracy (%)','VAL accuracy (%)','TRAIN accuracy (%)','TRAIN images moving (%)','TRAIN batches with gradient (%)')):
        ax.set_ylabel(title)
    axes[0,0].legend(fontsize=8, title='Dots mark VAL selection', title_fontsize=7)
    save_fig(fig,out/f'{ds}_trajectory.svg')


def page(data, out, formal):
    chunks = [f'<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><style>{STYLE}</style><main>',
              '<h1>四角偏移的训练轨迹与零边界梯度</h1>',
              '<p>既有实验和新对照均使用种子 37、53。每组训练 180 轮，按 VAL 正确数和交叉熵选模。测试指标用于轨迹观察和获选权重比较。每组帧数与优化器更新数等预算；观测梯度有额外计算开销。</p>']
    for ds,seeds in data.items():
        chunks.append(f'<h2>{DATASETS[ds][0]}</h2><h3>原存档的同轮比较</h3>')
        rows=[]
        for seed,r in seeds.items():
            orig=r['original']; z=orig['selection']
            rows.append([seed,z['fixed_epoch'],z['offset_epoch'],*z['test_at_fixed_epoch'],*z['test_at_offset_epoch'],
                         z['selected_offset_minus_fixed'],len(orig['nonzero_val_epochs'])])
        chunks.append(table(['种子','固定选轮','偏移选轮','固定轮·固定正确','固定轮·偏移正确','偏移轮·固定正确','偏移轮·偏移正确','各自选轮净差','原 VAL 非零轮数'],rows))
        pairs = [r['original']['selection'] for r in seeds.values()]
        same_fixed, same_offset = map(sum, zip(*(p['test_at_offset_epoch'] for p in pairs)))
        chunks.append(f'<p>两个种子都取各自偏移组选中的轮次时，固定模型合计答对 {same_fixed:,} 张，偏移模型合计答对 {same_offset:,} 张。'
                      f'各自按 VAL 选模时，偏移组合计多判对 {sum(p["selected_offset_minus_fixed"] for p in pairs):+} 张。'
                      '这些是按种子累加的评估次数。原始存档保留每轮末的完整 VAL 路由平均距离，训练批次的轨迹需要复跑观察。</p>')
        if not formal: continue
        chunks.extend(['<h3>从头复跑与可恢复梯度</h3>',
                       '<p>在边界及越界区域改变反向规则。两种模式使用相同的落点公式、槽位范围和零偏移初值。每张图按两个已选光斑中的较大位移统计。每轮末用冻结模型测量各划分的位移，另行记录优化过程中各 TRAIN 批次的实际移动。</p>'])
        rows=[]; tr=[]; replay=[]
        for seed,r in seeds.items():
            for arm in ARMS:
                a=r[arm]; i=a['selected_epoch']; e=a['epochs'][i-1]; z=a['splits']['test']; t=a['trace']
                net=z['all_images']; ac=lambda n: f"{100*n/net['n']:.2f}%"
                rows.append([seed,arm,i,*(f"{e[s]['accuracy_percent']:.2f}%" for s in SPLITS),ac(r['fixed']['correct']['test']),
                             ac(net['correct_before']),z['cumulative_displacement']['positive']['n'],net['corrected'],net['harmed'],
                             f"{a['epochs'][-1]['test']['accuracy_percent']:.2f}%",'是' if a['plateau']['plateau'] else '否'])
                def stamp(pair): return '无' if pair is None else f'E{pair[0]} / B{pair[1]}'
                total=t['total']
                tr.append([seed,arm,stamp(t['first_move']),stamp(t['last_move']),stamp(t['last_gradient']),total['moving_images'],
                           total['images_ge1'],f"{t['max_px']:.3f}",total['zero_offset_gradient_batches'],total['batches'],
                           total['blocked_lower_axes_with_inward_descent']])
            v=r['reproduction']
            replay.append([seed,v['old_selected'],v['new_selected'],*(v['epoch_metrics'][s]['exact_correct_counts'] for s in ('train','validation','test')),
                           v['epoch_metrics']['test']['max_abs_correct_count'],
                           *('逐位相同' if all(z['bitwise'] for z in v[key].values()) else '有差异' for key in ('best_tensors','last_tensors'))])
        chunks.append(table(['种子','模式','选轮','TRAIN','VAL','TEST','固定 TEST','同权重禁移 TEST','TEST 有移动张数','纠错','新增错','末轮 TEST','末轮 VAL 平台'],rows))
        chunks.append(table(['种子','模式','首次移动','末次移动','末次参数梯度','移动图像呈现数','≥1px 呈现数','最大 px','零参数梯度批数','总批数','低于下界且物理下降向内的轴次'],tr))
        chunks.append('<p>轴次累计入选槽位的两条轴，图像呈现数可含不同轮的同一图。向内下降计数使用分类损失对实际落点的一阶导数。负仿射值经旧硬裁剪后，其局部位置梯度为零。</p>')
        comparison=[]
        for seed,r in seeds.items():
            recovery=r['recoverable_offset']['splits']['test']['all_images']
            legacy=r['offset']['splits']['test']['all_images']
            changes = (recovery['correct_after']-r['fixed']['correct']['test'],
                       recovery['correct_after']-legacy['correct_after'], recovery['net_correct'])
            n=recovery['n']
            comparison.append([seed,*(f'{delta:+}/{n}' for delta in changes)])
        chunks.extend(['<h3>跨种子检验</h3>',
                       table(['种子','可恢复减固定四角','可恢复减旧裁剪复跑','同权重逐图偏移减强制四角'],comparison),
                       '<p>前两列比较独立训练、按 VAL 选出的权重，末列只改变同一张图的落点。每列两个种子都大于零，才视为该项收益在这两个种子上同方向复现。</p>'])
        if all('static_slot_comparison' in r for r in seeds.values()):
            static_rows=[]
            for seed,r in seeds.items():
                s=r['static_slot_comparison']; n=s['n']; c=s['correct']; paired=s['static_to_on']
                static_rows.append([seed, f"{r['fixed']['correct']['test']}/{n}",
                                    *(f"{c[key]}/{n}" for key in ('zero','static','on')),
                                    f"{paired['corrected']}/{n}",f"{paired['harmed']}/{n}",
                                    f"{paired['net_correct']:+}/{n} ({100*paired['net_correct']/n:+.2f} pp)"])
            chunks.extend(['<h3>同一获选权重，三种光斑放置方式</h3>',
                           '<p>每个槽的固定偏移取其在原始 TRAIN 中所有入选光斑的平均位置；训练中从未入选的槽保留角点。三次推理采用相同的 TEST 图像、Top-2 槽位和功率。另列的普通四角基线使用独立训练的权重。</p>',
                           table(['种子','普通四角基线正确','同权重强制四角正确','同权重每槽固定均值正确',
                                  '同权重逐图偏移正确','逐图相对槽均值纠错','逐图相对槽均值新增错','逐图相对槽均值净增'],static_rows)])
        chunks.append(table(['种子','原选轮','复跑选轮','TRAIN 正确数相同轮','VAL 相同轮','TEST 相同轮','TEST 最大正确数差','最佳权重','末轮权重'],replay))
        chunks.append(f'<img src="{ds}_trajectory.svg" alt="准确率、移动率、偏移参数梯度轨迹">')
        figures(ds,seeds,out)
    chunks.append('<p><a href="results.json">逐类、逐轮数值、各划分同权重干预及张量复核</a></p><p>历史 TEST 曾用于 T17 开发；Blood 原始划分有跨集合的重复像素。每个任务仅测两个种子。</p></main>')
    (out/'results.html').write_bytes(('\n'.join(chunks)+'\n').encode())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--runs',type=Path,help='Complete eight-run cohort. Omit to audit historical runs only.')
    parser.add_argument('--static-slot-comparison',type=Path,help='Optional four-model frozen replay receipt; defaults to static_slot_comparison.json in the output folder if present.')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    result=analyze(args.runs)
    receipt=args.static_slot_comparison
    if args.runs and receipt is None and (args.out/'static_slot_comparison.json').is_file():
        receipt=args.out/'static_slot_comparison.json'
    if receipt is not None:
        require(args.runs is not None, 'Frozen slot comparisons require completed recovery models')
        attach_slot_means(result,read_json(receipt))
    write_json(args.out/'results.json',dict(datasets=result,budget_epochs=EPOCHS,root=str(args.runs.name) if args.runs else None))
    page(result,args.out,args.runs is not None)


if __name__=='__main__':
    main()
