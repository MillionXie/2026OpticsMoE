"""Replace sample-dependent displacements with their per-slot TRAIN means at a locked checkpoint."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import train
from .continue_matched import load_pt
from .corner_offset import CornerOffsetLG
from .report_corner_offset import CORNERS, outcomes, paired_effect, verify_predictions
from .replay_epoch_curves import check, read


def train_mean_displacements(slots, positions):
    """Average inward offsets over occurrences of each slot, pooling both Top-2 ranks."""
    slots, positions = np.asarray(slots), np.asarray(positions, dtype=np.float64)
    check(slots.ndim == 2 and slots.shape[1] == 2 and positions.shape == (*slots.shape, 2)
          and np.issubdtype(slots.dtype, np.integer) and ((slots >= 0) & (slots < 4)).all()
          and (slots[:, 0] != slots[:, 1]).all(), 'Invalid selected TRAIN slot identity')
    corners = CORNERS[slots]
    inward = (positions - corners) * np.where(corners == 0, 1., -1.)
    check(np.isfinite(inward).all() and ((inward >= 0) & (inward <= 32)).all(), 'Illegal TRAIN position')
    counts = np.bincount(slots.ravel(), minlength=4)
    totals = np.zeros((4,2), dtype=np.float64)
    np.add.at(totals, slots.ravel(), inward.reshape(-1,2))
    return counts, totals / np.maximum(counts[:,None], 1)


class SlotMeanLG(CornerOffsetLG):
    def __init__(self, mean_yx, num_classes=8):
        super().__init__('recoverable_offset', num_classes)
        means = torch.as_tensor(mean_yx, dtype=torch.float32)
        if means.shape != (4,2) or not torch.isfinite(means).all() or not ((means >= 0) & (means <= 32)).all():
            raise ValueError('Invalid fixed inward offsets')
        self.register_buffer('train_means', means.clone(), persistent=False)

    def route_from_ccd(self, intensity, *, force_zero=False):
        corners, power, capture = super().route_from_ccd(intensity, force_zero=True)
        if force_zero:
            return corners, power, capture
        bottom, right = (corners > 127).long().unbind(-1)
        slots = 2 * bottom + right
        return corners + torch.where(corners == 0, 1., -1.) * self.train_means[slots], power, capture


def load_archive(run, split):
    with np.load(run/f'predictions_{split}.npz', allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


@torch.inference_mode()
def replay(models, fields, data, batch, device):
    """Recompute the canonical ON/OFF references on the same device as static placement."""
    canonical, static = models
    table = {'static_positions': [], 'static_scores': []}
    score_max_error = {'on': 0., 'zero': 0.}
    for i in range(0,len(fields),batch):
        sl = slice(i,i+batch)
        x = fields[sl].to(device)
        on, same, zero = canonical(x), static(x), canonical(x,force_zero=True)
        for key in ('slots','corners','power','router_capture'):
            check(torch.equal(on[key], same[key]) and torch.equal(on[key], zero[key]),
                  f'Static or zero placement changed gate field {key}')
        for mode, out, prefix in [('on',on,''), ('zero',zero,'zero_')]:
            for key in ('positions','power','router_capture'):
                check(np.array_equal(out[key].cpu().numpy(),data[prefix+key][sl]),
                      f'Canonical {mode} {key} differs from original GPU archive')
            scores = out['logits'].cpu().softmax(1).numpy()
            score_max_error[mode] = max(score_max_error[mode], float(np.abs(scores-data[prefix+'scores'][sl]).max()))
            check(np.array_equal(scores.argmax(1),data[prefix+'predictions'][sl]) and score_max_error[mode] <= 1e-5,
                  f'Canonical {mode} prediction/score replay differs from locked archive')
        table['static_positions'].append(same['positions'].cpu().numpy())
        table['static_scores'].append(same['logits'].cpu().softmax(1).numpy())
    result = {k:np.concatenate(v) for k,v in table.items()}
    check(np.isfinite(result['static_scores']).all() and np.isfinite(result['static_positions']).all(),
          'Nonfinite frozen probe output')
    result['static_predictions'] = result['static_scores'].argmax(1)
    return result, score_max_error


def checked_run(run, ds, seed):
    files = read(run/'manifest.json')
    for key in ('config.json','metadata.json','selection_lock.json','result.json','best_checkpoint.pt',
                'predictions_train.npz','predictions_test.npz'):
        check(train.sha256(run/key) == files[key], 'Wrong locked file: '+key)
    cfg, meta, lock, result = [read(run/name) for name in ('config.json','metadata.json','selection_lock.json','result.json')]
    check(read(run/'status.json')['state'] == 'complete' and cfg == meta['config'] and cfg['seed'] == seed
          and meta['dataset'] == cfg['dataset'] == {'kather':'kather2016', 'blood':'bloodmnist128'}[ds]
          and cfg['mode'] == lock['mode'] == 'recoverable_offset'
          and meta['source_commit'] == lock['source_commit'] == result['source_commit']
          and lock['target_epoch'] == result['target_epoch'] == 180 and lock['TEST_selection_calls'] == 0
          and lock['best_checkpoint_sha256'] == result['best_checkpoint_sha256'] == files['best_checkpoint.pt']
          and lock['selected_epoch'] == result['selected_epoch'], 'Expected a VAL-locked 180-epoch recoverable-offset run')
    sources = meta['source_sha256']
    relative = train.TASK.relative_to(train.REPO).as_posix()
    required = [relative+'/corner_offset.py', relative+'/model.py',relative+'/train.py',
                'LightGenV2/demo_check/pure_optical/models.py', 'LightGenV2/tasks/t17_router_classification/model_four.py',
                'LightGenV2/tasks/t17_router_classification/readout_data.py', 'LightGenV2/tasks/t17_router_classification/train_linear_ccd_8class.py']
    optics = [k for k in sources if k.endswith('/optical_reference/optics.py')]
    check(len(optics) == 1, 'Missing optical propagation source identity')
    for k in required+optics:
        check(k in sources and train.sha256(train.REPO/k) == sources[k], 'Different optical/data source: '+k)
    return cfg, meta, lock, result, files


@torch.inference_mode()
def run_job(parent, destination, ds, seed):
    name = f'{ds}_s{seed}_recoverable_offset'
    run, out = parent/name, destination/name
    if out.exists():
        raise FileExistsError(f'Use a new output directory: {out}')
    cfg, meta, lock, result, files = checked_run(run,ds,seed)
    gpu = train.require_authorized_gpu(cfg['authorized_gpu_uuids'])
    check(gpu == cfg['assigned_gpu_uuid'] == meta['gpu_uuid'], 'Use this seed’s original GPU')
    device = torch.device('cuda')
    raw, identity = train.load_raw(Path(cfg['data_root']), cfg)
    check(identity == meta['data'] and identity['raw_pixel_and_label_alignment_checked']
          and all(identity[k] == cfg[k] for k in ('index_sha256','manifest_sha256'))
          and identity['archive_sha256'] == cfg['source_archive_sha256']
          and identity['raw_cache_sha256'] == cfg['raw_cache_sha256'], 'Original split/data identity differs')
    archives = {}
    for split in ('train','test'):
        z = load_archive(run,split)
        labels, ids = raw[split]['labels'], raw[split]['ids'].astype(str)
        check(np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],labels),
              f'{split}: original IDs/labels differ')
        verify_predictions(z,cfg['mode'],len(ids))
        check(int((z['predictions'] == labels).sum()) == result[split]['correct']
              and int((z['zero_predictions'] == labels).sum()) == result['force_zero'][split]['correct'],
              f'{split}: correct counts differ from locked result')
        archives[split] = z
    counts, trained_means = train_mean_displacements(archives['train']['slots'],archives['train']['positions'])
    checkpoint = load_pt(run/'best_checkpoint.pt')
    check(checkpoint['source_commit'] == lock['source_commit'] and checkpoint['config'] == cfg
          and checkpoint['epoch'] == lock['selected_epoch'], 'Wrong VAL-locked checkpoint')
    canonical = CornerOffsetLG('recoverable_offset', cfg['num_classes'])
    static = SlotMeanLG(trained_means, cfg['num_classes'])
    for m in (canonical,static):
        m.load_state_dict(checkpoint['model'],strict=True)
        m.to(device).eval()
    z = archives['test']
    # Reuse the original 64-image encoding batches, only for the frozen TEST replay.
    images = raw['test']['images']
    del raw
    fields = torch.empty((len(images),224,224),dtype=torch.float32)
    for i in range(0,len(images),64):
        sl = slice(i,i+64)
        fields[sl] = train.encode(torch.from_numpy(images[sl]).to(device)).cpu()
    rows, delta = replay((canonical,static),fields,z,cfg['batch'],device)
    test_counts = np.bincount(z['slots'].ravel(),minlength=4)
    missing = counts == 0
    summary = dict(run=name, seed=seed,dataset=ds,training_source=lock['source_commit'],
                   selected_epoch=lock['selected_epoch'],best_sha256=files['best_checkpoint.pt'],
                   TRAIN_npz_sha256=files['predictions_train.npz'],TEST_npz_sha256=files['predictions_test.npz'],
                   source_sha256=train.sha256(Path(__file__)), data=identity, gpu_uuid=gpu,
                   archived_metadata_sha256=files['metadata.json'], locked_selection_sha256=files['selection_lock.json'],
                   TEST_optimization_steps=0, protocol='Original hard gate and powers; mean per slot over both ranks of original TRAIN. Unseen slot uses its original corner.',
                   train_slot_counts=counts.tolist(),train_mean_inward_yx_px=trained_means.tolist(),
                   test_slot_counts=test_counts.tolist(),unseen_train_slots_1based=(np.flatnonzero(missing)+1).tolist(),
                   fallback_test_beams=int(test_counts[missing].sum()),
                   fallback_test_images=int(missing[z['slots']].any(axis=1).sum()),
                   canonical_score_max_abs_error=delta, n=len(z['ids']),
                   correct={k:int((p==z['labels']).sum()) for k,p in [('zero',z['zero_predictions']),
                              ('static',rows['static_predictions']),('on',z['predictions'])]},
                   static_to_on=paired_effect(outcomes(z['labels'],rows['static_predictions'],z['predictions'])),
                   zero_to_static=paired_effect(outcomes(z['labels'],z['zero_predictions'],rows['static_predictions'])),
                   zero_to_on=paired_effect(outcomes(z['labels'],z['zero_predictions'],z['predictions'])))
    destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp)/'locked'
        stage.mkdir()
        np.savez_compressed(stage/'predictions_test.npz',**rows,**{k:z[k] for k in (
            'ids','labels','positions','power','slots','corners','router_capture','scores','predictions',
            'zero_positions','zero_scores','zero_predictions')})
        train.write(stage/'summary.json',summary)
        train.write(stage/'manifest.json',{f: train.sha256(stage/f) for f in ('summary.json','predictions_test.npz')})
        stage.rename(out)
    print(name, 'zero / static / per-image correct', summary['correct'],flush=True)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--runs',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--seed',type=int,choices=(37,53),required=True)
    cli.add_argument('--dataset',choices=('kather','blood'))
    args=cli.parse_args()
    torch.set_num_threads(4)
    for dataset in ([args.dataset] if args.dataset else ['kather','blood']):
        run_job(args.runs,args.out,dataset,args.seed)
