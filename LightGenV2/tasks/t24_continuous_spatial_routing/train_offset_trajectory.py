"""Observe every optimization minibatch of the legacy or boundary-recovery corner router."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from . import train
from . import train_corner_offset as worker


PROFILE = train.TASK / 'configs' / 'corner_offset_recovery_20261129.json'


def values(tensor):
    return tensor.detach().cpu().numpy()


def named_offsets(model):
    return {name: p for name, p in model.named_parameters() if name not in worker.COMMON}


def snapshot(parameters):
    return {name: values(p).tolist() for name, p in parameters.items()}


def movement(offsets):
    """Actual float32 coordinates from multiplex(), including corner arithmetic rounding."""
    distances = np.linalg.norm(offsets.astype(np.float64), axis=-1)
    maxima = distances.max(axis=1)
    return dict(images=int(len(maxima)), moving_images=int(np.count_nonzero(maxima)),
                images_ge1=int(np.count_nonzero(maxima >= 1)), max_px=float(maxima.max()))


class EpochObserver:
    def __init__(self, model, epoch):
        self.params = named_offsets(model)
        self.raw_grads = {}
        self.total_grad = None
        self.first_shared_grad_norms = {}
        self.clipped_steps = self.common_clipped_steps = 0
        self.max_clip_scale_difference = self.max_total_grad = 0.
        self.positions_grad = None
        self.output = None
        self.slots = np.zeros((4, 4), dtype=np.int64)
        self.counts = dict(images=0, moving_images=0, images_ge1=0, below_lower_axes=0,
                           at_lower_axes=0, above_upper_axes=0, zero_axes_with_inward_descent=0,
                           blocked_lower_axes_with_inward_descent=0, blocked_upper_axes_with_return_descent=0)
        self.epoch = epoch
        self.batches = self.zero_gradient_steps = self.nonmoving_steps = 0
        self.max_px = self.max_gradient = self.sum_gradient = 0.
        self.first_move = self.last_move = self.first_gradient = self.last_gradient = None
        self.initial = snapshot(self.params)
        self.first_epoch_steps = []

    def save_gradient(self, name):
        def hook(g):
            # Keep the original, pre-clipping gradient even when Adam subsequently clips .grad in place.
            self.raw_grads[name] = g.detach().clone()
        return hook

    def save_positions_gradient(self, g):
        self.positions_grad = g.detach()

    def save_clip(self, total_norm):
        self.total_grad = total_norm.detach()

    def common_gradient(self, name):
        def hook(g):
            if self.batches == 0:
                self.first_shared_grad_norms[name] = torch.linalg.vector_norm(g.detach())
        return hook

    def observe_forward(self, module, inputs, output):
        self.output = {k: output[k].detach() for k in ('offsets', 'slots', 'corners')}
        output['positions'].register_hook(self.save_positions_gradient)

    def on_step(self, optimizer, args, kwargs):
        z = self.output
        worker.check(z is not None and self.positions_grad is not None and self.total_grad is not None
                     and self.raw_grads.keys() == self.params.keys(),
                     'Missing actual minibatch forward or backward observation')
        self.batches += 1
        offsets, slots, corners = (values(z[k]) for k in ('offsets', 'slots', 'corners'))
        raw = values(self.trace['raw_fraction'])
        inward_derivative = values(self.positions_grad) * np.where(corners == 0, 1., -1.)
        gradient = torch.stack([self.raw_grads[name] for name in self.params])
        grad_norm = float(np.linalg.norm(values(gradient).astype(np.float64)))
        total_norm = self.total_grad.item()
        common_norm = float(np.sqrt(max(0., total_norm**2 - grad_norm**2)))
        if self.batches == 1:
            common_norm = torch.linalg.vector_norm(torch.stack([self.first_shared_grad_norms[k] for k in worker.COMMON])).item()
            self.first_step_norms = dict(total=total_norm, shared=common_norm, offsets=grad_norm)
        total_scale = min(1., 5./(total_norm+1.e-6))
        common_scale = min(1., 5./(common_norm+1.e-6))
        self.clipped_steps += int(total_scale < 1.)
        self.common_clipped_steps += int(common_scale < 1.)
        self.max_total_grad = max(self.max_total_grad, total_norm)
        self.max_clip_scale_difference = max(self.max_clip_scale_difference, abs(common_scale-total_scale))
        worker.check(np.isfinite(grad_norm) and np.isfinite(inward_derivative).all() and np.isfinite(raw).all(),
                     'Nonfinite router trace')
        move = movement(offsets)
        lower = raw < 0
        at_zero = self.trace['fraction'].detach().eq(0).cpu().numpy()
        inward_descent = inward_derivative < 0
        batch = dict(**move, below_lower_axes=int(lower.sum()), at_lower_axes=int(np.count_nonzero(raw == 0)),
                     above_upper_axes=int(np.count_nonzero(raw > 1)),
                     zero_axes_with_inward_descent=int(np.count_nonzero(at_zero & inward_descent)),
                     blocked_lower_axes_with_inward_descent=int(np.count_nonzero(lower & inward_descent)),
                     blocked_upper_axes_with_return_descent=int(np.count_nonzero((raw > 1) & (inward_derivative > 0))))
        for k in self.counts:
            self.counts[k] += batch[k]
        distances = np.linalg.norm(offsets.astype(np.float64), axis=-1)
        for col, mask in enumerate((np.ones_like(slots, dtype=bool), distances > 0, distances >= 1)):
            self.slots[:, col] += np.bincount(slots[mask], minlength=4)
        self.slots[:, 3] += np.bincount(np.repeat(slots[..., None], 2, axis=-1)[lower], minlength=4)
        self.max_px = max(self.max_px, move['max_px'])
        self.max_gradient = max(self.max_gradient, grad_norm)
        self.sum_gradient += grad_norm
        if move['moving_images']:
            self.first_move = self.first_move or self.batches
            self.last_move = self.batches
        else:
            self.nonmoving_steps += 1
        if grad_norm:
            self.first_gradient = self.first_gradient or self.batches
            self.last_gradient = self.batches
        else:
            self.zero_gradient_steps += 1
        if self.epoch == 1:
            self.first_epoch_steps.append(dict(step=self.batches, **batch, offset_grad_l2=grad_norm,
                                               total_grad_l2=total_norm, shared_grad_l2=common_norm,
                                               total_clip_scale=total_scale, shared_only_clip_scale=common_scale,
                                               parameters_after=snapshot(self.params)))
        self.raw_grads.clear()
        self.output = self.positions_grad = self.total_grad = None

    def attach(self, resources, model, optimizer):
        self.trace = resources.enter_context(model.capture_offset_trace())
        resources.enter_context(model.register_forward_hook(self.observe_forward))
        named = dict(model.named_parameters())
        for name in worker.COMMON:
            resources.enter_context(named[name].register_hook(self.common_gradient(name)))
        for name, p in self.params.items():
            resources.enter_context(p.register_hook(self.save_gradient(name)))
        resources.enter_context(optimizer.register_step_post_hook(self.on_step))

    def result(self):
        fields = ('beams', 'moving_beams', 'beams_ge1', 'below_lower_axes')
        out = dict(**self.counts, max_px=self.max_px, batches=self.batches,
                   zero_offset_gradient_batches=self.zero_gradient_steps, zero_movement_batches=self.nonmoving_steps,
                   mean_offset_gradient_l2=self.sum_gradient/self.batches, max_offset_gradient_l2=self.max_gradient,
                   clip5_batches=self.clipped_steps, shared_only_clip5_batches=self.common_clipped_steps,
                   first_batch_gradient_norms=self.first_step_norms, max_total_gradient_l2=self.max_total_grad,
                   max_shared_only_minus_total_clip_scale=self.max_clip_scale_difference,
                   first_moving_batch=self.first_move, last_moving_batch=self.last_move,
                   first_gradient_batch=self.first_gradient, last_gradient_batch=self.last_gradient,
                   by_slot=[dict(slot=i+1, **dict(zip(fields, run.tolist()))) for i, run in enumerate(self.slots)],
                   parameters_start=self.initial, parameters_end=snapshot(self.params))
        if self.epoch == 1:
            out['minibatches'] = self.first_epoch_steps
        return out


class Trajectory:
    @staticmethod
    def epoch(model, optimizer, inputs, cfg, rng, device, epoch):
        observer = EpochObserver(model, epoch)
        with ExitStack() as resources:
            observer.attach(resources, model, optimizer)
            # Exact same optimizer loop, sample order, mixed-parameter clip, loss and backward as archived.
            row = worker.train_epoch(model, optimizer, inputs, cfg, rng, device, observe_clip=observer.save_clip)
        trace = observer.result()
        worker.check(trace['batches'] == row['train_steps'] and trace['images'] == len(inputs['train'][1]),
                     'Incomplete minibatch observations')
        row['offset_trajectory'] = trace
        return row

    @staticmethod
    def evaluate(model, data, batch, device):
        placements = []
        def collect(module, inputs, output):
            placements.append(output['offsets'].detach())
        with model.register_forward_hook(collect):
            metrics = train.evaluate(model, data, batch, device)
        metrics['frozen_movement'] = movement(values(torch.cat(placements)))
        return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=worker.BASE_CONFIGS, required=True)
    p.add_argument('--seed', type=int, choices=(37, 53), required=True)
    p.add_argument('--mode', choices=('offset', 'recoverable_offset'), required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--out', type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--admission', action='store_true')
    g.add_argument('--finalize', action='store_true')
    g.add_argument('--to-epoch', type=int)
    args = p.parse_args()
    base = train.TASK / 'runs' / ('smoke' if args.admission else 'simulation') / PROFILE.stem
    args.out = args.out.resolve()
    if args.out.parent != base or args.out.name != f'{args.dataset}_s{args.seed}_{args.mode}':
        p.error(f'Use the new cohort output directory {base}/{args.dataset}_s{args.seed}_{args.mode}')
    profile = worker.read(PROFILE)
    limit = profile['fixed_epochs']
    if limit != 180 or args.to_epoch is not None and not 1 <= args.to_epoch <= limit:
        p.error('Target must be within the preregistered 180-epoch budget')
    cfg = worker.configuration(args.dataset, args.seed, args.mode, PROFILE)
    cfg.update(fixed_epochs=limit, reference_cohort=profile['reference_cohort'], reference_source=profile['reference_source'],
               trace='Every TRAIN optimization batch, before Adam; each entire split frozen at epoch end',
               clip_trace='Preclip total norm returned by torch; preclip shared norm directly measured on first batch each epoch, derived by subtracting squared offset norm on others.',
               offset_update=('Legacy affine/clamped forward, release the derivative for descent toward the feasible interval at a clipped boundary' if args.mode == 'recoverable_offset'
                              else 'Legacy Adam on bias/slope, clamp affine response during forward'))
    args.out.mkdir(parents=True, exist_ok=True)
    with worker.writer(args.out):
        worker.run(args, cfg, Trajectory, entry_module=__spec__.name)


if __name__ == '__main__':
    main()
