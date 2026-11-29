import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from .report_offset_trajectory import (
    ARMS, EPOCHS, SEEDS, SPLITS, attach_slot_means, page, selection_breakdown, state_diff, trace_summary,
)


def static_fixture(seed):
    name = f'kather_s{seed}_recoverable_offset'
    effects = dict(n=3, both_correct=1, corrected=1, harmed=1, both_wrong=0,
                   net_correct=0, delta_pp=0., correct_before=2, correct_after=2)
    files = {k:f'{i+seed:064x}' for i,k in enumerate(
        ('best_checkpoint.pt','metadata.json','selection_lock.json','predictions_train.npz','predictions_test.npz'))}
    probe = dict(run=name, dataset='kather', seed=seed, training_source='abc', selected_epoch=1,
                 best_sha256=files['best_checkpoint.pt'], archived_metadata_sha256=files['metadata.json'],
                 locked_selection_sha256=files['selection_lock.json'], TRAIN_npz_sha256=files['predictions_train.npz'],
                 TEST_npz_sha256=files['predictions_test.npz'], source_sha256='123', TEST_optimization_steps=0,
                 n=3, correct=dict(zero=2, static=2, on=2), **{k:dict(effects) for k in ('zero_to_on','zero_to_static','static_to_on')})
    run = dict(artifacts=files, selected_epoch=1, source='abc', splits=dict(test=dict(all_images=effects)))
    return name, probe, run


class TrajectoryEvidenceTest(unittest.TestCase):
    def test_accept_static_means_only_for_the_locked_rows(self):
        name, probe, run = static_fixture(37)
        data = dict(kather={37:dict(recoverable_offset=run)})
        receipt = dict(runs={name:probe}, exit=dict(source_file_sha256='123'))
        attach_slot_means(data,receipt)
        self.assertEqual(data['kather'][37]['static_slot_comparison']['static_to_on']['net_correct'],0)
        for field,value in [('best_sha256','other checkpoint'),('TEST_npz_sha256','other TEST pixels'),
                            ('selected_epoch',2),('TEST_optimization_steps',1)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                attach_slot_means(data,dict(receipt,runs={name:dict(probe,**{field:value})}))
        bad = dict(probe,static_to_on=dict(probe['static_to_on'],corrected=3))
        with self.assertRaises(ValueError):
            attach_slot_means(data,dict(receipt,runs={name:bad}))
    def test_epoch_anchoring(self):
        fixed, offset = [[{'test': {'correct': v}} for v in vals] for vals in ((600,540),(595,544))]
        evidence = selection_breakdown(fixed,offset,2,1)
        self.assertEqual(evidence['selected_offset_minus_fixed'],55)
        self.assertEqual(evidence['test_at_offset_epoch'],[600,595])
        self.assertEqual(evidence['offset_epoch_anchor'],dict(change_fixed_epoch=60,change_arm=-5))
        self.assertEqual(evidence['fixed_epoch_anchor'],dict(change_arm=4,change_offset_epoch=51))

    def test_tensor_identity_not_container_identity(self):
        with TemporaryDirectory() as temp:
            paths = [Path(temp)/name for name in ('original.pt','repeat.pt')]
            for i,path in enumerate(paths):
                torch.save({'model':{'mask':torch.tensor([.2])},'history':[i]}, path)
            self.assertEqual(state_diff(*paths)['mask'],dict(bitwise=True,max_abs=0.))
            torch.save({'model':{'mask':torch.tensor([.3])}}, paths[1])
            self.assertFalse(state_diff(*paths)['mask']['bitwise'])

    def test_live_training_and_frozen_split_can_disagree(self):
        frozen=dict(images=3,moving_images=0,images_ge1=0,max_px=0.)
        trace=dict(images=3, moving_images=1, images_ge1=0, batches=2, below_lower_axes=2,
                   blocked_lower_axes_with_inward_descent=1, zero_offset_gradient_batches=1,
                   zero_movement_batches=1, first_moving_batch=2, last_moving_batch=2, max_px=.03,
                   first_gradient_batch=1, last_gradient_batch=1, mean_offset_gradient_l2=.1,
                   max_shared_only_minus_total_clip_scale=.02, minibatches=[dict(step=1,max_px=0),dict(step=2,max_px=.03)])
        row=dict(epoch=1,train_steps=2,offset_trajectory=trace,
                 **{key:dict(frozen_movement=frozen) for key in ('validation','train','test')})
        row2=deepcopy(row)
        row2['epoch']=2
        row2['offset_trajectory'].update(moving_images=0,max_px=0,zero_offset_gradient_batches=2,
                                         zero_movement_batches=2,first_moving_batch=None,last_moving_batch=None,
                                         first_gradient_batch=None,last_gradient_batch=None)
        summary=trace_summary([row,row2],3)
        self.assertEqual(summary['last_move'],[1,2])
        self.assertEqual(summary['last_gradient'],[1,1])
        self.assertEqual(summary['frozen_val_nonzero_epochs'],[])
        self.assertEqual(summary['post_e1_zero_grad_inward_epochs'],[2])
        self.assertEqual(summary['total']['moving_images'],1)

    def test_completed_dashboard_with_frozen_and_train_curves(self):
        frozen = dict(images=3, moving_images=0, images_ge1=0, max_px=0.)
        split_trace = dict(gradient_batches=1, moving_images=1, split_frozen=dict(train=frozen))
        trace = dict(epochs=[split_trace]*EPOCHS, first_move=[1,2], last_move=[1,2], last_gradient=[1,1],
                     max_px=.03, total=dict(moving_images=1, images_ge1=0, zero_offset_gradient_batches=359,
                                            batches=360, blocked_lower_axes_with_inward_descent=10))
        selection = selection_breakdown([dict(test=dict(correct=2))], [dict(test=dict(correct=2))], 1, 1)
        arm = dict(selected_epoch=1, epochs=[{k:dict(accuracy_percent=66.7) for k in SPLITS}]*EPOCHS,
                   trace=trace, steps=360, plateau=dict(plateau=False),
                   splits=dict(test=dict(all_images=dict(n=3, correct_before=2, correct_after=2, corrected=1,
                                                         harmed=1, net_correct=0),
                                          cumulative_displacement=dict(positive=dict(n=1)))))
        evidence = dict(original=dict(selection=selection, nonzero_val_epochs=[]), fixed=dict(correct=dict(test=2)),
                        reproduction=dict(old_selected=1, new_selected=1, best_tensors={'m':dict(bitwise=True)},
                                          last_tensors={'m':dict(bitwise=False)},
                                          epoch_metrics={k:dict(exact_correct_counts=EPOCHS, max_abs_correct_count=0)
                                                         for k in ('train','validation','test')}),
                        **{key:arm for key in ARMS})
        original_curve = [{k:dict(accuracy=.665) for k in ('train','validation','test')}]*EPOCHS
        with TemporaryDirectory() as temp, patch(f'{page.__module__}.read_json', return_value=original_curve):
            data = dict(kather={seed:deepcopy(evidence) for seed in SEEDS})
            page(data, Path(temp), True)
            html = (Path(temp)/'results.html').read_text('utf-8')
            self.assertIn('同权重禁移',html)
            self.assertIn('末轮 VAL 平台',html)
            self.assertIn('在边界及越界区域',html)
            self.assertIn('TRAIN images moving', (Path(temp)/'kather_trajectory.svg').read_text('utf-8'))
            self.assertNotIn('逐图相对槽均值净增', html)
            for seed,r in data['kather'].items():
                r['static_slot_comparison'] = static_fixture(seed)[1]
            page(data,Path(temp),True)
            html = (Path(temp)/'results.html').read_text('utf-8')
            self.assertIn('同权重每槽固定均值正确', html)
            self.assertIn('+0/3 (+0.00 pp)', html)


if __name__ == '__main__':
    unittest.main()
