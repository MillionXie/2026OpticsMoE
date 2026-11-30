import hashlib

import numpy as np
import pytest

from .report_fourier import CORNERS, PAIRS, check_history, checked_audit_predictions, checked_offset_predictions, pair, route_power


def test_epoch_schedule_recomputes_forced_pairs_and_order():
    config = {'expected_counts': {'train': 12, 'val': 2}, 'batch': 4, 'epochs': 2,
              'exploration_epochs': 1, 'exploration_every_n_images': 4}
    rng = np.random.default_rng(37)
    history = []
    for epoch in (1, 2):
        order = rng.permutation(12).astype(np.int64)
        forced = np.full((12, 2), -1, dtype=np.int64)
        if epoch == 1:
            forced[[3, 7, 11]] = PAIRS[:3]
        history.append(dict(epoch=epoch, train_steps=3, train_loss=1., train_n=12, online_train_correct=9,
                            minibatch_order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                            forced_route_sha256=hashlib.sha256(forced.tobytes()).hexdigest(),
                            forced_route_count=3 if epoch == 1 else 0,
                            forced_pair_counts=[1,1,1,0,0,0] if epoch == 1 else [0]*6,
                            validation=dict(n=2,correct=1,accuracy=.5,cross_entropy=1.)))
    assert check_history(history, config, 37) == 6
    history[0]['forced_pair_counts'] = [0,0,0,1,1,1]
    with pytest.raises(ValueError, match='class-blind'):
        check_history(history, config, 37)


def test_different_slots_get_different_power_and_never_amplify():
    slots = np.array([[0,1],[0,1]])
    detector = np.array([[.61,.31,.07,.01],[.64,.26,.07,.03]])
    chosen = detector[:, :2]
    power = chosen/chosen.sum(1, keepdims=True)
    pre = np.pad(power, ((0,0),(0,2)))
    post = pre * np.array([.4,.5,1.,1.])
    arrays = dict(slot_indices=slots, positions=CORNERS[slots], power=power, router_port_energy=detector,
                  dense_power=detector, selected_gate_power=pre, pre_expert_power=pre, transmitted_power=post,
                  router_capture=chosen.sum(1))
    kinds = ['fourier_low','fourier_band','diffraction','diffraction']
    result = route_power(arrays, kinds)
    assert result['selection_count'] == [2,2,0,0]
    assert result['routes'] == {'E1+E2': 2}
    assert result['conditional_transmittance'] == pytest.approx([.4,.5,None,None])
    post[0,0] = pre[0,0] + .01
    with pytest.raises(ValueError, match='Unphysical gain'):
        route_power(arrays, kinds)


def test_fixed_movement_retains_ids_and_exact_displacement(tmp_path):
    reference = tmp_path/'parent'
    reference.mkdir()
    ids, labels = np.array(['a','b']), np.array([0,1])
    slots = np.array([[0,1],[2,0]])
    power = np.full((2,2), .5)
    score = np.array([[.9,.1],[.2,.8]])
    pred = score.argmax(1)
    positions = CORNERS[slots]
    np.savez(reference/'predictions_test.npz', ids=ids, labels=labels, scores=score, predictions=pred,
             positions=positions, slot_indices=slots, power=power)
    shifts = np.array([0.,3.,8.])[:,None,None,None]
    observed = positions + np.where(positions == 0,1.,-1.)*shifts
    fields = dict(ids=ids,labels=labels,scores=np.tile(score,(3,1,1)),predictions=np.tile(pred,(3,1)),
                  positions=observed,power=np.tile(power,(3,1,1)),slots=np.tile(slots,(3,1,1)),
                  case_order=np.array(['0','3','8']))
    metrics = {'shifts': {k: dict(n=2,correct=2,accuracy=1.,cross_entropy=.2) for k in ('0','3','8')}}
    np.savez(tmp_path/'test_predictions.npz', **fields)
    checked_audit_predictions(tmp_path, reference, 'test', metrics)
    observed[2,0,0,0] = 7
    np.savez(tmp_path/'test_predictions.npz', **fields)
    with pytest.raises(ValueError, match='movement'):
        checked_audit_predictions(tmp_path, reference, 'test', metrics)


def test_paired_accuracy_counts_both_corrections_and_new_errors():
    ids, labels = np.array(['a','b','c']), np.array([0,0,1])
    reference = (ids, labels, np.array([False,True,False]))
    treatment = (ids, labels, np.array([True,False,True]))
    result = pair(reference, treatment)
    assert result['net_correct'] == 1 and result['corrected'] == 2 and result['new_errors'] == 1
    assert result['by_label'][1] == {'n': 1, 'corrected': 1, 'new_errors': 0}
    with pytest.raises(ValueError, match='IDs'):
        pair(reference, (ids[::-1], *treatment[1:]))


def test_learned_placements_retain_the_same_slots_power_and_two_replays(tmp_path):
    reference = tmp_path/'parent'
    reference.mkdir()
    ids, labels = np.array(['a','b']), np.array([0,1])
    slots = np.array([[0,1],[2,0]])
    power = np.full((2,2),.5)
    scores = np.array([[.9,.1],[.6,.4]])
    pred = scores.argmax(1)
    corners = CORNERS[slots]
    sign = np.where(corners == 0,1.,-1.)
    np.savez(reference/'predictions_test.npz', ids=ids,labels=labels,scores=scores,predictions=pred,
             positions=corners,slot_indices=slots,power=power)
    result = {'test': {'zero': {}, 'learned': {}}}
    for s in (0,3,8):
        for mode in ('zero','learned'):
            learned = mode == 'learned'
            adjustment = np.zeros_like(corners,dtype=float)
            adjusted_scores = scores.copy()
            if learned:
                adjustment[1,0,0] = 1.25
                adjusted_scores[1] = scores[1,::-1]
            np.savez(tmp_path/f'test_{mode}_{s}px.npz',ids=ids,labels=labels,scores=adjusted_scores,
                     predictions=adjusted_scores.argmax(1),positions=corners+sign*(adjustment+s),slots=slots,power=power)
            result['test'][mode][str(s)] = dict(n=2,correct=2 if learned else 1,accuracy=1. if learned else .5,
                cross_entropy=.2,moved_images=int(learned),moved_ge1px=int(learned),
                max_displacement_px=1.25 if learned else 0.)
    outcome = checked_offset_predictions(tmp_path,reference,result,6.)
    assert all(outcome[str(s)]['corrected'] == 1 and outcome[str(s)]['new_errors'] == 0 for s in (0,3,8))
    result['test']['learned']['8']['moved_images'] = 0
    with pytest.raises(ValueError, match='offset magnitude'):
        checked_offset_predictions(tmp_path,reference,result,6.)
