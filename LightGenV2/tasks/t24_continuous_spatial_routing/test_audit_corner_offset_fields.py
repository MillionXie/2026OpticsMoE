import hashlib
import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

from . import audit_corner_offset_fields as audit
from .test_report_corner_offset import predictions


class TestEntranceFieldAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.renderer = audit.model.SpatialRoutingLG('fixed').cpu().eval()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.a = torch.zeros(1, 224, 224)
        self.a[0, 7, 19] = 1.
        self.anchors = torch.tensor([[0., 254.], [254., 0.]])
        self.gates = torch.tensor([.75, .25])

    def test_integer_offsets_at_opposite_edges_preserve_axis_and_sign(self):
        positions = self.anchors + torch.tensor([[3., -5.], [-8., 2.]])
        fields = audit.measure_field(self.renderer, self.a, positions, self.anchors, self.gates)
        for beam, expected_anchor, delta in zip(fields['beams'], [[7, 273], [261, 19]], [[3, -5], [-8, 2]]):
            np.testing.assert_allclose(beam['centroid_zero_yx_px'], expected_anchor, atol=1e-12)
            np.testing.assert_allclose(beam['centroid_delta_yx_px'], delta, atol=1e-12)
            np.testing.assert_allclose(beam['centroid_minus_commanded_yx_px'], [0, 0], atol=1e-12)
        np.testing.assert_allclose(fields['coherent_pair']['centroid_delta_yx_px'],
                                   np.average([[3, -5], [-8, 2]], axis=0, weights=[.75, .25]), atol=1e-6)
        self.assertAlmostEqual(fields['coherent_pair']['intensity_total_variation'], 1.)

    def test_fractional_command_not_substituted_for_intensity_centroid(self):
        positions = self.anchors + torch.tensor([[1.25, -6.], [-6., 1.75]])
        beams = audit.measure_field(self.renderer, self.a, positions, self.anchors, self.gates)['beams']
        # The field interpolates amplitudes, then squares. 0.25 deposits
        # 0.25²/(0.25²+0.75²) = 0.10 of a one-pixel impulse in the next pixel.
        np.testing.assert_allclose(beams[0]['centroid_delta_yx_px'], [1.1, -6], atol=1e-6)
        np.testing.assert_allclose(beams[1]['centroid_delta_yx_px'], [-6, 1.9], atol=1e-6)

    def test_zero_displacement_exact_and_zero_power_undefined(self):
        fields = audit.measure_field(self.renderer, self.a, self.anchors, self.anchors, self.gates)
        for field in [*fields['beams'], fields['coherent_pair']]:
            self.assertEqual(field['centroid_delta_yx_px'], [0., 0.])
            self.assertEqual(field['intensity_total_variation'], 0.)
        with self.assertRaisesRegex(ValueError, 'positive finite power'):
            audit.measure_field(self.renderer, self.a * 0, self.anchors, self.anchors, self.gates)

    def test_overlap_replays_actual_coherent_superposition(self):
        a = torch.ones_like(self.a)
        base = torch.tensor([[0., 0.], [0., 254.]])
        pos = base + torch.tensor([[0., 32.], [0., -32.]])
        fields = audit.measure_field(self.renderer, a, pos, base, self.gates)
        # Independent analytic 1D solution for the horizontal cross section.
        def profile(x1, x2):
            x = np.zeros(478)
            x[x1:x1+224] += np.sqrt(.75)
            x[x2:x2+224] += np.sqrt(.25)
            return x**2 / (x**2).sum()
        before, after = profile(0, 254), profile(32, 222)
        expected = np.abs(after - before).sum() / 2
        self.assertAlmostEqual(fields['coherent_pair']['intensity_total_variation'], expected, places=5)
        self.assertAlmostEqual(fields['coherent_pair']['centroid_on_yx_px'][1], np.arange(478) @ after, places=4)

    def test_example_requires_same_test_id_label_and_outcome(self):
        archived = predictions()
        distance = audit.verify_predictions(archived, 'offset', len(archived['ids'])).max(axis=1)
        row = dict(seed=37, id='a', label=0, split_index=0, outcome='corrected')
        self.assertEqual(audit.check_example(row, archived, distance), (0, 1))
        for wrong in [dict(id='b'), dict(label=5), dict(outcome='both_wrong'), dict(split_index=-1)]:
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                audit.check_example({**row, **wrong}, archived, distance)

    def test_figure_selection_preserves_mistakes_and_handles_empty_groups(self):
        rows = [dict(seed=37, id=id_, outcome=effect) for id_, effect in
                [('a', 'both_correct'), ('b', 'harmed'), ('c', 'corrected')]]
        rows.append(dict(seed=53, id='d', outcome='both_wrong'))
        self.assertEqual(audit.figure_examples(rows), {(37, 'b'), (37, 'c'), (53, 'd')})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            no_examples = audit.entrance_figure('blood', [], root)
            svg = ET.parse(root / no_examples['file']).getroot()
            self.assertIn('No selected TEST image', ''.join(svg.itertext()))
            self.assertEqual(no_examples['seeds_without_moved_example'], [37, 53])
            self.assertFalse(svg.findall('.//{http://www.w3.org/2000/svg}image'))

    def test_identical_pair_draws_explicit_no_difference(self):
        fields, pair = audit.measure_field(self.renderer, self.a, self.anchors, self.anchors,
                                           self.gates, return_pair=True)
        for b, slot in zip(fields['beams'], [2, 3]):
            b['corner_slot_1based'] = slot
        fields.update(seed=37, id='synthetic-no-difference-unit-test', outcome='both_correct',
                      class_name='a', predicted_class_zero='a', predicted_class_on='a')
        with tempfile.TemporaryDirectory() as folder:
            row = (fields, np.zeros((5, 5, 3), dtype=np.uint8), pair)
            info = audit.entrance_figure('kather', [row], Path(folder))
            svg = ET.parse(Path(folder, info['file'])).getroot()
            self.assertIn('Identical intensities', ''.join(svg.itertext()))
            self.assertIn('No moved TEST example selected for seed 53', ''.join(svg.itertext()))

    def test_full_pack_and_two_seed_identity_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images, report, runs = [root / s for s in ('images', 'report', 'runs')]
            for p in (images, report, runs):
                p.mkdir()
            draw = dict(id='a', label=0, split_index=0, outcome='corrected')
            selected = {ds: [dict(draw, seed=s) for s in audit.SEEDS] for ds in audit.DATA_CONFIG}
            audit.write_json(report / 'example_selection.json', selected)
            image_manifest = dict(split='test', selection_sha256=audit.sha(report / 'example_selection.json'), datasets={})
            report_data = dict(datasets={}, source_commit='test-fixture')
            sources = {Path(m.__file__).resolve().relative_to(audit.REPO).as_posix(): audit.sha(Path(m.__file__))
                       for m in (audit.model, audit.models)}
            for ds, cfg_name in audit.DATA_CONFIG.items():
                config = audit.read_json(audit.TASK / 'configs' / (cfg_name + '.json'))
                px = np.arange(7*5*3, dtype='uint8').reshape(1, 7, 5, 3)
                digest = hashlib.sha256(px[0].tobytes()).hexdigest()
                path = images / f'{ds}.npz'
                np.savez(path, images=px, ids=['a'], labels=[0], split_indices=[0], pixel_sha256=[digest],
                         source_archive_sha256=config['source_archive_sha256'])
                image_manifest['datasets'][ds] = dict(
                    file=path.name, file_sha256=audit.sha(path), image_shape=list(px.shape),
                    rows=[dict(id='a', label=0, split_index=0, pixel_sha256=digest)],
                    index_sha256=config['index_sha256'], raw_cache_sha256=config['raw_cache_sha256'],
                    data_manifest_sha256=config['manifest_sha256'], source_archive_sha256=config['source_archive_sha256'])
                entries = []
                for seed in audit.SEEDS:
                    run = runs / f'{ds}_s{seed}_offset'
                    run.mkdir()
                    (run / 'best_checkpoint.pt').write_bytes(b'test checkpoint identity binding')
                    np.savez(run / 'predictions_test.npz', **predictions())
                    hashes = {n: audit.sha(run / n) for n in ('best_checkpoint.pt', 'predictions_test.npz')}
                    audit.write_json(run / 'manifest.json', hashes)
                    entries.append(dict(directory=run.name, seed=seed, mode='offset', artifact_sha256=hashes,
                                        source_sha256=sources, source_commit='test-fixture',
                                        data=dict(counts=dict(test=6), classes=list('abcdefgh'))))
                report_data['datasets'][ds] = dict(runs=entries)
            audit.write_json(report / 'results.json', report_data)
            audit.write_json(images / 'manifest.json', image_manifest)
            audit.write_json(report / 'examples_transfer.json', dict(
                selection_sha256=image_manifest['selection_sha256'], remote_local_manifest_sha256=audit.sha(images / 'manifest.json')))
            result = audit.run_audit(report, runs, images, root / 'figures')
            self.assertEqual({(x['dataset'], x['seed']) for x in result['examples']},
                             {(ds, seed) for ds in audit.DATA_CONFIG for seed in audit.SEEDS})
            self.assertTrue(all(len(x['beams']) == 2 and x['outcome'] == 'corrected' for x in result['examples']))
            for ds, figure in result['figures'].items():
                file = root / 'figures' / figure['file']
                self.assertEqual(figure['sha256'], audit.sha(file))
                self.assertEqual(figure['seed_id_pairs'], [(37, 'a'), (53, 'a')])
                svg = ET.parse(file).getroot()
                labels = ''.join(svg.itertext())
                self.assertIn('ON − OFF · intensity difference', labels)
                self.assertIn('Single-copy centroid shifts (dy, dx)', labels)
                self.assertIn('fraction of total entrance power per pixel', labels)
                self.assertGreaterEqual(len(svg.findall('.//{http://www.w3.org/2000/svg}image')), 8)
            image_manifest['datasets']['blood']['rows'][0]['pixel_sha256'] = 'incorrect'
            with self.assertRaisesRegex(ValueError, 'pixels differ'):
                audit.checked_images(images, 'blood', image_manifest['datasets']['blood'], selected['blood'])


if __name__ == '__main__':
    unittest.main()
