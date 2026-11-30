import numpy as np
import pytest

from . import position_token_probe as probe
from . import report_position_token_probe as display


def test_position_codes_follow_slot_id_and_guard_against_clipping_mismatch():
    slots = np.array([[0, 3], [3, 0]])
    positions = np.array([[[1., 2.], [250., 249.]], [[250., 249.], [1., 2.]]])
    code = probe.position_features(slots, positions)
    np.testing.assert_array_equal(code[0], code[1])
    np.testing.assert_allclose(code[0], np.r_[1., 0., 0., 1., np.array([1, 2, 0, 0, 0, 0, 4, 5]) / 32])
    positions[0, 0, 0] = -1
    with pytest.raises(ValueError, match="original four corners"):
        probe.position_features(slots, positions)


def test_position_swaps_preserve_ordered_slots_and_never_use_the_same_paired_sample():
    slots = np.array([[3, 0], [0, 3], [3, 0], [1, 2], [3, 0]])
    order = probe.shuffled_indices(slots, 4, within_pairs=True)
    assert sorted(order.tolist()) == list(range(len(slots)))
    np.testing.assert_array_equal(slots[order], slots)
    assert (order[[0, 2, 4]] != [0, 2, 4]).all()
    assert (order[[1, 3]] == [1, 3]).all()
    global_order = probe.shuffled_indices(slots, 4, within_pairs=False)
    assert sorted(global_order.tolist()) == list(range(len(slots)))
    assert (global_order != np.arange(len(slots))).all()


def test_matching_readouts_use_every_ccd_feature_and_have_identical_coefficient_counts():
    rng = np.random.default_rng(1)
    ccd = rng.normal(size=(7, probe.CCD_DIM))
    latent = rng.normal(size=(7, probe.CONTENT_INTERACTIONS))
    position = rng.normal(size=(7, probe.CODE_DIM))
    controls = probe.condition(ccd, latent, latent[:, :probe.CODE_DIM])
    treated = probe.condition(ccd, latent, position)
    assert controls.shape == treated.shape == (7, probe.CCD_DIM + 3 + 64 * 3)
    np.testing.assert_array_equal(controls[:, :probe.CCD_DIM], ccd)
    np.testing.assert_array_equal(treated[:, :probe.CCD_DIM], ccd)
    np.testing.assert_allclose(treated[:, probe.CCD_DIM + 3:probe.CCD_DIM + 6],
                               latent[:, :1] * position)


def test_test_data_cannot_change_training_pca_ridge_coefficients_or_validation_choice():
    rng = np.random.default_rng(31)
    inputs = {part: rng.normal(size=(30, 5)) for part in probe.SPLITS}
    targets = {part: rng.integers(0, 8, size=30) for part in probe.SPLITS}
    original = probe.pc_scores(inputs, 3)
    fit = probe.fit(original, targets)
    inputs["test"] *= -41
    targets["test"] = 7 - targets["test"]
    changed = probe.pc_scores(inputs, 3)
    repeated = probe.fit(changed, targets)
    for part in ("train", "val"):
        np.testing.assert_array_equal(original[part], changed[part])
    assert fit["alpha"] == repeated["alpha"]
    np.testing.assert_array_equal(fit["weights"], repeated["weights"])


def test_frozen_feature_identity_is_enforced_and_report_recounts_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "CCD_DIM", 8)
    monkeypatch.setattr(probe, "CONTENT_INTERACTIONS", 4)
    archive, features, output = (tmp_path / key for key in ("archive", "features", "output"))
    for directory in (archive, features, output):
        directory.mkdir()
    checkpoint = archive / "best_checkpoint.pt"
    checkpoint.write_bytes(b"frozen")
    checkpoint_sha = probe.digest(checkpoint)
    probe.write(archive / "selection_lock.json",
                dict(best_checkpoint_sha256=checkpoint_sha, target_epoch=180, TEST_selection_calls=0,
                     mode="recoverable_offset", source_commit="test-source", selected_epoch=12))
    probe.write(archive / "metadata.json", {"data": {"split": "fixture"}})
    rng = np.random.default_rng(29)
    for part in probe.SPLITS:
        slots = np.tile([1, 3], (24, 1))
        corners = probe.CORNERS[slots]
        positions = corners + rng.uniform(0, 2, size=corners.shape) * np.where(corners == 0, 1., -1.)
        ids = np.array([f"{part}-{i}" for i in range(len(slots))])
        labels = np.arange(len(ids)) % probe.NUM_CLASSES
        np.savez(archive / f"predictions_{part}.npz", ids=ids, labels=labels, slots=slots,
                 positions=positions, predictions=labels)
        np.savez(features / f"features_{part}.npz", ids=ids, labels=labels,
                 ccd_features=rng.normal(size=(len(ids), probe.CCD_DIM)).astype(np.float32))
    manifest = {p.name: probe.digest(p) for p in archive.iterdir()}
    probe.write(archive / "manifest.json", manifest)
    probe.write(features / "metadata.json",
                dict(parent_sha256=checkpoint_sha, parent_manifest_sha256=probe.digest(archive / "manifest.json"),
                     parent_prediction_sha256={s: manifest[f"predictions_{s}.npz"] for s in probe.SPLITS},
                     source_commit="test-feature-source"))
    probe.write(features / "manifest.json", {p.name: probe.digest(p) for p in features.iterdir()})
    result, rows = probe.analyze(archive, features, seed=37)
    assert result["variants"]["ccd_linear"]["parameters"] == (8 + 1) * 8
    np.savez(output / "kather_s37_predictions.npz", **rows)
    probe.write(output / "status.json", {"state": "complete"})
    probe.write(output / "result.json", {"config": {"only_coordinates": False},
                                       "runs": {"kather_s37": result}})
    probe.write(output / "manifest.json", {p.name: probe.digest(p) for p in output.iterdir()})
    page = display.report(display.checked_results(output))
    assert "Kather2016 · 37" in page and "同有序 Top-2 内换码" in page
    with (features / "features_test.npz").open("ab") as handle:
        handle.write(b"bad")
    with pytest.raises(ValueError, match="File identity differs"):
        probe.analyze(archive, features, seed=37)
