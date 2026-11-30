"""Frozen CCD readouts with matched content and position conditioning."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np


TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[2]
SOURCE = TASK / "runs/simulation/corner_offset_recovery_20261129"
FEATURES = TASK / "runs/smoke/position_alignment_20261130"
SPLITS = ("train", "val", "test")
RIDGE = (1e-4, 1e-3, 1e-2, 1e-1, 1., 10.)
CORNERS = np.array([[0, 0], [0, 254], [254, 0], [254, 254]])
SEEDS = (37, 53)
DATASETS = ("kather", "blood")
NUM_CLASSES = 8
CCD_DIM = 784
CONTENT_INTERACTIONS = 64
CODE_DIM = 3


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def assert_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"File identity differs for {path.name}")


def load_inputs(run, feature_dir):
    manifest = read(run / "manifest.json")
    lock = read(run / "selection_lock.json")
    archive_metadata = read(run / "metadata.json")
    assert_digest(run / "best_checkpoint.pt", manifest["best_checkpoint.pt"])
    assert_digest(run / "selection_lock.json", manifest["selection_lock.json"])
    assert_digest(run / "metadata.json", manifest["metadata.json"])
    if (lock["best_checkpoint_sha256"] != manifest["best_checkpoint.pt"]
            or lock["target_epoch"] != 180 or lock["TEST_selection_calls"] != 0
            or lock["mode"] != "recoverable_offset"):
        raise ValueError("Expected a validation-locked recovery checkpoint")
    if feature_dir is not None:
        feature_manifest = read(feature_dir / "manifest.json")
        assert_digest(feature_dir / "metadata.json", feature_manifest["metadata.json"])
        feature_metadata = read(feature_dir / "metadata.json")
        if (feature_metadata["parent_sha256"] != manifest["best_checkpoint.pt"]
                or feature_metadata["parent_manifest_sha256"] != digest(run / "manifest.json")
                or feature_metadata["parent_prediction_sha256"] !=
                {part: manifest[f"predictions_{part}.npz"] for part in SPLITS}):
            raise ValueError("Frozen features do not match the archived checkpoint and data")
    targets, ids, slots, coordinates, features, previous = {}, {}, {}, {}, {}, {}
    for part in SPLITS:
        filename = f"predictions_{part}.npz"
        assert_digest(run / filename, manifest[filename])
        with np.load(run / filename, allow_pickle=False) as archive:
            ids[part] = archive["ids"]
            targets[part] = archive["labels"]
            slots[part] = archive["slots"]
            coordinates[part] = position_features(slots[part], archive["positions"])
            previous[part] = archive["predictions"]
            if (len(np.unique(ids[part])) != len(ids[part])
                    or targets[part].shape != ids[part].shape
                    or targets[part].dtype.kind not in "iu"
                    or np.any((targets[part] < 0) | (targets[part] >= NUM_CLASSES))):
                raise ValueError(f"Invalid sample identities in {part}")
        if feature_dir is not None:
            name = f"features_{part}.npz"
            assert_digest(feature_dir / name, feature_manifest[name])
            with np.load(feature_dir / name, allow_pickle=False) as archive:
                feature = archive["ccd_features"]
                if (not np.array_equal(ids[part], archive["ids"])
                        or not np.array_equal(targets[part], archive["labels"])
                        or feature.shape != (len(ids[part]), CCD_DIM)
                        or feature.dtype != np.float32 or not np.isfinite(feature).all()):
                    raise ValueError(f"Invalid aligned CCD features in {part}")
                features[part] = feature.astype(np.float64)
    provenance = dict(parent_sha256=manifest["best_checkpoint.pt"],
                      parent_manifest_sha256=digest(run / "manifest.json"),
                      parent_training_source=lock["source_commit"],
                      selected_epoch=lock["selected_epoch"], data=archive_metadata["data"],
                      parent_prediction_sha256={s: manifest[f"predictions_{s}.npz"] for s in SPLITS})
    if feature_dir is not None:
        provenance.update(feature_manifest_sha256=digest(feature_dir / "manifest.json"),
                          feature_files_sha256=feature_manifest,
                          feature_source_commit=feature_metadata["source_commit"])
    return targets, ids, slots, coordinates, features, previous, provenance


def position_features(slots, positions):
    """Represent each slot by its presence and its own inward row/column offsets."""
    if (slots.ndim != 2 or slots.shape[1] != 2 or slots.dtype.kind not in "iu"
            or (slots < 0).any() or (slots >= len(CORNERS)).any()
            or (slots[:, 0] == slots[:, 1]).any()
            or positions.shape != (*slots.shape, 2) or not np.isfinite(positions).all()):
        raise ValueError("Expected two distinct selected slots and a finite coordinate per copy")
    corners = CORNERS[slots]
    inward = (positions - corners) * np.where(corners == 0, 1., -1.)
    if (inward < -1e-5).any() or (inward > 32.00001).any():
        raise ValueError("Coordinates disagree with their original four corners and offset limit")
    occupied = np.eye(4, dtype=np.float64)[slots]
    offsets = np.einsum("nsj,nsa->nja", occupied, inward / 32.)
    return np.column_stack((occupied.sum(axis=1), offsets.reshape(-1, 8)))


def standardizer(train):
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    active = std > 1e-8
    return mean, np.divide(1., std, out=np.zeros_like(std), where=active)


def transform(values, scaler):
    mean, inverse_std = scaler
    return (values - mean) * inverse_std


def pc_scores(arrays, dimensions):
    """Standardize and fit a PCA basis on TRAIN, then apply it to all splits."""
    normalizer = standardizer(arrays["train"])
    train = transform(arrays["train"], normalizer)
    _, vectors = np.linalg.eigh(train.T @ train)
    basis = vectors[:, -dimensions:][:, ::-1]
    # Make signs reproducible even when libraries choose opposite eigenvector signs.
    sign = np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(dimensions)])
    basis = basis * sign
    return {s: transform(arrays[s], normalizer) @ basis for s in SPLITS}


def condition(ccd, latent_content, codes):
    interactions = (latent_content[:, :, None] * codes[:, None, :]).reshape(len(ccd), -1)
    return np.column_stack((ccd, codes, interactions))


def shuffled_indices(slots, seed, within_pairs):
    group = 4 * slots[:, 0] + slots[:, 1] if within_pairs else np.zeros(len(slots), dtype=int)
    rng = np.random.default_rng(seed)
    order = np.arange(len(slots))
    for g in np.unique(group):
        members = rng.permutation(np.flatnonzero(group == g))
        order[members] = np.roll(members, 1)
    return order


def fit(arrays, targets):
    """Choose a scalar ridge penalty by VAL count, then squared loss, then larger penalty."""
    scaler = standardizer(arrays["train"])
    train = transform(arrays["train"], scaler)
    val = transform(arrays["val"], scaler)
    target_train = np.eye(NUM_CLASSES, dtype=np.float64)[targets["train"]]
    target_val = np.eye(NUM_CLASSES, dtype=np.float64)[targets["val"]]
    bias = target_train.mean(axis=0)
    count = len(train)
    spectrum, eigenspace = np.linalg.eigh(train.T @ train / count)
    spectrum = spectrum.clip(min=0.)
    right = eigenspace.T @ (train.T @ (target_train - bias) / count)
    weights, best, trials = None, None, []
    for alpha in RIDGE:
        current = eigenspace @ (right / (spectrum + alpha)[:, None])
        logits = val @ current + bias
        correct = int(np.count_nonzero(logits.argmax(axis=1) == targets["val"]))
        loss = float(np.square(logits - target_val).mean())
        trials.append(dict(alpha=alpha, val_correct=correct, val_squared_loss=loss))
        key = correct, -loss, alpha
        if best is None or key > best:
            best, weights = key, current
    return dict(weights=weights, bias=bias, alpha=best[2], scaler=scaler, validation_grid=trials)


def predictions(model, arrays):
    return (transform(arrays, model["scaler"]) @ model["weights"] + model["bias"]).argmax(axis=1)


def metrics(predicted, expected):
    correct = int(np.count_nonzero(predicted == expected))
    return dict(correct=correct, total=len(expected), accuracy=float(correct / len(expected)))


def paired(reference, other, labels):
    before, after = reference == labels, other == labels
    corrected, harmed = int((~before & after).sum()), int((before & ~after).sum())
    return dict(corrected=corrected, new_errors=harmed, net_correct=corrected - harmed,
                prediction_changes=int((reference != other).sum()))


def analyze(run, features, seed):
    targets, ids, slots, coords, ccd, prior, provenance = load_inputs(run, features)
    arms = dict(slot_only={s: coords[s][:, :4] for s in SPLITS}, position_only=coords)
    if features is not None:
        content = pc_scores(ccd, CONTENT_INTERACTIONS)
        route_code = pc_scores(coords, CODE_DIM)
        arms.update(
            ccd_linear=ccd,
            position_additive={s: np.column_stack((ccd[s], route_code[s])) for s in SPLITS},
            content_matched={s: condition(ccd[s], content[s], content[s][:, :CODE_DIM]) for s in SPLITS},
            position_matched={s: condition(ccd[s], content[s], route_code[s]) for s in SPLITS},
        )
    result = dict(provenance=provenance, variants={},
                  locked_optical={s: metrics(prior[s], targets[s]) for s in SPLITS})
    rows = {f"{s}_{field}": table[s] for field, table in (
        ("ids", ids), ("labels", targets), ("locked_optical", prior)) for s in SPLITS}
    models = {}
    for name, arrays in arms.items():
        model = fit(arrays, targets)
        models[name] = model
        width, classes = model["weights"].shape
        summary = {s: metrics(predictions(model, arrays[s]), targets[s]) for s in SPLITS}
        summary.update(alpha=model["alpha"], validation_grid=model["validation_grid"],
                       feature_width=width, parameters=(width + 1) * classes)
        result["variants"][name] = summary
        for part in SPLITS:
            rows[f"{part}_{name}"] = predictions(model, arrays[part])
    for name in ("position_only", "position_additive", "position_matched"):
        if name not in arms:
            continue
        reference = rows[f"test_{name}"]
        entries = {}
        for within_pairs in (False, True):
            order = shuffled_indices(slots["test"], 1711 + seed, within_pairs)
            variant = "within_same_ordered_slots" if within_pairs else "all_samples"
            if name == "position_only":
                array = coords["test"][order]
            elif name == "position_additive":
                array = np.column_stack((ccd["test"], route_code["test"][order]))
            else:
                array = condition(ccd["test"], content["test"], route_code["test"][order])
            pred = predictions(models[name], array)
            rows[f"test_{name}_{variant}"] = pred
            rows[f"test_permutation_{variant}"] = order
            entries[variant] = dict(**metrics(pred, targets["test"]),
                                    **paired(reference, pred, targets["test"]),
                                    coordinate_rows_exchanged=int((order != np.arange(len(order))).sum()),
                                    coordinate_rows_changed=int((coords["test"][order] != coords["test"]).any(axis=1).sum()))
        result["variants"][name]["test_coordinate_swap"] = entries
    if features is not None:
        result["position_vs_matched_content_on_test"] = paired(
            rows["test_content_matched"], rows["test_position_matched"], targets["test"])
    return result, rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=SOURCE)
    cli.add_argument("--features", type=Path, default=FEATURES)
    cli.add_argument("--coordinates-only", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Use a new output directory")
    args.out.mkdir(parents=True)
    config = dict(
        datasets=list(DATASETS), seeds=list(SEEDS), ridge_grid=RIDGE,
        coordinate_fields="4 selected-slot indicators and 8 inward row/column offsets",
        ccd_shape=[28, 28],
        condition="full CCD vector plus 3 codes and 64 x 3 bilinear interactions",
        same_parameter_control="code replaces position PCA with the first 3 CCD PCA scores",
        fit="TRAIN only for PCA, standardization and ridge coefficients",
        select="VAL correct count, then squared loss, then larger ridge penalty",
        test="Previously exposed TEST, used for evaluation after fitting and selection",
        axes="All trained masks and per-image optical router outputs frozen",
        only_coordinates=args.coordinates_only,
        command=[sys.executable, *sys.argv],
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_file_sha256=digest(Path(__file__)),
        environment=dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform()),
    )
    write(args.out / "config.json", config)
    write(args.out / "status.json", {"state": "running"})
    results = {}
    try:
        for dataset in DATASETS:
            for seed in SEEDS:
                name = f"{dataset}_s{seed}"
                run = args.runs / f"{name}_recoverable_offset"
                feats = None if args.coordinates_only else args.features / f"{name}_features"
                result, rows = analyze(run, feats, seed)
                np.savez_compressed(args.out / f"{name}_predictions.npz", **rows)
                results[name] = result
                print(name, {a: v["test"]["correct"] for a, v in result["variants"].items()}, flush=True)
        write(args.out / "result.json", {"config": config, "runs": results})
        write(args.out / "status.json", {"state": "complete"})
        write(args.out / "manifest.json", {
            path.name: digest(path) for path in args.out.iterdir() if path.is_file()
        })
    except Exception as failure:
        write(args.out / "status.json", {"state": "failed", "reason": str(failure)})
        raise


if __name__ == "__main__":
    main()
