#!/usr/bin/env python3
"""Train the StayWeigh state-space-feature + Ridge prototype.

The fixed validation split keeps one capture per repeated mass.  Contiguous
same-mass captures within a session are recorded as one physical placement
batch, and the deterministic split is persisted in split_manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/stayweigh_matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from greybox_model import (
    FeatureConfig,
    extract_or_load_feature_cache,
    feature_calibration_mask,
    regression_metrics,
)


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
DEFAULT_DATASET = (
    WORKSPACE
    / "Data Collecting"
    / "stayweigh_data"
    / "stayweigh_s03_s04_s06_all_captures_20260827.csv"
)
DEFAULT_MANIFEST = HERE / "results" / "split_manifest.json"
EXPECTED_SESSIONS = {"s03", "s04", "s06"}
ORDER_PATTERN = re.compile(r"_o(\d+)_")


def parse_number_list(value: str, cast) -> list:
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def balanced_sample_weights(sessions: np.ndarray, masses: np.ndarray) -> np.ndarray:
    keys = [(str(session), float(mass)) for session, mass in zip(sessions, masses)]
    counts: dict[tuple[str, float], int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    weights = np.asarray([1.0 / counts[key] for key in keys], dtype=float)
    return weights / np.mean(weights)


def fit_ridge(
    features: np.ndarray,
    target: np.ndarray,
    sessions: np.ndarray,
    alpha: float,
) -> dict[str, object]:
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputed = imputer.fit_transform(features)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputed)
    ridge = Ridge(alpha=alpha)
    ridge.fit(
        scaled,
        target,
        sample_weight=balanced_sample_weights(sessions, target),
    )
    return {"imputer": imputer, "scaler": scaler, "ridge": ridge}


def predict_ridge(model: dict[str, object], features: np.ndarray) -> np.ndarray:
    imputed = model["imputer"].transform(features)
    scaled = model["scaler"].transform(imputed)
    return np.asarray(model["ridge"].predict(scaled), dtype=float)


def capture_order(capture_uid: str) -> int:
    match = ORDER_PATTERN.search(capture_uid)
    if not match:
        raise ValueError(f"Cannot read global order from capture_uid: {capture_uid}")
    return int(match.group(1))


def build_contiguous_batch_groups(
    capture_uids: np.ndarray,
    sessions: np.ndarray,
    masses: np.ndarray,
) -> list[dict]:
    groups: list[dict] = []
    for session in sorted(set(sessions.tolist())):
        indices = np.flatnonzero(sessions == session).tolist()
        indices.sort(key=lambda index: capture_order(str(capture_uids[index])))
        current: list[int] = []
        previous_mass: float | None = None
        previous_order: int | None = None

        def finish_group() -> None:
            if not current:
                return
            first_order = capture_order(str(capture_uids[current[0]]))
            last_order = capture_order(str(capture_uids[current[-1]]))
            mass = float(masses[current[0]])
            groups.append(
                {
                    "batch_group_id": (
                        f"{session}_{mass:g}kg_o{first_order:03d}-o{last_order:03d}"
                    ),
                    "session_id": session,
                    "mass_kg": mass,
                    "first_order": first_order,
                    "last_order": last_order,
                    "indices": current.copy(),
                }
            )

        for index in indices:
            mass = float(masses[index])
            order = capture_order(str(capture_uids[index]))
            if current and (
                mass != previous_mass
                or previous_order is None
                or order != previous_order + 1
            ):
                finish_group()
                current = []
            current.append(index)
            previous_mass = mass
            previous_order = order
        finish_group()
    return groups


def dataset_signature(capture_uids: np.ndarray) -> str:
    payload = "\n".join(str(value) for value in capture_uids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_split_manifest(
    manifest: dict,
    capture_uids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    current_uids = set(str(value) for value in capture_uids)
    if manifest.get("dataset_capture_uid_sha256") != dataset_signature(capture_uids):
        raise ValueError(
            "split_manifest.json does not match this dataset. "
            "Use --regenerate-split only if the dataset intentionally changed."
        )
    train_uids = set(manifest["train_capture_uids"])
    validation_uids = set(manifest["validation_capture_uids"])
    if train_uids & validation_uids:
        raise ValueError("Train and validation capture_uids overlap.")
    if train_uids | validation_uids != current_uids:
        raise ValueError("The manifest does not cover every accepted capture exactly once.")
    train_mask = np.array([str(uid) in train_uids for uid in capture_uids], dtype=bool)
    validation_mask = np.array(
        [str(uid) in validation_uids for uid in capture_uids], dtype=bool
    )
    return train_mask, validation_mask


def create_or_load_split_manifest(
    manifest_path: Path,
    dataset_path: Path,
    capture_uids: np.ndarray,
    sessions: np.ndarray,
    masses: np.ndarray,
    source_files: np.ndarray,
    regenerate: bool,
) -> tuple[dict, np.ndarray, np.ndarray]:
    if manifest_path.exists() and not regenerate:
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        train_mask, validation_mask = validate_split_manifest(manifest, capture_uids)
        return manifest, train_mask, validation_mask

    groups = build_contiguous_batch_groups(capture_uids, sessions, masses)
    groups_by_mass: dict[float, list[dict]] = defaultdict(list)
    for group in groups:
        groups_by_mass[float(group["mass_kg"])].append(group)
    zero_count_by_session = {
        session: int(np.sum((sessions == session) & np.isclose(masses, 0.0)))
        for session in sorted(set(sessions.tolist()))
    }
    selected_per_session: dict[str, int] = defaultdict(int)
    validation_indices: list[int] = []
    validation_records: list[dict] = []

    for mass in sorted(groups_by_mass):
        mass_indices = np.flatnonzero(np.isclose(masses, mass))
        if len(mass_indices) < 2:
            continue
        candidates = groups_by_mass[mass]
        if np.isclose(mass, 0.0):
            candidates = [
                group
                for group in candidates
                if zero_count_by_session[group["session_id"]] >= 2
            ]
            if not candidates:
                raise ValueError("No safe empty-bed validation candidate remains.")
        else:
            singleton_groups = [group for group in candidates if len(group["indices"]) == 1]
            if singleton_groups:
                candidates = singleton_groups

        selected_group = min(
            candidates,
            key=lambda group: (
                selected_per_session[group["session_id"]],
                len(group["indices"]),
                group["first_order"],
                group["session_id"],
            ),
        )
        chosen_index = selected_group["indices"][len(selected_group["indices"]) // 2]
        validation_indices.append(chosen_index)
        selected_per_session[selected_group["session_id"]] += 1
        validation_records.append(
            {
                "capture_uid": str(capture_uids[chosen_index]),
                "session_id": str(sessions[chosen_index]),
                "mass_kg": float(masses[chosen_index]),
                "source_file": str(source_files[chosen_index]),
                "batch_group_id": selected_group["batch_group_id"],
                "batch_group_size": len(selected_group["indices"]),
                "batch_group_overlap_with_train": len(selected_group["indices"]) > 1,
            }
        )

    validation_set = set(validation_indices)
    train_indices = [index for index in range(len(capture_uids)) if index not in validation_set]
    if len(validation_indices) != 43 or len(train_indices) != 314:
        raise RuntimeError(
            f"Unexpected split size: train={len(train_indices)}, "
            f"validation={len(validation_indices)}"
        )
    validation_masses = [float(masses[index]) for index in validation_indices]
    if len(set(validation_masses)) != 43:
        raise RuntimeError("Validation does not contain exactly one capture per held-out mass.")

    serializable_groups = []
    for group in groups:
        serializable_groups.append(
            {
                key: value
                for key, value in group.items()
                if key != "indices"
            }
            | {
                "capture_uids": [str(capture_uids[index]) for index in group["indices"]],
                "size": len(group["indices"]),
            }
        )
    overlap_count = sum(
        bool(record["batch_group_overlap_with_train"])
        for record in validation_records
    )
    manifest = {
        "format_version": 1,
        "created_date": "2026-08-28",
        "strategy": (
            "one fixed validation capture per repeated mass; contiguous same-session "
            "same-mass captures recorded as placement batch groups"
        ),
        "dataset_path": str(dataset_path.resolve()),
        "dataset_capture_uid_sha256": dataset_signature(capture_uids),
        "accepted_captures": int(len(capture_uids)),
        "train_captures": len(train_indices),
        "validation_captures": len(validation_indices),
        "future_test_session": "s07",
        "single_capture_mass_kept_in_train": 25.0,
        "validation_selection": (
            "prefer a singleton placement batch; otherwise choose one representative "
            "from the smallest available batch while balancing sessions"
        ),
        "batch_group_overlap_count": overlap_count,
        "batch_group_overlap_warning": (
            "Exact 314/43 sizing requires splitting a multi-capture placement batch "
            "for masses that have no singleton batch. These validation points are "
            "optimistic technical-repeat checks, not independent placement tests."
        ),
        "train_counts_by_session": {
            session: int(
                sum(str(sessions[index]) == session for index in train_indices)
            )
            for session in sorted(set(sessions.tolist()))
        },
        "validation_counts_by_session": {
            session: int(
                sum(str(sessions[index]) == session for index in validation_indices)
            )
            for session in sorted(set(sessions.tolist()))
        },
        "train_capture_uids": [str(capture_uids[index]) for index in train_indices],
        "validation_capture_uids": [
            str(capture_uids[index]) for index in validation_indices
        ],
        "validation_records": validation_records,
        "batch_groups": serializable_groups,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    train_mask, validation_mask = validate_split_manifest(manifest, capture_uids)
    return manifest, train_mask, validation_mask


def zero_calibrate_from_training(
    features: np.ndarray,
    sessions: np.ndarray,
    masses: np.ndarray,
    names: Sequence[str],
    train_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    calibrated = np.asarray(features, dtype=float).copy()
    calibration_mask = feature_calibration_mask(names)
    baselines: dict[str, np.ndarray] = {}
    columns = np.flatnonzero(calibration_mask)
    for session in sorted(set(sessions.tolist())):
        session_mask = sessions == session
        zero_train_mask = session_mask & train_mask & np.isclose(masses, 0.0)
        if not np.any(zero_train_mask):
            raise ValueError(f"Session {session} has no training empty-bed capture.")
        baseline = np.nanmedian(features[zero_train_mask], axis=0)
        baselines[session] = baseline
        rows = np.flatnonzero(session_mask)
        calibrated[np.ix_(rows, columns)] -= baseline[columns]
    return calibrated, baselines, calibration_mask


def select_order_and_alpha(
    features_by_order: dict[int, np.ndarray],
    target: np.ndarray,
    sessions: np.ndarray,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    state_orders: Sequence[int],
    alphas: Sequence[float],
    clip_range: tuple[float, float],
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    scored_validation = validation_mask & (target > 0.0)
    for state_order in state_orders:
        features = features_by_order[state_order]
        for alpha in alphas:
            model = fit_ridge(
                features[train_mask],
                target[train_mask],
                sessions[train_mask],
                alpha,
            )
            prediction = predict_ridge(model, features[scored_validation])
            prediction = np.clip(prediction, *clip_range)
            metrics = regression_metrics(target[scored_validation], prediction)
            rows.append(
                {
                    "state_order": int(state_order),
                    "ridge_alpha": float(alpha),
                    **metrics,
                }
            )
    rows.sort(key=lambda row: (row["mae_kg"], row["state_order"], row["ridge_alpha"]))
    return rows


def metrics_for_ranges(target: np.ndarray, prediction: np.ndarray) -> dict[str, dict]:
    nonzero = target > 0.0
    clinical = (target >= 40.0) & (target <= 90.0)
    return {
        "all": regression_metrics(target, prediction),
        "nonzero": regression_metrics(target[nonzero], prediction[nonzero]),
        "40_to_90_kg": regression_metrics(target[clinical], prediction[clinical]),
    }


def save_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_plot(path: Path, target: np.ndarray, prediction: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(target, prediction, s=35, alpha=0.8, color="#2F75B5")
    axes[0].plot([0, 110], [0, 110], "--", color="#555555", linewidth=1)
    axes[0].set(
        xlabel="True mass (kg)",
        ylabel="Predicted mass (kg)",
        title="Fixed per-mass validation",
    )
    axes[0].set_xlim(0, 110)
    axes[0].set_ylim(0, 110)
    axes[0].grid(alpha=0.2)

    error = prediction - target
    axes[1].axhline(0, color="#555555", linewidth=1)
    axes[1].scatter(target, error, s=35, alpha=0.8, color="#C55A11")
    axes[1].set(xlabel="True mass (kg)", ylabel="Prediction error (kg)", title="Residuals")
    axes[1].grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Common-pole state-space physical features + small Ridge prototype"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--orders", default="4,6,8,10")
    parser.add_argument(
        "--fixed-order",
        type=int,
        default=0,
        help="Use 0 to select state order by validation, or provide a fixed order.",
    )
    parser.add_argument("--alphas", default="0.1,1,10,100,1000")
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--regenerate-split", action="store_true")
    parser.add_argument("--clip-min", type=float, default=0.0)
    parser.add_argument("--clip-max", type=float, default=110.0)
    parser.add_argument("--force-features", action="store_true")
    args = parser.parse_args()

    state_orders = parse_number_list(args.orders, int)
    alphas = parse_number_list(args.alphas, float)
    config = FeatureConfig()
    cache_path = HERE / "cache" / "state_space_features_s03_s04_s06.npz"
    feature_data = extract_or_load_feature_cache(
        args.dataset,
        cache_path,
        state_orders,
        config,
        force=args.force_features,
    )
    capture_uids = np.asarray(feature_data["capture_uid"])
    sessions = np.asarray(feature_data["session_id"])
    target = np.asarray(feature_data["mass_kg"], dtype=float)
    source_files = np.asarray(feature_data["source_file"])
    qualities = np.asarray(feature_data["quality"])
    statuses = np.asarray(feature_data["status"])
    names = list(feature_data["feature_names"])
    raw_features_by_order: dict[int, np.ndarray] = feature_data["features"]

    if set(sessions.tolist()) != EXPECTED_SESSIONS:
        raise ValueError(
            f"Expected sessions {sorted(EXPECTED_SESSIONS)}, got {sorted(set(sessions.tolist()))}"
        )
    failed = np.array([not value.startswith("ok") for value in statuses])
    manifest, train_mask, validation_mask = create_or_load_split_manifest(
        args.split_manifest,
        args.dataset,
        capture_uids,
        sessions,
        target,
        source_files,
        args.regenerate_split,
    )
    print(
        f"accepted captures={len(target)}, train={int(np.sum(train_mask))}, "
        f"validation={int(np.sum(validation_mask))}, features={len(names)}, "
        f"identification failures={int(np.sum(failed))}"
    )
    print(
        f"validation placement-batch overlaps={manifest['batch_group_overlap_count']} "
        "(recorded in split_manifest.json)"
    )

    calibrated_features: dict[int, np.ndarray] = {}
    calibration_baselines: dict[str, np.ndarray] | None = None
    calibration_mask: np.ndarray | None = None
    for state_order in state_orders:
        calibrated, baselines, current_calibration_mask = zero_calibrate_from_training(
            raw_features_by_order[state_order],
            sessions,
            target,
            names,
            train_mask,
        )
        calibrated_features[state_order] = calibrated
        if state_order == args.fixed_order or calibration_baselines is None:
            calibration_baselines = baselines
            calibration_mask = current_calibration_mask

    clip_range = (args.clip_min, args.clip_max)
    search_rows = select_order_and_alpha(
        calibrated_features,
        target,
        sessions,
        train_mask,
        validation_mask,
        state_orders,
        alphas,
        clip_range,
    )
    if args.fixed_order:
        if args.fixed_order not in state_orders:
            raise ValueError("--fixed-order must be present in --orders.")
        best = next(row for row in search_rows if row["state_order"] == args.fixed_order)
        selection_rule = (
            f"state order {args.fixed_order} fixed; Ridge alpha selected on the fixed "
            "one-per-mass validation split"
        )
    else:
        best = search_rows[0]
        selection_rule = "state order and Ridge alpha selected on the fixed validation split"
    selected_order = int(best["state_order"])
    selected_alpha = float(best["ridge_alpha"])
    print(
        f"selected order={selected_order}, alpha={selected_alpha:g}, "
        f"validation MAE={best['mae_kg']:.3f} kg"
    )

    selected_features = calibrated_features[selected_order]
    trained_model = fit_ridge(
        selected_features[train_mask],
        target[train_mask],
        sessions[train_mask],
        selected_alpha,
    )
    raw_validation_prediction = predict_ridge(
        trained_model,
        selected_features[validation_mask],
    )
    clipped_validation_prediction = np.clip(raw_validation_prediction, *clip_range)
    validation_target = target[validation_mask]

    model_dir = HERE / "model"
    result_dir = HERE / "results"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    imputer = trained_model["imputer"]
    scaler = trained_model["scaler"]
    ridge = trained_model["ridge"]
    assert calibration_mask is not None
    model_npz = model_dir / "stayweigh_greybox_state_space_ridge.npz"
    np.savez_compressed(
        model_npz,
        feature_names=np.asarray(names, dtype=str),
        calibration_mask=calibration_mask,
        imputer_statistics=np.asarray(imputer.statistics_, dtype=float),
        scaler_mean=np.asarray(scaler.mean_, dtype=float),
        scaler_scale=np.asarray(scaler.scale_, dtype=float),
        ridge_coefficients=np.asarray(ridge.coef_, dtype=float),
        ridge_intercept=np.asarray(float(ridge.intercept_)),
        training_capture_uids=capture_uids[train_mask],
        validation_capture_uids=capture_uids[validation_mask],
    )

    metrics = {
        "evaluation_protocol": {
            "split_manifest": str(args.split_manifest.resolve()),
            "strategy": manifest["strategy"],
            "selection": selection_rule,
            "train_captures": int(np.sum(train_mask)),
            "validation_captures": int(np.sum(validation_mask)),
            "validation_nonzero_captures": int(
                np.sum(validation_mask & (target > 0.0))
            ),
            "future_test_session": "s07",
            "warning": manifest["batch_group_overlap_warning"],
        },
        "dataset": {
            "path": str(args.dataset.resolve()),
            "accepted_captures": int(len(target)),
            "captures_by_session": {
                session: int(np.sum(sessions == session))
                for session in sorted(set(sessions))
            },
            "identification_failures": int(np.sum(failed)),
        },
        "selected_model": {
            "state_order": selected_order,
            "ridge_alpha": selected_alpha,
            "feature_count": len(names),
            "coefficient_count": len(ridge.coef_) + 1,
            "training_captures": int(np.sum(train_mask)),
            "empty_bed_calibration_required": True,
        },
        "validation_raw": metrics_for_ranges(
            validation_target,
            raw_validation_prediction,
        ),
        "validation_clipped": metrics_for_ranges(
            validation_target,
            clipped_validation_prediction,
        ),
    }
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    model_json = {
        "format_version": 2,
        "model_version": "stayweigh-greybox-ss-ridge-fixed-validation-2026-08-28",
        "model_type": "stable common-pole frequency-domain state-space features + Ridge",
        "status": "research prototype; not for clinical use",
        "feature_config": asdict(config),
        "state_order": selected_order,
        "ridge_alpha": selected_alpha,
        "feature_count": len(names),
        "feature_names": names,
        "calibration_mask": calibration_mask.astype(int).tolist(),
        "training_sessions": sorted(set(sessions[train_mask].tolist())),
        "training_captures": int(np.sum(train_mask)),
        "validation_captures": int(np.sum(validation_mask)),
        "split_manifest_file": "../results/split_manifest.json",
        "output_range_kg": list(clip_range),
        "npz_file": model_npz.name,
        "parameters": {
            "imputer_statistics": np.asarray(imputer.statistics_, dtype=float).tolist(),
            "scaler_mean": np.asarray(scaler.mean_, dtype=float).tolist(),
            "scaler_scale": np.asarray(scaler.scale_, dtype=float).tolist(),
            "ridge_coefficients": np.asarray(ridge.coef_, dtype=float).tolist(),
            "ridge_intercept": float(ridge.intercept_),
        },
        "evaluation_summary": metrics,
    }
    with (model_dir / "stayweigh_greybox_state_space_ridge.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(model_json, handle, ensure_ascii=False, indent=2)

    search_fieldnames = [
        "state_order",
        "ridge_alpha",
        "n",
        "mae_kg",
        "median_absolute_error_kg",
        "rmse_kg",
        "maximum_absolute_error_kg",
        "p90_absolute_error_kg",
        "p95_absolute_error_kg",
        "mean_signed_error_kg",
        "within_10_percent",
        "within_20_percent",
    ]
    save_csv(result_dir / "order_alpha_search.csv", search_fieldnames, search_rows)

    validation_record_by_uid = {
        record["capture_uid"]: record for record in manifest["validation_records"]
    }
    validation_indices = np.flatnonzero(validation_mask)
    prediction_rows = []
    for local_index, dataset_index in enumerate(validation_indices):
        split_record = validation_record_by_uid[str(capture_uids[dataset_index])]
        prediction_rows.append(
            {
                "capture_uid": capture_uids[dataset_index],
                "session_id": sessions[dataset_index],
                "source_file": source_files[dataset_index],
                "quality": qualities[dataset_index],
                "batch_group_id": split_record["batch_group_id"],
                "batch_group_size": split_record["batch_group_size"],
                "batch_group_overlap_with_train": split_record[
                    "batch_group_overlap_with_train"
                ],
                "identification_status": statuses[dataset_index],
                "true_mass_kg": float(target[dataset_index]),
                "predicted_raw_kg": float(raw_validation_prediction[local_index]),
                "predicted_clipped_kg": float(
                    clipped_validation_prediction[local_index]
                ),
                "signed_error_kg": float(
                    clipped_validation_prediction[local_index] - target[dataset_index]
                ),
                "absolute_error_kg": float(
                    abs(clipped_validation_prediction[local_index] - target[dataset_index])
                ),
            }
        )
    save_csv(
        result_dir / "validation_predictions.csv",
        list(prediction_rows[0]),
        prediction_rows,
    )

    group_by_uid = {}
    for group in manifest["batch_groups"]:
        for uid in group["capture_uids"]:
            group_by_uid[uid] = group["batch_group_id"]
    diagnostic_indices = {
        "spectral_fit_mean": names.index("spectral_fit_mean"),
        "spectral_residual_nrmse_mean": names.index("spectral_residual_nrmse_mean"),
        "reflected_pole_fraction": names.index("reflected_pole_fraction"),
        "stable_band_mode_count": names.index("stable_band_mode_count"),
    }
    raw_selected = raw_features_by_order[selected_order]
    diagnostic_rows = []
    for index in range(len(target)):
        diagnostic_rows.append(
            {
                "capture_uid": capture_uids[index],
                "split": "train" if train_mask[index] else "validation",
                "batch_group_id": group_by_uid[str(capture_uids[index])],
                "session_id": sessions[index],
                "mass_kg": float(target[index]),
                "quality": qualities[index],
                "identification_status": statuses[index],
                "nan_feature_count": int(np.sum(~np.isfinite(raw_selected[index]))),
                **{
                    name: float(raw_selected[index, feature_index])
                    for name, feature_index in diagnostic_indices.items()
                },
            }
        )
    save_csv(
        result_dir / "feature_diagnostics.csv",
        list(diagnostic_rows[0]),
        diagnostic_rows,
    )
    nonzero_validation = validation_target > 0.0
    make_plot(
        result_dir / "validation_predictions.png",
        validation_target[nonzero_validation],
        clipped_validation_prediction[nonzero_validation],
    )

    clipped_nonzero = metrics["validation_clipped"]["nonzero"]
    print(
        f"validation nonzero: n={clipped_nonzero['n']}, "
        f"MAE={clipped_nonzero['mae_kg']:.3f} kg, "
        f"RMSE={clipped_nonzero['rmse_kg']:.3f} kg"
    )
    print(f"split manifest: {args.split_manifest}")
    print(f"model: {model_npz}")
    print(f"results: {result_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
