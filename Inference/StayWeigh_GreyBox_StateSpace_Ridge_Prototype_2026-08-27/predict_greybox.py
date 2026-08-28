#!/usr/bin/env python3
"""Run host-side inference from one raw capture and empty-bed calibration captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from greybox_model import (
    FeatureConfig,
    extract_features_for_orders,
    read_raw_capture,
)


HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "model" / "stayweigh_greybox_state_space_ridge.json"


def extract_raw_features(
    capture_path: Path,
    state_order: int,
    config: FeatureConfig,
) -> tuple[np.ndarray, list[str]]:
    drive, outputs = read_raw_capture(capture_path)
    features_by_order, names = extract_features_for_orders(
        drive,
        outputs,
        [state_order],
        config,
    )
    return features_by_order[state_order], names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="StayWeigh common-pole state-space + Ridge host inference"
    )
    parser.add_argument("capture", type=Path, help="Raw 2,000-sample capture CSV")
    parser.add_argument(
        "--zero",
        type=Path,
        action="append",
        required=True,
        help="Empty-bed raw capture CSV; repeat this option for a median calibration.",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    with args.model.open(encoding="utf-8") as handle:
        model = json.load(handle)
    config = FeatureConfig(**model["feature_config"])
    state_order = int(model["state_order"])
    target_features, names = extract_raw_features(args.capture, state_order, config)
    zero_features = []
    for zero_path in args.zero:
        features, zero_names = extract_raw_features(zero_path, state_order, config)
        if zero_names != names:
            raise RuntimeError("Feature schema changed between target and zero captures.")
        zero_features.append(features)
    if names != model["feature_names"]:
        raise RuntimeError("The extractor feature schema does not match the model.")

    zero_baseline = np.nanmedian(np.vstack(zero_features), axis=0)
    calibration_mask = np.asarray(model["calibration_mask"], dtype=bool)
    calibrated = target_features.copy()
    calibrated[calibration_mask] -= zero_baseline[calibration_mask]

    parameters = model["parameters"]
    imputer = np.asarray(parameters["imputer_statistics"], dtype=float)
    scaler_mean = np.asarray(parameters["scaler_mean"], dtype=float)
    scaler_scale = np.asarray(parameters["scaler_scale"], dtype=float)
    coefficients = np.asarray(parameters["ridge_coefficients"], dtype=float)
    intercept = float(parameters["ridge_intercept"])
    prepared = np.where(np.isfinite(calibrated), calibrated, imputer)
    scaled = (prepared - scaler_mean) / np.where(scaler_scale == 0.0, 1.0, scaler_scale)
    raw_prediction = float(intercept + coefficients @ scaled)
    lower, upper = (float(value) for value in model["output_range_kg"])
    clipped_prediction = float(np.clip(raw_prediction, lower, upper))

    fit_index = names.index("spectral_fit_mean")
    reflected_index = names.index("reflected_pole_fraction")
    mode_count_index = names.index("stable_band_mode_count")
    result = {
        "predicted_weight_kg": clipped_prediction,
        "raw_prediction_kg": raw_prediction,
        "spectral_fit_mean": float(target_features[fit_index]),
        "reflected_pole_fraction": float(target_features[reflected_index]),
        "stable_band_mode_count": int(round(target_features[mode_count_index])),
        "zero_calibration_captures": len(zero_features),
        "state_order": state_order,
        "ridge_alpha": float(model["ridge_alpha"]),
        "model_version": model["model_version"],
        "status": "research_prototype_not_clinical",
    }
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(f"예측 무게: {clipped_prediction:.2f} kg")
    print(f"원시 예측: {raw_prediction:.2f} kg")
    print(f"State-Space spectral fit: {result['spectral_fit_mean']:.3f}")
    print(f"안정 pole mode 수: {result['stable_band_mode_count']}")
    print(f"빈 침대 보정 파일: {len(zero_features)}개")
    print("주의: 연구용 프로토타입이며 임상용 모델이 아닙니다.")


if __name__ == "__main__":
    main()
