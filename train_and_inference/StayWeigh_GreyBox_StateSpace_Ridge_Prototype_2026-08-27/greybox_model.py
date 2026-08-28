"""StayWeigh grey-box state-space feature extraction and Ridge utilities.

This is a host-side research prototype.  For each capture it estimates the four
drive-to-sensor frequency responses, fits one stable low-order common-pole SIMO
transfer model, and treats that rational model as a state-space realization.
Only realization-invariant summaries (poles, damping, fitted frequency response,
and residuals) are exposed to the weight regressor; raw A/B/C matrices are not.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np


@dataclass(frozen=True)
class FeatureConfig:
    extractor_version: str = "common-pole-frf-v2"
    sample_rate_hz: int = 2000
    pre_samples: int = 100
    chirp_samples: int = 1800
    maximum_modes: int = 5
    identification_ridge: float = 1.0e-6
    frf_regularization: float = 1.0e-4
    fft_samples: int = 4096
    identification_stride_bins: int = 10
    denominator_iterations: int = 4
    maximum_pole_radius: float = 0.995
    analysis_band_low_hz: float = 80.0
    analysis_band_high_hz: float = 700.0
    frequency_grid_hz: tuple[float, ...] = (
        100.0,
        150.0,
        220.0,
        300.0,
        400.0,
        520.0,
        650.0,
    )


@dataclass
class Capture:
    capture_uid: str
    session_id: str
    mass_kg: float
    source_file: str
    quality: str
    drive_dac: np.ndarray
    outputs: np.ndarray


@dataclass
class EmpiricalFrequencyResponse:
    frequencies_hz: np.ndarray
    response: np.ndarray
    weights: np.ndarray


@dataclass
class CommonPoleModel:
    denominator: np.ndarray
    numerators: np.ndarray
    poles: np.ndarray
    reflected_poles: int
    spectral_fit: np.ndarray
    spectral_nrmse: np.ndarray


def feature_names(config: FeatureConfig) -> list[str]:
    names: list[str] = []
    for channel in range(1, 5):
        names.append(f"spectral_fit_ch{channel}")
    names.append("spectral_fit_mean")
    for channel in range(1, 5):
        names.append(f"spectral_residual_nrmse_ch{channel}")
    names.extend(
        [
            "spectral_residual_nrmse_mean",
            "reflected_pole_fraction",
            "stable_band_mode_count",
        ]
    )
    for frequency in config.frequency_grid_hz:
        frequency_label = int(round(frequency))
        for channel in range(1, 5):
            names.append(f"frf_{frequency_label:03d}hz_log_gain_ch{channel}")
        for channel in range(2, 5):
            names.append(f"frf_{frequency_label:03d}hz_log_ratio_ch{channel}_to_ch1")
    for mode in range(1, config.maximum_modes + 1):
        prefix = f"mode_{mode:02d}"
        names.extend(
            [
                f"{prefix}_present",
                f"{prefix}_frequency_hz",
                f"{prefix}_damping_ratio",
                f"{prefix}_pole_radius",
            ]
        )
        for channel in range(1, 5):
            names.append(f"{prefix}_log_gain_ch{channel}")
        for channel in range(2, 5):
            names.append(f"{prefix}_log_ratio_ch{channel}_to_ch1")
    return names


def feature_calibration_mask(names: Sequence[str]) -> np.ndarray:
    """Return features that should be expressed relative to an empty-bed capture."""

    quality_tokens = (
        "_present",
        "spectral_fit",
        "nrmse",
        "reflected_pole_fraction",
        "stable_band_mode_count",
    )
    return np.array(
        [not any(token in name for token in quality_tokens) for name in names],
        dtype=bool,
    )


def estimate_empirical_frequency_response(
    drive_dac: np.ndarray,
    outputs: np.ndarray,
    config: FeatureConfig,
) -> EmpiricalFrequencyResponse:
    drive_dac = np.asarray(drive_dac, dtype=float)
    outputs = np.asarray(outputs, dtype=float)
    expected_samples = config.pre_samples + config.chirp_samples
    if drive_dac.ndim != 1 or outputs.ndim != 2 or outputs.shape[1] != 4:
        raise ValueError("Expected drive shape (N,) and output shape (N, 4).")
    if len(drive_dac) < expected_samples or len(outputs) < expected_samples:
        raise ValueError("The capture does not contain PRE + CHIRP samples.")

    input_signal = drive_dac - np.median(drive_dac[: config.pre_samples])
    output_signal = outputs - np.median(outputs[: config.pre_samples], axis=0)
    input_fft = np.fft.rfft(input_signal, n=config.fft_samples)
    output_fft = np.fft.rfft(output_signal, n=config.fft_samples, axis=0)
    frequencies = np.fft.rfftfreq(config.fft_samples, d=1.0 / config.sample_rate_hz)
    selected = (frequencies >= config.analysis_band_low_hz) & (
        frequencies <= config.analysis_band_high_hz
    )
    frequencies = frequencies[selected]
    input_fft = input_fft[selected]
    output_fft = output_fft[selected]
    input_power = np.abs(input_fft) ** 2
    regularization = config.frf_regularization * max(float(np.max(input_power)), 1.0)
    response = (
        output_fft * np.conj(input_fft)[:, None] / (input_power[:, None] + regularization)
    )
    weights = np.sqrt(input_power / (input_power + regularization))
    stride = max(1, config.identification_stride_bins)
    return EmpiricalFrequencyResponse(
        frequencies_hz=frequencies[::stride],
        response=response[::stride],
        weights=weights[::stride],
    )


def _complex_real_ridge(
    design: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    strength: float,
) -> np.ndarray:
    weighted_design = design * weights[:, None]
    weighted_target = target * weights
    real_design = np.vstack([weighted_design.real, weighted_design.imag])
    real_target = np.concatenate([weighted_target.real, weighted_target.imag])
    gram = real_design.T @ real_design
    scale = max(float(np.trace(gram) / max(1, len(gram))), 1.0)
    regularized = gram + strength * scale * np.eye(len(gram))
    return np.linalg.solve(regularized, real_design.T @ real_target)


def _fit_common_pole_model(
    empirical: EmpiricalFrequencyResponse,
    state_order: int,
    config: FeatureConfig,
) -> CommonPoleModel:
    frequencies = empirical.frequencies_hz
    measured = empirical.response
    weights = empirical.weights
    q_value = np.exp(-2j * np.pi * frequencies / config.sample_rate_hz)
    denominator_terms = np.column_stack(
        [q_value**power for power in range(1, state_order + 1)]
    )
    numerator_terms = np.column_stack(
        [q_value**power for power in range(state_order + 1)]
    )
    denominator_tail = np.zeros(state_order, dtype=float)
    parameter_count = state_order + 4 * (state_order + 1)

    for _ in range(config.denominator_iterations):
        previous_denominator = 1.0 + denominator_terms @ denominator_tail
        design_blocks = []
        target_blocks = []
        weight_blocks = []
        for channel in range(4):
            design = np.zeros((len(frequencies), parameter_count), dtype=complex)
            design[:, :state_order] = measured[:, channel, None] * denominator_terms
            start = state_order + channel * (state_order + 1)
            design[:, start : start + state_order + 1] = -numerator_terms
            design_blocks.append(design)
            target_blocks.append(-measured[:, channel])
            weight_blocks.append(weights / np.maximum(np.abs(previous_denominator), 0.1))
        parameters = _complex_real_ridge(
            np.vstack(design_blocks),
            np.concatenate(target_blocks),
            np.concatenate(weight_blocks),
            config.identification_ridge,
        )
        denominator_tail = parameters[:state_order]

    raw_poles = np.roots(np.concatenate([[1.0], denominator_tail]))
    stable_poles = raw_poles.astype(complex).copy()
    reflected_poles = 0
    for index, pole in enumerate(stable_poles):
        radius = float(abs(pole))
        if radius >= config.maximum_pole_radius:
            new_radius = min(config.maximum_pole_radius, config.maximum_pole_radius / radius)
            stable_poles[index] = new_radius * np.exp(1j * np.angle(pole))
            reflected_poles += 1
    denominator = np.poly(stable_poles).real
    denominator /= denominator[0]
    denominator_response = numerator_terms @ denominator

    numerators = []
    for channel in range(4):
        numerator = _complex_real_ridge(
            numerator_terms,
            measured[:, channel] * denominator_response,
            weights,
            config.identification_ridge,
        )
        numerators.append(numerator)
    numerators_array = np.asarray(numerators, dtype=float)
    fitted = (numerator_terms @ numerators_array.T) / denominator_response[:, None]
    residual_nrmse = np.sqrt(np.mean(np.abs(fitted - measured) ** 2, axis=0)) / (
        np.sqrt(np.mean(np.abs(measured) ** 2, axis=0)) + 1.0e-9
    )
    spectral_fit = np.clip(1.0 - residual_nrmse, -5.0, 1.0)
    return CommonPoleModel(
        denominator=denominator,
        numerators=numerators_array,
        poles=stable_poles,
        reflected_poles=reflected_poles,
        spectral_fit=spectral_fit,
        spectral_nrmse=residual_nrmse,
    )


def _model_response(
    model: CommonPoleModel,
    frequencies_hz: np.ndarray,
    sample_rate_hz: float,
) -> np.ndarray:
    frequencies_hz = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
    q_value = np.exp(-2j * np.pi * frequencies_hz / sample_rate_hz)
    powers = np.column_stack(
        [q_value**power for power in range(len(model.denominator))]
    )
    return (powers @ model.numerators.T) / (powers @ model.denominator)[:, None]


def _gain_features(response: np.ndarray) -> list[float]:
    magnitude = np.maximum(np.abs(response), 1.0e-9)
    values = np.log1p(magnitude).tolist()
    reference = magnitude[0]
    values.extend(np.log(magnitude[1:] / reference).clip(-12.0, 12.0).tolist())
    return [float(value) for value in values]


def extract_features_from_model(
    model: CommonPoleModel,
    state_order: int,
    config: FeatureConfig,
) -> tuple[np.ndarray, list[str]]:
    mode_candidates: list[tuple[float, float, float, complex]] = []
    for pole in model.poles:
        radius = float(abs(pole))
        angle = float(np.angle(pole))
        if angle <= 1.0e-6 or radius <= 0.0 or radius >= 1.0:
            continue
        frequency_hz = angle * config.sample_rate_hz / (2.0 * np.pi)
        if not (config.analysis_band_low_hz <= frequency_hz <= config.analysis_band_high_hz):
            continue
        log_radius = math.log(max(radius, 1.0e-12))
        damping = -log_radius / math.sqrt(log_radius**2 + angle**2)
        mode_candidates.append((frequency_hz, damping, radius, pole))
    mode_candidates.sort(key=lambda item: item[0])

    values: list[float] = []
    values.extend(float(value) for value in model.spectral_fit)
    values.append(float(np.mean(model.spectral_fit)))
    values.extend(float(value) for value in model.spectral_nrmse)
    values.extend(
        [
            float(np.mean(model.spectral_nrmse)),
            float(model.reflected_poles / state_order),
            float(len(mode_candidates)),
        ]
    )
    fixed_response = _model_response(
        model,
        np.asarray(config.frequency_grid_hz),
        config.sample_rate_hz,
    )
    for response in fixed_response:
        values.extend(_gain_features(response))

    for index in range(config.maximum_modes):
        if index >= len(mode_candidates):
            values.extend([0.0] * 11)
            continue
        frequency_hz, damping, radius, _ = mode_candidates[index]
        response = _model_response(
            model,
            np.asarray([frequency_hz]),
            config.sample_rate_hz,
        )[0]
        values.extend([1.0, frequency_hz, damping, radius])
        values.extend(_gain_features(response))

    names = feature_names(config)
    result = np.asarray(values, dtype=float)
    if result.shape != (len(names),):
        raise RuntimeError(f"Feature shape mismatch: {result.shape} vs {len(names)}")
    result[~np.isfinite(result)] = np.nan
    return result, names


def extract_features_for_orders(
    drive_dac: np.ndarray,
    outputs: np.ndarray,
    state_orders: Sequence[int],
    config: FeatureConfig,
) -> tuple[dict[int, np.ndarray], list[str]]:
    state_orders = tuple(sorted(set(int(order) for order in state_orders)))
    empirical = estimate_empirical_frequency_response(drive_dac, outputs, config)
    results: dict[int, np.ndarray] = {}
    names: list[str] | None = None
    for state_order in state_orders:
        model = _fit_common_pole_model(empirical, state_order, config)
        features, current_names = extract_features_from_model(
            model,
            state_order,
            config,
        )
        if names is None:
            names = current_names
        elif names != current_names:
            raise RuntimeError("Feature names changed between state orders.")
        results[state_order] = features
    assert names is not None
    return results, names


def iter_accepted_captures(combined_csv: Path | str) -> Iterator[Capture]:
    combined_csv = Path(combined_csv)
    with combined_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        columns = {name: index for index, name in enumerate(header)}
        required = [
            "capture_uid",
            "session_id",
            "mass_kg",
            "source_file",
            "quality",
            "accepted",
            "sample_index",
            "drive_dac",
            "a1_reference",
            "a2_sensor1",
            "a3_sensor2",
            "a4_sensor3",
        ]
        missing = [name for name in required if name not in columns]
        if missing:
            raise ValueError(f"Missing columns: {', '.join(missing)}")

        current_uid: str | None = None
        current_metadata: dict[str, str] | None = None
        drive_values: list[float] = []
        output_values: list[list[float]] = []
        expected_index = 0

        def finish_capture() -> Capture | None:
            nonlocal drive_values, output_values, expected_index, current_metadata
            if current_metadata is None or current_metadata["accepted"] != "1":
                drive_values = []
                output_values = []
                expected_index = 0
                return None
            if expected_index != 2000:
                raise ValueError(
                    f"{current_metadata['capture_uid']} has {expected_index} samples, expected 2000."
                )
            capture = Capture(
                capture_uid=current_metadata["capture_uid"],
                session_id=current_metadata["session_id"],
                mass_kg=float(current_metadata["mass_kg"]),
                source_file=current_metadata["source_file"],
                quality=current_metadata["quality"],
                drive_dac=np.asarray(drive_values, dtype=float),
                outputs=np.asarray(output_values, dtype=float),
            )
            drive_values = []
            output_values = []
            expected_index = 0
            return capture

        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(f"Line {line_number} has {len(row)} columns, expected {len(header)}.")
            uid = row[columns["capture_uid"]]
            if uid != current_uid:
                completed = finish_capture()
                if completed is not None:
                    yield completed
                current_uid = uid
                current_metadata = {
                    "capture_uid": uid,
                    "session_id": row[columns["session_id"]],
                    "mass_kg": row[columns["mass_kg"]],
                    "source_file": row[columns["source_file"]],
                    "quality": row[columns["quality"]],
                    "accepted": row[columns["accepted"]],
                }
            if current_metadata is None or current_metadata["accepted"] != "1":
                continue
            sample_index = int(row[columns["sample_index"]])
            if sample_index != expected_index:
                raise ValueError(
                    f"{uid} sample index {sample_index}, expected {expected_index}."
                )
            expected_index += 1
            drive_values.append(float(row[columns["drive_dac"]]))
            output_values.append(
                [
                    float(row[columns["a1_reference"]]),
                    float(row[columns["a2_sensor1"]]),
                    float(row[columns["a3_sensor2"]]),
                    float(row[columns["a4_sensor3"]]),
                ]
            )
        completed = finish_capture()
        if completed is not None:
            yield completed


def read_raw_capture(raw_csv: Path | str) -> tuple[np.ndarray, np.ndarray]:
    raw_csv = Path(raw_csv)
    with raw_csv.open(newline="", encoding="utf-8-sig") as handle:
        lines = list(csv.reader(handle))
    raw_header = [
        "index",
        "time_us",
        "drive_dac",
        "a1_reference",
        "a2_sensor1",
        "a3_sensor2",
        "a4_sensor3",
    ]
    header_index = next(
        (index for index, row in enumerate(lines) if row == raw_header),
        None,
    )
    if header_index is None:
        raise ValueError(f"Raw data header not found in {raw_csv}")
    data_rows = []
    for row in lines[header_index + 1 :]:
        if row and row[0] == "#END":
            break
        if not row:
            continue
        data_rows.append(row)
    if len(data_rows) != 2000:
        raise ValueError(f"{raw_csv} has {len(data_rows)} samples, expected 2000.")
    data = np.asarray(data_rows, dtype=float)
    if not np.array_equal(data[:, 0].astype(int), np.arange(2000)):
        raise ValueError(f"{raw_csv} sample indices are not contiguous.")
    return data[:, 2], data[:, 3:7]


def extract_or_load_feature_cache(
    combined_csv: Path | str,
    cache_path: Path | str,
    state_orders: Sequence[int],
    config: FeatureConfig,
    force: bool = False,
) -> dict[str, np.ndarray | list[str] | dict[int, np.ndarray]]:
    combined_csv = Path(combined_csv)
    cache_path = Path(cache_path)
    state_orders = tuple(sorted(set(int(order) for order in state_orders)))
    config_json = json.dumps(asdict(config), sort_keys=True)
    source_stat = combined_csv.stat()
    source_signature = f"{source_stat.st_size}:{source_stat.st_mtime_ns}"

    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=False) as cached:
            cached_orders = tuple(int(value) for value in cached["state_orders"])
            if (
                cached["config_json"].item() == config_json
                and cached["source_signature"].item() == source_signature
                and cached_orders == state_orders
            ):
                return {
                    "capture_uid": cached["capture_uid"],
                    "session_id": cached["session_id"],
                    "mass_kg": cached["mass_kg"],
                    "source_file": cached["source_file"],
                    "quality": cached["quality"],
                    "status": cached["status"],
                    "feature_names": cached["feature_names"].tolist(),
                    "features": {
                        order: cached[f"features_order_{order}"] for order in state_orders
                    },
                }

    capture_uids: list[str] = []
    session_ids: list[str] = []
    masses: list[float] = []
    source_files: list[str] = []
    qualities: list[str] = []
    statuses: list[str] = []
    feature_rows: dict[int, list[np.ndarray]] = {order: [] for order in state_orders}
    names = feature_names(config)

    for capture_index, capture in enumerate(iter_accepted_captures(combined_csv), start=1):
        try:
            extracted, current_names = extract_features_for_orders(
                capture.drive_dac,
                capture.outputs,
                state_orders,
                config,
            )
            if current_names != names:
                raise RuntimeError("Unexpected feature name mismatch.")
            status = "ok"
        except Exception as error:  # Keep failed identifications visible to the regressor.
            extracted = {
                order: np.full(len(names), np.nan, dtype=float) for order in state_orders
            }
            status = f"failed:{type(error).__name__}:{error}"
        capture_uids.append(capture.capture_uid)
        session_ids.append(capture.session_id)
        masses.append(capture.mass_kg)
        source_files.append(capture.source_file)
        qualities.append(capture.quality)
        statuses.append(status)
        for order in state_orders:
            feature_rows[order].append(extracted[order])
        if capture_index == 1 or capture_index % 25 == 0:
            print(f"feature extraction: {capture_index} captures", flush=True)

    arrays = {order: np.vstack(feature_rows[order]) for order in state_orders}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "config_json": np.array(config_json),
        "source_signature": np.array(source_signature),
        "state_orders": np.asarray(state_orders, dtype=int),
        "capture_uid": np.asarray(capture_uids, dtype=str),
        "session_id": np.asarray(session_ids, dtype=str),
        "mass_kg": np.asarray(masses, dtype=float),
        "source_file": np.asarray(source_files, dtype=str),
        "quality": np.asarray(qualities, dtype=str),
        "status": np.asarray(statuses, dtype=str),
        "feature_names": np.asarray(names, dtype=str),
    }
    for order, array in arrays.items():
        payload[f"features_order_{order}"] = array
    np.savez_compressed(cache_path, **payload)
    return {
        "capture_uid": payload["capture_uid"],
        "session_id": payload["session_id"],
        "mass_kg": payload["mass_kg"],
        "source_file": payload["source_file"],
        "quality": payload["quality"],
        "status": payload["status"],
        "feature_names": names,
        "features": arrays,
    }


def zero_calibrate_features(
    features: np.ndarray,
    sessions: np.ndarray,
    masses: np.ndarray,
    names: Sequence[str],
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    calibrated = np.asarray(features, dtype=float).copy()
    mask = feature_calibration_mask(names)
    baselines: dict[str, np.ndarray] = {}
    for session in sorted(set(sessions.tolist())):
        session_mask = sessions == session
        zero_mask = session_mask & np.isclose(masses, 0.0)
        if not np.any(zero_mask):
            raise ValueError(f"Session {session} has no accepted empty-bed capture.")
        baseline = np.nanmedian(features[zero_mask], axis=0)
        baselines[session] = baseline
        calibrated[np.ix_(session_mask, mask)] -= baseline[mask]
    return calibrated, baselines, mask


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if len(target) == 0:
        return {"n": 0}
    error = prediction - target
    absolute = np.abs(error)
    nonzero = target > 0.0
    result: dict[str, float | int] = {
        "n": int(len(target)),
        "mae_kg": float(np.mean(absolute)),
        "median_absolute_error_kg": float(np.median(absolute)),
        "rmse_kg": float(np.sqrt(np.mean(error**2))),
        "maximum_absolute_error_kg": float(np.max(absolute)),
        "p90_absolute_error_kg": float(np.percentile(absolute, 90)),
        "p95_absolute_error_kg": float(np.percentile(absolute, 95)),
        "mean_signed_error_kg": float(np.mean(error)),
    }
    if np.any(nonzero):
        relative = absolute[nonzero] / target[nonzero]
        result["within_10_percent"] = float(np.mean(relative <= 0.10))
        result["within_20_percent"] = float(np.mean(relative <= 0.20))
    return result
