#!/usr/bin/env python3
"""StayWeigh Arduino serial capture collector.

The collector sends ``M`` to the Arduino and stores every byte from ``#START``
through ``#END``.  A randomized, resumable mass schedule and append-only
metadata are maintained for each bed/session pair.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol

try:
    import serial  # type: ignore[import-not-found]
    from serial.tools import list_ports  # type: ignore[import-not-found]
except ImportError:  # Replay/tests still work before pyserial is installed.
    serial = None
    list_ports = None


COLLECTOR_VERSION = "1.0.0"
MANIFEST_SCHEMA_VERSION = 1
DEFAULT_BED_ID = "bed01"
DEFAULT_MASSES = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
DEFAULT_TIMEOUT_SECONDS = 35.0
DEFAULT_BOOT_WAIT_SECONDS = 3.0
CAPTURE_HEADER = (
    "index,time_us,drive_dac,a1_reference,a2_sensor1,a3_sensor2,a4_sensor3"
)
FIRMWARE_SIGNATURE_KEYS = (
    "sample_rate_hz",
    "total_samples",
    "pre_samples",
    "chirp_samples",
    "post_samples",
    "chirp_start_hz",
    "chirp_end_hz",
    "dac_mid",
    "dac_amplitude",
    "dummy_adc_read",
)
FLOAT_SIGNATURE_KEYS = {"chirp_start_hz", "chirp_end_hz"}
METADATA_FIELDS = (
    "capture_uid",
    "timestamp_utc",
    "bed_id",
    "session_id",
    "round_id",
    "within_round",
    "global_order",
    "mass_kg",
    "load_position",
    "sensor_mount_id",
    "actuator_mount_id",
    "power_cycle_id",
    "attempt",
    "accepted",
    "decision",
    "quality",
    "failure_reasons",
    "filename",
    "serial_port",
    "measurement_id",
    "sample_rate_hz",
    "total_samples",
    "data_rows",
    "overrun_frames",
    "clipping_detected",
    "channel_1_pre_peak_to_peak",
    "channel_2_pre_peak_to_peak",
    "channel_3_pre_peak_to_peak",
    "channel_4_pre_peak_to_peak",
    "collector_version",
)


class SerialLike(Protocol):
    def reset_input_buffer(self) -> None: ...

    def write(self, data: bytes) -> int: ...

    def flush(self) -> None: ...

    def readline(self) -> bytes: ...


@dataclass(frozen=True)
class ScheduleItem:
    global_order: int
    round_id: int
    within_round: int
    mass_kg: float
    status: str = "pending"
    accepted_file: str = ""


@dataclass(frozen=True)
class ParsedCapture:
    headers: dict[str, str]
    data_rows: int
    expected_rows: int
    overrun_frames: int
    clipping_detected: int
    pre_peak_to_peak: tuple[int, int, int, int]
    quality: str
    failure_reasons: tuple[str, ...]
    warnings: tuple[str, ...]


class CaptureError(RuntimeError):
    """A capture failed after zero or more bytes were received."""

    def __init__(self, message: str, partial_capture: bytes = b"") -> None:
        super().__init__(message)
        self.partial_capture = partial_capture


class CaptureInterrupted(CaptureError):
    """The user pressed Ctrl-C while a capture was in progress."""


class ReplaySerial:
    """Small serial-compatible transport used by --replay-file and tests."""

    def __init__(self, captures: list[bytes]) -> None:
        if not captures:
            raise ValueError("replay capture가 없습니다.")
        self._captures = captures
        self._capture_index = 0
        self._lines: deque[bytes] = deque()

    def reset_input_buffer(self) -> None:
        self._lines.clear()

    def write(self, data: bytes) -> int:
        if data.strip().upper() != b"M":
            raise ValueError("ReplaySerial은 M 명령만 지원합니다.")
        capture = self._captures[self._capture_index % len(self._captures)]
        self._capture_index += 1
        self._lines.extend(capture.splitlines(keepends=True))
        return len(data)

    def flush(self) -> None:
        return None

    def readline(self) -> bytes:
        return self._lines.popleft() if self._lines else b""

    def close(self) -> None:
        self._lines.clear()

    def __enter__(self) -> "ReplaySerial":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def filename_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def safe_token(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value.strip())
    token = re.sub(r"[^\w.-]+", "-", normalized, flags=re.UNICODE).strip("-._")
    return token or "unknown"


def mass_token(mass_kg: float) -> str:
    value = f"{mass_kg:g}".replace("-", "m").replace(".", "p")
    return f"{value}kg"


def validate_masses(masses: Iterable[float]) -> list[float]:
    result = [float(value) for value in masses]
    if not result:
        raise ValueError("질량 목록이 비어 있습니다.")
    if any(not math.isfinite(value) or value < 0 for value in result):
        raise ValueError("질량은 0 이상의 유한한 숫자여야 합니다.")
    if len(set(result)) != len(result):
        raise ValueError("질량 목록에 중복 값이 있습니다.")
    return result


def build_randomized_schedule(
    masses: list[float], rounds: int, seed: int
) -> list[ScheduleItem]:
    masses = validate_masses(masses)
    if rounds < 1:
        raise ValueError("rounds는 1 이상이어야 합니다.")

    rng = random.Random(seed)
    result: list[ScheduleItem] = []
    previous_mass: float | None = None
    global_order = 1

    for round_id in range(1, rounds + 1):
        order = list(masses)
        rng.shuffle(order)
        if previous_mass is not None and len(order) > 1 and order[0] == previous_mass:
            swap_index = next(
                index for index, mass in enumerate(order[1:], start=1) if mass != previous_mass
            )
            order[0], order[swap_index] = order[swap_index], order[0]

        for within_round, mass_kg in enumerate(order, start=1):
            result.append(
                ScheduleItem(global_order, round_id, within_round, mass_kg)
            )
            global_order += 1
        previous_mass = order[-1]

    return result


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write a complete file and atomically replace the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_schedule(path: Path, schedule: Iterable[ScheduleItem]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=(
            "global_order",
            "round_id",
            "within_round",
            "mass_kg",
            "status",
            "accepted_file",
        ),
    )
    writer.writeheader()
    for item in schedule:
        writer.writerow(
            {
                "global_order": item.global_order,
                "round_id": item.round_id,
                "within_round": item.within_round,
                "mass_kg": f"{item.mass_kg:g}",
                "status": item.status,
                "accepted_file": item.accepted_file,
            }
        )
    atomic_write_text(path, buffer.getvalue())


def read_schedule(path: Path) -> list[ScheduleItem]:
    result: list[ScheduleItem] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            result.append(
                ScheduleItem(
                    global_order=int(row["global_order"]),
                    round_id=int(row["round_id"]),
                    within_round=int(row["within_round"]),
                    mass_kg=float(row["mass_kg"]),
                    status=row.get("status") or "pending",
                    accepted_file=row.get("accepted_file") or "",
                )
            )
    if not result or [item.global_order for item in result] != list(
        range(1, len(result) + 1)
    ):
        raise ValueError(f"손상되었거나 비어 있는 schedule 파일입니다: {path}")
    if any(item.status not in {"pending", "done"} for item in result):
        raise ValueError(f"알 수 없는 schedule 상태가 있습니다: {path}")
    return result


def mark_schedule_done(
    schedule: list[ScheduleItem], global_order: int, accepted_file: str
) -> list[ScheduleItem]:
    found = False
    result: list[ScheduleItem] = []
    for item in schedule:
        if item.global_order == global_order:
            found = True
            result.append(
                ScheduleItem(
                    item.global_order,
                    item.round_id,
                    item.within_round,
                    item.mass_kg,
                    "done",
                    accepted_file,
                )
            )
        else:
            result.append(item)
    if not found:
        raise ValueError(f"schedule 항목을 찾지 못했습니다: {global_order}")
    return result


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"JSON object가 아닙니다: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    atomic_write_text(
        path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def compare_configs(
    saved: dict[str, Any], requested: dict[str, Any]
) -> list[str]:
    differences: list[str] = []
    for key in sorted(set(saved) | set(requested)):
        if saved.get(key) != requested.get(key):
            differences.append(
                f"{key}: 저장값={saved.get(key)!r}, 요청값={requested.get(key)!r}"
            )
    return differences


def ensure_manifest(
    path: Path, config: dict[str, Any], force_resume: bool
) -> dict[str, Any]:
    if not path.exists():
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "collector_version": COLLECTOR_VERSION,
            "created_at_utc": utc_now(),
            "config": config,
        }
        write_json(path, manifest)
        return manifest

    manifest = load_json(path)
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("지원하지 않는 session_manifest.json 버전입니다.")
    saved_config = manifest.get("config")
    if not isinstance(saved_config, dict):
        raise ValueError("session_manifest.json에 config가 없습니다.")
    if "collection_mode" not in saved_config:
        saved_config["collection_mode"] = "scheduled"
        manifest["config"] = saved_config
        write_json(path, manifest)

    differences = compare_configs(saved_config, config)
    if differences and not force_resume:
        details = "\n  - ".join(differences)
        raise ValueError(
            "기존 세션 설정과 이번 실행 설정이 다릅니다. 데이터 혼합을 막기 위해 "
            f"중단합니다.\n  - {details}\n의도한 변경이면 --force-resume를 사용하세요."
        )
    if differences:
        overrides = manifest.setdefault("forced_resume_history", [])
        if not isinstance(overrides, list):
            raise ValueError("manifest의 forced_resume_history 형식이 잘못되었습니다.")
        overrides.append({"timestamp_utc": utc_now(), "differences": differences})
        write_json(path, manifest)
    return manifest


def canonical_header_value(key: str, value: str) -> str:
    try:
        if key in FLOAT_SIGNATURE_KEYS:
            return f"{float(value):g}"
        return str(int(float(value)))
    except (TypeError, ValueError):
        return value.strip()


def firmware_signature(headers: dict[str, str]) -> dict[str, str]:
    return {
        key: canonical_header_value(key, headers.get(key, ""))
        for key in FIRMWARE_SIGNATURE_KEYS
    }


def parse_capture(
    capture: bytes,
    pre_pp_warn: int,
    expected_firmware: dict[str, str] | None = None,
) -> ParsedCapture:
    lines = capture.decode("utf-8", errors="replace").splitlines()
    stripped_lines = [line.strip() for line in lines]
    headers: dict[str, str] = {}
    data_header_index: int | None = None

    for index, line in enumerate(stripped_lines):
        if line.startswith("#") and "=" in line:
            key, value = line[1:].split("=", 1)
            headers[key.strip()] = value.strip()
        if line == CAPTURE_HEADER:
            data_header_index = index
            break

    def header_int(name: str, default: int = -1) -> int:
        try:
            return int(float(headers.get(name, str(default))))
        except ValueError:
            return default

    expected_rows = header_int("total_samples", 0)
    overrun = header_int("overrun_frames")
    clipping = header_int("clipping_detected")
    pre_pp = tuple(
        header_int(f"channel_{channel}_pre_peak_to_peak")
        for channel in range(1, 5)
    )

    row_count = 0
    malformed_rows = 0
    observed_indices: list[int] = []
    if data_header_index is not None:
        for line in stripped_lines[data_header_index + 1 :]:
            if line == "#END":
                break
            if not line:
                continue
            row_count += 1
            try:
                row = next(csv.reader([line]))
                if len(row) != 7:
                    raise ValueError
                numeric_values = [int(value) for value in row]
                observed_indices.append(numeric_values[0])
            except (ValueError, csv.Error):
                malformed_rows += 1

    failures: list[str] = []
    if not stripped_lines or stripped_lines[0] != "#START":
        failures.append("#START marker가 첫 줄에 없음")
    if not stripped_lines or stripped_lines[-1] != "#END":
        failures.append("#END marker가 마지막 줄에 없음")
    if "#STAYWEIGH_RAW_CAPTURE_V3" not in stripped_lines:
        failures.append("V3 capture marker가 없음")
    if data_header_index is None:
        failures.append("CSV header가 없음")
    if expected_rows <= 0:
        failures.append("total_samples가 없거나 유효하지 않음")
    elif row_count != expected_rows:
        failures.append(f"data rows 불일치: {row_count}/{expected_rows}")
    if malformed_rows:
        failures.append(f"형식이 잘못된 data row: {malformed_rows}개")
    if expected_rows > 0 and observed_indices != list(range(expected_rows)):
        failures.append("sample index가 0부터 연속되지 않음")
    if overrun != 0:
        failures.append(f"overrun_frames={overrun}")
    if clipping != 0:
        failures.append(f"clipping_detected={clipping}")

    pre_samples = header_int("pre_samples")
    chirp_samples = header_int("chirp_samples")
    post_samples = header_int("post_samples")
    if min(pre_samples, chirp_samples, post_samples) < 0:
        failures.append("PRE/CHIRP/POST header가 없음")
    elif pre_samples + chirp_samples + post_samples != expected_rows:
        failures.append("PRE+CHIRP+POST가 total_samples와 다름")

    if expected_firmware:
        observed = firmware_signature(headers)
        for key, expected in expected_firmware.items():
            if observed.get(key) != expected:
                failures.append(
                    f"firmware 설정 불일치 {key}: {observed.get(key)!r} != {expected!r}"
                )
    else:
        missing_signature_headers = [
            key for key, value in firmware_signature(headers).items() if not value
        ]
        if missing_signature_headers:
            failures.append(
                "펌웨어 설정 header가 없음: " + ", ".join(missing_signature_headers)
            )

    warnings: list[str] = []
    noisy_channels = [
        str(index)
        for index, value in enumerate(pre_pp, start=1)
        if value >= 0 and value > pre_pp_warn
    ]
    if noisy_channels:
        warnings.append(
            f"PRE peak-to-peak > {pre_pp_warn}: channel {', '.join(noisy_channels)}"
        )

    quality = "FAIL" if failures else ("WARN" if warnings else "PASS")
    return ParsedCapture(
        headers=headers,
        data_rows=row_count,
        expected_rows=expected_rows,
        overrun_frames=overrun,
        clipping_detected=clipping,
        pre_peak_to_peak=pre_pp,  # type: ignore[arg-type]
        quality=quality,
        failure_reasons=tuple(failures),
        warnings=tuple(warnings),
    )


def capture_one(transport: SerialLike, timeout_seconds: float) -> bytes:
    """Send M and return exact received bytes from #START through #END."""
    transport.reset_input_buffer()
    transport.write(b"M\n")
    transport.flush()

    started = False
    chunks: list[bytes] = []
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            raw = transport.readline()
        except KeyboardInterrupt as exc:
            raise CaptureInterrupted(
                "사용자가 측정을 중단했습니다.", b"".join(chunks)
            ) from exc
        except Exception as exc:
            raise CaptureError(
                f"시리얼 연결이 끊어졌습니다: {exc}", b"".join(chunks)
            ) from exc
        if not raw:
            continue

        marker = raw.decode("utf-8", errors="replace").strip()
        if marker == "#START":
            started = True
            chunks = [raw]
            continue
        if started:
            chunks.append(raw)
            if marker == "#END":
                return b"".join(chunks)

    if not started:
        raise CaptureError(
            "시간 안에 #START를 받지 못했습니다. 펌웨어와 포트를 확인하세요."
        )
    raise CaptureError(
        "#START 이후 #END를 받기 전에 시간이 초과되었습니다.", b"".join(chunks)
    )


def extract_capture_blocks(path: Path) -> list[bytes]:
    """Extract #START...#END blocks from raw text or a Markdown fixture."""
    captures: list[bytes] = []
    current: list[bytes] | None = None
    for raw_line in path.read_bytes().splitlines(keepends=True):
        marker = raw_line.decode("utf-8", errors="replace").strip()
        if marker == "#START":
            current = [raw_line]
            continue
        if current is not None:
            current.append(raw_line)
            if marker == "#END":
                captures.append(b"".join(current))
                current = None
    if not captures:
        raise ValueError(f"#START...#END capture를 찾지 못했습니다: {path}")
    return captures


def append_metadata(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open("r", newline="", encoding="utf-8") as handle:
            existing_fields = next(csv.reader(handle), [])
        if tuple(existing_fields) != METADATA_FIELDS:
            raise ValueError(f"기존 metadata.csv 열 구성이 다릅니다: {path}")

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=METADATA_FIELDS)
    if not exists:
        writer.writeheader()
    writer.writerow({field: row.get(field, "") for field in METADATA_FIELDS})
    payload = buffer.getvalue().encode("utf-8")

    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        remaining = memoryview(payload)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("metadata.csv append 중 쓰기가 중단되었습니다.")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def max_attempts_by_order(metadata_path: Path) -> dict[int, int]:
    result: dict[int, int] = {}
    if not metadata_path.exists():
        return result
    with metadata_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                order = int(row["global_order"])
                attempt = int(row["attempt"])
            except (KeyError, ValueError):
                continue
            result[order] = max(result.get(order, 0), attempt)
    return result


def print_capture_summary(parsed: ParsedCapture, output_path: Path) -> None:
    print(f"저장 파일: {output_path}")
    print(
        f"품질: {parsed.quality} | rows={parsed.data_rows}/{parsed.expected_rows} | "
        f"overrun={parsed.overrun_frames} | clip={parsed.clipping_detected} | "
        f"PRE p-p={list(parsed.pre_peak_to_peak)}"
    )
    for reason in parsed.failure_reasons:
        print(f"  FAIL: {reason}")
    for warning in parsed.warnings:
        print(f"  WARN: {warning}")


def serial_ports() -> list[Any]:
    if list_ports is None:
        raise RuntimeError(
            "pyserial이 설치되어 있지 않습니다. 이 폴더에서 "
            "`.venv/bin/python -m pip install -r requirements.txt`를 실행하세요."
        )
    return list(list_ports.comports())


def print_serial_ports() -> int:
    ports = serial_ports()
    if not ports:
        print("연결된 시리얼 포트가 없습니다.")
        return 1
    print("사용 가능한 시리얼 포트:")
    for port in ports:
        print(f"  {port.device}  [{port.description}]")
    return 0


def choose_serial_port(explicit_port: str | None) -> str:
    if explicit_port:
        return explicit_port
    ports = serial_ports()
    if not ports:
        raise RuntimeError("시리얼 포트를 찾지 못했습니다. Arduino USB 연결을 확인하세요.")
    likely = [
        port
        for port in ports
        if "usbmodem" in port.device.lower()
        or "usbserial" in port.device.lower()
        or "arduino" in (port.description or "").lower()
    ]
    candidates = likely or ports
    if len(candidates) == 1:
        selected = candidates[0]
        print(f"자동 선택된 포트: {selected.device} ({selected.description})")
        return selected.device

    print("사용 가능한 시리얼 포트:")
    for index, port in enumerate(candidates, start=1):
        print(f"  {index}. {port.device}  [{port.description}]")
    while True:
        answer = input("Arduino 포트 번호를 선택하세요: ").strip()
        try:
            index = int(answer) - 1
            if 0 <= index < len(candidates):
                return str(candidates[index].device)
        except ValueError:
            pass
        print("목록에 있는 번호를 입력하세요.")


def open_serial_port(port: str, baud: int) -> Any:
    if serial is None:
        serial_ports()  # Raises the installation guidance above.
    assert serial is not None
    kwargs = {
        "port": port,
        "baudrate": baud,
        "timeout": 1.0,
        "write_timeout": 2.0,
    }
    try:
        return serial.Serial(exclusive=True, **kwargs)
    except TypeError:
        return serial.Serial(**kwargs)


def record_transport(
    manifest_path: Path, manifest: dict[str, Any], selected_port: str
) -> None:
    manifest["last_transport"] = {
        "selected_port": selected_port,
        "opened_at_utc": utc_now(),
    }
    write_json(manifest_path, manifest)


def record_firmware_lock(
    manifest_path: Path, manifest: dict[str, Any], parsed: ParsedCapture
) -> None:
    manifest["firmware_signature"] = firmware_signature(parsed.headers)
    manifest["firmware_locked_at_utc"] = utc_now()
    write_json(manifest_path, manifest)


def metadata_row(
    *,
    item: ScheduleItem,
    args: argparse.Namespace,
    capture_uid: str,
    timestamp_utc: str,
    attempt: int,
    accepted: bool,
    decision: str,
    parsed: ParsedCapture,
    filename: str,
    selected_port: str,
) -> dict[str, object]:
    headers = parsed.headers
    pre = parsed.pre_peak_to_peak
    return {
        "capture_uid": capture_uid,
        "timestamp_utc": timestamp_utc,
        "bed_id": safe_token(args.bed_id),
        "session_id": safe_token(args.session_id),
        "round_id": item.round_id,
        "within_round": item.within_round,
        "global_order": item.global_order,
        "mass_kg": f"{item.mass_kg:g}",
        "load_position": safe_token(args.position),
        "sensor_mount_id": safe_token(args.sensor_mount_id),
        "actuator_mount_id": safe_token(args.actuator_mount_id),
        "power_cycle_id": safe_token(args.power_cycle_id),
        "attempt": attempt,
        "accepted": int(accepted),
        "decision": decision,
        "quality": parsed.quality,
        "failure_reasons": " | ".join(parsed.failure_reasons),
        "filename": filename,
        "serial_port": selected_port,
        "measurement_id": headers.get("measurement_id", ""),
        "sample_rate_hz": headers.get("sample_rate_hz", ""),
        "total_samples": parsed.expected_rows,
        "data_rows": parsed.data_rows,
        "overrun_frames": parsed.overrun_frames,
        "clipping_detected": parsed.clipping_detected,
        "channel_1_pre_peak_to_peak": pre[0],
        "channel_2_pre_peak_to_peak": pre[1],
        "channel_3_pre_peak_to_peak": pre[2],
        "channel_4_pre_peak_to_peak": pre[3],
        "collector_version": COLLECTOR_VERSION,
    }


def prompt_ready() -> str:
    try:
        return input("준비되면 Enter = 측정 / q = 안전하게 종료: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return "q"


def prompt_after_problem() -> str:
    try:
        return input(
            "Enter = 이 측정 채택 / r = 다시 측정 / q = 저장 후 종료: "
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return "q"


def prompt_after_capture_error() -> str:
    try:
        return input("r = 재시도 / q = 종료: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return "q"


def prompt_text(label: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    while True:
        try:
            answer = input(f"{label}{suffix}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return "q"
        if answer:
            return answer
        if default is not None:
            return default
        print("값을 입력하세요. 취소하려면 q를 입력하세요.")


def prompt_positive_int(label: str, default: int) -> int | None:
    while True:
        answer = prompt_text(label, str(default))
        if answer.lower() == "q":
            return None
        try:
            value = int(answer)
            if value >= 1:
                return value
        except ValueError:
            pass
        print("1 이상의 정수를 입력하세요.")


def prompt_mass_list(label: str, default: list[float]) -> list[float] | None:
    default_text = ",".join(f"{value:g}" for value in default)
    while True:
        answer = prompt_text(label, default_text)
        if answer.lower() == "q":
            return None
        try:
            values = [
                float(token)
                for token in re.split(r"[\s,]+", answer.strip())
                if token
            ]
            return validate_masses(values)
        except ValueError as exc:
            print(f"입력 오류: {exc}")


def prompt_single_mass() -> float | None:
    """Read one mass; q means finish the manual collection session."""
    while True:
        answer = prompt_text("하중을 올린 뒤 실제 무게(kg) 입력, q = 종료").lower()
        if answer == "q":
            return None
        try:
            values = validate_masses([float(answer)])
            return values[0]
        except ValueError as exc:
            print(f"입력 오류: {exc}")


def next_session_id(output_root: Path, bed_id: str) -> str:
    bed_dir = output_root / safe_token(bed_id)
    used_numbers: list[int] = []
    if bed_dir.exists():
        for child in bed_dir.iterdir():
            match = re.fullmatch(r"s(\d+)", child.name, flags=re.IGNORECASE)
            if child.is_dir() and match:
                used_numbers.append(int(match.group(1)))
    return f"s{max(used_numbers, default=0) + 1:02d}"


def discover_serial_sessions(
    output_root: Path,
) -> list[tuple[Path, dict[str, Any], int, int]]:
    sessions: list[tuple[Path, dict[str, Any], int, int]] = []
    if not output_root.exists():
        return sessions
    for manifest_path in output_root.glob("*/*/session_manifest.json"):
        try:
            manifest = load_json(manifest_path)
            config = manifest.get("config")
            if not isinstance(config, dict) or config.get("transport_mode") != "serial":
                continue
            schedule_path = manifest_path.parent / "schedule.csv"
            schedule = read_schedule(schedule_path)
            completed = sum(item.status == "done" for item in schedule)
            sessions.append((manifest_path, config, completed, len(schedule)))
        except (OSError, ValueError, json.JSONDecodeError, KeyError):
            continue
    sessions.sort(key=lambda item: item[0].stat().st_mtime, reverse=True)
    return sessions


def apply_saved_config(args: argparse.Namespace, config: dict[str, Any]) -> None:
    args.bed_id = str(config["bed_id"])
    args.session_id = str(config["session_id"])
    args.manual = config.get("collection_mode", "scheduled") == "manual"
    if args.manual:
        args.masses = []
        args.rounds = 1
    else:
        args.masses = [float(value) for value in config["masses_kg"]]
        args.rounds = int(config["rounds"])
    args.seed = int(config["seed"])
    args.position = str(config["load_position"])
    args.sensor_mount_id = str(config["sensor_mount_id"])
    args.actuator_mount_id = str(config["actuator_mount_id"])
    args.power_cycle_id = str(config["power_cycle_id"])
    args.baud = int(config["baud"])
    args.pre_pp_warn = int(config["pre_pp_warn"])
    requested_port = str(config.get("requested_port", "auto"))
    args.port = None if requested_port == "auto" else requested_port


def interactive_setup(args: argparse.Namespace) -> bool:
    """Fill CLI arguments through a number-key menu when none were supplied."""
    output_root = Path(args.output).expanduser().resolve()
    print("\nStayWeigh 수집 메뉴")
    print("  1. 무게를 직접 입력하며 계속 측정")
    print("  2. 기본 자동 일정 (0~100 kg, 5라운드)")
    print("  3. 무게 목록과 라운드 직접 설정")
    print("  4. 기존 세션 이어하기")
    print("  q. 종료")

    while True:
        choice = prompt_text("번호 선택", "1").lower()
        if choice == "q":
            return False
        if choice in {"1", "2", "3", "4"}:
            break
        print("1, 2, 3, 4 중 하나를 입력하세요.")

    if choice == "4":
        sessions = discover_serial_sessions(output_root)
        if not sessions:
            print("이어갈 기존 시리얼 수집 세션이 없습니다.")
            return False
        print("\n기존 세션:")
        for index, (_, config, completed, total) in enumerate(sessions, start=1):
            print(
                f"  {index}. {config['bed_id']}/{config['session_id']} "
                f"({completed}/{total} 완료)"
            )
        while True:
            answer = prompt_text("이어갈 세션 번호").lower()
            if answer == "q":
                return False
            try:
                selected = int(answer) - 1
                if 0 <= selected < len(sessions):
                    apply_saved_config(args, sessions[selected][1])
                    break
            except ValueError:
                pass
            print("목록에 있는 번호를 입력하세요.")
    else:
        bed_id = DEFAULT_BED_ID
        print(f"침대 ID: {bed_id} (자동)")
        suggested_session = next_session_id(output_root, bed_id)
        session_id = prompt_text("새 세션 ID", suggested_session)
        if session_id.lower() == "q":
            return False
        args.bed_id = bed_id
        args.session_id = session_id

        if choice == "1":
            args.manual = True
            args.masses = []
            args.rounds = 1
        elif choice == "2":
            args.manual = False
            args.masses = list(DEFAULT_MASSES)
            args.rounds = 5
        else:
            args.manual = False
            masses = prompt_mass_list("무게 목록(쉼표로 구분)", DEFAULT_MASSES)
            if masses is None:
                return False
            rounds = prompt_positive_int("라운드 수", 5)
            if rounds is None:
                return False
            args.masses = masses
            args.rounds = rounds

    print("\n실행 설정")
    print(f"  침대/세션: {args.bed_id}/{args.session_id}")
    if args.manual:
        print("  방식: 무게를 직접 입력하며 연속 측정 (q까지)")
    else:
        print(f"  무게(kg): {', '.join(f'{value:g}' for value in args.masses)}")
        print(f"  라운드: {args.rounds}")
        print(f"  총 측정 수: {len(args.masses) * args.rounds}")
    confirm = prompt_text("Enter = 시작, q = 취소", "start").lower()
    return confirm != "q"


def build_config(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    replay_source = ""
    if args.replay_file:
        replay_source = str(Path(args.replay_file).expanduser().resolve())
    return {
        "bed_id": safe_token(args.bed_id),
        "session_id": safe_token(args.session_id),
        "collection_mode": "manual" if args.manual else "scheduled",
        "masses_kg": [] if args.manual else validate_masses(args.masses),
        "rounds": 0 if args.manual else args.rounds,
        "seed": seed,
        "load_position": safe_token(args.position),
        "sensor_mount_id": safe_token(args.sensor_mount_id),
        "actuator_mount_id": safe_token(args.actuator_mount_id),
        "power_cycle_id": safe_token(args.power_cycle_id),
        "requested_port": args.port or "auto",
        "baud": args.baud,
        "pre_pp_warn": args.pre_pp_warn,
        "transport_mode": "replay" if args.replay_file else "serial",
        "replay_source": replay_source,
    }


def create_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Arduino에 M을 보내 StayWeigh capture를 자동 저장합니다."
    )
    parser.add_argument("--port", help="예: /dev/cu.usbmodem1101 (생략 시 자동 선택)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--output", default=str(script_dir / "stayweigh_data"))
    parser.add_argument("--bed-id")
    parser.add_argument("--session-id")
    parser.add_argument("--position", default="center")
    parser.add_argument("--sensor-mount-id", default="sm01")
    parser.add_argument("--actuator-mount-id", default="am01")
    parser.add_argument("--power-cycle-id", default="pc01")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--masses", nargs="+", type=float, default=DEFAULT_MASSES)
    parser.add_argument(
        "--manual",
        action="store_true",
        help="매 측정 전에 무게를 직접 입력하고 q까지 계속 수집",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--pre-pp-warn", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--boot-wait", type=float, default=DEFAULT_BOOT_WAIT_SECONDS)
    parser.add_argument("--force-resume", action="store_true")
    parser.add_argument("--list-ports", action="store_true")
    parser.add_argument(
        "--replay-file",
        help="보드 대신 텍스트/Markdown 안의 #START...#END 블록을 재생",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="replay에서만 사용: PASS/WARN 자동 채택, FAIL에서 중단",
    )
    parser.add_argument("--bell", action="store_true", help="세션 완료 시 terminal bell")
    parser.add_argument("--version", action="version", version=COLLECTOR_VERSION)
    return parser


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.list_ports:
        return print_serial_ports()
    if not args.bed_id and not args.session_id:
        if not interactive_setup(args):
            print("실행을 취소했습니다.")
            return 0
    elif not args.bed_id or not args.session_id:
        parser.error("--bed-id와 --session-id가 필요합니다.")
    if args.non_interactive and not args.replay_file:
        parser.error("--non-interactive는 안전을 위해 --replay-file과만 사용할 수 있습니다.")
    if args.manual and args.non_interactive:
        parser.error("--manual은 무게 입력이 필요하므로 --non-interactive와 함께 쓸 수 없습니다.")
    if (
        (not args.manual and args.rounds < 1)
        or args.baud <= 0
        or args.timeout <= 0
        or args.boot_wait < 0
    ):
        parser.error("rounds/baud/timeout/boot-wait 값을 확인하세요.")
    if args.pre_pp_warn < 0:
        parser.error("--pre-pp-warn은 0 이상이어야 합니다.")

    bed_id = safe_token(args.bed_id)
    session_id = safe_token(args.session_id)
    output_root = Path(args.output).expanduser().resolve()
    session_dir = output_root / bed_id / session_id
    raw_dir = session_dir / "raw"
    partial_dir = session_dir / "partial"
    schedule_path = session_dir / "schedule.csv"
    metadata_path = session_dir / "metadata.csv"
    manifest_path = session_dir / "session_manifest.json"

    saved_manifest = load_json(manifest_path) if manifest_path.exists() else None
    if args.seed is not None:
        seed = args.seed
    elif saved_manifest and isinstance(saved_manifest.get("config"), dict):
        seed = int(saved_manifest["config"].get("seed"))
    else:
        seed = random.SystemRandom().randrange(0, 2**32)

    config = build_config(args, seed)
    manifest = ensure_manifest(manifest_path, config, args.force_resume)

    if args.manual:
        if schedule_path.exists():
            schedule = read_schedule(schedule_path)
            print(f"기존 수동 측정 기록 재개: {schedule_path}")
        else:
            schedule = []
            print("수동 연속 측정: 무게를 입력하면 즉시 측정합니다.")
    else:
        if schedule_path.exists():
            schedule = read_schedule(schedule_path)
            print(f"기존 일정 재개: {schedule_path}")
        else:
            schedule = build_randomized_schedule(config["masses_kg"], args.rounds, seed)
            write_schedule(schedule_path, schedule)
            print(f"새 무작위 일정 저장: {schedule_path}")
            print(f"random seed: {seed}")

    if not args.manual and all(item.status == "done" for item in schedule):
        print("이 세션의 모든 측정이 이미 완료되었습니다.")
        return 0

    if args.replay_file:
        replay_path = Path(args.replay_file).expanduser().resolve()
        captures = extract_capture_blocks(replay_path)
        transport_context: Any = ReplaySerial(captures)
        selected_port = f"replay:{replay_path.name}"
        print(f"Replay mode: {len(captures)}개 capture 블록")
    else:
        selected_port = choose_serial_port(args.port)
        print("중요: Arduino IDE의 Serial Monitor/Serial Plotter를 닫아 두세요.")
        print(f"시리얼 연결: {selected_port} @ {args.baud}")
        try:
            transport_context = open_serial_port(selected_port, args.baud)
        except Exception as exc:
            raise RuntimeError(
                f"시리얼 포트를 열 수 없습니다: {exc}\n"
                "Serial Monitor/Plotter를 닫고 포트 이름과 USB 연결을 확인하세요."
            ) from exc

    record_transport(manifest_path, manifest, selected_port)
    attempts = max_attempts_by_order(metadata_path)

    with transport_context as transport:
        if not args.replay_file and args.boot_wait:
            print(f"Arduino 재시작 대기: {args.boot_wait:g}초")
            time.sleep(args.boot_wait)
            transport.reset_input_buffer()

        pending_items: deque[ScheduleItem] = deque(
            item for item in schedule if item.status != "done"
        )
        scheduled_total = len(schedule)
        while True:
            if pending_items:
                item = pending_items.popleft()
                print("\n" + "=" * 68)
                if args.manual:
                    print(
                        f"미완료 측정 #{item.global_order}: {item.mass_kg:g} kg"
                    )
                    print("해당 무게를 준비한 뒤 Enter를 누르세요.")
                else:
                    print(
                        f"[{item.global_order}/{scheduled_total}] "
                        f"Round {item.round_id} | 이번 질량: {item.mass_kg:g} kg"
                    )
                    print("이전 하중을 완전히 제거한 뒤 표시된 질량을 다시 적재하세요.")
                if not args.non_interactive and prompt_ready() == "q":
                    print("안전하게 종료했습니다. 다음 실행에서 이어갈 수 있습니다.")
                    return 0
            elif args.manual:
                print("\n" + "=" * 68)
                mass_kg = prompt_single_mass()
                if mass_kg is None:
                    break
                next_order = max(
                    (existing.global_order for existing in schedule), default=0
                ) + 1
                item = ScheduleItem(
                    global_order=next_order,
                    round_id=1,
                    within_round=next_order,
                    mass_kg=mass_kg,
                )
                schedule.append(item)
                write_schedule(schedule_path, schedule)
                print(f"{mass_kg:g} kg로 기록하고 바로 측정을 시작합니다.")
            else:
                break

            attempt = attempts.get(item.global_order, 0) + 1
            while True:
                stamp = filename_timestamp()
                timestamp_utc = utc_now()
                capture_uid = (
                    f"{bed_id}_{session_id}_o{item.global_order:03d}_"
                    f"a{attempt:02d}_{stamp}"
                )
                filename = (
                    f"{capture_uid}_r{item.round_id:02d}_"
                    f"{mass_token(item.mass_kg)}_{safe_token(args.position)}.csv"
                )
                relative_filename = str(Path("raw") / filename)
                output_path = raw_dir / filename
                print("Arduino에 M 전송, #START...#END 수신 중...")

                try:
                    capture = capture_one(transport, args.timeout)
                except CaptureError as exc:
                    print(f"수신 오류: {exc}", file=sys.stderr)
                    partial_filename = ""
                    if exc.partial_capture:
                        partial_name = filename.removesuffix(".csv") + ".partial"
                        partial_path = partial_dir / partial_name
                        atomic_write_bytes(partial_path, exc.partial_capture)
                        partial_filename = str(Path("partial") / partial_name)
                        print(f"부분 수신 데이터 보존: {partial_path}")
                    incomplete = parse_capture(
                        exc.partial_capture, args.pre_pp_warn
                    )
                    incomplete = replace(
                        incomplete,
                        quality="FAIL",
                        failure_reasons=incomplete.failure_reasons
                        + (f"capture error: {exc}",),
                    )
                    interrupted = isinstance(exc, CaptureInterrupted)
                    append_metadata(
                        metadata_path,
                        metadata_row(
                            item=item,
                            args=args,
                            capture_uid=capture_uid,
                            timestamp_utc=timestamp_utc,
                            attempt=attempt,
                            accepted=False,
                            decision="interrupted" if interrupted else "capture_error",
                            parsed=incomplete,
                            filename=partial_filename,
                            selected_port=selected_port,
                        ),
                    )
                    attempts[item.global_order] = attempt
                    if interrupted:
                        print("중단했습니다. 현재 항목은 pending으로 유지됩니다.")
                        return 130
                    if args.non_interactive or prompt_after_capture_error() != "r":
                        return 1
                    attempt += 1
                    continue

                expected_firmware = manifest.get("firmware_signature")
                if not isinstance(expected_firmware, dict):
                    expected_firmware = None
                parsed = parse_capture(capture, args.pre_pp_warn, expected_firmware)
                atomic_write_bytes(output_path, capture)
                print_capture_summary(parsed, output_path)

                if parsed.quality == "PASS":
                    decision = "accept"
                elif args.non_interactive:
                    decision = "accept" if parsed.quality == "WARN" else "quit"
                else:
                    print("WARN/FAIL 원본은 이미 보존되었습니다.")
                    action = prompt_after_problem()
                    decision = "retry" if action == "r" else ("quit" if action == "q" else "accept")

                accepted = decision == "accept"
                append_metadata(
                    metadata_path,
                    metadata_row(
                        item=item,
                        args=args,
                        capture_uid=capture_uid,
                        timestamp_utc=timestamp_utc,
                        attempt=attempt,
                        accepted=accepted,
                        decision=decision,
                        parsed=parsed,
                        filename=relative_filename,
                        selected_port=selected_port,
                    ),
                )
                attempts[item.global_order] = attempt

                if (
                    parsed.quality in {"PASS", "WARN"}
                    and not isinstance(manifest.get("firmware_signature"), dict)
                ):
                    record_firmware_lock(manifest_path, manifest, parsed)
                    print("첫 정상 capture의 펌웨어 설정을 manifest에 고정했습니다.")

                if decision == "retry":
                    attempt += 1
                    continue
                if decision == "quit":
                    print("저장 후 종료했습니다. 현재 항목은 pending으로 유지됩니다.")
                    return 1 if args.non_interactive else 0

                schedule = mark_schedule_done(
                    schedule, item.global_order, relative_filename
                )
                write_schedule(schedule_path, schedule)
                if args.manual:
                    print("저장 완료. 다음 무게를 입력하세요.")
                else:
                    print("완료 처리됨. 다음 질량으로 이동합니다.")
                break

    print("\n수동 연속 측정을 종료했습니다." if args.manual else "\n세션 수집 완료")
    print(f"원시 데이터: {raw_dir}")
    print(f"메타데이터: {metadata_path}")
    if schedule_path.exists():
        print(f"측정 기록: {schedule_path}")
    if args.bell:
        print("\a", end="", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)
    try:
        return run(args, parser)
    except (RuntimeError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n중단했습니다. 완료되지 않은 항목은 pending으로 유지됩니다.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
