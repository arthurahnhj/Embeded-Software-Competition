from __future__ import annotations

import csv
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

import collect_stayweigh as collector


def make_capture(
    *,
    rows: int = 4,
    overrun: int = 0,
    clipping: int = 0,
    pre_pp: int = 5,
    sample_rate: int = 2000,
) -> bytes:
    data = [
        "#START",
        "#STAYWEIGH_RAW_CAPTURE_V3",
        "#measurement_id=7",
        f"#sample_rate_hz={sample_rate}",
        f"#total_samples={rows}",
        "#pre_samples=1",
        f"#chirp_samples={rows - 2}",
        "#post_samples=1",
        "#chirp_start_hz=80.00",
        "#chirp_end_hz=700.00",
        "#dac_mid=2048",
        "#dac_amplitude=60",
        f"#overrun_frames={overrun}",
        f"#clipping_detected={clipping}",
        "#dummy_adc_read=0",
    ]
    data.extend(
        f"#channel_{channel}_pre_peak_to_peak={pre_pp}" for channel in range(1, 5)
    )
    data.append(collector.CAPTURE_HEADER)
    data.extend(
        f"{index},{index * 500},2048,2000,2001,2002,2003"
        for index in range(rows)
    )
    data.append("#END")
    return ("\r\n".join(data) + "\r\n").encode()


class FakeSerial:
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = list(chunks)
        self.written = b""

    def reset_input_buffer(self) -> None:
        return None

    def write(self, data: bytes) -> int:
        self.written += data
        return len(data)

    def flush(self) -> None:
        return None

    def readline(self) -> bytes:
        return self.chunks.pop(0) if self.chunks else b""


def test_capture_sends_m_and_preserves_exact_bytes() -> None:
    expected = make_capture()
    fake = FakeSerial([b"Ready\r\n", *expected.splitlines(keepends=True)])
    actual = collector.capture_one(fake, timeout_seconds=0.2)
    assert fake.written == b"M\n"
    assert actual == expected


def test_safe_token_keeps_korean_labels() -> None:
    assert collector.safe_token("침대 01 / 중앙") == "침대-01-중앙"


def test_interactive_manual_setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    answers = iter(["1", "s01", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    args = Namespace(
        output=str(tmp_path),
        bed_id=None,
        session_id=None,
        masses=list(collector.DEFAULT_MASSES),
        rounds=5,
        position="center",
        sensor_mount_id="sm01",
        actuator_mount_id="am01",
        power_cycle_id="pc01",
        baud=115200,
        pre_pp_warn=30,
        port=None,
        seed=None,
        manual=False,
    )
    assert collector.interactive_setup(args)
    assert args.bed_id == "bed01"
    assert args.session_id == "s01"
    assert args.manual is True
    assert args.masses == []
    assert args.rounds == 1


def test_parse_pass_warn_and_fail() -> None:
    passed = collector.parse_capture(make_capture(), pre_pp_warn=30)
    warned = collector.parse_capture(make_capture(pre_pp=31), pre_pp_warn=30)
    failed = collector.parse_capture(make_capture(overrun=1), pre_pp_warn=30)
    assert passed.quality == "PASS"
    assert warned.quality == "WARN"
    assert failed.quality == "FAIL"
    assert "overrun_frames=1" in failed.failure_reasons


def test_missing_row_is_fail() -> None:
    capture = make_capture(rows=4).replace(
        b"2,1000,2048,2000,2001,2002,2003\r\n", b""
    )
    parsed = collector.parse_capture(capture, pre_pp_warn=30)
    assert parsed.quality == "FAIL"
    assert any("data rows" in reason for reason in parsed.failure_reasons)
    assert any("sample index" in reason for reason in parsed.failure_reasons)


def test_firmware_signature_mismatch_is_fail() -> None:
    first = collector.parse_capture(make_capture(), pre_pp_warn=30)
    signature = collector.firmware_signature(first.headers)
    changed = collector.parse_capture(
        make_capture(sample_rate=1000), pre_pp_warn=30, expected_firmware=signature
    )
    assert changed.quality == "FAIL"
    assert any("sample_rate_hz" in reason for reason in changed.failure_reasons)


def test_schedule_is_deterministic_and_avoids_round_boundary_repeat() -> None:
    first = collector.build_randomized_schedule([0, 10, 20], rounds=20, seed=123)
    second = collector.build_randomized_schedule([0, 10, 20], rounds=20, seed=123)
    assert first == second
    for left, right in zip(first, first[1:]):
        if left.round_id != right.round_id:
            assert left.mass_kg != right.mass_kg


def test_schedule_atomic_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "schedule.csv"
    expected = collector.build_randomized_schedule([0, 10], rounds=2, seed=1)
    collector.write_schedule(path, expected)
    assert collector.read_schedule(path) == expected
    assert not list(tmp_path.glob("*.tmp"))


def test_manifest_mismatch_requires_force(tmp_path: Path) -> None:
    path = tmp_path / "session_manifest.json"
    collector.ensure_manifest(path, {"rounds": 1}, force_resume=False)
    with pytest.raises(ValueError, match="설정과 이번 실행 설정이 다릅니다"):
        collector.ensure_manifest(path, {"rounds": 2}, force_resume=False)
    manifest = collector.ensure_manifest(path, {"rounds": 2}, force_resume=True)
    assert manifest["forced_resume_history"]


def test_replay_cli_collects_and_resumes(tmp_path: Path) -> None:
    fixture = tmp_path / "capture.txt"
    fixture.write_bytes(make_capture())
    output = tmp_path / "output"
    script = Path(collector.__file__).resolve()
    command = [
        sys.executable,
        str(script),
        "--bed-id",
        "testbed",
        "--session-id",
        "testsession",
        "--rounds",
        "1",
        "--masses",
        "0",
        "--replay-file",
        str(fixture),
        "--non-interactive",
        "--output",
        str(output),
    ]
    first = subprocess.run(command, text=True, capture_output=True, check=False)
    second = subprocess.run(command, text=True, capture_output=True, check=False)
    assert first.returncode == 0, first.stderr + first.stdout
    assert second.returncode == 0, second.stderr + second.stdout

    session = output / "testbed" / "testsession"
    assert len(list((session / "raw").glob("*.csv"))) == 1
    with (session / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["accepted"] == "1"
    assert rows[0]["quality"] == "PASS"
    assert "모든 측정이 이미 완료" in second.stdout


def test_manual_cli_accepts_masses_until_q(tmp_path: Path) -> None:
    fixture = tmp_path / "capture.txt"
    fixture.write_bytes(make_capture())
    output = tmp_path / "output"
    script = Path(collector.__file__).resolve()
    command = [
        sys.executable,
        str(script),
        "--bed-id",
        "testbed",
        "--session-id",
        "manual01",
        "--manual",
        "--replay-file",
        str(fixture),
        "--output",
        str(output),
    ]
    result = subprocess.run(
        command,
        input="35\nq\n",
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "35 kg로 기록하고 바로 측정을 시작" in result.stdout
    assert "저장 완료. 다음 무게를 입력" in result.stdout

    session = output / "testbed" / "manual01"
    with (session / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["mass_kg"] == "35"
    assert rows[0]["accepted"] == "1"
    schedule = collector.read_schedule(session / "schedule.csv")
    assert schedule[0].mass_kg == 35
    assert schedule[0].status == "done"
