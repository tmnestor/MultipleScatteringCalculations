"""The state the Mac-side AWS command reports for a run on a runner (aws/msc_aws.py: state, _runs_in_progress).

AWS keeps the record of a command sent to an instance for about 30 days. After that the lookup fails in the
same way as it does in the first seconds after a run is sent, and a run long finished must not be reported as
still waiting. No test here calls AWS: the lookup is replaced by a stand-in.
"""

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("msc_aws", ROOT / "aws" / "msc_aws.py")
assert _spec is not None and _spec.loader is not None
msc = importlib.util.module_from_spec(_spec)
sys.modules["msc_aws"] = msc
_spec.loader.exec_module(msc)

NOT_FOUND = (
    "aws: [ERROR]: An error occurred (InvocationDoesNotExist) when calling the GetCommandInvocation "
    "operation: Invocation not found for 1111, i-0aaa"
)
DAY = 86400.0


def _reply(returncode: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=["aws"], returncode=returncode, stdout=stdout, stderr=stderr)


def _found(status: str, code: int) -> subprocess.CompletedProcess:
    return _reply(0, stdout=json.dumps({"Status": status, "ResponseCode": code}))


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """An empty aws-runs folder, and a list of the lookups made."""
    monkeypatch.setattr(msc, "RUNS", tmp_path)
    return tmp_path


def _use(monkeypatch, reply: subprocess.CompletedProcess) -> list[tuple]:
    calls: list[tuple] = []

    def fake_aws(*args, **kwargs):
        calls.append(args)
        return reply

    monkeypatch.setattr(msc, "aws", fake_aws)
    return calls


def _rec(run_id: str = "20261031-120000-x", age: float = 40 * DAY, **extra) -> dict:
    rec = {
        "id": run_id,
        "on": "ec2",
        "kind": "cpu",
        "command": ["python", "x.py"],
        "bucket": "b",
        "region": "ap-southeast-2",
        "submitted": time.time() - age,
        "array": None,
        "instance": "i-0aaa",
        "command_id": "1111",
    }
    rec.update(extra)
    return rec


def test_a_run_just_sent_is_pending(runs, monkeypatch):
    _use(monkeypatch, _reply(254, stderr=NOT_FOUND))
    assert msc.state(_rec(age=5.0)) == ("Pending", "")


def test_an_old_run_with_no_record_at_aws_is_not_pending(runs, monkeypatch):
    _use(monkeypatch, _reply(254, stderr=NOT_FOUND))
    st, detail = msc.state(_rec(age=40 * DAY))
    assert st == msc.EXPIRED
    assert st not in ("Pending", "InProgress")
    assert "expired" in detail


def test_an_expired_run_is_not_stored_as_final(runs, monkeypatch):
    """The lookup also finds nothing when it is made in the wrong account or region, so 'expired' is never kept."""
    _use(monkeypatch, _reply(254, stderr=NOT_FOUND))
    rec = _rec()
    msc._save(rec)
    msc.state(rec)
    assert "final" not in json.loads((runs / rec["id"] / "run.json").read_text())


def test_the_stored_outcome_is_used_without_asking_aws(runs, monkeypatch):
    calls = _use(monkeypatch, _reply(254, stderr=NOT_FOUND))
    assert msc.state(_rec(final="TimedOut", final_detail="exit 137")) == ("TimedOut", "exit 137")
    assert msc.state(_rec(final="Success", final_detail="")) == ("Success", "")
    assert calls == []


def test_an_outcome_stored_without_its_exit_status_gets_it_from_aws_once(runs, monkeypatch):
    """Records written before the exit status was kept: AWS is asked while it still knows, and then no more."""
    calls = _use(monkeypatch, _found("TimedOut", 137))
    rec = _rec(final="TimedOut")
    msc._save(rec)
    assert msc.state(rec) == ("TimedOut", "exit 137")
    assert json.loads((runs / rec["id"] / "run.json").read_text())["final_detail"] == "exit 137"
    assert msc.state(rec) == ("TimedOut", "exit 137")
    assert len(calls) == 1


def test_an_outcome_stored_without_its_exit_status_survives_aws_forgetting(runs, monkeypatch):
    calls = _use(monkeypatch, _reply(254, stderr=NOT_FOUND))
    rec = _rec(final="Success")
    msc._save(rec)
    assert msc.state(rec) == ("Success", "")
    assert msc.state(rec) == ("Success", "")
    assert len(calls) == 1  # the empty detail is stored, so the second call does not ask


def test_an_outcome_seen_at_aws_is_stored_with_its_exit_status(runs, monkeypatch):
    _use(monkeypatch, _found("Failed", 1))
    rec = _rec(age=60.0)
    msc._save(rec)
    assert msc.state(rec) == ("Failed", "exit 1")
    stored = json.loads((runs / rec["id"] / "run.json").read_text())
    assert (stored["final"], stored["final_detail"]) == ("Failed", "exit 1")


def test_a_run_in_progress_is_reported_and_not_stored(runs, monkeypatch):
    _use(monkeypatch, _found("InProgress", -1))
    rec = _rec(age=60.0)
    msc._save(rec)
    assert msc.state(rec) == ("InProgress", "")
    assert "final" not in json.loads((runs / rec["id"] / "run.json").read_text())


@pytest.mark.parametrize(("exit_code", "expected"), [(0, "Success"), (3, "Failed")])
def test_an_expired_run_takes_its_outcome_from_the_fetched_results(runs, monkeypatch, exit_code, expected):
    _use(monkeypatch, _reply(254, stderr=NOT_FOUND))
    rec = _rec()
    msc._save(rec)
    fetched = runs / rec["id"] / "s3"
    fetched.mkdir()
    (fetched / "status.json").write_text(json.dumps({"exit_code": exit_code}))
    assert msc.state(rec) == (expected, f"exit {exit_code}")
    assert json.loads((runs / rec["id"] / "run.json").read_text())["final"] == expected


def test_another_aws_error_is_named_and_not_called_pending(runs, monkeypatch):
    stderr = (
        "aws: [ERROR]: An error occurred (ExpiredToken) when calling the GetCommandInvocation operation"
    )
    _use(monkeypatch, _reply(254, stderr=stderr))
    st, detail = msc.state(_rec(age=5.0))
    assert st == "unknown"
    assert "ExpiredToken" in detail


def test_an_expired_run_does_not_block_the_runner(runs, monkeypatch):
    """Before the fix, a run older than AWS's record and with no stored outcome made 'run' refuse a new job."""
    _use(monkeypatch, _reply(254, stderr=NOT_FOUND))
    msc._save(_rec("20261031-120000-old", age=40 * DAY))
    msc._save(_rec("20261208-120000-new", age=5.0))
    assert msc._runs_in_progress("i-0aaa") == ["20261208-120000-new"]


@pytest.mark.parametrize("upload_fails", [False, True])
def test_the_temporary_file_of_an_upload_is_removed(monkeypatch, upload_fails):
    """_s3_put_bytes hands the bytes to the CLI in a temporary file, and removes it whether or not the copy works."""
    seen: dict = {}

    def fake_aws(*args, **kwargs):
        seen["path"] = Path(args[3])
        seen["bytes"] = seen["path"].read_bytes()
        seen["url"] = args[4]
        if upload_fails:
            raise SystemExit("aws s3 cp failed")
        return _reply(0)

    monkeypatch.setattr(msc, "aws", fake_aws)
    if upload_fails:
        with pytest.raises(SystemExit):
            msc._s3_put_bytes(b"bundle", "s3://b/runs/x/code.tgz")
    else:
        msc._s3_put_bytes(b"bundle", "s3://b/runs/x/code.tgz")
    assert (seen["bytes"], seen["url"]) == (b"bundle", "s3://b/runs/x/code.tgz")
    assert not seen["path"].exists()
