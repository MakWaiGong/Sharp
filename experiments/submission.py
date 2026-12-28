"""Persist one complete scalar prediction set. Never read the evaluator's labels."""
import hashlib
import json
import os
from pathlib import Path

from data_pipeline.local import numeric, token


def align(rows, patients):
    """Failure rows are mandatory too; no self-scoring or extra columns."""
    if not isinstance(rows, list) or len(rows) != len(patients):
        raise ValueError("one row per requested patient is required")
    by_patient = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"patient", "fold", "value", "reason"}:
            raise ValueError("prediction fields: patient, fold, value, reason")
        key, value, reason = row["patient"], row["value"], row["reason"]
        if not isinstance(key, str) or key in by_patient or key not in patients or row["fold"] != patients[key]:
            raise ValueError("unknown, duplicate or wrong-fold prediction key")
        if value is None:
            if not isinstance(reason, str) or not reason.strip() or len(reason) > 256:
                raise ValueError("failed prediction requires a short reason")
        elif not numeric(value) or reason is not None:
            raise ValueError("expected finite scalar and null reason")
        by_patient[key] = row
    if set(patients) != set(by_patient):
        raise ValueError("prediction roster mismatch")
    return [by_patient[p] for p in patients]


def publish(run_root: Path, run_id: str, context: dict, rows: list):
    """Reserve an ID by mkdir; a complete file, never a partial one, is visible."""
    body = {**context, "schema": 1, "run_id": run_id, "predictions": rows}
    payload = (json.dumps(body, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n").encode()
    directory = run_root / token(run_id)
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        raise ValueError("run ID already reserved; no overwrite") from None
    # A failed write deliberately leaves the ID reserved. Do not reuse it.
    pending = directory / ".submission.tmp"
    with pending.open("xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.link(pending, directory / "submission.json")  # atomic, no replacement
    pending.unlink()
    return {"run_id": run_id, "rows": len(rows), "failures": sum(r["value"] is None for r in rows),
            "sha256": hashlib.sha256(payload).hexdigest(), "scored": False}
