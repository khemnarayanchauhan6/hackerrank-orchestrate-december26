"""Tests for final output.csv schema, compactness, and full 500-case coverage."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from config import AgentConfig
from agent.agent import OUTPUT_CSV_COLUMNS
from agent.data_loader import DatasetRepository


def test_output_csv_schema_and_coverage_if_present() -> None:
    cfg = AgentConfig()
    if not cfg.output_csv_path.exists():
        return
    repo = DatasetRepository(cfg)
    raw = cfg.output_csv_path.read_bytes()
    assert b"\r\n" not in raw, "output.csv must use LF line endings"

    with cfg.output_csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == OUTPUT_CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == len(repo.requests) == 500
    assert {r["case_id"] for r in rows} == {r.case_id for r in repo.requests}

    json_cols = [c for c in OUTPUT_CSV_COLUMNS if c.endswith("_json")]
    for row in rows:
        for col in json_cols:
            cell = row[col]
            assert "```" not in cell
            assert "\n" not in cell
            parsed = json.loads(cell)
            assert isinstance(parsed, list)
        assert "```" not in row["rationale"]
