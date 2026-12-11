"""Unit tests for analyze_agreement script and annotation package."""

from __future__ import annotations

import csv
import sys
import zipfile
from pathlib import Path

import openpyxl
import pytest

_repo_root = Path(__file__).resolve().parent.parent.parent
eval_src_path = str(_repo_root / "eval" / "src")
if eval_src_path not in sys.path:
    sys.path.insert(0, eval_src_path)
eval_path = str(_repo_root / "eval")
if eval_path not in sys.path:
    sys.path.insert(0, eval_path)

from analyze_agreement import bootstrap_hit10, load_key, load_sheet


def test_load_key_valid(tmp_path: Path):
    key_file = tmp_path / "test_key.csv"
    with open(key_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["row_id", "question_id", "first_annotator_label"])
        writer.writeheader()
        writer.writerow({"row_id": "1", "question_id": "q1", "first_annotator_label": "CORRECT"})
        writer.writerow({"row_id": "2", "question_id": "q2", "first_annotator_label": "AMBIGUOUS"})

    data = load_key(key_file)
    assert len(data) == 2
    assert data[1]["label"] == "CORRECT"
    assert data[2]["label"] == "AMBIGUOUS"


def test_load_sheet_refuses_missing_label(tmp_path: Path):
    sheet_file = tmp_path / "sheet.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Label"
    ws.append(["row_id", "question", "reference_answer", "evidence", "label", "note"])
    ws.append([1, "Q?", "Ans", "Ev", "", ""])  # empty label
    wb.save(sheet_file)

    with pytest.raises(ValueError, match="Missing label"):
        load_sheet(sheet_file)


def test_load_sheet_refuses_invalid_label(tmp_path: Path):
    sheet_file = tmp_path / "sheet.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Label"
    ws.append(["row_id", "question", "reference_answer", "evidence", "label", "note"])
    ws.append([1, "Q?", "Ans", "Ev", "INVALID_CHOICE", ""])
    wb.save(sheet_file)

    with pytest.raises(ValueError, match="Invalid label"):
        load_sheet(sheet_file)


def test_bootstrap_hit10():
    values = [1.0, 1.0, 0.0, 1.0]
    mean, lo, hi = bootstrap_hit10(values, n_resamples=1000, seed=42)
    assert pytest.approx(mean, 0.01) == 0.75
    assert 0.0 <= lo <= mean <= hi <= 1.0


def test_annotation_package_zip_integrity():
    zip_path = Path("eval/results/annotation/send_to_labmate.zip")
    assert zip_path.exists(), "send_to_labmate.zip must exist"

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert set(names) == {"annotation_sheet.xlsx", "annotation_instructions.md"}
        assert "annotation_key.csv" not in names

    # Load xlsx from package
    wb = openpyxl.load_workbook(Path("eval/results/annotation/annotation_sheet.xlsx"))
    assert wb.sheetnames == ["Instructions", "Label"]
    ws = wb["Label"]
    headers = [ws.cell(1, c).value for c in range(1, 7)]
    assert headers == ["row_id", "question", "reference_answer", "evidence", "label", "note"]

    # Ensure no first annotator labels exist
    for r in range(2, 102):
        assert ws.cell(r, 5).value is None
