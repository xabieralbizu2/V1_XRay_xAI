"""Consistency checks on the published results and splits (results/, splits/).

These protect the numbers in the README: if the code or a CSV changes, the verdict and the
split sizes must still match what is reported.
"""
from pathlib import Path

import pandas as pd
import pytest

from src.evaluate import fix_verdict

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIXES = ["E1 + per-view threshold", "E2", "E4"]


@pytest.fixture(scope="module")
def stage6():
    table = pd.read_csv(RESULTS / "stage6_test_metrics.csv")
    deltas = pd.read_csv(RESULTS / "stage6_test_deltas_vs_e1.csv")
    verdict = pd.read_csv(RESULTS / "stage6_verdict.csv").set_index("model")
    return table, deltas, verdict


def test_fix_verdict_reproduces_published_verdict(stage6):
    table, deltas, published = stage6
    recomputed = fix_verdict(table, deltas, FIXES)
    pd.testing.assert_frame_equal(recomputed, published.loc[FIXES], check_dtype=False,
                                  check_names=False)


def test_published_success_flags(stage6):
    *_, verdict = stage6
    assert verdict.loc["E4", "success"]
    assert verdict.loc["E1 + per-view threshold", "success"]
    assert not verdict.loc["E2", "success"]


def test_m3_gap_equals_difference_of_published_fprs(stage6):
    table, *_ = stage6
    v = table.pivot(index="model", columns="metric", values="value")
    pd.testing.assert_series_equal(v.m3_gap, v.fpr_normal_ap - v.fpr_normal_pa,
                                   check_names=False)


def test_published_cis_contain_point_estimates(stage6):
    table, deltas, _ = stage6
    for df, col in [(table, "value"), (deltas, "delta")]:
        assert (df.ci_low <= df[col] + 1e-9).all()
        assert (df[col] <= df.ci_high + 1e-9).all()


def test_headline_numbers_in_readme(stage6):
    table, *_ = stage6
    v = table.pivot(index="model", columns="metric", values="value")
    assert v.loc["E1", "auc"] == pytest.approx(0.865, abs=5e-4)
    assert v.loc["E1", "m3_gap"] == pytest.approx(15.6, abs=0.05)
    assert v.loc["E4", "m3_gap"] == pytest.approx(6.0, abs=0.05)


def test_patient_splits_are_disjoint_with_reported_sizes():
    splits = pd.read_csv(ROOT / "splits" / "patient_splits.csv")
    assert splits.patientId.is_unique
    assert splits.split.value_counts().to_dict() == {"train": 18675, "val": 4002, "test": 4002}
    assert len(splits) == 26679
