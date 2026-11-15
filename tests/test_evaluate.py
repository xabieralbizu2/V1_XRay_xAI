"""Tests for the frozen primary metrics (src/evaluate.py) on synthetic data.

The key test reproduces the lesson of Stage 3: a constant "AP bonus" is invisible to
within-view AUC but shows up in view leakage (M2) and the Normal false-positive gap (M3).
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluate import (
    bias_metrics,
    bootstrap_bias_metrics,
    decision_scores,
    fast_auc,
    per_view_thresholds,
    threshold_at_sensitivity,
)


def synthetic_cohort(n: int = 4000, ap_bonus: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """RSNA-like cohort: AP has higher prevalence and fewer Normal negatives than PA.

    The score depends on the true label only, plus `ap_bonus` added to every AP study.
    """
    rng = np.random.default_rng(seed)
    is_ap = rng.random(n) < 0.456
    target = rng.random(n) < np.where(is_ap, 0.383, 0.093)
    p_normal = np.where(is_ap, 0.134 / 0.617, 0.497 / 0.907)  # Normal share among negatives
    normal = ~target & (rng.random(n) < p_normal)
    score = 1.5 * target + rng.normal(size=n) + ap_bonus * is_ap
    cls = np.where(target, "Lung Opacity", np.where(normal, "Normal", "No Lung Opacity / Not Normal"))
    return pd.DataFrame({"view": np.where(is_ap, "AP", "PA"), "target": target.astype(int),
                         "class": cls, "score": score})


def metrics_of(df: pd.DataFrame, d=None) -> dict:
    d = df.score.to_numpy() if d is None else d
    return bias_metrics(d, df.target.to_numpy(), (df.view == "AP").to_numpy(),
                        (df["class"] == "Normal").to_numpy())


# --- fast_auc ---------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_fast_auc_matches_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.random(500) < 0.3
    s = rng.normal(size=500) + y
    assert fast_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_fast_auc_handles_ties_like_sklearn():
    rng = np.random.default_rng(0)
    y = rng.random(1000) < 0.4
    s = rng.integers(0, 5, size=1000)  # heavy ties
    assert fast_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_fast_auc_extremes():
    assert fast_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert fast_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert fast_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


# --- thresholds -------------------------------------------------------------------------------

# np.quantile interpolates between positives, so the achieved sensitivity can fall short of the
# target by less than one positive (e.g. 89.6 % with 202 positives). The tests allow that slack;
# np.quantile(..., method="lower") would guarantee ">= target" exactly.

@pytest.mark.parametrize("sensitivity", [0.8, 0.9, 0.95])
@pytest.mark.parametrize("seed", range(3))
def test_threshold_reaches_target_sensitivity(sensitivity, seed):
    df = synthetic_cohort(seed=seed)
    pos = df.score[df.target == 1]
    thr = threshold_at_sensitivity(df.score, df.target, sensitivity)
    achieved = (pos >= thr).mean()
    assert achieved >= sensitivity - 1 / len(pos)
    assert achieved < sensitivity + 0.01  # and not much more


def test_per_view_thresholds_reach_sensitivity_in_each_view():
    df = synthetic_cohort(ap_bonus=1.0)
    thr = per_view_thresholds(df, "score", 0.9)
    assert set(thr) == {"AP", "PA"}
    for view, d in df.groupby("view"):
        pos = d.score[d.target == 1]
        assert (pos >= thr[view]).mean() >= 0.9 - 1 / len(pos)


def test_per_view_decision_score_keeps_within_view_auc():
    """Subtracting a constant per view cannot change within-view AUC (claim in evaluate.py)."""
    val, test = synthetic_cohort(seed=1, ap_bonus=1.0), synthetic_cohort(seed=2, ap_bonus=1.0)
    raw = metrics_of(test)
    shifted = metrics_of(test, decision_scores(val, test, "score", per_view=True))
    assert shifted["auc_ap"] == pytest.approx(raw["auc_ap"])
    assert shifted["auc_pa"] == pytest.approx(raw["auc_pa"])


# --- bias metrics (M1-M3) ---------------------------------------------------------------------

def test_unbiased_model_has_no_leakage_and_no_gap():
    df = synthetic_cohort(n=20000, ap_bonus=0.0)
    m = metrics_of(df, decision_scores(df, df, "score"))
    assert m["leakage"] == pytest.approx(0.5, abs=0.03)
    assert m["m3_gap"] == pytest.approx(0.0, abs=2.0)


def test_ap_bonus_is_invisible_to_within_view_auc_but_not_to_m2_m3():
    """The lesson of Stage 3, as a test."""
    fair, biased = synthetic_cohort(ap_bonus=0.0), synthetic_cohort(ap_bonus=1.0)
    m_fair = metrics_of(fair, decision_scores(fair, fair, "score"))
    m_biased = metrics_of(biased, decision_scores(biased, biased, "score"))

    # M1: identical, the bonus is a constant within each view
    assert m_biased["auc_ap"] == pytest.approx(m_fair["auc_ap"])
    assert m_biased["auc_pa"] == pytest.approx(m_fair["auc_pa"])
    # M2 and M3: the bias appears when comparing across views
    assert m_biased["leakage"] > 0.7
    assert m_biased["m3_gap"] > 10
    assert m_biased["fpr_normal_ap"] > m_biased["fpr_normal_pa"]


def test_m3_gap_is_difference_of_normal_fprs():
    df = synthetic_cohort(ap_bonus=0.5)
    m = metrics_of(df, decision_scores(df, df, "score"))
    assert m["m3_gap"] == pytest.approx(m["fpr_normal_ap"] - m["fpr_normal_pa"])


def test_per_view_threshold_equalises_sensitivity():
    df = synthetic_cohort(n=20000, ap_bonus=1.0)
    m = metrics_of(df, decision_scores(df, df, "score", per_view=True))
    assert m["sens_ap"] == pytest.approx(90, abs=1)
    assert m["sens_pa"] == pytest.approx(90, abs=1)


# --- bootstrap --------------------------------------------------------------------------------

def test_bootstrap_cis_contain_point_and_reference_delta_is_zero():
    test = synthetic_cohort(n=1500)
    d = test.score.to_numpy()
    decision = {"E1": d, "same": d.copy(), "shifted_ap": d + 1.0 * (test.view == "AP")}
    table, deltas = bootstrap_bias_metrics(decision, test, ref="E1", n_boot=200)

    assert (table.ci_low <= table.value + 1e-12).all()
    assert (table.value <= table.ci_high + 1e-12).all()
    same = deltas[deltas.model == "same"]
    assert np.allclose(same[["delta", "ci_low", "ci_high"]], 0)
    assert "E1" not in set(deltas.model)
    leak = deltas.query("model == 'shifted_ap' and metric == 'leakage'").iloc[0]
    assert leak.ci_low > 0  # the paired CI detects the added view bias
