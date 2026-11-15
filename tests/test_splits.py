"""Tests for patient-level stratified splits (src/splits.py)."""
import numpy as np
import pandas as pd
import pytest

from src.splits import make_splits


@pytest.fixture
def meta():
    rng = np.random.default_rng(0)
    n = 5000
    view = np.where(rng.random(n) < 0.456, "AP", "PA")
    target = (rng.random(n) < np.where(view == "AP", 0.38, 0.09)).astype(int)
    age = rng.integers(1, 95, n)
    age[:5] = [0, 0, 150, 200, 121]  # invalid ages, as in RSNA
    return pd.DataFrame({"patientId": [f"p{i}" for i in range(n)], "view": view,
                         "target": target, "age": age})


def test_invalid_ages_are_excluded(meta):
    parts = pd.concat(make_splits(meta))
    assert len(parts) == len(meta) - 5
    assert parts.age.between(1, 120).all()


def test_splits_are_disjoint_and_complete(meta):
    train, val, test = make_splits(meta)
    ids = [set(d.patientId) for d in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(map(len, ids)) == len(meta) - 5


def test_split_sizes_and_stratification(meta):
    train, val, test = make_splits(meta)
    n = len(meta) - 5
    assert len(train) / n == pytest.approx(0.70, abs=0.005)
    assert len(val) / n == pytest.approx(0.15, abs=0.005)
    assert len(test) / n == pytest.approx(0.15, abs=0.005)
    ref = pd.concat([train, val, test])
    for part in (train, val, test):
        assert part.target.mean() == pytest.approx(ref.target.mean(), abs=0.01)
        assert (part.view == "AP").mean() == pytest.approx((ref.view == "AP").mean(), abs=0.01)


def test_splits_are_deterministic(meta):
    a, b = make_splits(meta), make_splits(meta)
    for x, y in zip(a, b):
        assert list(x.patientId) == list(y.patientId)
