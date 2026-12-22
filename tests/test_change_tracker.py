"""Unit tests for bi-temporal T1 -> T2 surface-water change state machine."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.change_tracker import STATE_NAMES, classify_water_change, summarize_water_change


def test_all_change_states_classified() -> None:
    prob_t1 = np.array([[0.10, 0.90, 0.65], [0.95, 0.10, 0.90]], dtype=np.float32)
    prob_t2 = np.array([[0.10, 0.85, 0.40], [0.20, 0.80, 0.90]], dtype=np.float32)
    valid_t2 = np.array([[True, True, True], [True, True, False]])

    states = classify_water_change(prob_t1, prob_t2, valid_t2=valid_t2, water_thresh=0.50, early_dry_delta=0.35)
    assert states[0, 0] == 0  # land
    assert states[0, 1] == 1  # permanent
    assert states[0, 2] == 2  # seasonal (drop=0.25 < 0.35)
    assert states[1, 0] == 3  # drying_early (drop=0.75 >= 0.35)
    assert states[1, 1] == 4  # newly_observed
    assert states[1, 2] == 5  # uncertain (cloud/invalid at T2)

    summary = summarize_water_change(states, pixel_size_m=24.0)
    assert summary["valid_pixels"] == 5
    assert summary["uncertain_pixels"] == 1
    assert set(summary["states"].keys()) == set(STATE_NAMES.values())


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        classify_water_change(np.zeros((4, 4)), np.zeros((4, 5)))
