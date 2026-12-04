import numpy as np
import pytest

from predictor.evaluate import accuracy, brier, calibration, log_loss, market_probs, rps


def test_log_loss_reference_values():
    y = np.array([0, 1, 2])
    assert log_loss(np.eye(3), y) == pytest.approx(0, abs=1e-9)
    assert log_loss(np.full((3, 3), 1 / 3), y) == pytest.approx(np.log(3))


def test_rps_and_brier_known_example():
    P, y = np.array([[0.5, 0.3, 0.2]]), np.array([0])
    assert rps(P, y) == pytest.approx(0.145)
    assert brier(P, y) == pytest.approx(0.25 + 0.09 + 0.04)
    assert brier(np.array([[0, 0, 1.0]]), y) == pytest.approx(2.0)


def test_accuracy_and_calibration():
    P = np.array([[0.6, 0.2, 0.2], [0.2, 0.2, 0.6], [0.7, 0.2, 0.1]])
    y = np.array([0, 0, 0])
    assert accuracy(P, y) == pytest.approx(2 / 3)
    cal = calibration(P, y, bins=10)
    home = [b for b in cal if b["outcome"] == "1" and b["n"] > 0]
    assert sum(b["n"] for b in home) == 3


def test_market_probs_remove_margin():
    p = market_probs(np.array([2.0]), np.array([3.4]), np.array([3.8]))
    assert p.sum() == pytest.approx(1)
    assert p[0, 0] > p[0, 2]
