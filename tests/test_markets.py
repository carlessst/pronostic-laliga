import numpy as np
from scipy.stats import poisson

from predictor.markets import derive_markets, score_grid


def test_grid_normalized_and_markets_coherent():
    g = score_grid(1.7, 0.95, rho=-0.1)
    assert g.shape == (11, 11)
    m = derive_markets(g)
    assert abs(m["p_home"] + m["p_draw"] + m["p_away"] - 1) < 1e-8
    for line in ("0.5", "1.5", "2.5", "3.5", "4.5"):
        assert abs(m[f"over_{line}"] + m[f"under_{line}"] - 1) < 1e-8
    assert abs(m["p_1x"] - (m["p_home"] + m["p_draw"])) < 1e-12
    assert len(m["top_scores"]) == 5 and m["top_scores"][0]["p"] >= m["top_scores"][1]["p"]
    assert (g >= 0).all()


def test_independent_poisson_matches_closed_form():
    g = score_grid(1.5, 1.0, rho=0.0)
    ph = sum(poisson.pmf(i, 1.5) * poisson.pmf(j, 1.0) for i in range(11) for j in range(11) if i > j)
    tot = sum(poisson.pmf(i, 1.5) * poisson.pmf(j, 1.0) for i in range(11) for j in range(11))
    assert abs(derive_markets(g)["p_home"] - ph / tot) < 1e-10


def test_negative_rho_inflates_low_draws():
    g0, g1 = score_grid(1.3, 1.1, 0.0), score_grid(1.3, 1.1, -0.15)
    assert g1[0, 0] > g0[0, 0] and g1[1, 1] > g0[1, 1]


def test_btts_and_clean_sheets():
    m = derive_markets(score_grid(1.4, 1.2))
    g = score_grid(1.4, 1.2)
    assert abs(m["btts"] - g[1:, 1:].sum()) < 1e-12
    assert abs(m["home_clean_sheet"] - g[:, 0].sum()) < 1e-12
    assert 0 <= m["tail_mass"] < 1e-3
