import numpy as np
import pandas as pd
import pytest

from predictor.schema import MATCH_COLUMNS, make_fixture_id


def simulate_league(n_seasons=3, n_teams=10, seed=0, start="2020-08-15", strengths=None):
    """Lliga sintètica a doble volta; força d'atac = -força de defensa."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(n_teams)]
    s = np.linspace(0.5, -0.5, n_teams) if strengths is None else np.asarray(strengths)
    rows, t0 = [], pd.Timestamp(start, tz="UTC")
    for season in range(n_seasons):
        day = t0 + pd.Timedelta(days=365 * season)
        pairs = [(h, a) for h in range(n_teams) for a in range(n_teams) if h != a]
        rng.shuffle(pairs)
        for k, (h, a) in enumerate(pairs):
            lh = np.exp(0.15 + 0.25 + s[h] - s[a])
            la = np.exp(0.15 + s[a] - s[h])
            ko = day + pd.Timedelta(days=int(k // (n_teams // 2)) * 3, hours=19)
            seas = f"{ko.year}-{(ko.year + 1) % 100:02d}"
            row = {c: np.nan for c in MATCH_COLUMNS}
            row.update(fixture_id=make_fixture_id(f"S{season}", teams[h], teams[a]), season=f"S{season}",
                       kickoff_utc=ko, home=teams[h], away=teams[a], home_goals=rng.poisson(lh),
                       away_goals=rng.poisson(la), status="played", source="sim")
            rows.append(row)
    df = pd.DataFrame(rows, columns=MATCH_COLUMNS).sort_values("kickoff_utc").reset_index(drop=True)
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True)
    return df


@pytest.fixture(scope="session")
def league():
    return simulate_league()
