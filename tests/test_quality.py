import pandas as pd

from predictor.quality import Profiles, team_absence


def test_star_absence_weighs_more_than_bench_player():
    rows = []
    for i in range(10):
        d = (pd.Timestamp("2026-09-01", tz="UTC") + pd.Timedelta(days=7 * i)).isoformat()
        rows += [dict(fixture_id=f"f{i}", date=d, team="FC Barcelona", name="Lamine Yamal", status="start", pos="RM",
                      goals=1, assists=1),
                 dict(fixture_id=f"f{i}", date=d, team="FC Barcelona", name="Suplent", status="bench", pos="SUB",
                      goals=0, assists=0),
                 dict(fixture_id=f"f{i}", date=d, team="FC Barcelona", name="Defensa", status="start", pos="CD-L",
                      goals=0, assists=0),
                 dict(fixture_id=f"f{i}", date=d, team="FC Barcelona", name="Davanter", status="start", pos="F",
                      goals=1, assists=0)]
    prof = Profiles(pd.DataFrame(rows)).at("FC Barcelona", pd.Timestamp("2026-12-01", tz="UTC"))
    att, dfn, _ = team_absence(prof, [("Lamine Yamal", 1.0)])
    assert abs(att - 2 / 3) < 1e-9 and dfn == 0
    att2, dfn2, _ = team_absence(prof, [("Suplent", 1.0), ("Defensa", 1.0)])
    assert att2 == 0 and dfn2 == 1.0


def test_long_injured_player_keeps_importance_from_before_injury():
    rows = []
    for i in range(30):
        d = (pd.Timestamp("2026-08-01", tz="UTC") + pd.Timedelta(days=7 * i)).isoformat()
        rows.append(dict(fixture_id=f"f{i}", date=d, team="Rayo Vallecano", name="Altre", status="start", pos="F",
                         goals=1, assists=0))
        if i < 20:  # titular fix els primers 20 partits, després lesionat 10 jornades (no convocat)
            rows.append(dict(fixture_id=f"f{i}", date=d, team="Rayo Vallecano", name="Lesionat", status="start",
                             pos="CD-L", goals=0, assists=1))
    prof = Profiles(pd.DataFrame(rows)).at("Rayo Vallecano", pd.Timestamp("2027-06-01", tz="UTC"))
    share, starts, is_def, recent = prof["lesionat"]
    assert starts == 1.0 and is_def and not recent
    assert abs(share - 0.5) < 1e-9  # 1 assistència de cada 2 gols de l'equip quan jugava
