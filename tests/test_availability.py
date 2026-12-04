import pandas as pd

from predictor.availability import absence_features


def _long(rows):
    return pd.DataFrame(rows, columns=["season", "team", "idx", "player", "name", "status"])


def test_absent_regular_is_counted_from_previous_match():
    rows = []
    for i in range(1, 6):
        rows += [("S", "A", i, "p1", "Estrella", "start" if i < 5 else "out"),
                 ("S", "A", i, "p2", "Suplent", "bench"),
                 ("S", "A", i, "p3", "Titular", "start")]
    f = absence_features(_long(rows), window=10, min_imp=0.3)
    f = f.set_index("idx")
    # partit 5: encara no se sap que l'Estrella falta (al 4 hi era)
    assert f.loc[5, "absent_imp"] == 0
    # partit 6 (el següent, encara sense jugar): l'Estrella no era a la convocatòria del 5
    assert abs(f.loc[6, "absent_imp"] - 0.8) < 1e-9  # titular en 4 dels 5 partits
    assert f.loc[6, "absent_names"] == ["Estrella"]


def test_rotation_player_below_threshold_is_ignored():
    rows = []
    for i in range(1, 11):
        rows += [("S", "A", i, "p1", "Rotació", "start" if i % 5 == 0 else "bench")]
    rows += [("S", "A", 11, "p1", "Rotació", "out")]
    f = absence_features(_long(rows), window=10, min_imp=0.3).set_index("idx")
    assert f.loc[12, "absent_imp"] == 0


def test_player_who_left_is_not_absent():
    rows = [("S", "A", i, "p1", "Venut", "start") for i in range(1, 5)] + [("S", "A", 5, "p1", "Venut", "left")]
    f = absence_features(_long(rows)).set_index("idx")
    assert f.loc[6, "absent_imp"] == 0


def test_espn_absences_with_suspension():
    import numpy as np
    from predictor.availability import espn_absences
    fx = [dict(fixture_id=f"S_A_X{i}", season="S", home="A", away=f"X{i}",
               kickoff_utc=pd.Timestamp("2026-09-01", tz="UTC") + pd.Timedelta(days=7 * i),
               status="played" if i < 3 else "scheduled") for i in range(4)]
    m = pd.DataFrame(fx)
    lu = []
    for i in range(3):
        lu.append(dict(fixture_id=f"S_A_X{i}", team="A", player="p1", name="Estrella", status="start",
                       yellow=0, red=1 if i == 2 else 0))
        lu.append(dict(fixture_id=f"S_A_X{i}", team="A", player="p2", name="Lesionat", status="start" if i < 2 else "bench",
                       yellow=0, red=0))
    out = espn_absences(pd.DataFrame(lu), m, "S").set_index("fixture_id")
    nxt = out.loc["S_A_X3"]
    assert nxt.absent_names == ["Estrella"]  # vermella al partit anterior: sancionat
    assert nxt.side == "home"


def test_known_mode_uses_status_of_the_same_match():
    rows = []
    for i in range(1, 6):
        rows += [("S", "A", i, "p1", "Estrella", "start" if i < 5 else "known_out")]
    f = absence_features(_long(rows), mode="known").set_index("idx")
    assert f.loc[5, "absent_names"] == ["Estrella"] and f.loc[5, "absent_imp"] == 1.0
    assert f.loc[4, "absent_imp"] == 0
