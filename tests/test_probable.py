import pandas as pd

from predictor.probable import probable_xi, season_stats

XI = [("1", "Porter", "G", "1"), ("2", "Lateral Dret", "RB", "2"), ("3", "Central A", "CD-R", "4"),
      ("4", "Central B", "CD-L", "5"), ("5", "Lateral Esq", "LB", "3"), ("6", "Pivot", "DM", "6"),
      ("7", "Interior A", "CM-R", "8"), ("8", "Interior B", "CM-L", "10"), ("9", "Extrem Dret", "RW", "7"),
      ("10", "Davanter", "F", "9"), ("11", "Extrem Esq", "LW", "11")]
BENCH = [("12", "Central Suplent", "SUB", "15"), ("13", "Davanter Suplent", "SUB", "19"), ("14", "Porter Suplent", "SUB", "13")]


def _match(k, xi, bench, goals=None):
    fid, date = f"S_m{k}", f"2026-09-{k + 1:02d}T18:00Z"
    rows = []
    for pid, name, pos, num in xi:
        rows.append(dict(fixture_id=fid, date=date, team="T", player=pid, name=name, short=name, status="start", pos=pos,
                         number=num, formation="4-3-3", subbed_in=0, goals=(goals or {}).get(pid, 0), assists=0, yellow=0, red=0))
    for pid, name, pos, num in bench:
        rows.append(dict(fixture_id=fid, date=date, team="T", player=pid, name=name, short=name, status="bench", pos=pos,
                         number=num, formation="4-3-3", subbed_in=int(pid == "13"), goals=0, assists=0, yellow=0, red=0))
    return rows


def _history():
    rows = []
    for k in range(1, 6):
        xi = list(XI)
        if k == 2:  # el central suplent juga un partit de central esquerre
            xi[3] = ("12", "Central Suplent", "CD-L", "15")
            bench = [("4", "Central B", "SUB", "5")] + BENCH[1:]
        else:
            bench = BENCH
        rows += _match(k, xi, bench, goals={"10": 1})
    return pd.DataFrame(rows)


def test_probable_is_last_xi_when_nobody_is_missing():
    lu = probable_xi(_history(), "T", pd.Timestamp("2026-10-01", tz="UTC"), absent=[])
    assert lu["formation"] == "4-3-3"
    assert sorted(p["id"] for p in lu["players"] if p["starter"]) == sorted(pid for pid, *_ in XI)
    assert not lu["changes"]


def test_injured_starter_replaced_by_same_line_player():
    lu = probable_xi(_history(), "T", pd.Timestamp("2026-10-01", tz="UTC"), absent=["Central B"])
    starters = {p["id"]: p for p in lu["players"] if p["starter"]}
    assert "4" not in starters and "12" in starters
    assert starters["12"]["pos"] == "CD-L"  # ocupa el lloc del que falta
    assert lu["changes"] == [{"out": "Central B", "in": "Central Suplent"}]


def test_absent_names_matched_loosely():
    lu = probable_xi(_history(), "T", pd.Timestamp("2026-10-01", tz="UTC"), absent=["Davanter"])
    ids = {p["id"] for p in lu["players"] if p["starter"]}
    assert "10" not in ids and "13" in ids


def test_only_matches_before_cutoff_are_used():
    lu = probable_xi(_history(), "T", pd.Timestamp("2026-09-04T00:00Z"), absent=[])
    # abans del 4/9 l'últim partit és el 2n, amb el central suplent de titular
    assert "12" in {p["id"] for p in lu["players"] if p["starter"]}


def test_season_stats_counts_apps_goals():
    st = season_stats(_history(), "T", pd.Timestamp("2026-10-01", tz="UTC"))
    assert st["10"]["goals"] == 5 and st["10"]["starts"] == 5 and st["10"]["apps"] == 5
    assert st["13"]["apps"] == 5 and st["13"]["starts"] == 0  # surt de la banqueta a cada partit
    assert st["14"]["apps"] == 0


def test_no_history_returns_none():
    assert probable_xi(_history(), "Altre", pd.Timestamp("2026-10-01", tz="UTC"), absent=[]) is None


def test_match_ff_short_names_to_espn():
    from predictor.probable import match_player
    cands = {"roger brugue": "1", "isi palazon": "2", "andrei ratiu": "3", "jorge de frutos": "4", "unai lopez": "5",
             "alvaro garcia": "6"}
    assert match_player("Brugui", "roger-brugue", cands) == "1"
    assert match_player("Isi", "isi-palazon", cands) == "2"
    assert match_player("Ratiu", "andrei-florin", cands) == "3"
    assert match_player("De Frutos", "jorge-de-frutos", cands) == "4"
    assert match_player("Álvaro García", "alvaro-garcia", cands) == "6"
    assert match_player("Desconegut", "desconegut-total", cands) is None
