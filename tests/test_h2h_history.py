from predictor.ingest.h2h_history import parse_rows, update


CSV = """Div,Date,HomeTeam,AwayTeam,FTHG,FTAG
SP2,12/09/1999,Santander,La Coruna,2,1
SP2,19/09/1999,Equip Inventat,La Coruna,0,0
SP2,26/09/1999,La Coruna,Santander,,
"""


def test_parse_keeps_known_teams_with_result():
    rows = parse_rows(CSV, "Segona")
    assert rows == [{"date": "1999-09-12", "competition": "Segona", "home": "Racing de Santander",
                     "away": "Deportivo", "home_goals": 2, "away_goals": 1}]


def test_update_downloads_once(tmp_path):
    calls = []

    def dl(url, dest):
        calls.append(url)
        dest.write_text(CSV)
        return True

    df = update(tmp_path / "raw", tmp_path / "h2h.csv", 1999, dl, first_model_year=1995)
    assert len(df) == 2 and set(df.competition) == {"LaLiga", "Segona"}  # SP1 1993-94 i 1994-95, SP2 1996-1999
    n = len(calls)
    update(tmp_path / "raw", tmp_path / "h2h.csv", 1999, dl, first_model_year=1995)
    assert len(calls) - n == 2  # només es refresquen les dues últimes temporades de Segona
