import glob
import json
from pathlib import Path

import pytest

from predictor.teams import UnknownTeamError, canonical_team
from predictor.schema import make_fixture_id

FIX = Path(__file__).parent / "fixtures" / "openfootball"


def test_aliases_resolve_to_same_team():
    assert canonical_team("Ath Madrid") == canonical_team("Club Atlético de Madrid") == "Atlético de Madrid"
    assert canonical_team("Espanol") == "Espanyol"


def test_unknown_team_raises():
    with pytest.raises(UnknownTeamError):
        canonical_team("Desconegut FC")


def test_fixture_id():
    assert make_fixture_id("2026-27", "Real Madrid", "FC Barcelona") == "2026-27_real-madrid_fc-barcelona"
    assert make_fixture_id("2026-27", "Atlético de Madrid", "Alavés") == "2026-27_atletico-de-madrid_alaves"


def test_all_openfootball_names_resolve():
    for f in glob.glob(str(FIX / "es_*.json")):
        for m in json.loads(Path(f).read_text())["matches"]:
            canonical_team(m["team1"])
            canonical_team(m["team2"])
