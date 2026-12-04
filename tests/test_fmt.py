import pandas as pd

from predictor.site.fmt import day, de, pct


def test_catalan_formatting():
    assert de("Espanyol") == "d'Espanyol" and de("Getafe") == "de Getafe" and de("Hércules") == "d'Hércules"
    assert pct(0.4567) == "45,7 %"
    assert day(pd.Timestamp("2026-10-10T19:00Z")) == "dissabte 10 d'octubre"
