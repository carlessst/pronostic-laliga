import pandas as pd

from predictor.backtest import summarize, walk_forward
from predictor.models.dixon_coles import DixonColesModel


class SpyModel:
    name = "spy"

    def __init__(self):
        self.as_of = None

    def fit(self, matches, as_of):
        self.as_of = as_of
        SpyModel.seen.append((as_of, matches[pd.to_datetime(matches.kickoff_utc, utc=True) >= as_of]))

    def predict(self, home, away):
        from predictor.models.base import Forecast
        return Forecast(0.4, 0.3, 0.3)


def test_walk_forward_never_predicts_with_same_block(league):
    SpyModel.seen = []
    start = str(league.kickoff_utc.iloc[150].date())
    preds = walk_forward(league, SpyModel, start=start, end="2030-01-01", refit_days=7)
    assert len(preds) == (league.kickoff_utc >= pd.Timestamp(start, tz="UTC")).sum()
    # cada predicció es fa amb un model ajustat abans del seu partit
    for fid, ko, as_of in preds[["fixture_id", "kickoff_utc", "as_of"]].itertuples(index=False):
        assert as_of <= ko < as_of + pd.Timedelta(days=7)


def test_summarize_reports_partitions(league):
    preds = walk_forward(league, DixonColesModel, start=str(league.kickoff_utc.iloc[150].date()),
                         end="2030-01-01")
    preds["kickoff_utc"] = preds["kickoff_utc"] + pd.DateOffset(years=2)  # cau a 'validation'
    s = summarize(preds)
    v = s["dixon-coles"]["validation"]
    assert v["n"] > 0 and 0 < v["log_loss"] < 1.2
