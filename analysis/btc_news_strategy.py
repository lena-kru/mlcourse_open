"""
Strategy prototype: trade BTC based on engagement-heavy news.

This script:
1. extracts bitcoin-related news items from `data/howpop_train.csv`
2. scores their sentiment with a Russian-language transformer
3. aggregates per-day news intensity features
4. downloads BTC-USD prices (daily)
5. aligns news features with next-day BTC returns
6. surfaces the most correlated news features
7. backtests a simple short-only strategy that sells when engagement z-scores spike

Outputs are written to `analysis/outputs/`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from transformers import pipeline


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


@dataclass
class BacktestResult:
    threshold: float
    transaction_cost: float
    trades: int
    net_return: float
    max_drawdown: float
    win_rate: float
    avg_trade: float
    sharpe: float


def load_news() -> pd.DataFrame:
    """Load bitcoin-related articles from the Howpop dataset."""
    df = pd.read_csv(DATA_DIR / "howpop_train.csv", parse_dates=["published"])
    mask = df["title"].str.contains("bitcoin|btc", case=False, na=False)
    btc_df = df.loc[mask].copy().reset_index(drop=True)
    btc_df["date"] = btc_df["published"].dt.floor("D")
    btc_df["hour"] = (
        btc_df["published"].dt.hour + btc_df["published"].dt.minute / 60.0
    )
    return btc_df


def score_sentiment(news_df: pd.DataFrame) -> pd.DataFrame:
    """Score titles with a Russian sentiment model (positive-negative probability gap)."""
    if news_df.empty:
        news_df["sentiment"] = []
        return news_df

    clf = pipeline(
        task="sentiment-analysis",
        model="cointegrated/rubert-tiny-sentiment-balanced",
        device=-1,
        top_k=None,
    )

    scores: List[List[Dict[str, float]]] = clf(
        news_df["title"].tolist(),
        truncation=True,
        batch_size=16,
    )

    def to_scalar(entry: List[Dict[str, float]]) -> float:
        bucket = {item["label"]: item["score"] for item in entry}
        return bucket.get("positive", 0.0) - bucket.get("negative", 0.0)

    news_df["sentiment"] = [to_scalar(entry) for entry in scores]
    return news_df


def enrich_features(news_df: pd.DataFrame) -> pd.DataFrame:
    """Create per-article engineered inputs before aggregation."""
    news_df["votes_diff"] = news_df["votes_plus"] - news_df["votes_minus"]
    news_df["log_views"] = np.log1p(news_df["views"].fillna(0))
    news_df["engagement"] = (
        news_df["views"].fillna(0)
        + 20 * news_df["comments"].fillna(0)
        + 10 * news_df["favs"].fillna(0)
    )
    news_df["is_polling"] = news_df["polling"].astype(int)
    news_df["is_positive"] = (news_df["sentiment"] > 0.05).astype(int)
    news_df["is_negative"] = (news_df["sentiment"] < -0.05).astype(int)

    flow_dummies = pd.get_dummies(news_df["flow"], prefix="flow")
    if not flow_dummies.empty:
        news_df = pd.concat([news_df, flow_dummies], axis=1)
    return news_df


def aggregate_daily(news_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate engineered features to daily resolution."""
    if news_df.empty:
        return pd.DataFrame()

    agg_map: Dict[str, List[str] | str] = {
        "sentiment": ["sum", "mean"],
        "votes_diff": ["sum", "mean"],
        "views": "sum",
        "comments": "sum",
        "favs": "sum",
        "engagement": "sum",
        "log_views": ["sum", "mean"],
        "hour": "mean",
        "is_polling": "mean",
        "is_positive": "sum",
        "is_negative": "sum",
        "title": "count",
    }

    flow_cols = [col for col in news_df.columns if col.startswith("flow_")]
    for col in flow_cols:
        agg_map[col] = "sum"

    grouped = news_df.groupby("date").agg(agg_map)
    grouped.columns = [
        "_".join(filter(None, map(str, col))).strip("_")
        for col in grouped.columns
    ]
    grouped = grouped.rename(columns={"title_count": "article_count"})

    weighted_sentiment = (news_df["sentiment"] * news_df["log_views"]).groupby(
        news_df["date"]
    ).sum()
    grouped["sentiment_weighted"] = weighted_sentiment.reindex(
        grouped.index, fill_value=0.0
    )

    grouped["engagement_mean"] = (
        news_df.groupby("date")["engagement"].mean().reindex(
            grouped.index, fill_value=0.0
        )
    )
    grouped = grouped.reset_index()
    return grouped


def fetch_prices(start: str = "2014-01-01", end: str = "2016-12-31") -> pd.DataFrame:
    """Download BTC-USD daily closes."""
    price = yf.download(
        "BTC-USD",
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if isinstance(price.columns, pd.MultiIndex):
        price.columns = [col[0] for col in price.columns]
    price = price.reset_index()
    price = price[["Date", "Close", "Volume"]].rename(columns={"Date": "date"})
    price = price.sort_values("date")
    price["return"] = price["Close"].pct_change()
    price["future_return"] = price["Close"].pct_change().shift(-1)
    return price


def merge_datasets(
    price_df: pd.DataFrame, feature_df: pd.DataFrame
) -> Tuple[pd.DataFrame, List[str]]:
    """Align news features with price returns and fill missing days."""
    merged = price_df.merge(feature_df, on="date", how="left")
    feature_cols = [col for col in feature_df.columns if col != "date"]
    merged[feature_cols] = merged[feature_cols].fillna(0)
    merged = merged.sort_values("date").reset_index(drop=True)
    return merged, feature_cols


def rank_correlations(
    merged: pd.DataFrame, feature_cols: List[str], top_n: int = 10
) -> pd.Series:
    """Compute correlation of each news feature with next-day returns."""
    mask = merged["future_return"].notna()
    correlations = (
        merged.loc[mask, feature_cols]
        .corrwith(merged.loc[mask, "future_return"])
        .dropna()
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    return correlations.head(top_n)


def _expanding_zscore(series: pd.Series, min_periods: int = 5) -> pd.Series:
    """Compute expanding z-score with look-ahead bias avoided."""
    expanding = series.expanding(min_periods=min_periods)
    mean = expanding.mean().shift(1)
    std = expanding.std().shift(1)
    z = (series - mean) / std
    z = z.where(std > 0).fillna(0)
    return z


def backtest_engagement_short(
    merged: pd.DataFrame,
    threshold: float = 1.0,
    cost: float = 0.002,
) -> Tuple[pd.DataFrame, BacktestResult]:
    """Short BTC when engagement features spike above threshold."""
    df = merged.copy()
    news_mask = df["article_count"] > 0

    df["comments_z"] = _expanding_zscore(
        df["comments_sum"].where(news_mask), min_periods=3
    )
    df["votes_z"] = _expanding_zscore(
        df["votes_diff_sum"].where(news_mask), min_periods=3
    )
    df["engagement_signal"] = 0.5 * df["comments_z"] + 0.5 * df["votes_z"]

    df["signal"] = np.where(
        (news_mask) & (df["engagement_signal"] > threshold),
        -1,
        0,
    )

    df["strategy_return"] = df["signal"] * df["future_return"]

    trade_flag = df["signal"].diff().abs().fillna(0)
    # count position openings; both entry & exit share the cost parameter
    df["transaction_cost"] = trade_flag * cost
    df["net_return"] = df["strategy_return"] - df["transaction_cost"]

    df["equity"] = (1 + df["net_return"].fillna(0)).cumprod()
    rolling_max = df["equity"].cummax()
    drawdown = df["equity"] / rolling_max - 1

    trades = df.loc[df["signal"] != 0, "net_return"]
    sharpe = 0.0
    if df["net_return"].std() > 0:
        sharpe = (
            df["net_return"].mean() / df["net_return"].std() * np.sqrt(365)
        )

    result = BacktestResult(
        threshold=threshold,
        transaction_cost=cost,
        trades=int((df["signal"] != 0).sum()),
        net_return=float(df["equity"].iloc[-2] - 1),
        max_drawdown=float(drawdown.min()),
        win_rate=float((trades > 0).mean()) if not trades.empty else 0.0,
        avg_trade=float(trades.mean()) if not trades.empty else 0.0,
        sharpe=float(sharpe),
    )

    return df, result


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def write_outputs(
    daily_features: pd.DataFrame,
    merged: pd.DataFrame,
    correlations: pd.Series,
    backtest_df: pd.DataFrame,
    backtest_stats: BacktestResult,
) -> None:
    ensure_output_dir()
    daily_features.to_csv(OUTPUT_DIR / "btc_news_daily_features.csv", index=False)
    merged.to_csv(OUTPUT_DIR / "btc_news_price_features.csv", index=False)
    backtest_df.to_csv(OUTPUT_DIR / "btc_news_strategy_signals.csv", index=False)
    correlations.to_csv(OUTPUT_DIR / "btc_news_feature_correlations.csv")

    metrics = {
        "threshold": backtest_stats.threshold,
        "transaction_cost": backtest_stats.transaction_cost,
        "trades": backtest_stats.trades,
        "net_return": backtest_stats.net_return,
        "max_drawdown": backtest_stats.max_drawdown,
        "win_rate": backtest_stats.win_rate,
        "avg_trade": backtest_stats.avg_trade,
        "sharpe": backtest_stats.sharpe,
        "top_correlations": correlations.to_dict(),
    }
    (OUTPUT_DIR / "btc_news_strategy_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )


def main() -> None:
    news = load_news()
    news = score_sentiment(news)
    news = enrich_features(news)
    daily = aggregate_daily(news)

    prices = fetch_prices(start="2014-01-01", end="2016-12-31")
    merged, feature_cols = merge_datasets(prices, daily)
    correlations = rank_correlations(merged, feature_cols, top_n=10)
    backtest_df, backtest_stats = backtest_engagement_short(merged)

    write_outputs(daily, merged, correlations, backtest_df, backtest_stats)

    print("Top correlated features (abs):\n", correlations)
    print("\nBacktest summary:")
    print(backtest_stats)


if __name__ == "__main__":
    main()