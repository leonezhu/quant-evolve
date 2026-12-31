"""拉取茅台 600519 日线并缓存为 CSV（判官的粮食）。"""
import akshare as ak
import pandas as pd
from pathlib import Path

CSV = Path(__file__).parent / "data" / "600519.csv"


def fetch() -> pd.DataFrame:
    CSV.parent.mkdir(exist_ok=True)
    if CSV.exists():
        df = pd.read_csv(CSV, parse_dates=["date"])
        if len(df) >= 700:
            return df
    raw = ak.stock_zh_a_hist_em(symbol="600519", period="daily", start_date="20230101", adjust="qfq")
    df = raw.rename(columns={"日期": "date", "收盘": "close"})[["date", "close"]]
    df["date"] = pd.to_datetime(df["date"])
    df.to_csv(CSV, index=False)
    return df


if __name__ == "__main__":
    df = fetch()
    print(f"茅台 600519 前复权日线: {len(df)} 个交易日 ({df.date.min().date()} ~ {df.date.max().date()})")
    print(df.tail(3).to_string(index=False))
