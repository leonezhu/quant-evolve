"""判官：最小回测引擎（#118 规格重建）。

对一份策略持仓序列打分：年化收益 / 最大回撤 / 夏普。
信号到执行 shift(1) 防前视，分段复利算净值。
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 244


def run_backtest(df: pd.DataFrame, positions: pd.Series) -> dict:
    """df 需含 close 列；positions 为当日目标仓位(0/1)，内部 shift 防前视。"""
    pos = positions.shift(1).fillna(0.0)
    ret = df["close"].pct_change().fillna(0.0)
    strat_ret = ret * pos

    # 分段复利净值
    equity = (1 + strat_ret).cumprod()

    years = len(df) / TRADING_DAYS
    annual = equity.iloc[-1] ** (1 / years) - 1 if equity.iloc[-1] > 0 else -1.0

    peak = equity.cummax()
    max_dd = float((equity / peak - 1).min())

    std = strat_ret.std()
    sharpe = float(strat_ret.mean() / std * np.sqrt(TRADING_DAYS)) if std > 0 else 0.0

    return {
        "annual_return": round(float(annual), 4),
        "max_drawdown": round(max_dd, 4),
        "sharpe": round(sharpe, 2),
        "trades": int(pos.diff().abs().sum()),
        "equity": equity,
    }


def score(metrics: dict) -> float:
    """综合适应度：夏普为主，回撤惩罚。飞轮只认这个数。"""
    return round(metrics["sharpe"] - abs(metrics["max_drawdown"]) * 2, 3)
