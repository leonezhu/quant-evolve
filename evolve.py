"""策略进化飞轮：程序搜索 + 自动判官。

基因 = 策略参数向量 [fast_ma, slow_ma, 止损回撤%, 空仓冷却天数]
每代：变异/交叉生成候选 → 回测引擎打分 → 精英保留 → 下一代。
这就是 Heuristic Learning 的最小可跑形态：好坏由判官自动判定，无人肉打分。
"""
import random
import pandas as pd
from engine import run_backtest, score
from fetch_data import fetch

random.seed(2026)

GENE_MIN = {"fast": 3, "slow": 10, "stop_dd": 3, "cooldown": 0}
GENE_MAX = {"fast": 15, "slow": 60, "stop_dd": 20, "cooldown": 5}
KEYS = list(GENE_MIN)


def genome_random():
    g = {}
    g["fast"] = random.randint(GENE_MIN["fast"], 10)
    g["slow"] = random.randint(max(g["fast"] + 5, GENE_MIN["slow"]), GENE_MAX["slow"])
    g["stop_dd"] = random.randint(GENE_MIN["stop_dd"], GENE_MAX["stop_dd"])
    g["cooldown"] = random.randint(GENE_MIN["cooldown"], GENE_MAX["cooldown"])
    return g


def signal_from_genome(df: pd.DataFrame, g: dict) -> pd.Series:
    """基因 → 持仓序列：双均线金叉持币，组合回撤超阈值或冷却期空仓。"""
    fast = df["close"].rolling(g["fast"]).mean()
    slow = df["close"].rolling(g["slow"]).mean()
    pos = (fast > slow).astype(float)

    # 组合级回撤止损：近期组合回撤超过 stop_dd% 就空仓 cooldown 天
    equity = (1 + df["close"].pct_change().fillna(0) * pos.shift(1).fillna(0)).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1
    stop_days = (dd * 100 < -g["stop_dd"]).astype(int)
    # 止损信号向后冷却 N 天（近似：滚动和>0 则空仓）
    cool = stop_days.rolling(g["cooldown"] + 1 if g["cooldown"] > 0 else 1, min_periods=1).sum()
    pos[cool > 0] = 0.0
    return pos


def evaluate(df, g):
    m = run_backtest(df, signal_from_genome(df, g))
    return m, score(m)


def mutate(g):
    c = dict(g)
    k = random.choice(KEYS)
    step = max(1, (GENE_MAX[k] - GENE_MIN[k]) // 8)
    c[k] = max(GENE_MIN[k], min(GENE_MAX[k], c[k] + random.choice([-step, step])))
    if c["fast"] >= c["slow"]:
        c["slow"] = min(GENE_MAX["slow"], c["fast"] + 5)
    return c


def crossover(a, b):
    return {k: random.choice([a[k], b[k]]) for k in KEYS}


def evolve(df, generations=10, pop_size=24, elite=4):
    pop = [genome_random() for _ in range(pop_size)]
    history = []
    for gen in range(1, generations + 1):
        scored = sorted(((g, *evaluate(df, g)) for g in pop), key=lambda x: -x[2])
        best_genome, best_m, best_s = scored[0]
        history.append({"gen": gen, "score": best_s,
                        **{k: best_m[k] for k in ("annual_return", "max_drawdown", "sharpe", "trades")},
                        "gene": best_genome})

        # 精英保留（按分数取前 elite，去重防近亲）
        elite_genomes = []
        seen = set()
        for g, _, _ in scored:
            key = tuple(sorted(g.items()))
            if key not in seen:
                seen.add(key)
                elite_genomes.append(g)
            if len(elite_genomes) >= elite:
                break
        while len(elite_genomes) < elite:
            elite_genomes.append(random.choice(pop))

        nxt = list(elite_genomes)
        while len(nxt) < pop_size:
            if random.random() < 0.3:
                nxt.append(mutate(random.choice(elite_genomes)))
            else:
                nxt.append(mutate(crossover(random.choice(elite_genomes), random.choice(elite_genomes))))
        pop = nxt
    return history


if __name__ == "__main__":
    df = fetch()
    print(f"判官就绪: 茅台 {len(df)} 个交易日 ({df.date.min().date()}~{df.date.max().date()})\n")
    print(f"{'代':>3} {'分数':>7} {'年化':>8} {'最大回撤':>9} {'夏普':>6} {'交易数':>5}  最优基因")
    hist = evolve(df)
    for h in hist:
        g = h["gene"]
        print(f"{h['gen']:>3} {h['score']:>7.3f} {h['annual_return']*100:>7.1f}% {h['max_drawdown']*100:>8.1f}% {h['sharpe']:>6.2f} {h['trades']:>5}  fast={g['fast']} slow={g['slow']} stop={g['stop_dd']}% cool={g['cooldown']}")
    base = run_backtest(df, pd.Series(1.0, index=df.index))
    print(f"\n参照（一直满仓）: 年化 {base['annual_return']*100:.1f}% 回撤 {base['max_drawdown']*100:.1f}% 夏普 {base['sharpe']:.2f}")
    print("进化 winner:", hist[-1]["gene"])
