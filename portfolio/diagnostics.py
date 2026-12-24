import secretshield

import numpy as np
import pandas as pd


def _compound(x):
    return (1 + x).prod() - 1


def trade_log(df):
    cols = [
        "entry", "exit", "side", "days", "return", "status", "is_open",
        "regime_at_entry", "strategy_at_entry",
    ]
    side = np.sign(df["position"])
    held = side != 0
    episode = (side != side.shift(fill_value=0)).cumsum()
    sig_cols = [c for c in df.columns if c.startswith("sig_")]
    prev_sig = df[sig_cols].shift(1)
    prev_regime = df["regime"].shift(1) if "regime" in df else pd.Series(index=df.index)
    fill = df.attrs.get("fill_assumption", "next_available_open")
    factors = {}

    for i, date in enumerate(df.index):
        current_side = side.iloc[i]
        previous_side = side.iloc[i - 1] if i else 0
        current_episode = int(episode.iloc[i]) if current_side else None
        previous_episode = int(episode.iloc[i - 1]) if i and previous_side else None
        net_factor = 1 + float(df["strategy_return"].iloc[i] or 0)
        cost_fraction = (
            float(df["execution_cost_fraction"].iloc[i])
            if "execution_cost_fraction" in df else 0.0
        )
        if fill == "next_available_close":
            pre_cost = (
                1 + float(df["gross_strategy_return"].iloc[i])
                - float(df["borrow"].iloc[i])
            )
            cost_factor = net_factor / pre_cost if pre_cost > 0 else net_factor
            if (
                previous_episode is not None and current_episode is not None
                and previous_episode != current_episode and pre_cost > 0
            ):
                previous_position = float(df["position"].iloc[i - 1])
                current_position = float(df["position"].iloc[i])
                closing_share = (
                    abs(previous_position) / abs(current_position - previous_position)
                    if previous_position * current_position < 0 else 0.0
                )
                previous_cost_factor = (
                    1 - cost_fraction * closing_share / pre_cost
                )
                if previous_cost_factor > 0:
                    factors.setdefault(previous_episode, []).append(
                        pre_cost * previous_cost_factor
                    )
                    factors.setdefault(current_episode, []).append(
                        cost_factor / previous_cost_factor
                    )
                else:
                    factors.setdefault(current_episode, []).append(net_factor)
            else:
                if previous_episode is not None:
                    factors.setdefault(previous_episode, []).append(pre_cost)
                cost_episode = current_episode or previous_episode
                if cost_episode is not None:
                    factors.setdefault(cost_episode, []).append(cost_factor)
        elif (
            previous_episode is not None and current_episode is not None
            and previous_episode != current_episode
        ):
            previous_position = float(df["position"].iloc[i - 1])
            current_position = float(df["position"].iloc[i])
            overnight_factor = 1 + previous_position * float(
                df["overnight_return"].iloc[i]
            )
            closing_share = (
                abs(previous_position) / abs(current_position - previous_position)
                if previous_position * current_position < 0 else 0.0
            )
            overnight_factor -= cost_fraction * closing_share
            if overnight_factor > 0:
                factors.setdefault(previous_episode, []).append(overnight_factor)
                factors.setdefault(current_episode, []).append(net_factor / overnight_factor)
            else:
                factors.setdefault(current_episode, []).append(net_factor)
        else:
            active_episode = current_episode or previous_episode
            if active_episode is not None:
                factors.setdefault(active_episode, []).append(net_factor)

    rows = []
    final_episode = int(episode.iloc[-1]) if len(df) and held.iloc[-1] else None
    for group_id, chunk in df[held].groupby(episode[held]):
        start = chunk.index[0]
        names = [c[4:] for c in sig_cols if prev_sig.loc[start, c] != 0]
        is_open = group_id == final_episode
        last_active = chunk.index[-1]
        last_loc = df.index.get_loc(last_active)
        exit_date = (
            df.index[last_loc + 1]
            if not is_open and last_loc + 1 < len(df.index)
            else last_active
        )
        episode_factors = factors.get(int(group_id), [])
        rows.append({
            "entry": start,
            "exit": exit_date,
            "side": "LONG" if side.loc[start] > 0 else "SHORT",
            "days": len(episode_factors),
            "return": float(np.prod(episode_factors) - 1) if episode_factors else 0.0,
            "status": "open" if is_open else "closed",
            "is_open": is_open,
            "regime_at_entry": prev_regime.get(start, np.nan),
            "strategy_at_entry": "+".join(names),
        })
    trades = pd.DataFrame(rows, columns=cols)
    trades["is_open"] = trades["is_open"].astype(bool)
    return trades


def action_log(df):
    cols = ["date", "action", "from", "to", "price", "regime"]
    pos = df["position"]
    prev = pos.shift(1).fillna(0)
    if df.attrs.get("fill_assumption") == "next_available_open" and "open" in df:
        execution_price = df["open"]
    else:
        execution_price = df["close"]
    prev_regime = df["regime"].shift(1)
    changed = (pos - prev).abs() > 1e-9

    rows = []
    for date in df.index[changed]:
        p, q = prev.loc[date], pos.loc[date]
        if p == 0:
            action = "BUY" if q > 0 else "SHORT"
        elif q == 0:
            action = "SELL" if p > 0 else "COVER"
        elif p > 0 > q:
            action = "SELL and SHORT"
        elif p < 0 < q:
            action = "COVER and BUY"
        else:
            action = "ADD" if abs(q) > abs(p) else "REDUCE"
        rows.append({
            "date": date, "action": action,
            "from": round(p, 2), "to": round(q, 2),
            "price": round(execution_price.loc[date], 2),
            "regime": prev_regime.loc[date],
        })
    return pd.DataFrame(rows, columns=cols)


def trade_stats(trades, df, fee_rate):
    fees_drag = (
        df["execution_cost_fraction"].sum()
        if "execution_cost_fraction" in df
        else (df["trade"] * fee_rate).sum()
    )
    out = {
        "trades": len(trades),
        "completed_trades": (
            int((~trades["is_open"]).sum()) if "is_open" in trades else len(trades)
        ),
        "open_trades": (
            int(trades["is_open"].sum()) if "is_open" in trades else 0
        ),
        "time_in_market": (df["position"] != 0).mean(),
        "fees_drag": fees_drag,
        "borrow_drag": df["borrow"].sum() if "borrow" in df else 0.0,
        "profit_factor": None,
    }
    completed = trades[~trades["is_open"]] if "is_open" in trades else trades
    if len(completed):
        wins = completed[completed["return"] > 0]
        losses = completed[completed["return"] <= 0]
        gross_losses = -losses["return"].sum()
        out["win_rate"] = len(wins) / len(completed)
        out["profit_factor"] = wins["return"].sum() / gross_losses if gross_losses > 0 else None
        out["avg_win"] = wins["return"].mean() if len(wins) else 0.0
        out["avg_loss"] = losses["return"].mean() if len(losses) else 0.0
        out["avg_days_held"] = completed["days"].mean()
        out["average_holding_period"] = out["avg_days_held"]
    return out


def regime_table(df, fee_rate):
    tmp = df.assign(prev_regime=df["regime"].shift(1))
    tmp["ret"] = tmp["return"].fillna(0)
    tmp["strat"] = tmp["strategy_return"].fillna(0)
    tmp["fees"] = (
        tmp["execution_cost_fraction"]
        if "execution_cost_fraction" in tmp
        else tmp["trade"] * fee_rate
    )
    g = tmp.groupby("prev_regime")
    return pd.DataFrame({
        "days": g.size(),
        "in_market": g["position"].apply(lambda x: (x != 0).mean()),
        "strategy": g["strat"].apply(_compound),
        "stock": g["ret"].apply(_compound),
        "fees": g["fees"].sum(),
    })


def strategy_contribution(df):
    on_cols = [c for c in df.columns if c.startswith("on_")]
    active = df[on_cols].sum(axis=1).clip(lower=1)
    fill = df.attrs.get("fill_assumption", "next_available_open")
    out = {}
    components = {
        col[4:]: (df[col] / active).shift(1).fillna(0)
        for col in df.columns if col.startswith("sig_")
    }
    if fill == "next_available_close":
        position_components = {
            name: weight.shift(1).fillna(0) * df["return"].fillna(0)
            for name, weight in components.items()
        }
    else:
        overnight = df["overnight_return"].fillna(0)
        intraday = df["intraday_return"].fillna(0)
        prior_position = sum(components.values(), start=pd.Series(0.0, index=df.index)).shift(1).fillna(0)
        position_components = {
            name: weight.shift(1).fillna(0) * overnight
            + (1 + prior_position * overnight) * weight * intraday
            for name, weight in components.items()
        }
    for name, contributions in position_components.items():
        out[name] = _compound(contributions)
    return out


def yearly_table(df):
    years = df.index.year
    return pd.DataFrame({
        "strategy": (1 + df["strategy_return"].fillna(0)).groupby(years).prod() - 1,
        "buy_hold": (1 + df["return"].fillna(0)).groupby(years).prod() - 1,
    })