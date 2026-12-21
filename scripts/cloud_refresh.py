"""Standalone GitHub Actions cloud refresh for Top 5 FX Dashboard.

Uses Yahoo Finance D1 OHLC + last synced Doo Prime Swap snapshot (swap_specs.json).
Never overwrites same-day (or newer) local Doo Prime MT4 data unless --force is passed.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

SITE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_JSON_PATH = os.path.join(SITE_ROOT, "data.json")
SWAP_SPECS_PATH = os.path.join(SITE_ROOT, "swap_specs.json")

P1_POOL = ["EURUSD.s", "GBPUSD.s", "AUDUSD.s", "NZDUSD.s", "USDJPY.s", "USDCAD.s", "XTIUSD.s"]
P3_POOL = ["EURUSD.s", "GBPUSD.s", "AUDUSD.s", "NZDUSD.s", "USDJPY.s", "USDCHF.s", "USDCAD.s", "XAUUSD.s", "XAGUSD.s", "XTIUSD.s"]
P4_POOL = ["XAUUSD.s", "XTIUSD.s"]
P5_POOL = [
    "EURUSD.s", "GBPUSD.s", "AUDUSD.s", "NZDUSD.s", "USDJPY.s", "USDCHF.s", "USDCAD.s",
    "EURJPY.s", "GBPJPY.s", "EURGBP.s", "AUDJPY.s", "CADJPY.s", "NZDJPY.s", "AUDCAD.s",
    "AUDCHF.s", "AUDNZD.s", "CHFJPY.s", "EURAUD.s", "EURCAD.s", "EURCHF.s", "EURNZD.s",
    "GBPAUD.s", "GBPCAD.s", "GBPCHF.s", "GBPNZD.s", "NZDCAD.s", "NZDCHF.s", "USDCNH.s",
]
P8_POOL = P5_POOL + ["XAUUSD.s", "XAGUSD.s", "XTIUSD.s"]
TOP5_KEYS = ["P1_CarryDonchian", "P3_SuperTrend", "P4_CommodityMacro", "P5_RSIPullback", "P8_TripleEMA_ROC"]


def yf_ticker(sym: str) -> str:
    if sym == "XAUUSD.s":
        return "GC=F"
    if sym == "XAGUSD.s":
        return "SI=F"
    if sym == "XTIUSD.s":
        return "CL=F"
    return sym.replace(".s", "") + "=X"


def pair_currencies(sym: str) -> Tuple[str, str]:
    if sym == "XAUUSD.s":
        return "XAU", "USD"
    if sym == "XAGUSD.s":
        return "XAG", "USD"
    if sym == "XTIUSD.s":
        return "XTI", "USD"
    clean = sym.replace(".s", "")
    return clean[:3], clean[3:6]


def compute_ema(arr: np.ndarray, period: int) -> np.ndarray:
    s = pd.Series(arr, dtype=np.float64)
    return s.ewm(span=period, adjust=False).mean().to_numpy()


def compute_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(c)
    atr = np.full(n, np.nan, dtype=np.float64)
    if n < period + 1:
        return atr
    tr = np.empty(n, dtype=np.float64)
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    val = float(np.mean(tr[1 : period + 1]))
    atr[period] = val
    for i in range(period + 1, n):
        val = (val * (period - 1) + tr[i]) / period
        atr[i] = val
    return atr


def compute_rsi_wilder(closes: np.ndarray, period: int = 2) -> np.ndarray:
    c = np.asarray(closes, dtype=np.float64)
    n = len(c)
    if n < period + 2:
        return np.full(n, np.nan)
    d = np.diff(c, prepend=c[0])
    up = np.where(d > 0.0, d, 0.0)
    dn = np.where(d < 0.0, -d, 0.0)
    ru = pd.Series(up).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()
    rd = pd.Series(dn).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()
    rsi = 100.0 - 100.0 / (1.0 + ru / np.maximum(rd, 1e-12))
    rsi[: period + 1] = np.nan
    return rsi


def compute_supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 10, mult: float = 2.5) -> Tuple[np.ndarray, np.ndarray]:
    atr = compute_atr(h, l, c, period)
    hl2 = 0.5 * (h + l)
    n = len(c)
    st_dir = np.zeros(n, dtype=np.int8)
    st_line = np.full(n, np.nan, dtype=np.float64)
    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    start = period + 1
    if n <= start:
        return st_dir, st_line
    upper[start] = hl2[start] + mult * atr[start]
    lower[start] = hl2[start] - mult * atr[start]
    st_dir[start] = 1 if c[start] >= hl2[start] else -1
    st_line[start] = lower[start] if st_dir[start] > 0 else upper[start]
    for i in range(start + 1, n):
        bu = hl2[i] + mult * atr[i]
        bl = hl2[i] - mult * atr[i]
        prev_u, prev_l = upper[i - 1], lower[i - 1]
        upper[i] = bu if (bu < prev_u or c[i - 1] > prev_u) else prev_u
        lower[i] = bl if (bl > prev_l or c[i - 1] < prev_l) else prev_l
        if st_dir[i - 1] > 0:
            if c[i] < lower[i]:
                st_dir[i] = -1
                st_line[i] = upper[i]
            else:
                st_dir[i] = 1
                st_line[i] = lower[i]
        else:
            if c[i] > upper[i]:
                st_dir[i] = 1
                st_line[i] = lower[i]
            else:
                st_dir[i] = -1
                st_line[i] = upper[i]
    return st_dir, st_line


def calc_lot_sizing(usd_per_lot_1r: float, equity: float, risk_pct: float = 1.50, cap_pct: float = 2.00) -> dict:
    if usd_per_lot_1r <= 0 or equity <= 0:
        return {"lots": 0.0, "risk_pct": 0.0, "risk_usd": 0.0, "ok": False}
    raw_lots = (equity * (risk_pct / 100.0)) / usd_per_lot_1r
    lots = float(np.floor((raw_lots + 1e-12) / 0.01) * 0.01)
    if lots < 0.01:
        lots = 0.01
    risk_usd = lots * usd_per_lot_1r
    actual_pct = 100.0 * risk_usd / equity
    return {"lots": round(lots, 2), "risk_pct": round(actual_pct, 2), "risk_usd": round(risk_usd, 2), "ok": bool(actual_pct <= cap_pct + 1e-9)}


def swap_check(spec: dict, side: int, entry: float, dist: float, gate: str) -> Tuple[bool, float, float]:
    raw_sw = spec["swap_long"] if side > 0 else spec["swap_short"]
    if spec["swap_mode"] == 2:
        sw_n = ((raw_sw / 100.0 / 360.0) * entry) / dist
    else:
        sw_n = (raw_sw * spec["point"]) / dist
    if gate == "pos_only":
        return (raw_sw > 0.0), raw_sw, sw_n
    if gate == "mild_ok":
        return (sw_n > -0.0020), raw_sw, sw_n
    return True, raw_sw, sw_n


def download_all_d1(today_utc: datetime.date) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for sym in P8_POOL:
        tk = yf_ticker(sym)
        try:
            df = yf.download(tk, period="400d", interval="1d", auto_adjust=False, progress=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close"]].dropna().copy()
            # Exclude forming current UTC day bar
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df[df.index.date < today_utc]
            if len(df) >= 165:
                out[sym] = df
        except Exception as exc:
            print(f"[warn] failed {sym} ({tk}): {exc}")
    return out


def build_q2usd(dfs: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    def _last(sym, fb):
        return float(dfs[sym]["Close"].iloc[-1]) if sym in dfs and len(dfs[sym]) else fb

    usdjpy, usdchf, usdcad = _last("USDJPY.s", 155.0), _last("USDCHF.s", 0.88), _last("USDCAD.s", 1.38)
    gbpusd, nzdusd, audusd = _last("GBPUSD.s", 1.28), _last("NZDUSD.s", 0.59), _last("AUDUSD.s", 0.65)
    eurusd, usdcnh = _last("EURUSD.s", 1.08), _last("USDCNH.s", 7.15)
    qmap = {"USD": 1.0, "JPY": 1.0 / usdjpy, "CHF": 1.0 / usdchf, "CAD": 1.0 / usdcad, "GBP": gbpusd, "NZD": nzdusd, "AUD": audusd, "EUR": eurusd, "CNH": 1.0 / usdcnh}
    return {s: (1.0 if s in ("XAUUSD.s", "XAGUSD.s", "XTIUSD.s") else qmap.get(pair_currencies(s)[1], 1.0)) for s in P8_POOL}


def run_cloud_refresh(force: bool = False):
    with open(DATA_JSON_PATH, "r", encoding="utf-8") as fp:
        existing = json.load(fp)
    with open(SWAP_SPECS_PATH, "r", encoding="utf-8") as fp:
        specs_bundle = json.load(fp)
    specs = specs_bundle["specs"]

    today_utc = datetime.datetime.now(datetime.timezone.utc).date()
    dfs = download_all_d1(today_utc)
    if len(dfs) < 20:
        print(f"[abort] Only {len(dfs)} symbols downloaded from Yahoo Finance; keeping existing data.json.")
        return

    latest_dates = [df.index[-1].strftime("%Y-%m-%d") for df in dfs.values()]
    new_bar_date = max(latest_dates)
    old_bar_date = existing.get("meta", {}).get("signal_bar_date", "1970-01-01")
    if not force and new_bar_date <= old_bar_date:
        print(f"[skip] Existing data.json ({old_bar_date}) is already up to date vs cloud ({new_bar_date}).")
        return

    q2usd = build_q2usd(dfs)
    active_signals: List[dict] = []
    near_triggers: List[dict] = []
    recent_signals: List[dict] = []
    watchlist_31: List[dict] = []
    kline_cache: Dict[str, dict] = {}

    for sym in P8_POOL:
        if sym not in dfs or sym not in specs:
            continue
        df = dfs[sym]
        spec = specs[sym]
        dig = int(spec["digits"])
        pip_sz = spec["point"] * 10.0 if dig in (3, 5) else spec["point"]
        q_rate = q2usd.get(sym, 1.0)
        base_c, quote_c = pair_currencies(sym)

        h = df["High"].to_numpy(dtype=np.float64)
        l = df["Low"].to_numpy(dtype=np.float64)
        c = df["Close"].to_numpy(dtype=np.float64)
        dates = [d.strftime("%Y-%m-%d") for d in df.index]
        ts_arr = [int(pd.Timestamp(d).tz_localize("UTC").timestamp()) for d in df.index]

        atr14 = compute_atr(h, l, c, 14)
        atr60 = compute_atr(h, l, c, 60)
        vol_ratio = np.where(np.isfinite(atr14) & np.isfinite(atr60) & (atr60 > 0), atr14 / atr60, np.nan)
        e10, e30, e50, e100, e150 = compute_ema(c, 10), compute_ema(c, 30), compute_ema(c, 50), compute_ema(c, 100), compute_ema(c, 150)
        rsi2 = compute_rsi_wilder(c, 2)
        sma3 = pd.Series(c).rolling(3).mean().to_numpy()
        p_hi10 = pd.Series(h).rolling(10).max().shift(1).to_numpy()
        p_lo10 = pd.Series(l).rolling(10).min().shift(1).to_numpy()
        p_hi15 = pd.Series(h).rolling(15).max().shift(1).to_numpy()
        p_lo15 = pd.Series(l).rolling(15).min().shift(1).to_numpy()
        st_dir, st_line = compute_supertrend(h, l, c, 10, 2.5)
        roc10 = c - np.roll(c, 10)
        roc10[:10] = np.nan

        idx = len(c) - 1
        start_recent = max(155, len(c) - 14)

        def _check_bar(i: int) -> List[dict]:
            if not np.isfinite(atr14[i]) or atr14[i] <= spec["point"] * 5.0:
                return []
            en = float(c[i])
            at = float(atr14[i])
            vr = float(vol_ratio[i]) if np.isfinite(vol_ratio[i]) else float("nan")
            res = []

            def _emit(sid, sh, nm, side, slm, td, rsn, rsw, swn):
                dist = slm * at
                sl = en - side * dist
                u1r = dist * float(spec["contract_size"]) * float(q_rate)
                res.append({
                    "strategy_id": sid, "strategy_short": sh, "strategy_name": nm,
                    "symbol": sym, "digits": dig, "bar_date": dates[i], "bar_ts": ts_arr[i],
                    "side": int(side), "direction": "做多 LONG" if side > 0 else "做空 SHORT",
                    "entry_ref": round(en, dig), "sl_price": round(sl, dig),
                    "sl_dist": round(dist, dig + 2), "sl_pips": round(dist / pip_sz, 1),
                    "usd_per_lot_1r": round(u1r, 4), "swap_pts": round(rsw, 3),
                    "swap_r_night_pct": round(swn * 100.0, 4),
                    "vol_ratio": round(vr, 2) if np.isfinite(vr) else None,
                    "trail_desc": td, "trigger_reason": rsn,
                    "base_ccy": base_c, "quote_ccy": quote_c,
                    "ccy_exposure": f"{'+' if side > 0 else '-'}{base_c} / {'-' if side > 0 else '+'}{quote_c}",
                    "sizing_150": {f"${eq}": calc_lot_sizing(u1r, float(eq), 1.50, 2.00) for eq in (1000, 2500, 5000, 10000)},
                })

            if sym in P1_POOL and i >= 105 and np.isfinite(vr) and vr <= 2.5:
                sd = 1 if (en > p_hi10[i] and en > e100[i] and e100[i] > e100[i - 5]) else (-1 if (en < p_lo10[i] and en < e100[i] and e100[i] < e100[i - 5]) else 0)
                if sd:
                    ok, rsw, swn = swap_check(spec, sd, en, 2.0 * at, "pos_only")
                    if ok:
                        _emit("P1_CarryDonchian", "P1", "正息通道突破", sd, 2.0, "Chandelier 4.0 ATR", f"突破10日极值，顺EMA100，正息{rsw:+.2f}", rsw, swn)
            if sym in P3_POOL and i >= 105 and st_dir[i] != 0 and st_dir[i - 1] != 0 and st_dir[i] != st_dir[i - 1]:
                sd = int(st_dir[i])
                if (sd > 0 and en > e100[i]) or (sd < 0 and en < e100[i]):
                    ok, rsw, swn = swap_check(spec, sd, en, 2.0 * at, "mild_ok")
                    if ok:
                        _emit("P3_SuperTrend", "P3", "超级趋势翻转", sd, 2.0, "Chandelier 3.0 ATR", f"SuperTrend(10,2.5)翻{'多' if sd > 0 else '空'}，顺EMA100", rsw, swn)
            if sym in P4_POOL and i >= 65:
                sd = 1 if (en > p_hi15[i] and en > e50[i] and e50[i] > e50[i - 5]) else (-1 if (en < p_lo15[i] and en < e50[i] and e50[i] < e50[i - 5]) else 0)
                if sd:
                    ok, rsw, swn = swap_check(spec, sd, en, 1.5 * at, "mild_ok")
                    if ok:
                        _emit("P4_CommodityMacro", "P4", "商品宏观突破", sd, 1.5, "Chandelier 3.0 ATR", f"突破15日极值，顺EMA50", rsw, swn)
            if sym in P5_POOL and i >= 155 and np.isfinite(rsi2[i]):
                sd = 1 if (en > e150[i] and rsi2[i] < 15.0) else (-1 if (en < e150[i] and rsi2[i] > 85.0) else 0)
                if sd:
                    ok, rsw, swn = swap_check(spec, sd, en, 1.5 * at, "mild_ok")
                    if ok:
                        _emit("P5_RSIPullback", "P5", "RSI(2)顺势回踩", sd, 1.5, "收盘过SMA(3)止盈 / 最多12日", f"顺EMA150回踩，RSI(2)={rsi2[i]:.1f}", rsw, swn)
            if sym in P8_POOL and i >= 105 and np.isfinite(roc10[i]) and np.isfinite(roc10[i - 1]) and atr14[i - 1] > 0:
                rn, rp = roc10[i] / at, roc10[i - 1] / atr14[i - 1]
                sd = 1 if (e10[i] > e30[i] > e100[i] and rn >= 1.0 and rp < 1.0) else (-1 if (e10[i] < e30[i] < e100[i] and -rn >= 1.0 and -rp < 1.0) else 0)
                if sd:
                    ok, rsw, swn = swap_check(spec, sd, en, 2.5 * at, "pos_only")
                    if ok:
                        _emit("P8_TripleEMA_ROC", "P8", "三均线动量点火", sd, 2.5, "Chandelier 3.0 ATR", f"三均线排列，ROC10/ATR={rn:+.2f}", rsw, swn)
            return res

        prior_keys = set()
        sym_rec = []
        for k in range(max(155, start_recent - 5), idx + 1):
            ks = _check_bar(k)
            if k < start_recent:
                for sr in ks:
                    prior_keys.add((sr["strategy_id"], sr["side"], k))
                continue
            for sr in ks:
                sr["is_continuation"] = any((sr["strategy_id"], sr["side"], p) in prior_keys for p in range(k - 5, k))
                if sr["strategy_id"] == "P5_RSIPullback" and k < idx:
                    rev_d = None
                    for m in range(k + 1, min(len(c), k + 13)):
                        if np.isfinite(sma3[m]) and ((c[m] > sma3[m]) if sr["side"] > 0 else (c[m] < sma3[m])):
                            rev_d = dates[m]
                            break
                    sr["p5_exit_status"] = f"已回归SMA3 ({rev_d})" if rev_d else "待回归SMA3 / 持仓中"
                elif sr["strategy_id"] == "P5_RSIPullback":
                    sr["p5_exit_status"] = "新触发"
                else:
                    sr["p5_exit_status"] = ""
                prior_keys.add((sr["strategy_id"], sr["side"], k))
                sym_rec.append(sr)

        recent_signals.extend(sym_rec)
        active_here = [s for s in sym_rec if s["bar_date"] == dates[idx]]
        active_signals.extend(active_here)
        already = {(s["strategy_id"], s["symbol"]) for s in active_here}

        # Near-triggers
        cv, av = float(c[idx]), float(atr14[idx])
        near_before = len(near_triggers)
        if np.isfinite(av) and av > spec["point"] * 5.0:
            if sym in P1_POOL and np.isfinite(vol_ratio[idx]) and vol_ratio[idx] <= 2.5:
                if cv > e100[idx] and e100[idx] > e100[idx - 5] and p_hi10[idx] >= cv:
                    gap = (p_hi10[idx] - cv) / av
                    ok, rsw, _ = swap_check(spec, 1, cv, 2.0 * av, "pos_only")
                    if ok and 0 <= gap <= 0.50 and ("P1_CarryDonchian", sym) not in already:
                        near_triggers.append({"strategy_id": "P1_CarryDonchian", "strategy_short": "P1", "symbol": sym, "side": 1, "direction": "关注多 LONG", "close": round(cv, dig), "trigger_level": f"> {p_hi10[idx]:.{dig}f}", "proximity_score": round(gap, 3), "detail": f"距10日高仅 {gap:.2f} ATR", "swap_pts": round(rsw, 3)})
                elif cv < e100[idx] and e100[idx] < e100[idx - 5] and p_lo10[idx] <= cv:
                    gap = (cv - p_lo10[idx]) / av
                    ok, rsw, _ = swap_check(spec, -1, cv, 2.0 * av, "pos_only")
                    if ok and 0 <= gap <= 0.50 and ("P1_CarryDonchian", sym) not in already:
                        near_triggers.append({"strategy_id": "P1_CarryDonchian", "strategy_short": "P1", "symbol": sym, "side": -1, "direction": "关注空 SHORT", "close": round(cv, dig), "trigger_level": f"< {p_lo10[idx]:.{dig}f}", "proximity_score": round(gap, 3), "detail": f"距10日低仅 {gap:.2f} ATR", "swap_pts": round(rsw, 3)})
            if sym in P5_POOL and np.isfinite(rsi2[idx]):
                if cv > e150[idx] and 15.0 <= rsi2[idx] <= 25.0:
                    ok, rsw, _ = swap_check(spec, 1, cv, 1.5 * av, "mild_ok")
                    if ok and ("P5_RSIPullback", sym) not in already:
                        near_triggers.append({"strategy_id": "P5_RSIPullback", "strategy_short": "P5", "symbol": sym, "side": 1, "direction": "关注多 LONG", "close": round(cv, dig), "trigger_level": "RSI(2) < 15", "proximity_score": round((rsi2[idx] - 15.0) / 20.0, 3), "detail": f"RSI(2)={rsi2[idx]:.1f}", "swap_pts": round(rsw, 3)})
                elif cv < e150[idx] and 75.0 <= rsi2[idx] <= 85.0:
                    ok, rsw, _ = swap_check(spec, -1, cv, 1.5 * av, "mild_ok")
                    if ok and ("P5_RSIPullback", sym) not in already:
                        near_triggers.append({"strategy_id": "P5_RSIPullback", "strategy_short": "P5", "symbol": sym, "side": -1, "direction": "关注空 SHORT", "close": round(cv, dig), "trigger_level": "RSI(2) > 85", "proximity_score": round((85.0 - rsi2[idx]) / 20.0, 3), "detail": f"RSI(2)={rsi2[idx]:.1f}", "swap_pts": round(rsw, 3)})

        pools = [tag for tag, pool in (("P1", P1_POOL), ("P3", P3_POOL), ("P4", P4_POOL), ("P5", P5_POOL), ("P8", P8_POOL)) if sym in pool]
        watchlist_31.append({
            "symbol": sym, "digits": dig, "bar_date": dates[idx],
            "close": round(float(c[idx]), dig), "atr14": round(float(atr14[idx]), dig),
            "atr_pips": round(float(atr14[idx]) / pip_sz, 1),
            "vol_ratio": round(float(vol_ratio[idx]), 2) if np.isfinite(vol_ratio[idx]) else None,
            "ema50_trend": 1 if (c[idx] > e50[idx] and e50[idx] > e50[idx - 5]) else (-1 if (c[idx] < e50[idx] and e50[idx] < e50[idx - 5]) else 0),
            "ema100_trend": 1 if (c[idx] > e100[idx] and e100[idx] > e100[idx - 5]) else (-1 if (c[idx] < e100[idx] and e100[idx] < e100[idx - 5]) else 0),
            "ema150_trend": 1 if c[idx] > e150[idx] else (-1 if c[idx] < e150[idx] else 0),
            "ema100_above": 1 if c[idx] > e100[idx] else -1,
            "triple_ema_dir": 1 if (e10[idx] > e30[idx] > e100[idx]) else (-1 if (e10[idx] < e30[idx] < e100[idx]) else 0),
            "st_dir": int(st_dir[idx]), "st_line": round(float(st_line[idx]), dig) if np.isfinite(st_line[idx]) else None,
            "rsi2": round(float(rsi2[idx]), 1) if np.isfinite(rsi2[idx]) else None,
            "sma3": round(float(sma3[idx]), dig) if np.isfinite(sma3[idx]) else None,
            "roc10_atr": round(float(roc10[idx] / atr14[idx]), 2) if np.isfinite(roc10[idx]) and atr14[idx] > 0 else None,
            "swap_long": round(float(spec["swap_long"]), 2), "swap_short": round(float(spec["swap_short"]), 2),
            "trail_long_3atr": round(float(h[idx] - 3.0 * atr14[idx]), dig),
            "trail_short_3atr": round(float(l[idx] + 3.0 * atr14[idx]), dig),
            "trail_long_4atr": round(float(h[idx] - 4.0 * atr14[idx]), dig),
            "trail_short_4atr": round(float(l[idx] + 4.0 * atr14[idx]), dig),
            "pools": pools,
        })

        if sym_recent or len(near_triggers) > near_before:
            s0 = max(0, len(c) - 60)
            bars_arr = []
            for b in range(s0, len(c)):
                def _rd(v):
                    return round(float(v), dig) if np.isfinite(v) else None
                bars_arr.append([
                    dates[b],
                    _rd(float(df["Open"].iloc[b])), _rd(h[b]), _rd(l[b]), _rd(c[b]),
                    _rd(e50[b]), _rd(e100[b]), _rd(e150[b]),
                    _rd(st_line[b]), _rd(sma3[b]),
                ])
            kline_cache[sym] = {"digits": dig, "bars": bars_arr}

    order = {k: i for i, k in enumerate(TOP5_KEYS)}
    active_signals.sort(key=lambda x: (order.get(x["strategy_id"], 99), x["symbol"]))
    near_triggers.sort(key=lambda x: (x["proximity_score"], order.get(x["strategy_id"], 99), x["symbol"]))
    recent_signals.sort(key=lambda x: (-x["bar_ts"], order.get(x["strategy_id"], 99), x["symbol"]))

    existing["meta"]["generated_at"] = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S BJT")
    existing["meta"]["signal_bar_date"] = new_bar_date
    existing["meta"]["is_live_mt4"] = False
    existing["meta"]["data_dir"] = "GitHub Actions Cloud"
    existing["meta"]["source_label"] = "GitHub Actions 云端日线 (Yahoo Finance OHLC + Doo Prime Swap快照)"
    existing["meta"]["symbol_count"] = len(watchlist_31)
    existing["meta"]["data_freshness_note"] = f"云端自动刷新（日线OHLC源自Yahoo Finance，隔夜息源自 {specs_bundle.get('synced_at', '')} 同步的 Doo Prime Swap 快照）。"
    existing["active_signals"] = active_signals
    existing["near_triggers"] = near_triggers
    existing["recent_signals_14d"] = recent_signals
    existing["watchlist_31"] = watchlist_31
    existing["kline_snippets"] = kline_cache
    # Preserve existing portfolio_sim & strategy_examples from last local sync

    with open(DATA_JSON_PATH, "w", encoding="utf-8") as fp:
        json.dump(existing, fp, ensure_ascii=False)
    print(f"[ok] Updated data.json to {new_bar_date}: {len(watchlist_31)} syms, {len(active_signals)} active, {len(near_triggers)} near.")
    send_telegram_alert(existing)


def format_telegram_alert(payload: dict, equity: float = 2500.0, risk_pct: float = 1.50, cap_pct: float = 2.00) -> str:
    meta = payload.get("meta", {})
    sigs = payload.get("active_signals", [])
    near = payload.get("near_triggers", [])
    lines = [
        f"📊 Top 5 组合看板日报 ({meta.get('signal_bar_date', 'unknown')})",
        f"风控档位：单笔 {risk_pct:.2f}% | 参考净值 ${equity:,.0f} | 硬上限 {cap_pct:.2f}%",
        "🌐 在线看板：https://mmmmon.github.io/fx-top5-board/",
    ]
    if not sigs:
        lines.append("\n✅ 今日无新触发信号（D1 低频节奏，关注下方预警雷达并维护移动止损）。")
    else:
        lines.append(f"\n🔔 今日新触发 {len(sigs)} 条信号：")
        for s in sigs:
            sz = calc_lot_sizing(float(s.get("usd_per_lot_1r", 0.0)), equity, risk_pct, cap_pct)
            flag = "OK" if sz["ok"] else "超限跳过"
            lines.append(
                f"• [{s['strategy_short']}] {s['symbol']} {s['direction']} @ {s['entry_ref']} | "
                f"SL {s['sl_price']} ({s['sl_pips']}p) | Swap {float(s['swap_pts']):+.2f} | {sz['lots']:.2f}手({sz['risk_pct']:.2f}% {flag})"
            )
    if near:
        lines.append(f"\n👀 临近触发预警 ({len(near)} 条，展示前 6)：")
        for n_item in near[:6]:
            lines.append(f"  [{n_item['strategy_short']}] {n_item['symbol']} {n_item['direction']} ({n_item['trigger_level']}) | {n_item['detail']}")
    lines.append(f"\n数据源：{meta.get('source_label', 'GitHub Actions 云端日线')}")
    return "\n".join(lines)[:4000]


def send_telegram_alert(payload: dict) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[tg] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set; skipping push.")
        return
    text = format_telegram_alert(payload)
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = json.dumps({"chat_id": chat_id, "text": text, "disable_web_page_preview": False}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            print(f"[tg] Sent status={resp.status}")
    except Exception as exc:
        print(f"[tg] Push failed: {type(exc).__name__}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    p.add_argument("--notify", action="store_true", help="Send Telegram notification using current data.json without refetch")
    args = p.parse_args()
    if args.notify:
        with open(DATA_JSON_PATH, "r", encoding="utf-8") as fp:
            send_telegram_alert(json.load(fp))
    else:
        run_cloud_refresh(force=args.force)
