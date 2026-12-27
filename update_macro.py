import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import yfinance as yf

OUT_PATH = Path("latest.json")
OLD_DATA = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="


def load_fred_series(series_id: str) -> pd.DataFrame:
    df = pd.read_csv(f"{FRED_BASE}{series_id}")
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=[date_col, val_col]).sort_values(date_col)
    df.columns = ["date", "value"]
    return df


def fetch_fred(series_id: str, scale: float = 1.0, decimals: int = 2):
    try:
        df = load_fred_series(series_id)
        if df.empty:
            return None
        val = round(float(df["value"].iloc[-1]) * scale, decimals)
        prev = round(float(df["value"].iloc[-2]) * scale, decimals) if len(df) >= 2 else None
        obs4 = round(float(df["value"].iloc[-5]) * scale, decimals) if len(df) >= 5 else None
        return {
            "value": val,
            "date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
            "chg_1obs": round(val - prev, decimals) if prev is not None else None,
            "chg_4obs": round(val - obs4, decimals) if obs4 is not None else None,
        }
    except Exception as e:
        print(f"[WARN] FRED {series_id} failed: {e}")
        return None


def fetch_fred_with_sma(series_id: str, window: int = 10, decimals: int = 2):
    try:
        df = load_fred_series(series_id)
        if len(df) < window:
            return None
        sma = df["value"].rolling(window).mean()
        streak = 0
        for flag in (df["value"] < sma).iloc[::-1]:
            if bool(flag):
                streak += 1
            else:
                break
        val = round(float(df["value"].iloc[-1]), decimals)
        sma_val = round(float(sma.iloc[-1]), decimals)
        return {
            "value": val,
            "sma10": sma_val,
            "below_sma10": bool(val < sma_val),
            "consecutive_closes_below_sma10": streak,
            "date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        print(f"[WARN] FRED SMA {series_id} failed: {e}")
        return None


def fetch_sofr_iorb_spread():
    try:
        sofr = load_fred_series("SOFR").rename(columns={"value": "sofr"})
        iorb = load_fred_series("IORB").rename(columns={"value": "iorb"})
        merged = pd.merge(sofr, iorb, on="date", how="inner").sort_values("date")
        if merged.empty:
            return None
        merged["spread_bps"] = (merged["sofr"] - merged["iorb"]) * 100.0
        latest = round(float(merged["spread_bps"].iloc[-1]), 1)
        avg5d = round(float(merged["spread_bps"].tail(5).mean()), 1)
        return {
            "latest_bps": latest,
            "avg_5d_bps": avg5d,
            "date": merged["date"].iloc[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        print(f"[WARN] SOFR-IORB spread failed: {e}")
        return None


def fetch_ticker(symbol: str):
    try:
        hist = yf.Ticker(symbol).history(period="1y", auto_adjust=False)
        if hist is None or hist.empty or "Close" not in hist:
            return None
        close = pd.to_numeric(hist["Close"], errors="coerce").dropna()
        if close.empty:
            return None
        last = float(close.iloc[-1])
        sma10 = float(close.rolling(10).mean().iloc[-1]) if len(close) >= 10 else None
        sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
        streak_below_10 = 0
        if len(close) >= 10:
            s10 = close.rolling(10).mean()
            for flag in (close < s10).iloc[::-1]:
                if bool(flag):
                    streak_below_10 += 1
                else:
                    break
        return {
            "close": round(last, 2),
            "date": close.index[-1].strftime("%Y-%m-%d"),
            "sma10": round(sma10, 2) if sma10 is not None else None,
            "below_sma10": bool(last < sma10) if sma10 is not None else None,
            "consecutive_closes_below_10d": streak_below_10,
            "sma200": round(sma200, 2) if sma200 is not None else None,
            "pct_vs_200d": round((last / sma200 - 1) * 100, 2) if sma200 else None,
        }
    except Exception as e:
        print(f"[WARN] Yahoo {symbol} failed: {e}")
        return None


# --- FRED Data (unit-scaled: WALCL/WTREGEN/WRESBAL = millions, RRP = billions) ---
old_fred = OLD_DATA.get("fred", {})
walcl = fetch_fred("WALCL", scale=1 / 1_000_000, decimals=3) or old_fred.get("walcl_t")
tga = fetch_fred("WTREGEN", scale=1 / 1_000, decimals=1) or old_fred.get("tga_b")
rrp = fetch_fred("RRPONTSYD", scale=1.0, decimals=2) or old_fred.get("on_rrp_b")
reserves = fetch_fred("WRESBAL", scale=1 / 1_000_000, decimals=3) or old_fred.get("reserves_t")

net_liquidity_t = None
if walcl and tga and rrp:
    net_liquidity_t = round(walcl["value"] - (tga["value"] / 1_000) - (rrp["value"] / 1_000), 3)

fred_data = {
    "walcl_t": walcl,
    "tga_b": tga,
    "on_rrp_b": rrp,
    "reserves_t": reserves,
    "net_liquidity_t": net_liquidity_t,
    "sofr_iorb": fetch_sofr_iorb_spread() or old_fred.get("sofr_iorb"),
    "dgs2": fetch_fred_with_sma("DGS2", window=10, decimals=2) or old_fred.get("dgs2"),
    "dgs10": fetch_fred("DGS10", scale=1.0, decimals=2) or old_fred.get("dgs10"),
    "tips_5y_real": fetch_fred("DFII5", scale=1.0, decimals=2) or old_fred.get("tips_5y_real"),
    "breakeven_5y5y": fetch_fred("T5YIFR", scale=1.0, decimals=2) or old_fred.get("breakeven_5y5y"),
    "hy_oas_bps": fetch_fred("BAMLH0A0HYM2", scale=100.0, decimals=0) or old_fred.get("hy_oas_bps"),
    "bbb_oas_bps": fetch_fred("BAMLC0A4CBBB", scale=100.0, decimals=0) or old_fred.get("bbb_oas_bps"),
}

# --- Yahoo Finance Market Data (graceful fallback to prior values) ---
old_mkt = OLD_DATA.get("market", {})
tickers = {
    "dxy": "DX-Y.NYB",
    "spy": "SPY",
    "rsp": "RSP",
    "iwm": "IWM",
    "kre": "KRE",
    "xlf": "XLF",
    "vix": "^VIX",
}
market_data = {k: fetch_ticker(sym) or old_mkt.get(k) for k, sym in tickers.items()}

# Preserve optional manual overrides for proprietary / paid-only series
manual_overrides = OLD_DATA.get("manual_overrides", {
    "gmi_fci_3m": None,
    "global_m2_3m_z": None,
    "gs_gross_leverage_pct": None,
    "orcl_5y_cds_bps": None,
    "srf_b": 0,
    "notes": "Edit these values directly on GitHub whenever you pull them from your Friday Gemini report."
})

payload = {
    "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "fred": fred_data,
    "market": market_data,
    "manual_overrides": manual_overrides,
}

OUT_PATH.write_text(json.dumps(payload, indent=2))
print("Successfully wrote latest.json")
