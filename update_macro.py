import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import yfinance as yf

OUT_PATH = Path("latest.json")
OLD_DATA = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="


def load_fred(series_id: str) -> pd.DataFrame:
    df = pd.read_csv(f"{FRED_BASE}{series_id}")
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=[date_col, val_col]).sort_values(date_col)
    df.columns = ["date", "value"]
    return df.reset_index(drop=True)


def fetch_level(series_id: str, scale: float = 1.0, decimals: int = 2, wow_lag: int = 5):
    try:
        df = load_fred(series_id)
        if df.empty:
            return None
        v = round(float(df["value"].iloc[-1]) * scale, decimals)
        prev = round(float(df["value"].iloc[-2]) * scale, decimals) if len(df) >= 2 else None
        lag = round(float(df["value"].iloc[-(wow_lag + 1)]) * scale, decimals) if len(df) > wow_lag else None
        return {
            "value": v,
            "date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
            "chg_1obs": round(v - prev, decimals) if prev is not None else None,
            "chg_lag": round(v - lag, decimals) if lag is not None else None,
        }
    except Exception as e:
        print(f"[WARN] FRED {series_id}: {e}")
        return None


def fetch_sma_series(series_id: str, window: int = 10, decimals: int = 2):
    try:
        df = load_fred(series_id)
        if len(df) < max(window, 6):
            return None
        sma = df["value"].rolling(window).mean()
        streak_below = 0
        for flag in (df["value"] < sma).iloc[::-1]:
            if bool(flag):
                streak_below += 1
            else:
                break
        last = float(df["value"].iloc[-1])
        prev_5 = float(df["value"].iloc[-6])
        sma_last = float(sma.iloc[-1])
        return {
            "value": round(last, decimals),
            "sma": round(sma_last, decimals),
            "below_sma": bool(last < sma_last),
            "consecutive_below": streak_below,
            "chg_5obs_bps": round((last - prev_5) * 100.0, 0),
            "date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        print(f"[WARN] FRED SMA {series_id}: {e}")
        return None


def fetch_growth(series_id: str, mode: str = "monthly"):
    try:
        df = load_fred(series_id)
        if mode == "monthly" and len(df) >= 13:
            last, m1, m6, y1 = (
                float(df["value"].iloc[-1]),
                float(df["value"].iloc[-2]),
                float(df["value"].iloc[-7]),
                float(df["value"].iloc[-13]),
            )
            return {
                "value": round(last, 3),
                "mom_pct": round((last / m1 - 1) * 100, 2),
                "ann_6m_pct": round(((last / m6) ** 2 - 1) * 100, 2),
                "yoy_pct": round((last / y1 - 1) * 100, 2),
                "date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
            }
        if mode == "quarterly" and len(df) >= 5:
            last, q1, q2, y1 = (
                float(df["value"].iloc[-1]),
                float(df["value"].iloc[-2]),
                float(df["value"].iloc[-3]),
                float(df["value"].iloc[-5]),
            )
            return {
                "value": round(last, 3),
                "qoq_saar_pct": round(((last / q1) ** 4 - 1) * 100, 2),
                "ann_2q_pct": round(((last / q2) ** 2 - 1) * 100, 2),
                "yoy_pct": round((last / y1 - 1) * 100, 2),
                "date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
            }
        return None
    except Exception as e:
        print(f"[WARN] FRED growth {series_id}: {e}")
        return None


def fetch_net_liquidity():
    try:
        walcl = load_fred("WALCL").rename(columns={"value": "walcl_m"})
        tga = load_fred("WTREGEN").rename(columns={"value": "tga_m"})
        rrp = load_fred("RRPONTSYD").rename(columns={"value": "rrp_b"})
        merged = pd.merge_asof(walcl, tga, on="date", direction="backward")
        merged = pd.merge_asof(merged, rrp, on="date", direction="backward").dropna()
        if len(merged) < 5:
            return None
        merged["nl_t"] = (merged["walcl_m"] - merged["tga_m"]) / 1_000_000.0 - merged["rrp_b"] / 1_000.0
        last = float(merged["nl_t"].iloc[-1])
        prev_1w = float(merged["nl_t"].iloc[-2])
        prev_4w = float(merged["nl_t"].iloc[-5])
        return {
            "net_liquidity_t": round(last, 3),
            "chg_1w_b": round((last - prev_1w) * 1_000.0, 1),
            "chg_4w_b": round((last - prev_4w) * 1_000.0, 1),
            "date": merged["date"].iloc[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        print(f"[WARN] Net Liquidity: {e}")
        return None


def fetch_sofr_iorb():
    try:
        sofr = load_fred("SOFR").rename(columns={"value": "sofr"})
        iorb = load_fred("IORB").rename(columns={"value": "iorb"})
        m = pd.merge(sofr, iorb, on="date", how="inner").sort_values("date")
        if m.empty:
            return None
        m["bps"] = (m["sofr"] - m["iorb"]) * 100.0
        return {
            "latest_bps": round(float(m["bps"].iloc[-1]), 1),
            "avg_5d_bps": round(float(m["bps"].tail(5).mean()), 1),
            "date": m["date"].iloc[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        print(f"[WARN] SOFR-IORB: {e}")
        return None


def fetch_ticker(symbol: str):
    try:
        hist = yf.Ticker(symbol).history(period="1y", auto_adjust=False)
        if hist is None or hist.empty or "Close" not in hist:
            return None
        c = pd.to_numeric(hist["Close"], errors="coerce").dropna()
        if c.empty:
            return None
        last = float(c.iloc[-1])
        sma10 = float(c.rolling(10).mean().iloc[-1]) if len(c) >= 10 else None
        sma200 = float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else None
        streak_below_10 = 0
        if len(c) >= 10:
            s10 = c.rolling(10).mean()
            for flag in (c < s10).iloc[::-1]:
                if bool(flag):
                    streak_below_10 += 1
                else:
                    break
        return {
            "close": round(last, 2),
            "date": c.index[-1].strftime("%Y-%m-%d"),
            "sma10": round(sma10, 2) if sma10 is not None else None,
            "below_sma10": bool(last < sma10) if sma10 is not None else None,
            "consecutive_below_10d": streak_below_10,
            "sma200": round(sma200, 2) if sma200 is not None else None,
            "pct_vs_200d": round((last / sma200 - 1) * 100, 2) if sma200 else None,
        }
    except Exception as e:
        print(f"[WARN] Yahoo {symbol}: {e}")
        return None


def fetch_ratio_20d(sym_num: str, sym_den: str):
    try:
        a = yf.Ticker(sym_num).history(period="3mo", auto_adjust=False)["Close"].dropna()
        b = yf.Ticker(sym_den).history(period="3mo", auto_adjust=False)["Close"].dropna()
        ratio = (a / b).dropna()
        if len(ratio) < 21:
            return None
        last = float(ratio.iloc[-1])
        prev20 = float(ratio.iloc[-21])
        return {
            "ratio": round(last, 4),
            "chg_20d_pct": round((last / prev20 - 1) * 100, 2),
            "date": ratio.index[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        print(f"[WARN] Ratio {sym_num}/{sym_den}: {e}")
        return None


# --- 1) Macro / Real Economy (Card 1 / Scorecard 03) ---
old_macro = OLD_DATA.get("macro", {})
m2 = fetch_growth("M2SL", "monthly") or old_macro.get("m2_us")
gdp = fetch_growth("GDP", "quarterly") or old_macro.get("gdp_nominal")
us_excess_liq_pp = (
    round(m2["ann_6m_pct"] - gdp["ann_2q_pct"], 2)
    if (m2 and gdp and m2.get("ann_6m_pct") is not None and gdp.get("ann_2q_pct") is not None)
    else old_macro.get("us_excess_liquidity_pp")
)

macro_data = {
    "unrate": fetch_level("UNRATE", 1.0, 1, wow_lag=1) or old_macro.get("unrate"),
    "jolts_quits_rate": fetch_level("JTSQUR", 1.0, 1, wow_lag=1) or old_macro.get("jolts_quits_rate"),
    "claims_4w": fetch_level("IC4WSA", 1 / 1_000, 1, wow_lag=4) or old_macro.get("claims_4w"),
    "cpi_headline": fetch_growth("CPIAUCSL", "monthly") or old_macro.get("cpi_headline"),
    "cpi_core": fetch_growth("CPILFESL", "monthly") or old_macro.get("cpi_core"),
    "pce_core": fetch_growth("PCEPILFE", "monthly") or old_macro.get("pce_core"),
    "productivity": fetch_growth("OPHNFB", "quarterly") or old_macro.get("productivity"),
    "unit_labor_costs": fetch_growth("ULCNFB", "quarterly") or old_macro.get("unit_labor_costs"),
    "m2_us": m2,
    "gdp_nominal": gdp,
    "us_excess_liquidity_pp": us_excess_liq_pp,
    "effr": fetch_level("EFFR", 1.0, 2, wow_lag=5) or old_macro.get("effr"),
    "t10y2y_bps": fetch_sma_series("T10Y2Y", window=100, decimals=2) or old_macro.get("t10y2y_bps"),
    "bank_credit_t": fetch_level("TOTBKCR", 1 / 1_000, 2, wow_lag=4) or old_macro.get("bank_credit_t"),
}

# --- 2) Liquidity & Credit Plumbing (Cards 1–3) ---
old_fred = OLD_DATA.get("fred", {})
dgs2 = fetch_sma_series("DGS2", window=10, decimals=2) or old_fred.get("dgs2")
effr_val = macro_data["effr"]["value"] if macro_data.get("effr") else None
dgs2_vs_effr_bps = (
    round((dgs2["value"] - effr_val) * 100.0, 0)
    if (dgs2 and effr_val is not None)
    else old_fred.get("dgs2_vs_effr_bps")
)

fred_data = {
    "net_liquidity": fetch_net_liquidity() or old_fred.get("net_liquidity"),
    "walcl_t": fetch_level("WALCL", 1 / 1_000_000, 3, wow_lag=4) or old_fred.get("walcl_t"),
    "tga_b": fetch_level("WTREGEN", 1 / 1_000, 1, wow_lag=4) or old_fred.get("tga_b"),
    "on_rrp_b": fetch_level("RRPONTSYD", 1.0, 2, wow_lag=5) or old_fred.get("on_rrp_b"),
    "reserves_t": fetch_level("WRESBAL", 1 / 1_000_000, 3, wow_lag=4) or old_fred.get("reserves_t"),
    "srf_b": fetch_level("RPONTSYD", 1.0, 3, wow_lag=5) or old_fred.get("srf_b"),
    "sofr_iorb": fetch_sofr_iorb() or old_fred.get("sofr_iorb"),
    "dgs2": dgs2,
    "dgs2_vs_effr_bps": dgs2_vs_effr_bps,
    "dgs10": fetch_level("DGS10", 1.0, 2, wow_lag=5) or old_fred.get("dgs10"),
    "tips_5y_real": fetch_level("DFII5", 1.0, 2, wow_lag=5) or old_fred.get("tips_5y_real"),
    "breakeven_5y5y": fetch_level("T5YIFR", 1.0, 2, wow_lag=5) or old_fred.get("breakeven_5y5y"),
    "hy_oas_bps": fetch_level("BAMLH0A0HYM2", 100.0, 0, wow_lag=5) or old_fred.get("hy_oas_bps"),
    "bbb_oas_bps": fetch_level("BAMLC0A4CBBB", 100.0, 0, wow_lag=5) or old_fred.get("bbb_oas_bps"),
}

# --- 3) Market Prices & Breadth (Cards 2–3) ---
old_mkt = OLD_DATA.get("market", {})
symbols = {
    "dxy": "DX-Y.NYB",
    "spy": "SPY",
    "rsp": "RSP",
    "iwm": "IWM",
    "kre": "KRE",
    "xlf": "XLF",
    "vix": "^VIX",
}
market_data = {k: fetch_ticker(sym) or old_mkt.get(k) for k, sym in symbols.items()}
market_data["kre_vs_xlf_20d"] = fetch_ratio_20d("KRE", "XLF") or old_mkt.get("kre_vs_xlf_20d")

# --- 4) Manual Overrides (seeded with 25 Dec 2026 baseline; edit directly on GitHub) ---
manual_overrides = OLD_DATA.get("manual_overrides", {
    "ism_mfg": 55.4,
    "ism_mfg_new_orders": 56.9,
    "ism_svc": 55.8,
    "ism_svc_new_orders": 61.9,
    "global_excess_liquidity_pp": -1.74,
    "narrow_excess_liquidity_pp": -10.34,
    "gmi_fci_3m": 50.29,
    "gmi_fci_prev": 53.48,
    "gmi_fci_status": "Red",
    "gmi_global_liq_t": 142.79,
    "gmi_global_liq_yoy_pct": 3.48,
    "global_m2_3m_z_positive": False,
    "pboc_stance": "Supportive",
    "gs_gross_leverage_pct": 314,
    "gs_gross_leverage_pctile": 96,
    "hyperscaler_capex_b": 600,
    "tech_ig_ytd_b": 200,
    "orcl_5y_cds_bps": 385,
    "abs_a_minus_status": "Elevated",
    "prior_washout_active": True,
    "notes": "Update ISM monthly & proprietary/credit figures weekly from your Friday Gemini report."
})

payload = {
    "schema_version": "lean-v2.1-json",
    "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "macro": macro_data,
    "fred": fred_data,
    "market": market_data,
    "manual_overrides": manual_overrides,
}

OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False))
print("Successfully wrote latest.json")
