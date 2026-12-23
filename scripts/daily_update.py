#!/usr/bin/env python3
"""
台股多因子籌碼量化每日更新引擎 (Plan A: GitHub Actions -> docs/data/dashboard_data.json + Telegram 推播)

功能：
1. 串接台灣證交所 OpenAPI (股本/簡稱)、FinMind API v4 (三大法人買賣超)、yfinance (還原價量/總經)
2. 支援 .cache/ 本地增量快取，大幅縮短 GitHub Actions 執行時間並避免 API 限流
3. 建立時間週期(季底作帳/MSCI/外資長假)、標準化籌碼動能與交互特徵
4. 執行 Purged Walk-Forward LightGBM 回測 (含 2.8 折手續費、0.3% 證交稅、Buffer Rule 換手緩衝)
5. 使用最新 240 日訓練正式模型，產出次一交易日開盤操作訊號與 docs/data/dashboard_data.json
6. 支援盤後自動推播格式化日報卡片至 Telegram Bot
"""

import argparse
import html
import json
import math
import os
import tempfile
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_LGBM = False

# ==========================================
# 路徑與全域參數
# ==========================================
REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / ".cache"
DATA_DIR = REPO_ROOT / "docs" / "data"
DASHBOARD_JSON_PATH = DATA_DIR / "dashboard_data.json"
STATE_JSON_PATH = DATA_DIR / "portfolio_state.json"

TAIPEI_TZ = timezone(timedelta(hours=8))

# 預設 25 檔台股高流動性核心股票池（可自由擴充至台灣 50 + 中型 100）
DEFAULT_STOCKS = {
    "2330": "台積電", "2317": "鴻海", "2454": "聯發科", "2382": "廣達", "2308": "台達電",
    "2303": "聯電", "3231": "緯創", "2357": "華碩", "2376": "技嘉", "3017": "奇鋐",
    "2379": "瑞昱", "3034": "聯詠", "2345": "智邦", "2368": "金像電", "2383": "台光電",
    "3661": "世芯-KY", "6669": "緯穎", "2449": "京元電子", "2603": "長榮", "2609": "陽明",
    "2881": "富邦金", "2882": "國泰金", "2891": "中信金", "1519": "華城", "1513": "中興電",
}

FEATURE_COLUMNS = [
    "days_to_quarter_end", "days_to_year_end", "window_dressing_zone",
    "is_foreign_holiday", "is_msci_rebalance_window", "sin_day", "cos_day",
    "usd_twd_chg_5d", "sox_ret_5d", "ret_5d", "ret_20d", "vol_20d",
    "trust_vol_ratio_z60", "foreign_vol_ratio_z60",
    "trust_cap_10d", "foreign_cap_10d",
    "trust_flow_accel", "foreign_flow_accel", "mkt_cap_rank",
    "window_dressing_score", "profit_taking_signal", "fx_foreign_divergence",
]

FEATURE_LABELS_ZH = {
    "days_to_quarter_end": "距季底交易日數",
    "days_to_year_end": "距年底交易日數",
    "window_dressing_zone": "季底作帳區間",
    "is_foreign_holiday": "外資聖誕長假",
    "is_msci_rebalance_window": "MSCI 換股視窗",
    "sin_day": "年週期正弦編碼",
    "cos_day": "年週期餘弦編碼",
    "usd_twd_chg_5d": "台幣 5日匯率變動",
    "sox_ret_5d": "費半 5日報酬",
    "ret_5d": "個股 5日動能",
    "ret_20d": "個股 20日動能",
    "vol_20d": "20日波動率",
    "trust_vol_ratio_z60": "投信成交佔比 Z60",
    "foreign_vol_ratio_z60": "外資成交佔比 Z60",
    "trust_cap_10d": "投信 10日鎖碼比",
    "foreign_cap_10d": "外資 10日鎖碼比",
    "trust_flow_accel": "投信籌碼加速度",
    "foreign_flow_accel": "外資籌碼加速度",
    "mkt_cap_rank": "市值橫斷面排名",
    "window_dressing_score": "季底作帳交互分數",
    "profit_taking_signal": "季底結帳反轉訊號",
    "fx_foreign_divergence": "外資匯率背離度",
}

FINMIND_TOKEN = os.getenv("FINMIND_TOKEN", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
DASHBOARD_URL = os.getenv("DASHBOARD_URL", "").strip()


# ==========================================
# 工具函式：統一日期型別、安全數值與原子寫入
# ==========================================
def normalize_date_series(values) -> pd.Series:
    """
    將任何日期序列統一轉為無時區、去時間、datetime64[ns] 型別，
    避免 pandas 2.x/3.x 出現 datetime64[s] / datetime64[us] / object 合併失敗。
    """
    dt = pd.to_datetime(values, errors="coerce")
    if isinstance(dt, pd.DatetimeIndex):
        if dt.tz is not None:
            dt = dt.tz_localize(None)
        return pd.Series(dt.normalize(), dtype="datetime64[ns]")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_localize(None)
    return dt.dt.normalize().astype("datetime64[ns]")


def empty_chips_df() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.Series(dtype="datetime64[ns]"),
        "foreign_net": pd.Series(dtype="float64"),
        "trust_net": pd.Series(dtype="float64"),
    })


def safe_float(val, digits: int = 4, default: float = 0.0) -> float:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return round(f, digits)
    except (TypeError, ValueError):
        return default


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


# ==========================================
# 1A. 離線 Demo 模擬資料（供首次快速測試與預覽）
# ==========================================
def generate_demo_market_data(stock_map: dict, lookback_years: int = 4) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(202612)
    end_dt = pd.Timestamp(datetime.now(TAIPEI_TZ).date())
    start_dt = end_dt - pd.DateOffset(years=lookback_years)
    dates = normalize_date_series(pd.bdate_range(start=start_dt, end=end_dt))
    n_days = len(dates)

    market_ret = rng.normal(0.00045, 0.0105, n_days)
    taiex = 17500.0 * np.cumprod(1.0 + market_ret)
    usd_twd = 31.4 + np.cumsum(rng.normal(0.0005, 0.045, n_days))
    usd_twd = np.clip(usd_twd, 29.0, 33.8)
    sox_ret = market_ret * 1.15 + rng.normal(0.0003, 0.013, n_days)

    macro_df = pd.DataFrame({
        "date": dates,
        "taiex": taiex,
        "market_ret": market_ret,
        "usd_twd": usd_twd,
        "sox_ret": sox_ret,
    })

    records = []
    for idx, (sid, _) in enumerate(stock_map.items()):
        shares_out = float(rng.uniform(8e7, 2.5e9) if idx >= 3 else rng.uniform(3e9, 2.5e10))
        base_price = float(rng.uniform(45, 950))
        beta = float(rng.uniform(0.75, 1.35))

        trust_raw = rng.normal(0, 0.03, n_days)
        foreign_raw = rng.normal(0, 0.06, n_days)
        trust_signal = pd.Series(trust_raw).ewm(span=6).mean().values
        foreign_signal = pd.Series(foreign_raw).ewm(span=8).mean().values

        alpha_drift = np.zeros(n_days)
        for t in range(5, n_days):
            alpha_drift[t] = 0.18 * trust_signal[t - 2] + 0.08 * foreign_signal[t - 2]

        daily_ret = market_ret * beta + alpha_drift + rng.normal(0, 0.014, n_days)
        close = base_price * np.cumprod(1.0 + daily_ret)
        open_p = close / (1.0 + daily_ret * rng.uniform(0.4, 0.8, n_days))
        volume = rng.integers(800_000, 22_000_000, n_days).astype(float)

        df_s = pd.DataFrame({
            "date": dates,
            "stock_id": sid,
            "open": open_p,
            "close": close,
            "volume": volume,
            "shares_outstanding": shares_out,
            "foreign_net": foreign_signal * volume,
            "trust_net": trust_signal * volume,
        })
        records.append(df_s)

    panel = pd.concat(records, ignore_index=True)
    panel = panel.merge(macro_df, on="date", how="inner")
    panel = panel.sort_values(["stock_id", "date"]).reset_index(drop=True)
    return panel, dict(stock_map)


# ==========================================
# 1B. 真實資料串接層 (TWSE + FinMind + yfinance，含增量快取)
# ==========================================
def fetch_twse_company_meta(stock_map: dict) -> tuple[dict, dict]:
    import requests

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "twse_meta.json"
    if cache_file.exists():
        age_days = (time.time() - cache_file.stat().st_mtime) / 86400.0
        if age_days < 7:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            merged_names = {**stock_map, **cached.get("names", {})}
            return cached.get("shares", {}), merged_names

    url = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"
    shares_map, names_map = {}, dict(stock_map)
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        for item in resp.json():
            sid = str(item.get("公司代號", "")).strip()
            sname = str(item.get("公司簡稱", "")).strip()
            shares_str = str(item.get("已發行普通股數或TDR原股發行股數", "0")).replace(",", "").strip()
            if sid and shares_str.isdigit() and int(shares_str) > 0:
                shares_map[sid] = float(shares_str)
            if sid and sname:
                names_map[sid] = sname
        atomic_write_json(cache_file, {"shares": shares_map, "names": names_map})
    except Exception as e:
        print(f"[警告] TWSE OpenAPI 抓取失敗 ({e})，將使用預設股本與名稱。")
    return shares_map, names_map


def fetch_finmind_chips_incremental(stock_id: str, start_date: str, end_date: str) -> pd.DataFrame:
    import requests

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"chips_{stock_id}.parquet"
    existing = empty_chips_df()
    fetch_start = start_date

    if cache_file.exists():
        try:
            existing = pd.read_parquet(cache_file)
            existing["date"] = normalize_date_series(existing["date"])
            if not existing.empty:
                last_dt = existing["date"].max()
                fetch_start = (last_dt - timedelta(days=3)).strftime("%Y-%m-%d")
        except Exception:
            existing = empty_chips_df()

    if fetch_start > end_date:
        return existing

    url = "https://api.finmindtrade.com/api/v4/data"
    params = {
        "dataset": "TaiwanStockInstitutionalInvestorsBuySell",
        "data_id": stock_id,
        "start_date": fetch_start,
        "end_date": end_date,
    }
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN

    try:
        resp = requests.get(url, params=params, timeout=25)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("status") == 200 and payload.get("data"):
            raw = pd.DataFrame(payload["data"])
            raw["net"] = raw["buy"].astype(float) - raw["sell"].astype(float)
            pivot = raw.pivot_table(index="date", columns="name", values="net", aggfunc="sum").fillna(0.0)
            new_df = pd.DataFrame({
                "date": normalize_date_series(pivot.index),
                "foreign_net": pivot.get("Foreign_Investor", pd.Series(0.0, index=pivot.index)).astype(float).values,
                "trust_net": pivot.get("Investment_Trust", pd.Series(0.0, index=pivot.index)).astype(float).values,
            })
            parts = [df_p for df_p in (existing, new_df) if not df_p.empty]
            combined = pd.concat(parts, ignore_index=True) if parts else empty_chips_df()
            combined["date"] = normalize_date_series(combined["date"])
            combined = combined.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
            combined.to_parquet(cache_file, index=False)
            time.sleep(0.35)
            return combined
    except Exception as e:
        print(f"  [警告] FinMind {stock_id} 抓取失敗 ({e})，沿用快取資料。")

    existing["date"] = normalize_date_series(existing["date"])
    return existing


def fetch_macro_data(start_date: str, end_date: str) -> pd.DataFrame:
    import yfinance as yf

    tickers = {"^TWII": "taiex", "TWD=X": "usd_twd", "^SOX": "sox"}
    dfs = []
    yf_end = (pd.Timestamp(end_date) + timedelta(days=2)).strftime("%Y-%m-%d")
    for sym, col_name in tickers.items():
        data = yf.download(sym, start=start_date, end=yf_end, auto_adjust=True, progress=False)
        if data.empty:
            raise RuntimeError(f"無法從 Yahoo Finance 取得總經資料: {sym}")
        close_s = data["Close"].iloc[:, 0] if isinstance(data.columns, pd.MultiIndex) else data["Close"]
        s = pd.DataFrame({
            "date": normalize_date_series(close_s.index),
            col_name: close_s.values.astype(float),
        }).dropna(subset=["date"])
        s = s.drop_duplicates(subset=["date"], keep="last")
        dfs.append(s)

    macro = dfs[0]
    for d in dfs[1:]:
        macro = macro.merge(d, on="date", how="outer")

    macro = macro.sort_values("date").ffill()
    macro["date"] = normalize_date_series(macro["date"])
    macro["market_ret"] = macro["taiex"].pct_change()
    macro["sox_ret"] = macro["sox"].pct_change()
    return macro[["date", "taiex", "market_ret", "usd_twd", "sox_ret"]].dropna().reset_index(drop=True)


def load_real_market_data(stock_map: dict, lookback_years: int = 4) -> tuple[pd.DataFrame, dict]:
    import yfinance as yf

    end_dt = datetime.now(TAIPEI_TZ).date()
    start_dt = (pd.Timestamp(end_dt) - pd.DateOffset(years=lookback_years)).date()
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")
    yf_end = (end_dt + timedelta(days=2)).strftime("%Y-%m-%d")

    print(f"載入真實台股資料: {len(stock_map)} 檔 ({start_str} ~ {end_str})...")
    shares_map, names_map = fetch_twse_company_meta(stock_map)
    macro_df = fetch_macro_data(start_str, end_str)

    yf_symbols = [f"{sid}.TW" for sid in stock_map.keys()]
    raw_batch = yf.download(yf_symbols, start=start_str, end=yf_end, auto_adjust=True, group_by="ticker", progress=False)

    records = []
    top_levels = set(raw_batch.columns.get_level_values(0)) if isinstance(raw_batch.columns, pd.MultiIndex) else set()
    for sid in stock_map.keys():
        sym = f"{sid}.TW"
        try:
            if isinstance(raw_batch.columns, pd.MultiIndex):
                if sym not in top_levels:
                    print(f"  [跳過] {sym} 不在批次下載結果中")
                    continue
                sub = raw_batch[sym]
            else:
                sub = raw_batch
            sub = sub[["Open", "Close", "Volume"]].dropna()
            if sub.empty:
                print(f"  [跳過] {sym} 無有效價量資料")
                continue
            p_df = pd.DataFrame({
                "date": normalize_date_series(sub.index),
                "stock_id": sid,
                "open": sub["Open"].values.astype(float),
                "close": sub["Close"].values.astype(float),
                "volume": sub["Volume"].values.astype(float),
            }).drop_duplicates(subset=["date"], keep="last")
        except Exception as e:
            print(f"  [跳過] {sym} 解析失敗: {e}")
            continue

        chips_df = fetch_finmind_chips_incremental(sid, start_str, end_str)
        chips_df["date"] = normalize_date_series(chips_df["date"])
        merged = p_df.merge(chips_df, on="date", how="left")
        merged["foreign_net"] = merged["foreign_net"].fillna(0.0)
        merged["trust_net"] = merged["trust_net"].fillna(0.0)
        merged["shares_outstanding"] = shares_map.get(sid, 5e8)
        records.append(merged)

    if not records:
        raise RuntimeError("所有標的皆無法取得有效價量資料，請檢查網路連線。")

    panel = pd.concat(records, ignore_index=True)
    panel["date"] = normalize_date_series(panel["date"])
    macro_df["date"] = normalize_date_series(macro_df["date"])
    panel = panel.merge(macro_df, on="date", how="inner")
    panel = panel.sort_values(["stock_id", "date"]).reset_index(drop=True)
    print(f"真實資料載入完成，共 {len(panel):,} 筆日頻資料，最新交易日: {panel['date'].max().date()}")
    return panel, names_map


# ==========================================
# 2. 時間週期與多因子特徵工程
# ==========================================
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    建立完整年度工作日曆後再計算距離季底/年底交易日數，
    避免「當季尚未結束」時誤判最新一天為季底第 0 天。
    """
    df["date"] = normalize_date_series(df["date"])
    min_date = df["date"].min()
    max_year = int(df["date"].max().year)
    full_bdays = normalize_date_series(pd.bdate_range(start=min_date, end=f"{max_year}-12-31"))

    cal = pd.DataFrame({"date": full_bdays})
    cal["year"] = cal["date"].dt.year
    cal["month"] = cal["date"].dt.month
    cal["quarter"] = cal["date"].dt.quarter

    cal["days_to_quarter_end"] = cal.groupby(["year", "quarter"]).cumcount(ascending=False)
    cal["days_to_year_end"] = cal.groupby("year").cumcount(ascending=False)

    cal["window_dressing_zone"] = np.where(
        cal["days_to_quarter_end"].between(4, 15), 1,
        np.where(cal["days_to_quarter_end"].between(0, 3), 2, 0),
    )

    md = cal["date"].dt.month * 100 + cal["date"].dt.day
    cal["is_foreign_holiday"] = ((md >= 1215) | (md <= 102)).astype(int)

    cal["m_rem"] = cal.groupby(["year", "month"]).cumcount(ascending=False)
    cal["is_msci_rebalance_window"] = (cal["month"].isin([2, 5, 8, 11]) & (cal["m_rem"] <= 3)).astype(int)

    day_of_year_idx = cal.groupby("year").cumcount()
    cal["sin_day"] = np.sin(2 * np.pi * day_of_year_idx / 245.0)
    cal["cos_day"] = np.cos(2 * np.pi * day_of_year_idx / 245.0)

    keep_cols = [
        "date", "days_to_quarter_end", "days_to_year_end",
        "window_dressing_zone", "is_foreign_holiday",
        "is_msci_rebalance_window", "sin_day", "cos_day",
    ]
    return df.merge(cal[keep_cols], on="date", how="left")


def build_features(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    df = add_calendar_features(df.copy())

    macro = df[["date", "usd_twd", "sox_ret"]].drop_duplicates(subset=["date"]).sort_values("date")
    macro["usd_twd_chg_5d"] = macro["usd_twd"].pct_change(5)
    macro["sox_ret_5d"] = (1.0 + macro["sox_ret"]).rolling(5).apply(np.prod, raw=True) - 1.0
    df = df.merge(macro[["date", "usd_twd_chg_5d", "sox_ret_5d"]], on="date", how="left")

    def _stock_fe(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values("date").copy()
        g["ret_1d"] = g["close"].pct_change(1)
        g["ret_5d"] = g["close"].pct_change(5)
        g["ret_20d"] = g["close"].pct_change(20)
        g["vol_20d"] = g["ret_1d"].rolling(20).std()

        vol_safe = g["volume"].replace(0, np.nan)
        g["trust_vol_ratio"] = g["trust_net"] / vol_safe
        g["foreign_vol_ratio"] = g["foreign_net"] / vol_safe
        g["trust_cap_10d"] = g["trust_net"].rolling(10).sum() / g["shares_outstanding"]
        g["foreign_cap_10d"] = g["foreign_net"].rolling(10).sum() / g["shares_outstanding"]

        g["trust_flow_accel"] = g["trust_vol_ratio"].rolling(5).mean() - g["trust_vol_ratio"].rolling(20).mean()
        g["foreign_flow_accel"] = g["foreign_vol_ratio"].rolling(5).mean() - g["foreign_vol_ratio"].rolling(20).mean()

        for col in ["trust_vol_ratio", "foreign_vol_ratio"]:
            mean_60 = g[col].rolling(60).mean()
            std_60 = g[col].rolling(60).std().replace(0, np.nan)
            g[f"{col}_z60"] = ((g[col] - mean_60) / std_60).fillna(0.0)

        # T+1 開盤買進，持有 horizon 天至收盤賣出 (嚴防未來函數)
        g["next_open"] = g["open"].shift(-1)
        g["fwd_ret"] = (g["close"].shift(-(1 + horizon)) / g["next_open"]) - 1.0
        g["fwd_mkt_ret"] = (
            (1.0 + g["market_ret"]).shift(-1).rolling(horizon).apply(np.prod, raw=True).shift(-(horizon - 1)) - 1.0
        )
        g["fwd_excess_ret"] = g["fwd_ret"] - g["fwd_mkt_ret"]
        return g

    parts = []
    for sid, g in df.groupby("stock_id", sort=False):
        part = _stock_fe(g)
        part["stock_id"] = sid
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)

    df["mkt_cap"] = df["close"] * df["shares_outstanding"]
    df["mkt_cap_rank"] = df.groupby("date")["mkt_cap"].rank(pct=True)

    df["window_dressing_score"] = (
        df["trust_cap_10d"] * (df["window_dressing_zone"] == 1).astype(float) * (1.0 - df["mkt_cap_rank"])
    )
    df["profit_taking_signal"] = (
        df["ret_20d"] * np.minimum(df["trust_flow_accel"], 0.0) * (df["days_to_quarter_end"] <= 5).astype(float)
    )
    df["fx_foreign_divergence"] = df["usd_twd_chg_5d"] * df["foreign_vol_ratio_z60"]

    df["target_rank"] = df.groupby("date")["fwd_excess_ret"].rank(pct=True)
    return df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)


# ==========================================
# 3. 模型工廠與 Purged Walk-Forward 訓練
# ==========================================
def create_model():
    if HAS_LGBM:
        return lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=42,
            verbose=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=15,
        random_state=42,
    )


def extract_feature_importances(model, X_val: pd.DataFrame, feature_cols: list) -> np.ndarray:
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
        return imp / (imp.sum() + 1e-12)
    preds = model.predict(X_val[feature_cols])
    corrs = np.array([abs(np.corrcoef(X_val[c].values, preds)[0, 1]) if X_val[c].std() > 0 else 0.0 for c in feature_cols])
    corrs = np.nan_to_num(corrs, nan=0.0)
    return corrs / (corrs.sum() + 1e-12)


def run_walk_forward_and_live(
    fe_df: pd.DataFrame,
    train_days: int = 240,
    test_days: int = 60,
    purge_gap: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    labeled_df = fe_df.dropna(subset=["target_rank"]).copy()
    unique_dates = np.sort(labeled_df["date"].unique())

    preds_list = []
    imp_list = []

    start_idx = train_days
    while start_idx + purge_gap + test_days <= len(unique_dates):
        train_dates = unique_dates[start_idx - train_days : start_idx]
        test_dates = unique_dates[start_idx + purge_gap : start_idx + purge_gap + test_days]

        train_df = labeled_df[labeled_df["date"].isin(train_dates)]
        test_df = labeled_df[labeled_df["date"].isin(test_dates)].copy()

        model = create_model()
        model.fit(train_df[FEATURE_COLUMNS], train_df["target_rank"])
        test_df["pred_score"] = model.predict(test_df[FEATURE_COLUMNS])

        preds_list.append(test_df[[
            "date", "stock_id", "open", "close", "market_ret", "pred_score", "fwd_excess_ret"
        ]])
        imp_list.append(extract_feature_importances(model, test_df, FEATURE_COLUMNS))
        start_idx += test_days

    oof_df = pd.concat(preds_list, ignore_index=True)

    live_train_dates = unique_dates[-train_days:]
    live_train_df = labeled_df[labeled_df["date"].isin(live_train_dates)]
    live_model = create_model()
    live_model.fit(live_train_df[FEATURE_COLUMNS], live_train_df["target_rank"])

    latest_date = fe_df["date"].max()
    latest_df = fe_df[fe_df["date"] == latest_date].copy()
    latest_df["pred_score"] = live_model.predict(latest_df[FEATURE_COLUMNS])
    latest_df = latest_df.sort_values("pred_score", ascending=False).reset_index(drop=True)
    latest_df["rank"] = np.arange(1, len(latest_df) + 1)

    mean_imp = np.mean(imp_list, axis=0) if imp_list else extract_feature_importances(live_model, latest_df, FEATURE_COLUMNS)
    imp_dict = {col: float(w) for col, w in zip(FEATURE_COLUMNS, mean_imp)}
    return oof_df, latest_df, imp_dict


# ==========================================
# 4. 台股真實回測引擎 (含 2.8折手續費 + 0.3% 證交稅 + Buffer Rule)
# ==========================================
def run_tw_backtest(
    oof_df: pd.DataFrame,
    top_k: int = 5,
    buffer_k: int = 10,
    rebalance_freq: int = 5,
    fee_discount: float = 0.28,
    tax_rate: float = 0.003,
    rf_annual: float = 0.015,
) -> tuple[pd.DataFrame, dict]:
    buy_cost = 0.001425 * fee_discount
    sell_cost = 0.001425 * fee_discount + tax_rate

    by_date = {pd.Timestamp(d): g.set_index("stock_id") for d, g in oof_df.groupby("date")}
    dates = sorted(by_date.keys())

    holdings = set()
    equity = 1.0
    bench_equity = 1.0
    history = []

    for i in range(len(dates) - 1):
        d_sig = dates[i]
        d_exec = dates[i + 1]
        g_sig = by_date[d_sig]
        g_exec = by_date[d_exec]

        turnover = 0.0
        cost_drag = 0.0
        is_rebal = (i % rebalance_freq == 0) or (not holdings)

        if is_rebal:
            ranked = g_sig["pred_score"].sort_values(ascending=False)
            rank_map = {sid: rank + 1 for rank, sid in enumerate(ranked.index)}

            kept = {sid for sid in holdings if rank_map.get(sid, 9999) <= buffer_k and sid in g_exec.index}
            sold = holdings - kept

            candidates = [sid for sid in ranked.index if sid not in kept and sid in g_exec.index]
            needed = max(0, top_k - len(kept))
            bought = set(candidates[:needed])
            new_holdings = kept | bought

            sell_w = len(sold) / len(holdings) if holdings else 0.0
            buy_w = len(bought) / max(1, len(new_holdings))
            turnover = (sell_w + buy_w) / 2.0
            cost_drag = sell_w * sell_cost + buy_w * buy_cost
            holdings = new_holdings

        valid_holds = [sid for sid in holdings if sid in g_exec.index and sid in g_sig.index]
        if valid_holds:
            if is_rebal:
                daily_rets = (g_exec.loc[valid_holds, "close"] / g_exec.loc[valid_holds, "open"]) - 1.0
            else:
                daily_rets = (g_exec.loc[valid_holds, "close"] / g_sig.loc[valid_holds, "close"]) - 1.0
            port_ret = float(daily_rets.mean()) - cost_drag
        else:
            port_ret = 0.0

        mkt_ret = float(g_exec["market_ret"].iloc[0])
        equity *= (1.0 + port_ret)
        bench_equity *= (1.0 + mkt_ret)

        history.append({
            "date": pd.Timestamp(d_exec),
            "port_ret": port_ret,
            "mkt_ret": mkt_ret,
            "equity": equity,
            "bench_equity": bench_equity,
            "turnover": turnover,
        })

    res = pd.DataFrame(history)
    res["cum_max"] = res["equity"].cummax()
    res["drawdown"] = (res["equity"] - res["cum_max"]) / res["cum_max"]

    n_years = max(len(res) / 245.0, 0.01)
    cagr = (res["equity"].iloc[-1] ** (1.0 / n_years)) - 1.0
    bench_cagr = (res["bench_equity"].iloc[-1] ** (1.0 / n_years)) - 1.0
    ann_vol = float(res["port_ret"].std() * np.sqrt(245))
    sharpe = (cagr - rf_annual) / ann_vol if ann_vol > 0 else 0.0
    mdd = float(res["drawdown"].min())

    rebal_turnovers = res.loc[res["turnover"] > 0, "turnover"]
    avg_turnover = float(rebal_turnovers.mean()) if not rebal_turnovers.empty else 0.0

    ic_vals = []
    for _, g in oof_df.groupby("date"):
        if len(g) >= 3 and g["pred_score"].nunique() > 1 and g["fwd_excess_ret"].nunique() > 1:
            corr = spearmanr(g["pred_score"], g["fwd_excess_ret"]).correlation
            if not np.isnan(corr):
                ic_vals.append(float(corr))
    mean_ic = float(np.mean(ic_vals)) if ic_vals else 0.0
    ic_std = float(np.std(ic_vals, ddof=1)) if len(ic_vals) > 1 else 0.0
    icir = mean_ic / ic_std if ic_std > 0 else 0.0

    metrics = {
        "backtest_start": res["date"].iloc[0].strftime("%Y-%m-%d"),
        "backtest_end": res["date"].iloc[-1].strftime("%Y-%m-%d"),
        "rank_ic": safe_float(mean_ic, 4),
        "icir": safe_float(icir, 2),
        "strategy_cum_ret": safe_float(res["equity"].iloc[-1] - 1.0, 4),
        "bench_cum_ret": safe_float(res["bench_equity"].iloc[-1] - 1.0, 4),
        "strategy_cagr": safe_float(cagr, 4),
        "bench_cagr": safe_float(bench_cagr, 4),
        "ann_vol": safe_float(ann_vol, 4),
        "sharpe": safe_float(sharpe, 2),
        "mdd": safe_float(mdd, 4),
        "avg_turnover": safe_float(avg_turnover, 4),
        "top_k": top_k,
        "buffer_k": buffer_k,
        "rebalance_freq": rebalance_freq,
    }
    return res, metrics


# ==========================================
# 5. 投資組合狀態管理與輸出 dashboard_data.json
# ==========================================
def build_reason_tags(row: pd.Series) -> list[str]:
    tags = []
    if row["window_dressing_score"] > 0.0005:
        tags.append("投信作帳高分")
    if row["trust_vol_ratio_z60"] >= 1.0:
        tags.append("投信積極加碼")
    if row["foreign_vol_ratio_z60"] >= 1.0:
        tags.append("外資動能轉強")
    if row["fx_foreign_divergence"] > 0.005:
        tags.append("抗貶逆勢買超")
    if row["profit_taking_signal"] < -0.002:
        tags.append("留意季底結帳")
    if not tags:
        tags.append("綜合因子領先" if row["rank"] <= 5 else "中性觀察")
    return tags[:3]


def update_portfolio_and_export(
    latest_df: pd.DataFrame,
    bt_df: pd.DataFrame,
    metrics: dict,
    imp_dict: dict,
    names_map: dict,
    top_k: int,
    buffer_k: int,
    rebalance_freq: int,
    force_rebalance: bool,
    is_demo: bool,
) -> dict:
    latest_date = pd.Timestamp(latest_df["date"].iloc[0])
    latest_date_str = latest_date.strftime("%Y-%m-%d")

    state = {"holdings": [], "last_rebalance_date": None}
    if STATE_JSON_PATH.exists():
        try:
            state = json.loads(STATE_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    prev_holdings = set(state.get("holdings", []))
    last_rebal_str = state.get("last_rebalance_date")

    days_elapsed = 999
    if last_rebal_str:
        days_elapsed = len(pd.bdate_range(start=last_rebal_str, end=latest_date_str)) - 1
    is_friday = latest_date.weekday() == 4
    is_rebalance_day = force_rebalance or (not prev_holdings) or (days_elapsed >= rebalance_freq) or (is_friday and days_elapsed >= 3)

    rank_map = dict(zip(latest_df["stock_id"], latest_df["rank"]))
    ordered_ids = latest_df["stock_id"].tolist()

    kept = {sid for sid in prev_holdings if rank_map.get(sid, 9999) <= buffer_k}
    sold = prev_holdings - kept
    candidates = [sid for sid in ordered_ids if sid not in kept]
    needed = max(0, top_k - len(kept))
    bought = set(candidates[:needed])
    new_holdings = sorted(list(kept | bought), key=lambda x: rank_map.get(x, 9999))

    if is_rebalance_day and not is_demo:
        new_state = {
            "holdings": new_holdings,
            "last_rebalance_date": latest_date_str,
            "updated_at": datetime.now(TAIPEI_TZ).isoformat(timespec="seconds"),
        }
        atomic_write_json(STATE_JSON_PATH, new_state)

    def _row_to_item(r: pd.Series, action: str) -> dict:
        sid = str(r["stock_id"])
        return {
            "stock_id": sid,
            "name": names_map.get(sid, sid),
            "rank": int(r["rank"]),
            "action": action,
            "close": safe_float(r["close"], 2),
            "ret_1d": safe_float(r["ret_1d"], 4),
            "ret_5d": safe_float(r["ret_5d"], 4),
            "ret_20d": safe_float(r["ret_20d"], 4),
            "pred_score": safe_float(r["pred_score"], 4),
            "trust_net_lots": int(round(safe_float(r["trust_net"], 0) / 1000.0)),
            "foreign_net_lots": int(round(safe_float(r["foreign_net"], 0) / 1000.0)),
            "trust_cap_10d": safe_float(r["trust_cap_10d"], 5),
            "window_dressing_score": safe_float(r["window_dressing_score"], 5),
            "fx_foreign_divergence": safe_float(r["fx_foreign_divergence"], 4),
            "tags": build_reason_tags(r),
        }

    rankings = []
    actions = {"buy": [], "hold": [], "sell": []}
    for _, row in latest_df.iterrows():
        sid = str(row["stock_id"])
        if sid in bought:
            act = "BUY"
        elif sid in kept:
            act = "HOLD"
        elif sid in sold:
            act = "SELL"
        else:
            act = "WATCH"

        item = _row_to_item(row, act)
        rankings.append(item)
        if act == "BUY":
            actions["buy"].append(item)
        elif act == "HOLD":
            actions["hold"].append(item)
        elif act == "SELL":
            actions["sell"].append(item)

    r0 = latest_df.iloc[0]
    wd_zone = int(r0["window_dressing_zone"])
    wd_label_map = {
        0: "常態交易期",
        1: "季底作帳拉抬期 (前15~4日)",
        2: "季底結帳警戒期 (最後3日)",
    }

    alerts = []
    if wd_zone == 1:
        alerts.append({"level": "warm", "text": "進入投信季底作帳黃金視窗，留意中小型鎖碼股"})
    elif wd_zone == 2:
        alerts.append({"level": "danger", "text": "逼近季底結算日，慎防漲多持股提前結帳反轉"})
    if int(r0["is_msci_rebalance_window"]) == 1:
        alerts.append({"level": "info", "text": "MSCI 季度調整生效視窗，留意最後一盤被動爆量甩尾"})
    if int(r0["is_foreign_holiday"]) == 1:
        alerts.append({"level": "info", "text": "歐美外資聖誕/跨年長假期間，內資與投信主導力上升"})
    if safe_float(r0["usd_twd_chg_5d"], 4) >= 0.008:
        alerts.append({"level": "danger", "text": "新台幣近 5 日走貶明顯，留意權值股外資匯出賣壓"})
    if not alerts:
        alerts.append({"level": "ok", "text": "目前無特殊結算或匯率異常警示，依多因子分數紀律操作"})

    market_regime = {
        "taiex_close": safe_float(r0["taiex"], 2),
        "taiex_ret_1d": safe_float(r0["market_ret"], 4),
        "usd_twd": safe_float(r0["usd_twd"], 3),
        "usd_twd_chg_5d": safe_float(r0["usd_twd_chg_5d"], 4),
        "sox_ret_5d": safe_float(r0["sox_ret_5d"], 4),
        "days_to_quarter_end": int(r0["days_to_quarter_end"]),
        "days_to_year_end": int(r0["days_to_year_end"]),
        "window_dressing_zone": wd_zone,
        "window_dressing_label": wd_label_map.get(wd_zone, "常態交易期"),
        "is_foreign_holiday": bool(int(r0["is_foreign_holiday"]) == 1),
        "is_msci_rebalance_window": bool(int(r0["is_msci_rebalance_window"]) == 1),
        "alerts": alerts,
    }

    sorted_imp = sorted(imp_dict.items(), key=lambda x: x[1], reverse=True)[:8]
    feature_importance = [
        {"feature": k, "label": FEATURE_LABELS_ZH.get(k, k), "weight": safe_float(v, 4)}
        for k, v in sorted_imp
    ]

    equity_curve = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "strategy": safe_float(row["equity"], 4),
            "benchmark": safe_float(row["bench_equity"], 4),
            "drawdown": safe_float(row["drawdown"], 4),
        }
        for _, row in bt_df.iterrows()
    ]

    payload = {
        "meta": {
            "app_name": "台股籌碼量化儀表板",
            "updated_at_taipei": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M CST"),
            "latest_trade_date": latest_date_str,
            "is_rebalance_day": bool(is_rebalance_day),
            "last_rebalance_date": latest_date_str if is_rebalance_day else (last_rebal_str or latest_date_str),
            "next_action_note": (
                "今日為週期再平衡日，請於次一交易日開盤執行買賣換股"
                if is_rebalance_day
                else "今日為非換股日，以下為最新籌碼模擬預覽（建議維持現有持股以節省證交稅）"
            ),
            "universe_size": len(rankings),
            "model_engine": "LightGBM (Purged Walk-Forward)" if HAS_LGBM else "HistGBR Fallback (Demo)",
            "is_demo": bool(is_demo),
        },
        "market_regime": market_regime,
        "metrics": metrics,
        "actions": actions,
        "rankings": rankings,
        "feature_importance": feature_importance,
        "equity_curve": equity_curve,
    }

    atomic_write_json(DASHBOARD_JSON_PATH, payload)
    print(f"成功輸出前端資料: {DASHBOARD_JSON_PATH}")
    return payload


# ==========================================
# 6. Telegram 盤後自動推播模組 (HTML 格式)
# ==========================================
def format_telegram_message(payload: dict, dashboard_url: str = "") -> str:
    meta = payload["meta"]
    reg = payload["market_regime"]
    metrics = payload["metrics"]
    actions = payload["actions"]

    def _pct(v: float, digits: int = 2) -> str:
        return f"{v * 100:+.{digits}f}%"

    def _lots(v: int) -> str:
        return f"{v:+,d}張"

    def _fmt_stock_lines(items: list[dict], empty_text: str = "無") -> list[str]:
        if not items:
            return [f"  • {empty_text}"]
        lines = []
        for s in items:
            sid = html.escape(str(s["stock_id"]))
            name = html.escape(str(s["name"]))
            lines.append(
                f"  • <b>#{s['rank']} {sid} {name}</b>｜收 {s['close']:.1f} ({_pct(s['ret_5d'], 1)})"
                f"\n    投信 {_lots(s['trust_net_lots'])}｜外資 {_lots(s['foreign_net_lots'])}"
            )
        return lines

    title_prefix = "🧪 [Demo] " if meta.get("is_demo") else "📊 "
    lines = [
        f"{title_prefix}<b>台股籌碼量化日報｜{html.escape(meta['latest_trade_date'])}</b>",
        "",
        "🏛 <b>大盤與總經狀態</b>",
        f"  • 加權指數：<b>{reg['taiex_close']:,.2f}</b> ({_pct(reg['taiex_ret_1d'])})",
        f"  • 美元兌台幣：<b>{reg['usd_twd']:.3f}</b> (5日 {_pct(reg['usd_twd_chg_5d'])})",
        f"  • 費半 5日動能：<b>{_pct(reg['sox_ret_5d'])}</b>",
        f"  • 法人週期：{html.escape(reg['window_dressing_label'])}（距季底 {reg['days_to_quarter_end']} 日）",
    ]

    alert_icons = {"danger": "🚨", "warm": "🔥", "info": "ℹ️", "ok": "✅"}
    for alert in reg.get("alerts", []):
        icon = alert_icons.get(alert.get("level", "info"), "•")
        lines.append(f"  {icon} {html.escape(alert.get('text', ''))}")

    lines.append("")
    if meta.get("is_rebalance_day"):
        lines.append("🔔 <b>【今日為換股日】次交易日開盤執行以下動作：</b>")
    else:
        lines.append("👀 <b>【今日非換股日】以下為最新籌碼模擬預覽：</b>")

    lines.append("")
    lines.append(f"🔴 <b>買進清單 (BUY: {len(actions['buy'])})</b>")
    lines.extend(_fmt_stock_lines(actions["buy"]))

    lines.append(f"🔵 <b>續抱清單 (HOLD: {len(actions['hold'])})</b>")
    lines.extend(_fmt_stock_lines(actions["hold"]))

    lines.append(f"🟢 <b>賣出清單 (SELL: {len(actions['sell'])})</b>")
    lines.extend(_fmt_stock_lines(actions["sell"]))

    lines.extend([
        "",
        f"📈 樣本外 CAGR <b>{_pct(metrics['strategy_cagr'], 1)}</b>｜MDD <b>{metrics['mdd'] * 100:.1f}%</b>｜Rank IC <b>{metrics['rank_ic']:.4f}</b>",
    ])
    if dashboard_url:
        safe_url = html.escape(dashboard_url, quote=True)
        lines.append(f'🔗 <a href="{safe_url}">開啟完整量化儀表板</a>')

    msg = "\n".join(lines)
    if len(msg) > 4000:
        msg = msg[:3980] + "\n...(內容過長已截斷)"
    return msg


def send_telegram_notification(payload: dict) -> bool:
    """發送日報至 Telegram（支援多組 Chat ID 以逗號分隔；失敗不影響主資料更新）"""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[略過推播] 未設定 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID。")
        return False

    import requests

    text = format_telegram_message(payload, dashboard_url=DASHBOARD_URL)
    chat_ids = [cid.strip() for cid in TELEGRAM_CHAT_ID.split(",") if cid.strip()]
    api_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"

    all_ok = True
    for cid in chat_ids:
        try:
            resp = requests.post(
                api_url,
                json={
                    "chat_id": cid,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=15,
            )
            if resp.status_code == 200 and resp.json().get("ok"):
                print(f"[推播成功] 已發送 Telegram 日報至 chat_id={cid}")
            else:
                all_ok = False
                print(f"[推播失敗] chat_id={cid}, HTTP={resp.status_code}, 回應={resp.text[:200]}")
        except Exception as e:
            all_ok = False
            print(f"[推播異常] chat_id={cid}, 錯誤類型={type(e).__name__}")
    return all_ok


# ==========================================
# 主程式進入點
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="台股籌碼多因子量化每日自動更新管線")
    parser.add_argument("--demo", action="store_true", help="使用內建模擬資料執行（免聯網，供快速驗收）")
    parser.add_argument("--lookback-years", type=int, default=4, help="歷史回溯年數（預設 4 年）")
    parser.add_argument("--top-k", type=int, default=5, help="目標持股檔數（預設 5）")
    parser.add_argument("--buffer-k", type=int, default=10, help="換手緩衝排名門檻（預設 10）")
    parser.add_argument("--rebalance-freq", type=int, default=5, help="再平衡頻率/交易日（預設 5）")
    parser.add_argument("--force-rebalance", action="store_true", help="強制將最新交易日視為換股日")
    parser.add_argument("--no-telegram", action="store_true", help="本次執行略過 Telegram 推播")
    args = parser.parse_args()

    if args.demo:
        print("[Demo 模式] 使用模擬台股資料驗證完整管線...")
        panel_df, names_map = generate_demo_market_data(DEFAULT_STOCKS, lookback_years=args.lookback_years)
    else:
        panel_df, names_map = load_real_market_data(DEFAULT_STOCKS, lookback_years=args.lookback_years)

    fe_df = build_features(panel_df, horizon=5)
    oof_df, latest_df, imp_dict = run_walk_forward_and_live(fe_df, train_days=240, test_days=60, purge_gap=5)
    bt_df, metrics = run_tw_backtest(
        oof_df,
        top_k=args.top_k,
        buffer_k=args.buffer_k,
        rebalance_freq=args.rebalance_freq,
    )

    payload = update_portfolio_and_export(
        latest_df=latest_df,
        bt_df=bt_df,
        metrics=metrics,
        imp_dict=imp_dict,
        names_map=names_map,
        top_k=args.top_k,
        buffer_k=args.buffer_k,
        rebalance_freq=args.rebalance_freq,
        force_rebalance=args.force_rebalance,
        is_demo=args.demo,
    )

    print(
        f"摘要 | 最新日期: {payload['meta']['latest_trade_date']} | "
        f"Rank IC: {metrics['rank_ic']:.4f} | CAGR: {metrics['strategy_cagr']:.2%} | "
        f"MDD: {metrics['mdd']:.2%} | BUY: {len(payload['actions']['buy'])} / "
        f"HOLD: {len(payload['actions']['hold'])} / SELL: {len(payload['actions']['sell'])}"
    )

    if not args.no_telegram and not args.demo:
        send_telegram_notification(payload)


if __name__ == "__main__":
    main()
