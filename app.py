import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import streamlit as st
import yfinance as yf
from xgboost import XGBClassifier

st.set_page_config(page_title="台股全功能AI預測與選股旗艦版 V5", layout="wide")
st.title("台股全功能 AI 價格預測、低接策略與選股系統 V5")
st.caption("雙引擎預測（上漲機率＋預估目標價區間）｜整合技術面、大盤強弱與停損停利風控（僅供研究參考）")

with st.sidebar:
    st.header("1. 核心標的與策略")
    stock_id = st.text_input("台股代號（純數字）", value="2330").strip()
    strategy_mode = st.selectbox("進場位階策略", ["逆勢低接（超跌反彈）", "AI 全市場判斷", "順勢突破（多頭動能）"])
    model_type = st.selectbox("分類預測引擎", ["Random Forest", "XGBoost", "Gradient Boosting"])
    period = st.selectbox("歷史訓練區間", ["2y", "3y", "5y"], index=1)
    st.header("2. 預測週期與門檻")
    horizon = st.slider("預測持有交易日數 (N)", 3, 20, 10)
    min_goal = st.slider("有效上漲門檻 (%)", 0.0, 5.0, 1.0, 0.5) / 100.0
    threshold = st.slider("買進機率門檻", 0.45, 0.80, 0.52, 0.01)
    st.header("3. 風控與成本設定")
    use_sl_tp = st.checkbox("啟用停損停利風控", value=True)
    sl_pct = st.slider("停損點 (%)", 2.0, 15.0, 6.0, 0.5) / 100.0
    tp_pct = st.slider("停利點 (%)", 3.0, 30.0, 12.0, 1.0) / 100.0
    fee_disc = st.slider("手續費折數", 0.10, 1.00, 0.28, 0.02)
    init_cap = st.number_input("初始本金（元）", 100000, 50000000, 1000000, 100000)
    st.header("4. 自選股批次掃描")
    watchlist_raw = st.text_area("代號（逗號分隔）", "2330, 2317, 2454, 2303, 2881, 0050", height=68)

@st.cache_data(ttl=3600)
def load_ohlcv(symbol: str, hist_period: str) -> pd.DataFrame:
    df = yf.download(symbol, period=hist_period, auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.dropna()

@st.cache_data(ttl=3600)
def load_chips(code: str, start_date: str) -> pd.DataFrame:
    try:
        r = requests.get("https://finmindtrade.com", params={"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": code, "start_date": start_date}, timeout=5).json()
        if r.get("msg") != "success" or not r.get("data"):
            return pd.DataFrame()
        df = pd.DataFrame(r["data"])
        df["net"] = (df["buy"] - df["sell"]) / 1000.0
        piv = df.pivot_table(index="date", columns="name", values="net", aggfunc="sum").fillna(0)
        piv.index = pd.to_datetime(piv.index)
        return pd.DataFrame({"foreign_net": piv.get("Foreign_Investor", 0.0), "trust_net": piv.get("Investment_Trust", 0.0)}, index=piv.index)
    except Exception:
        return pd.DataFrame()

def build_features(price_df, mkt_df, chip_df, days, goal, sl_tp, sl, tp):
    d = price_df.copy()
    c, h, l = d["Close"], d["High"], d["Low"]
    for k in (1, 3, 5, 10, 20):
        d[f"ret_{k}d"] = c.pct_change(k)
    d["vol_20d"] = d["ret_1d"].rolling(20).std()
    for w in (5, 20, 60):
        d[f"ma{w}"] = c.rolling(w).mean()
        d[f"bias_{w}"] = (c - d[f"ma{w}"]) / d[f"ma{w}"]
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    d["rsi_14"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    dif = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["macd_norm"] = (dif - dif.ewm(span=9, adjust=False).mean()) / c
    bb_m, bb_s = c.rolling(20).mean(), c.rolling(20).std()
    d["bb_up"], d["bb_lo"] = bb_m + 2 * bb_s, bb_m - 2 * bb_s
    d["bb_b"] = (c - d["bb_lo"]) / (d["bb_up"] - d["bb_lo"]).replace(0, np.nan)
    d["vol_ratio"] = d["Volume"] / d["Volume"].rolling(20).mean()
    fcols = ["ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d", "vol_20d", "bias_5", "bias_20", "bias_60", "rsi_14", "macd_norm", "bb_b", "vol_ratio"]
    if not mkt_df.empty:
        d = d.join(mkt_df[["Close"]].rename(columns={"Close": "twii"}), how="left")
        d["twii_ret5"] = d["twii"].ffill().pct_change(5)
        d["alpha_5d"] = d["ret_5d"] - d["twii_ret5"]
        fcols.extend(["twii_ret5", "alpha_5d"])
    has_chip = False
    if not chip_df.empty:
        d = d.join(chip_df, how="left").fillna({"foreign_net": 0, "trust_net": 0})
        vl = (d["Volume"] / 1000.0).replace(0, np.nan)
        d["f_ratio5"] = d["foreign_net"].rolling(5).sum() / vl.rolling(5).sum()
        d["t_ratio5"] = d["trust_net"].rolling(5).sum() / vl.rolling(5).sum()
        fcols.extend(["f_ratio5", "t_ratio5"])
        has_chip = True
    ca, ha, la = c.tolist(), h.tolist(), l.tolist()
    rets, reasons = [np.nan] * len(d), [""] * len(d)
    for i in range(len(d) - days):
        ep = ca[i]
        fr, rsn = (ca[i + days] - ep) / ep, "到期平倉"
        if sl_tp:
            for s in range(1, days + 1):
                if (la[i + s] - ep) / ep <= -sl:
                    fr, rsn = -sl, f"第{s}日停損"
                    break
                if (ha[i + s] - ep) / ep >= tp:
                    fr, rsn = tp, f"第{s}日停利"
                    break
        rets[i], reasons[i] = fr, rsn
    d["future_ret"], d["exit_reason"] = rets, reasons
    d["target"] = (d["future_ret"] > goal).astype(int)
    return d, fcols, has_chip

def get_clf(name: str):
    if name == "XGBoost":
        return XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, random_state=42, eval_metric="logloss")
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=180, max_depth=4, min_samples_leaf=8, random_state=42)
    return GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.04, random_state=42)

def check_zone(df_sub: pd.DataFrame, mode: str) -> pd.Series:
    if "逆勢低接" in mode:
        return (df_sub["bias_20"] < 0) & (df_sub["bb_b"] < 0.45)
    if "順勢突破" in mode:
        return (df_sub["bias_20"] > 0) & (df_sub["ma5"] > df_sub["ma20"])
    return pd.Series(True, index=df_sub.index)

def run_prediction(labeled_df: pd.DataFrame, fcols: list, m_name: str):
    sp = int(len(labeled_df) * 0.78)
    probs = np.full(len(labeled_df), np.nan)
    last_clf = None
    for start in range(sp, len(labeled_df), 20):
        end = min(start + 20, len(labeled_df))
        tr = labeled_df.iloc[max(0, start - 250):start]
        if tr["target"].nunique() < 2:
            continue
        m = get_clf(m_name)
        m.fit(tr[fcols], tr["target"])
        probs[start:end] = m.predict_proba(labeled_df.iloc[start:end][fcols])[:, 1]
        last_clf = m
    reg = GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.04, random_state=42)
    reg.fit(labeled_df.iloc[-250:][fcols], labeled_df.iloc[-250:]["future_ret"])
    test_out = labeled_df.iloc[sp:].copy()
    test_out["prob_up"] = probs[sp:]
    return test_out.dropna(subset=["prob_up"]), last_clf, reg

ticker = f"{stock_id}.TW"
raw_p = load_ohlcv(ticker, period)
if raw_p.empty:
    ticker = f"{stock_id}.TWO"
    raw_p = load_ohlcv(ticker, period)
if raw_p.empty or len(raw_p) < 150:
    st.error("找不到足夠歷史資料，請確認台股代號。")
    st.stop()

raw_m = load_ohlcv("^TWII", period)
raw_c = load_chips(stock_id, raw_p.index.min().strftime("%Y-%m-%d"))
feat_df, features, has_chips = build_features(raw_p, raw_m, raw_c, horizon, min_goal, use_sl_tp, sl_pct, tp_pct)
labeled = feat_df.dropna(subset=features + ["future_ret"]).copy()
test_df, clf_model, reg_model = run_prediction(labeled, features, model_type)

cost = (0.001425 * fee_disc * 2) + 0.003
zone_ok = check_zone(test_df, strategy_mode)
test_df["signal"] = ((test_df["prob_up"] >= threshold) & zone_ok).astype(int)
test_df["net_ret"] = np.where(test_df["signal"] == 1, test_df["future_ret"] - cost, 0.0)

acc = accuracy_score(test_df["target"], test_df["signal"])
auc = roc_auc_score(test_df["target"], test_df["prob_up"]) if test_df["target"].nunique() > 1 else 0.5
trig = test_df[test_df["signal"] == 1]

lat = feat_df.dropna(subset=features).tail(1)
lat_date = lat.index.strftime("%Y-%m-%d")[0]
lat_close = float(lat["Close"].tolist()[0])
lat_vol = float(lat["vol_20d"].tolist()[0]) * np.sqrt(horizon)
lat_prob = float(clf_model.predict_proba(lat[features])[0, 1])
pred_ret = float(reg_model.predict(lat[features])[0])
pred_price = lat_close * (1 + pred_ret)
pred_high = lat_close * (1 + pred_ret + lat_vol)
pred_low = lat_close * (1 + pred_ret - lat_vol)
lat_zone = bool(check_zone(lat, strategy_mode).tolist()[0])
lat_buy = (lat_prob >= threshold) and lat_zone

step_bt = test_df.iloc[::horizon].copy()
step_bt["strat_eq"] = init_cap * (1 + step_bt["net_ret"]).cumprod()
step_bt["bh_eq"] = init_cap * (1 + step_bt["future_ret"]).cumprod()
s_ret = float(step_bt["strat_eq"].tolist()[-1]) / init_cap - 1
b_ret = float(step_bt["bh_eq"].tolist()[-1]) / init_cap - 1

st.info(f"**{ticker}** ｜ 策略：**{strategy_mode[:4]}** ｜ 預估 {horizon} 日目標價：**{pred_price:,.1f} 元**（區間 {pred_low:,.0f} ～ {pred_high:,.0f} 元）｜ 建議停損：**{lat_close*(1-sl_pct):,.0f} 元**")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(f"收盤({lat_date[5:]})", f"{lat_close:,.0f}元", f"預估{pred_ret*100:+.1f}%")
k2.metric(f"{horizon}日機率", f"{lat_prob*100:.1f}%", "低檔達標買進" if lat_buy else ("位階偏高觀望" if not lat_zone else "機率未達標"))
k3.metric("AUC / 準確率", f"{auc:.2f} / {acc*100:.0f}%")
k4.metric(f"勝率({len(trig)}次)", f"{(trig['net_ret']>0).mean()*100:.1f}%" if len(trig) else "0次", f"淨期望{trig['net_ret'].mean()*100:+.2f}%" if len(trig) else "無觸發")
k5.metric("策略總報酬", f"{s_ret*100:+.1f}%", f"買進持有{b_ret*100:+.1f}%")

t1, t2, t3, t4, t5 = st.tabs(["1. 價格預測與訊號圖", "2. 資金與回撤回測", "3. 自選股批次預測", "4. 因子權重", "5. 報表與資料庫"])

with t1:
    pdf = test_df.tail(120)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.72, 0.28])
