import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import streamlit as st
import yfinance as yf
from xgboost import XGBClassifier

st.set_page_config(page_title="台股全功能量化預測儀表板 V3", layout="wide")
st.title("台股全功能量化預測、風控回測與選股系統 V3")
st.caption("整合技術面、三大法人籌碼、加權指數環境、停損停利模擬與多股掃描器（僅供研究參考）。")

with st.sidebar:
    st.header("1. 核心標的與模型")
    stock_id = st.text_input("台股代號（純數字）", value="2330").strip()
    period = st.selectbox("歷史訓練區間", ["2y", "3y", "5y"], index=1)
    model_type = st.selectbox("機器學習模型", ["XGBoost", "Random Forest", "Gradient Boosting"])
    st.header("2. 預測目標與門檻")
    horizon = st.slider("預計持有交易日數 (N)", 1, 20, 5)
    target_min_ret = st.slider("有效上漲最低報酬 (%)", 0.0, 5.0, 0.5, 0.5) / 100.0
    threshold = st.slider("AI 看漲機率門檻", 0.45, 0.80, 0.55, 0.01)
    st.header("3. 風控與交易成本")
    use_sl_tp = st.checkbox("啟用停損停利風控", value=True)
    stop_loss = st.slider("停損點 (%)", 1.0, 15.0, 5.0, 0.5) / 100.0
    take_profit = st.slider("停利點 (%)", 2.0, 30.0, 10.0, 1.0) / 100.0
    fee_discount = st.slider("手續費折數", 0.10, 1.00, 0.28, 0.02)
    initial_capital = st.number_input("初始本金（元）", 100000, 50000000, 1000000, 100000)
    st.header("4. 自選股掃描清單")
    watchlist_raw = st.text_area("代號（逗號分隔）", "2330, 2317, 2454, 2303, 2409, 2881, 0050", height=68)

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
        r = requests.get(
            "https://finmindtrade.com",
            params={"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": code, "start_date": start_date},
            timeout=8,
        ).json()
        if r.get("msg") != "success" or not r.get("data"):
            return pd.DataFrame()
        df = pd.DataFrame(r["data"])
        df["net"] = (df["buy"] - df["sell"]) / 1000.0
        piv = df.pivot_table(index="date", columns="name", values="net", aggfunc="sum").fillna(0)
        piv.index = pd.to_datetime(piv.index)
        out = pd.DataFrame(index=piv.index)
        out["foreign_net"] = piv.get("Foreign_Investor", 0.0)
        out["trust_net"] = piv.get("Investment_Trust", 0.0)
        return out
    except Exception:
        return pd.DataFrame()

def build_features(price_df, market_df, chip_df, days, min_ret, sl_tp, sl, tp):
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
    if not market_df.empty:
        d = d.join(market_df[["Close"]].rename(columns={"Close": "twii"}), how="left")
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
    d["target"] = (d["future_ret"] > min_ret).astype(int)
    return d, fcols, has_chip

def get_model(name: str):
    if name == "XGBoost":
        return XGBClassifier(n_estimators=160, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.5, random_state=42, eval_metric="logloss")
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=220, max_depth=5, min_samples_leaf=5, random_state=42)
    return GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.04, random_state=42)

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
feat_df, features, has_chips = build_features(raw_p, raw_m, raw_c, horizon, target_min_ret, use_sl_tp, stop_loss, take_profit)
st.info(f"標的：**{ticker}** ｜ 特徵數：**{len(features)}** ｜ 籌碼：**{'已串接' if has_chips else '無資料'}** ｜ 風控：**{'停損 -'+str(round(stop_loss*100,1))+'% / 停利 +'+str(round(take_profit*100,1))+'%' if use_sl_tp else '到期平倉'}**")

labeled = feat_df.dropna(subset=features + ["future_ret"]).copy()
sp = int(len(labeled) * 0.8)
train_df, test_df = labeled.iloc[:sp], labeled.iloc[sp:].copy()
model = get_model(model_type)
model.fit(train_df[features], train_df["target"])

cost = (0.001425 * fee_discount * 2) + 0.003
test_df["prob_up"] = model.predict_proba(test_df[features])[:, 1]
test_df["signal"] = (test_df["prob_up"] >= threshold).astype(int)
test_df["net_ret"] = np.where(test_df["signal"] == 1, test_df["future_ret"] - cost, 0.0)

acc = accuracy_score(test_df["target"], test_df["signal"])
auc = roc_auc_score(test_df["target"], test_df["prob_up"]) if test_df["target"].nunique() > 1 else 0.5
trig = test_df[test_df["signal"] == 1]
lat = feat_df.dropna(subset=features).tail(1)
lat_date = lat.index.strftime("%Y-%m-%d")[0]
lat_close = float(lat["Close"].tolist()[0])
lat_prob = float(model.predict_proba(lat[features])[0, 1])

step_bt = test_df.iloc[::horizon].copy()
step_bt["strat_eq"] = initial_capital * (1 + step_bt["net_ret"]).cumprod()
step_bt["bh_eq"] = initial_capital * (1 + step_bt["future_ret"]).cumprod()
s_ret = float(step_bt["strat_eq"].tolist()[-1]) / initial_capital - 1
b_ret = float(step_bt["bh_eq"].tolist()[-1]) / initial_capital - 1

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(f"最新收盤（{lat_date}）", f"{lat_close:,.1f} 元")
k2.metric(f"未來 {horizon} 日達標機率", f"{lat_prob*100:.1f}%", "偏多關注" if lat_prob >= threshold else "觀望")
k3.metric("測試集 AUC / 準確率", f"{auc:.3f} / {acc*100:.1f}%")
k4.metric(f"扣稅費勝率（{len(trig)}次）", f"{(trig['net_ret']>0).mean()*100:.1f}%" if len(trig) else "0次", f"淨期望 {trig['net_ret'].mean()*100:+.2f}%" if len(trig) else "調低門檻")
k5.metric("測試期策略報酬", f"{s_ret*100:+.1f}%", f"買進持有 {b_ret*100:+.1f}%")

t1, t2, t3, t4, t5 = st.tabs(["1. 技術籌碼訊號圖", "2. 資金與回撤回測", "3. 自選股批次掃描", "4. 因子重要度", "5. 報表匯出與資料庫"])

with t1:
    pdf = test_df.tail(120)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.72, 0.28])
    fig.add_trace(go.Candlestick(x=pdf.index, open=pdf["Open"], high=pdf["High"], low=pdf["Low"], close=pdf["Close"], name="K線"), row=1, col=1)
    for col, nm, clr in [("ma5", "MA5", "#1f77b4"), ("ma20", "MA20", "#ff7f0e"), ("ma60", "MA60", "#2ca02c")]:
        fig.add_trace(go.Scatter(x=pdf.index, y=pdf[col], name=nm, line=dict(color=clr, width=1.2)), row=1, col=1)
    buys = pdf[pdf["signal"] == 1]
    fig.add_trace(go.Scatter(x=buys.index, y=buys["Low"] * 0.985, mode="markers", name="買進訊號", marker=dict(symbol="triangle-up", size=11, color="#00cc96")), row=1, col=1)
    fig.add_trace(go.Scatter(x=pdf.index, y=pdf["prob_up"], name="看漲機率", line=dict(color="#ab63fa", width=2)), row=2, col=1)
    fig.add_hline(y=threshold, line_dash="dash", line_color="red", row=2, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, height=620)
    st.plotly_chart(fig, use_container_width=True)

with t2:
    step_bt["dd"] = step_bt["strat_eq"] / step_bt["strat_eq"].cummax() - 1
    eq_fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32])
    eq_fig.add_trace(go.Scatter(x=step_bt.index, y=step_bt["strat_eq"], name="AI策略淨值", line=dict(color="#00cc96", width=2.5)), row=1, col=1)
    eq_fig.add_trace(go.Scatter(x=step_bt.index, y=step_bt["bh_eq"], name="買進持有淨值", line=dict(dash="dot")), row=1, col=1)
    eq_fig.add_trace(go.Scatter(x=step_bt.index, y=step_bt["dd"] * 100, name="策略回撤(%)", fill="tozeroy", line=dict(color="#ef553b")), row=2, col=1)
    eq_fig.update_layout(height=500, title="測試期間累計資金成長與最大回撤")
    st.plotly_chart(eq_fig, use_container_width=True)
    if len(trig) > 0:
        st.subheader("觸發訊號之出場原因統計")
        summary_df = trig.groupby("exit_reason").agg(
            次數=("net_ret", "count"),
            勝率=("net_ret", lambda s: (s > 0).mean()),
            平均淨報酬=("net_ret", "mean"),
        )
        st.dataframe(summary_df.style.format({"勝率": "{:.1%}", "平均淨報酬": "{:+.2%}"}), use_container_width=True)

with t3:
    st.markdown("點擊下方按鈕，系統將逐一抓取並訓練自選股清單，找出今日看漲機率最高的標的。")
    if st.button("開始掃描全部自選股", type="primary"):
        codes = [c.strip() for c in watchlist_raw.split(",") if c.strip()]
        rows = []
        prog = st.progress(0)
        for idx, code in enumerate(codes):
            sym = f"{code}.TW"
            df_s = load_ohlcv(sym, period)
            if df_s.empty:
                sym = f"{code}.TWO"
                df_s = load_ohlcv(sym, period)
            if not df_s.empty and len(df_s) >= 150:
                chips_s = load_chips(code, df_s.index.min().strftime("%Y-%m-%d"))
                fdf, fcols, _ = build_features(df_s, raw_m, chips_s, horizon, target_min_ret, use_sl_tp, stop_loss, take_profit)
                lbl = fdf.dropna(subset=fcols + ["future_ret"])
                s_idx = int(len(lbl) * 0.8)
                ms = get_model(model_type)
                ms.fit(lbl.iloc[:s_idx][fcols], lbl.iloc[:s_idx]["target"])
                lt = fdf.dropna(subset=fcols).tail(1)
                p_now = float(ms.predict_proba(lt[fcols])[0, 1])
                c_now = float(lt["Close"].tolist()[0])
                r_now = float(lt["ret_1d"].tolist()[0])
                rows.append({
                    "股票代號": sym,
                    "最新收盤": c_now,
                    "單日漲跌": r_now,
                    f"未來{horizon}日機率": p_now,
                    "訊號狀態": "達標看漲" if p_now >= threshold else "觀望",
                })
            prog.progress((idx + 1) / len(codes))
        if rows:
            res_df = pd.DataFrame(rows).sort_values(f"未來{horizon}日機率", ascending=False)
            st.dataframe(
                res_df.style.format({"最新收盤": "{:,.1f}", "單日漲跌": "{:+.2%}", f"未來{horizon}日機率": "{:.1%}"}),
                use_container_width=True,
            )

with t4:
    c_a, c_b = st.columns(2)
    with c_a:
        st.subheader("AI 模型特徵權重排行")
        imp_df = pd.DataFrame({"因子": features, "重要度": model.feature_importances_}).sort_values("重要度", ascending=False)
        st.bar_chart(imp_df.set_index("因子"))
    with c_b:
        st.subheader("最新交易日各項因子數值")
        lv = lat[features].T
        lv.columns = ["最新數值"]
        st.dataframe(lv.style.format("{:.4f}"), use_container_width=True, height=450)

with t5:
    st.subheader("測試期最近 25 筆預測與真實報酬明細")
    cols = ["Close", "rsi_14", "bias_20", "prob_up", "signal", "exit_reason", "future_ret", "net_ret"]
    st.dataframe(
        test_df[cols].tail(25).style.format({
            "Close": "{:.1f}", "rsi_14": "{:.1f}", "bias_20": "{:.2%}",
            "prob_up": "{:.1%}", "future_ret": "{:+.2%}", "net_ret": "{:+.2%}",
        }),
        use_container_width=True,
    )
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "下載完整 CSV 回測報表",
            test_df[cols].to_csv().encode("utf-8-sig"),
            f"{stock_id}_backtest.csv",
            "text/csv",
        )
    with d2:
        if st.button("寫入本機 SQLite 資料庫"):
            conn = sqlite3.connect("tw_quant_history.db")
            conn.execute("CREATE TABLE IF NOT EXISTS logs (time TEXT, stock TEXT, date TEXT, close REAL, prob REAL)")
            conn.execute("INSERT INTO logs VALUES (?, ?, ?, ?, ?)", (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ticker, lat_date, lat_close, lat_prob))
            conn.commit()
            conn.close()
            st.success("已成功寫入本機 tw_quant_history.db！")

