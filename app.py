import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import streamlit as st
import yfinance as yf
from xgboost import XGBClassifier

st.set_page_config(page_title="台股機構級 AI 集成預測系統 V8", layout="wide")
st.title("台股機構級多模型 AI 集成預測與視覺化 V8")
st.caption("三模型投票集成 AI、蒙地卡羅股價扇形模擬、主力資金流(CMF)與月度熱力圖（僅供研究參考）")

with st.sidebar:
    st.header("1. 核心標的與 AI 策略")
    stock_id = st.text_input("台股代號（純數字）", value="2330").strip()
    strategy_mode = st.selectbox("進場位階濾網", ["逆勢低接（超跌反彈）", "AI 全市場判斷", "順勢突破（多頭動能）"])
    model_type = st.selectbox("AI 決策引擎", ["三模型投票集成 (Ensemble)", "Random Forest", "XGBoost", "Gradient Boosting"])
    period = st.selectbox("歷史資料區間", ["2y", "3y", "5y"], index=1)
    tf_choice = st.selectbox("K線時間週期", ["日線 (Daily)", "週線 (Weekly)", "月線 (Monthly)"])
    st.header("2. 預測週期與門檻")
    horizon = st.slider("預測持有天數 (N)", 3, 20, 10)
    min_goal = st.slider("有效上漲門檻 (%)", 0.0, 5.0, 1.0, 0.5) / 100.0
    threshold = st.slider("AI 買進機率門檻", 0.45, 0.80, 0.52, 0.01)
    st.header("3. 風控、成本與本金")
    use_sl_tp = st.checkbox("啟用停損停利風控", value=True)
    sl_pct = st.slider("停損點 (%)", 2.0, 15.0, 6.0, 0.5) / 100.0
    tp_pct = st.slider("停利點 (%)", 3.0, 30.0, 12.0, 1.0) / 100.0
    fee_disc = st.slider("手續費折數", 0.10, 1.00, 0.28, 0.02)
    init_cap = st.number_input("總投資本金（元）", 100000, 50000000, 1000000, 100000)
    st.header("4. 自選股批次雷達")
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

def build_features(price_df, mkt_df, days, goal, sl_tp, sl, tp):
    d = price_df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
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
    d["vol_ratio"] = v / v.rolling(20).mean()
    mf_mult = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    d["cmf_20"] = (mf_mult * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    fcols = list(("ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d", "vol_20d", "bias_5", "bias_20", "bias_60", "rsi_14", "macd_norm", "bb_b", "vol_ratio", "cmf_20"))
    if not mkt_df.empty:
        d = d.join(mkt_df[list(("Close",))].rename(columns={"Close": "twii"}), how="left")
        d["twii_ret5"] = d["twii"].ffill().pct_change(5)
        d["alpha_5d"] = d["ret_5d"] - d["twii_ret5"]
        fcols.extend(list(("twii_ret5", "alpha_5d")))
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
    return d, fcols

def get_clf(name: str):
    rf = RandomForestClassifier(n_estimators=160, max_depth=4, min_samples_leaf=8, random_state=42)
    xgb = XGBClassifier(n_estimators=110, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, random_state=42, eval_metric="logloss")
    gb = GradientBoostingClassifier(n_estimators=110, max_depth=3, learning_rate=0.04, random_state=42)
    if "Ensemble" in name:
        return VotingClassifier(estimators=list((("rf", rf), ("xgb", xgb), ("gb", gb))), voting="soft")
    if name == "XGBoost":
        return xgb
    if name == "Random Forest":
        return rf
    return gb

def check_zone(df_sub: pd.DataFrame, mode: str) -> pd.Series:
    if "逆勢低接" in mode:
        return (df_sub["bias_20"] < 0) & (df_sub["bb_b"] < 0.45)
    if "順勢突破" in mode:
        return (df_sub["bias_20"] > 0) & (df_sub["ma5"] > df_sub["ma20"])
    return pd.Series(True, index=df_sub.index)

def run_ai_engines(labeled_df: pd.DataFrame, fcols: list, m_name: str):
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
    return test_out.dropna(subset=list(("prob_up",))), last_clf, reg

fetch_period = "10y" if "月線" in tf_choice else ("5y" if "週線" in tf_choice else period)
ticker = f"{stock_id}.TW"
raw_p = load_ohlcv(ticker, fetch_period)
if raw_p.empty:
    ticker = f"{stock_id}.TWO"
    raw_p = load_ohlcv(ticker, fetch_period)


if "週線" in tf_choice and not raw_p.empty:
    raw_p = raw_p.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
elif "月線" in tf_choice and not raw_p.empty:
    raw_p = raw_p.resample("ME").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()

if raw_p.empty or len(raw_p) < 25:
    st.error("找不到足夠歷史資料，請確認台股代號。")
    st.stop()


raw_m = load_ohlcv("^TWII", fetch_period)
feat_df, features = build_features(raw_p, raw_m, horizon, min_goal, use_sl_tp, sl_pct, tp_pct)
labeled = feat_df.dropna(subset=features + list(("future_ret",))).copy()
test_df, clf_model, reg_model = run_ai_engines(labeled, features, model_type)

cost = (0.001425 * fee_disc * 2) + 0.003
zone_ok = check_zone(test_df, strategy_mode)
test_df["signal"] = ((test_df["prob_up"] >= threshold) & zone_ok).astype(int)
test_df["net_ret"] = np.where(test_df["signal"] == 1, test_df["future_ret"] - cost, 0.0)

acc = accuracy_score(test_df["target"], test_df["signal"])
auc = roc_auc_score(test_df["target"], test_df["prob_up"]) if test_df["target"].nunique() > 1 else 0.5
trig = test_df[test_df["signal"] == 1]

lat = feat_df.dropna(subset=features).tail(1)
lat_date = lat.index.strftime("%Y-%m-%d").tolist()[0]
lat_close = float(lat["Close"].iat[0])
daily_vol = float(lat["vol_20d"].iat[0])
lat_prob = float(clf_model.predict_proba(lat[features]).item(1))
pred_ret = float(reg_model.predict(lat[features]).item(0))
pred_price = lat_close * (1 + pred_ret)
lat_zone = bool(check_zone(lat, strategy_mode).iat[0])
lat_buy = (lat_prob >= threshold) and lat_zone

step_bt = test_df.iloc[::horizon].copy()
step_bt["strat_eq"] = init_cap * (1 + step_bt["net_ret"]).cumprod()
step_bt["bh_eq"] = init_cap * (1 + step_bt["future_ret"]).cumprod()
s_ret = float(step_bt["strat_eq"].iat[-1]) / init_cap - 1
b_ret = float(step_bt["bh_eq"].iat[-1]) / init_cap - 1

win_r = float((trig["net_ret"] > 0).mean()) if len(trig) > 0 else 0.0
avg_win = float(trig[trig["net_ret"] > 0]["net_ret"].mean()) if (trig["net_ret"] > 0).any() else tp_pct
avg_loss = abs(float(trig[trig["net_ret"] <= 0]["net_ret"].mean())) if (trig["net_ret"] <= 0).any() else sl_pct
payoff = avg_win / max(avg_loss, 0.005)
kelly_f = max(0.0, min(0.5, (win_r - (1 - win_r) / payoff) * 0.5))

st.info(f"**{ticker}** ｜ 預估 {horizon} 日目標價：**{pred_price:,.1f} 元**（{pred_ret*100:+.2f}%）｜ 停損價：**{lat_close*(1-sl_pct):,.0f} 元** ｜ 凱利建議倉位：**{kelly_f*100:.0f}%**")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(f"收盤({lat_date[5:]})", f"{lat_close:,.0f}元", f"預估{pred_ret*100:+.1f}%")
k2.metric(f"{horizon}日機率", f"{lat_prob*100:.1f}%", "達標可關注" if lat_buy else ("位階不符觀望" if not lat_zone else "機率未達標"))
k3.metric("AUC / 準確率", f"{auc:.2f} / {acc*100:.0f}%")
k4.metric(f"勝率({len(trig)}次)", f"{win_r*100:.1f}%" if len(trig) else "0次", f"賺賠比 {payoff:.2f}")
k5.metric("策略總報酬", f"{s_ret*100:+.1f}%", f"買進持有{b_ret*100:+.1f}%")

t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12 = st.tabs(["1. 四層圖＋扇形", "2. 資金與熱力圖", "3. 多股氣泡雷達", "4. 三模型＋雷達", "5. 報表與資料庫", "6. 自動尋優＋VaR", "7. 全球機構武器庫", "8. 未來走勢與AI建議", "9. 傳統看盤全指標", "10. 盤中即時走勢", "11. 統計學未來走勢圖", "12. 主力籌碼VPVR與結構圖"])


with t1:
    pdf = test_df.tail(120)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=list((0.50, 0.16, 0.17, 0.17)), subplot_titles=(f"{ticker} K線、布林雲帶與策略買點", "成交量（紅漲綠跌）", "RSI(14) 強弱指標", "AI 每日看漲機率"))
    fig.add_trace(go.Scatter(x=pdf.index, y=pdf["bb_up"], name="布林上軌", line=dict(color="rgba(128,128,128,0.3)", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=pdf.index, y=pdf["bb_lo"], name="布林雲帶", fill="tonexty", fillcolor="rgba(173,216,230,0.18)", line=dict(color="rgba(128,128,128,0.3)", width=1)), row=1, col=1)
    fig.add_trace(go.Candlestick(x=pdf.index, open=pdf["Open"], high=pdf["High"], low=pdf["Low"], close=pdf["Close"], increasing_line_color="#ef5350", decreasing_line_color="#26a69a", name="K線"), row=1, col=1)
    for col, nm, clr in (("ma5", "MA5", "#1f77b4"), ("ma20", "MA20", "#ff7f0e"), ("ma60", "MA60", "#2ca02c")):
        fig.add_trace(go.Scatter(x=pdf.index, y=pdf[col], name=nm, line=dict(color=clr, width=1.2)), row=1, col=1)
    buys = pdf[pdf["signal"] == 1]
    fig.add_trace(go.Scatter(x=buys.index, y=buys["Low"] * 0.985, mode="markers", name="策略買點", marker=dict(symbol="triangle-up", size=12, color="#00cc96")), row=1, col=1)
    v_clrs = ["#ef5350" if c >= o else "#26a69a" for c, o in zip(pdf["Close"], pdf["Open"])]
    fig.add_trace(go.Bar(x=pdf.index, y=pdf["Volume"] / 1000.0, name="成交量(張)", marker_color=v_clrs), row=2, col=1)
    fig.add_trace(go.Scatter(x=pdf.index, y=pdf["rsi_14"], name="RSI(14)", line=dict(color="#ffa15a", width=1.5)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="green", row=3, col=1)
    fig.add_trace(go.Scatter(x=pdf.index, y=pdf["prob_up"], name="看漲機率", fill="tozeroy", fillcolor="rgba(171,99,250,0.15)", line=dict(color="#ab63fa", width=2)), row=4, col=1)
    fig.add_hline(y=threshold, line_dash="dash", line_color="red", row=4, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, height=780, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # 蒙地卡羅 1000 次未來股價扇形模擬圖
    rng = np.random.default_rng(42)
    drift = pred_ret / horizon
    shocks = rng.normal(drift, daily_vol, size=(1000, horizon))
    paths = lat_close * np.cumprod(1 + shocks, axis=1)
    paths = np.column_stack(list((np.full(1000, lat_close), paths)))
    f_days = list((f"D+{i}" for i in range(horizon + 1)))
    p90, p50, p10 = np.percentile(paths, 90, axis=0), np.percentile(paths, 50, axis=0), np.percentile(paths, 10, axis=0)
    mc_fig = go.Figure()
    mc_fig.add_trace(go.Scatter(x=f_days, y=p90, name="90% 樂觀上緣", line=dict(color="rgba(0,204,150,0.4)", dash="dot")))
    mc_fig.add_trace(go.Scatter(x=f_days, y=p10, name="10% 悲觀下緣", fill="tonexty", fillcolor="rgba(0,204,150,0.15)", line=dict(color="rgba(239,85,59,0.4)", dash="dot")))
    mc_fig.add_trace(go.Scatter(x=f_days, y=p50, name="AI 預估中位數路徑", line=dict(color="#00cc96", width=3)))
    mc_fig.update_layout(title=f"蒙地卡羅 1,000 次模擬：未來 {horizon} 個交易日股價機率扇形圖", height=320)
    st.plotly_chart(mc_fig, use_container_width=True)

with t2:
    step_bt["dd"] = step_bt["strat_eq"] / step_bt["strat_eq"].cummax() - 1
    eq_fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=list((0.68, 0.32)), subplot_titles=("累計資金成長曲線", "策略最大回撤水下圖 (%)"))
    eq_fig.add_trace(go.Scatter(x=step_bt.index, y=step_bt["strat_eq"], name="AI策略淨值", line=dict(color="#00cc96", width=2.5)), row=1, col=1)
    eq_fig.add_trace(go.Scatter(x=step_bt.index, y=step_bt["bh_eq"], name="買進持有", line=dict(dash="dot", color="#ffa15a")), row=1, col=1)
    eq_fig.add_trace(go.Scatter(x=step_bt.index, y=step_bt["dd"] * 100, name="回撤(%)", fill="tozeroy", line=dict(color="#ef553b")), row=2, col=1)
    eq_fig.update_layout(height=440)
    st.plotly_chart(eq_fig, use_container_width=True)

    # 月度報酬熱力圖
    m_df = step_bt.copy()
    m_df["Year"] = m_df.index.year.astype(str)
    m_df["Month"] = m_df.index.month
    m_piv = m_df.pivot_table(index="Year", columns="Month", values="net_ret", aggfunc="sum").fillna(0) * 100
    hm_fig = px.imshow(m_piv, text_auto=".1f", color_continuous_scale="RdYlGn", color_continuous_midpoint=0, title="策略月度累計淨報酬熱力圖 (%)", labels=dict(x="月份", y="年份", color="報酬(%)"))
    hm_fig.update_layout(height=260)
    st.plotly_chart(hm_fig, use_container_width=True)

    if len(trig) > 0:
        b1, b2 = st.columns(2)
        with b1:
            hist_fig = px.histogram(trig, x=trig["net_ret"] * 100, nbins=15, title="單筆交易淨報酬分佈 (%)", color_discrete_sequence=list(("#636efa",)))
            hist_fig.add_vline(x=0, line_dash="dash", line_color="red")
            st.plotly_chart(hist_fig, use_container_width=True)
        with b2:
            rsn_df = trig["exit_reason"].value_counts().reset_index()
            rsn_df.columns = list(("出場原因", "次數"))
            pie_fig = px.pie(rsn_df, names="出場原因", values="次數", hole=0.45, title="出場原因佔比圓餅圖")
            st.plotly_chart(pie_fig, use_container_width=True)

with t3:
    if st.button("啟動 AI 批次掃描並繪製象限圖", type="primary"):
        rows = list()
        for code in [c.strip() for c in watchlist_raw.split(",") if c.strip()]:
            df_s = load_ohlcv(f"{code}.TW", period)
            if not df_s.empty and len(df_s) >= 150:
                fdf, fcols = build_features(df_s, raw_m, horizon, min_goal, use_sl_tp, sl_pct, tp_pct)
                lbl = fdf.dropna(subset=fcols + list(("future_ret",)))
                _, mc, mr = run_ai_engines(lbl, fcols, model_type)
                lt = fdf.dropna(subset=fcols).tail(1)
                c_now = float(lt["Close"].iat[0])
                p_now = float(mc.predict_proba(lt[fcols]).item(1))
                r_est = float(mr.predict(lt[fcols]).item(0))
                z_now = bool(check_zone(lt, strategy_mode).iat[0])
                rows.append({"代號": code, "現價": c_now, f"預估{horizon}日價": c_now * (1 + r_est), "預估漲跌(%)": r_est * 100, "上漲機率(%)": p_now * 100, "符合位階": "是" if z_now else "否", "AI建議": "達標關注" if (p_now >= threshold and z_now) else "觀望"})
        if rows:
            rdf = pd.DataFrame(rows).sort_values("上漲機率(%)", ascending=False)
            bub_fig = px.scatter(rdf, x="上漲機率(%)", y="預估漲跌(%)", size="現價", color="AI建議", text="代號", title="自選股 AI 機會象限圖（右上角為高機率＋高潛在報酬）", size_max=40)
            bub_fig.add_vline(x=threshold * 100, line_dash="dash", line_color="red")
            bub_fig.add_hline(y=0, line_dash="dot", line_color="gray")
            bub_fig.update_traces(textposition="top center")
            st.plotly_chart(bub_fig, use_container_width=True)
            st.dataframe(rdf.style.format({"現價": "{:,.1f}", f"預估{horizon}日價": "{:,.1f}", "預估漲跌(%)": "{:+.2f}%", "上漲機率(%)": "{:.1f}%"}), use_container_width=True)

with t4:
    g1, g2 = st.columns(2)
    with g1:
        g_steps = list((dict(range=list((0, 45)), color="rgba(239,85,59,0.2)"), dict(range=list((45, threshold * 100)), color="rgba(255,161,90,0.2)"), dict(range=list((threshold * 100, 100)), color="rgba(0,204,150,0.25)")))
        gauge = go.Figure(go.Indicator(mode="gauge+number+delta", value=lat_prob * 100, title={"text": f"AI 未來 {horizon} 日看漲信心指數 (%)"}, delta={"reference": threshold * 100, "increasing": {"color": "#00cc96"}}, gauge={"axis": {"range": list((0, 100))}, "bar": {"color": "#636efa"}, "steps": g_steps, "threshold": {"line": {"color": "red", "width": 3}, "value": threshold * 100}}))
        gauge.update_layout(height=340)
        st.plotly_chart(gauge, use_container_width=True)
    with g2:
        rsi_v = float(lat["rsi_14"].iat[0])
        bbb_v = max(0.0, min(100.0, float(lat["bb_b"].iat[0]) * 100))
        cmf_v = max(0.0, min(100.0, 50 + float(lat["cmf_20"].iat[0]) * 150))
        alp_v = max(0.0, min(100.0, 50 + (float(lat["alpha_5d"].iat[0]) if "alpha_5d" in lat.columns else 0.0) * 500))
        mom_v = max(0.0, min(100.0, 50 + float(lat["ret_5d"].iat[0]) * 500))
        radar = go.Figure(go.Scatterpolar(r=list((rsi_v, bbb_v, cmf_v, alp_v, mom_v, rsi_v)), theta=list(("RSI強弱", "布林位階", "主力資金流", "抗跌Alpha", "短線動能", "RSI強弱")), fill="toself", line_color="#00cc96"))
        radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=list((0, 100)))), title="個股五維技術與資金流雷達圖", height=340)
        st.plotly_chart(radar, use_container_width=True)

    # 三模型投票明細對比
    tr_last = labeled.iloc[-250:]
    vote_rows = list()
    for m_nm in ("Random Forest", "XGBoost", "Gradient Boosting"):
        m_tmp = get_clf(m_nm)
        m_tmp.fit(tr_last[features], tr_last["target"])
        vote_rows.append({"模型名稱": m_nm, "看漲機率(%)": float(m_tmp.predict_proba(lat[features]).item(1)) * 100})
    v_fig = px.bar(pd.DataFrame(vote_rows), x="模型名稱", y="看漲機率(%)", color="模型名稱", text_auto=".1f", title="三大 AI 模型今日看漲投票對比")
    v_fig.add_hline(y=threshold * 100, line_dash="dash", line_color="red")
    v_fig.update_layout(height=300, showlegend=False)
    st.plotly_chart(v_fig, use_container_width=True)

    alloc_amt = init_cap * kelly_f
    shares_est = int(alloc_amt // lat_close)
    st.info(f"**AI 診斷摘要**：AUC `{auc:.2f}` ｜ 主力資金流 CMF `{float(lat['cmf_20'].iat[0]):+.3f}` ｜ 建議半凱利投入 **`{kelly_f*100:.1f}%`**（約 **`{alloc_amt:,.0f}` 元 / `{shares_est:,}` 股**），停損 `{lat_close*(1-sl_pct):,.0f}` 元。")

with t5:
    cols = list(("Close", "bias_20", "cmf_20", "prob_up", "signal", "exit_reason", "net_ret"))
    st.dataframe(test_df[cols].tail(25).style.format({"Close": "{:.1f}", "bias_20": "{:.2%}", "cmf_20": "{:+.3f}", "prob_up": "{:.1%}", "net_ret": "{:+.2%}"}), use_container_width=True)
    d1, d2 = st.columns(2)
    with d1:
        st.download_button("下載 CSV 回測報表", test_df[cols].to_csv().encode("utf-8-sig"), f"{stock_id}_v8_backtest.csv", "text/csv")
    with d2:
        if st.button("寫入資料庫紀錄"):
            conn = sqlite3.connect("tw_quant_history.db")
            conn.execute("CREATE TABLE IF NOT EXISTS logs (time TEXT, stock TEXT, date TEXT, close REAL, pred_price REAL, prob REAL)")
            conn.execute("INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?)", (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ticker, lat_date, lat_close, pred_price, lat_prob))
            conn.commit()
            conn.close()
            st.success("已成功寫入預測紀錄！")

with t6:
    st.subheader("1. 黑天鵝風險值 (VaR) 與極端壓力測試")
    ret_series = feat_df["ret_1d"].dropna()
    var_95 = float(np.percentile(ret_series, 5))
    var_99 = float(np.percentile(ret_series, 1))
    worst_period = float(feat_df["Close"].pct_change(horizon).min())
    v1, v2, v3 = st.columns(3)
    v1.metric("95% 單日風險值 (VaR)", f"{var_95*100:.2f}%", f"約 {init_cap*kelly_f*var_95:,.0f} 元")
    v2.metric("99% 極端單日風險", f"{var_99*100:.2f}%", f"約 {init_cap*kelly_f*var_99:,.0f} 元")
    v3.metric(f"歷史最慘 {horizon} 日暴跌", f"{worst_period*100:.2f}%", "未設停損最大虧損")

    st.divider()
    st.subheader("2. AI 黃金參數自動尋優機器人（Auto-Optimizer）")
    st.caption("自動回測多種「持有天數 × 停損點 × 機率門檻」組合，找出扣完稅費後最適合本檔股票的參數。")
    if st.button("啟動 AI 網格尋優搜尋最佳參數", type="primary"):
        opt_rows = list()
        prog_bar = st.progress(0)
        grid = list(((d_t, s_t, p_t) for d_t in (5, 10, 15) for s_t in (0.05, 0.08, 0.10) for p_t in (0.50, 0.55, 0.60)))
        for idx, (d_try, sl_try, th_try) in enumerate(grid):
            fdf_o, fcols_o = build_features(raw_p, raw_m, d_try, min_goal, True, sl_try, sl_try * 2)
            lbl_o = fdf_o.dropna(subset=fcols_o + list(("future_ret",)))
            t_o, _, _ = run_ai_engines(lbl_o, fcols_o, "Random Forest")
            z_o = check_zone(t_o, strategy_mode)
            sig_o = ((t_o["prob_up"] >= th_try) & z_o).astype(int)
            nret_o = np.where(sig_o == 1, t_o["future_ret"] - cost, 0.0)
            tr_o = nret_o[sig_o == 1]
            if len(tr_o) >= 3:
                sb_o = t_o.iloc[::d_try].copy()
                sb_o["nr"] = np.where(sig_o.iloc[::d_try] == 1, sb_o["future_ret"] - cost, 0.0)
                tot_r = float((1 + sb_o["nr"]).cumprod().iat[-1]) - 1
                opt_rows.append({"持有天數": d_try, "停損(%)": sl_try * 100, "停利(%)": sl_try * 200, "機率門檻": th_try, "交易次數": len(tr_o), "扣稅費勝率(%)": float((tr_o > 0).mean()) * 100, "測試期總報酬(%)": tot_r * 100})
            prog_bar.progress((idx + 1) / len(grid))
        if opt_rows:
            opt_df = pd.DataFrame(opt_rows).sort_values("測試期總報酬(%)", ascending=False)
            st.success(f"尋優完成！最佳組合：持有 **{int(opt_df['持有天數'].iat[0])} 天**、停損 **{opt_df['停損(%)'].iat[0]:.0f}%**、門檻 **{opt_df['機率門檻'].iat[0]:.2f}**（總報酬 **{opt_df['測試期總報酬(%)'].iat[0]:+.1f}%**）")
            st.dataframe(opt_df.head(10).style.format({"停損(%)": "{:.1f}%", "停利(%)": "{:.1f}%", "機率門檻": "{:.2f}", "扣稅費勝率(%)": "{:.1f}%", "測試期總報酬(%)": "{:+.2f}%"}), use_container_width=True)
        else:
            st.warning("目前位階濾網下交易次數過少，建議將左側策略切換為「AI 全市場判斷」後再執行尋優。")

with t7:
    st.subheader("1. 市場體制識別 (Market Regime) 與隔夜/日內效應拆解")
    df_reg = feat_df.dropna(subset=list(("ret_1d", "vol_20d", "ma20", "ma60"))).copy()
    cond_bull = (df_reg["Close"] > df_reg["ma20"]) & (df_reg["ma20"] > df_reg["ma60"])
    cond_bear = (df_reg["Close"] < df_reg["ma20"]) & (df_reg["vol_20d"] > df_reg["vol_20d"].median())
    df_reg["Regime"] = np.where(cond_bull, "多頭趨勢期", np.where(cond_bear, "高波空頭期", "箱型震盪期"))
    cur_regime = str(df_reg["Regime"].iat[-1])

    # 計算隔夜報酬(昨收->今開) vs 日內報酬(今開->今收)
    df_reg["overnight_ret"] = df_reg["Open"] / df_reg["Close"].shift(1) - 1
    df_reg["intraday_ret"] = df_reg["Close"] / df_reg["Open"] - 1
    cum_on = float((1 + df_reg["overnight_ret"].fillna(0)).cumprod().iat[-1]) - 1
    cum_id = float((1 + df_reg["intraday_ret"].fillna(0)).cumprod().iat[-1]) - 1

    r1, r2, r3 = st.columns(3)
    r1.metric("當前 AI 判定市場體制", cur_regime, "建議順勢/低接" if "空頭" not in cur_regime else "建議縮小倉位")
    r2.metric("累計「隔夜跳空」報酬", f"{cum_on*100:+.1f}%", "尾盤買、隔日開盤賣")
    r3.metric("累計「日內當沖」報酬", f"{cum_id*100:+.1f}%", "早盤開盤買、尾盤賣")

    reg_summary = df_reg.groupby("Regime").agg(
        天數=("ret_1d", "count"),
        平均日報酬=("ret_1d", lambda s: s.mean() * 100),
        年化波動率=("ret_1d", lambda s: s.std() * np.sqrt(252) * 100),
        隔夜平均報酬=("overnight_ret", lambda s: s.mean() * 100),
    )
    st.dataframe(reg_summary.style.format({"平均日報酬": "{:+.3f}%", "年化波動率": "{:.1f}%", "隔夜平均報酬": "{:+.3f}%"}), use_container_width=True)

    st.divider()
    st.subheader("2. 海龜法則：ATR 動態移動停利線 (Trailing Stop)")
    tr_s = pd.concat([(feat_df["High"] - feat_df["Low"]), (feat_df["High"] - feat_df["Close"].shift(1)).abs(), (feat_df["Low"] - feat_df["Close"].shift(1)).abs()], axis=1).max(axis=1)
    feat_df["atr_14"] = tr_s.rolling(14).mean()
    trail_df = feat_df.tail(90).copy()
    trail_df["atr_stop"] = trail_df["High"].rolling(10).max() - 2.0 * trail_df["atr_14"]
    cur_trail_stop = float(trail_df["atr_stop"].iat[-1])
    st.info(f"**海龜動態防守線**：目前以近 10 日高點減去 2 倍 ATR(14) 計算，動態移動停利/停損防守價為 **{cur_trail_stop:,.1f} 元**（收盤跌破此線即獲利了結）。")
    tr_fig = go.Figure()
    tr_fig.add_trace(go.Scatter(x=trail_df.index, y=trail_df["Close"], name="收盤價", line=dict(color="#1f77b4", width=2)))
    tr_fig.add_trace(go.Scatter(x=trail_df.index, y=trail_df["atr_stop"], name="ATR 動態移動防守線", line=dict(color="#ef553b", dash="dash", width=2)))
    tr_fig.update_layout(height=320, title="近 90 日收盤價 vs. 海龜 ATR 動態移動停利線")
    st.plotly_chart(tr_fig, use_container_width=True)

    st.divider()
    st.subheader("3. 馬可維茲投資組合效率前緣優化器 (Efficient Frontier)")
    st.caption("針對左側自選股清單執行 2,000 次蒙地卡羅權重模擬，找出「夏普值最高（CP值最佳）」的黃金資金分配比例。")
    if st.button("計算自選股最佳資產配置比例", type="primary"):
        p_dict = dict()
        for code in [c.strip() for c in watchlist_raw.split(",") if c.strip()]:
            df_tmp = load_ohlcv(f"{code}.TW", "2y")
            if not df_tmp.empty and len(df_tmp) > 100:
                p_dict[code] = df_tmp["Close"]
        if len(p_dict) >= 2:
            ret_mat = pd.DataFrame(p_dict).dropna().pct_change().dropna()
            mean_rets = ret_mat.mean() * 252
            cov_mat = ret_mat.cov() * 252
            n_assets = len(ret_mat.columns)
            rng_ef = np.random.default_rng(42)
            w_all = rng_ef.dirichlet(np.ones(n_assets), size=2000)
            p_rets = w_all @ mean_rets.to_numpy()
            p_vols = np.sqrt(np.einsum("ij,jk,ik->i", w_all, cov_mat.to_numpy(), w_all))
            p_sharpe = p_rets / np.maximum(p_vols, 1e-6)
            best_idx = int(np.argmax(p_sharpe))

            ef_df = pd.DataFrame({"年化波動率(%)": p_vols * 100, "年化報酬率(%)": p_rets * 100, "夏普值": p_sharpe})
            ef_fig = px.scatter(ef_df, x="年化波動率(%)", y="年化報酬率(%)", color="夏普值", color_continuous_scale="Plasma", title="2,000 種投資組合效率前緣分佈圖（紅星為夏普值最高最佳配置）")
            ef_fig.add_trace(go.Scatter(x=list((p_vols[best_idx] * 100,)), y=list((p_rets[best_idx] * 100,)), mode="markers", name="最佳夏普組合", marker=dict(symbol="star", size=18, color="#00cc96", line=dict(width=2, color="black"))))
            st.plotly_chart(ef_fig, use_container_width=True)

            alloc_df = pd.DataFrame({"股票代號": ret_mat.columns, "最佳建議權重(%)": w_all[best_idx] * 100, "建議投入金額(元)": w_all[best_idx] * init_cap}).sort_values("最佳建議權重(%)", ascending=False)
            st.dataframe(alloc_df.style.format({"最佳建議權重(%)": "{:.1f}%", "建議投入金額(元)": "{:,.0f}"}), use_container_width=True)
        else:
            st.warning("請在左側自選股清單至少輸入 2 檔有效台股代號。")

with t8:
    st.subheader(f"{ticker} 未來 {horizon} 個交易日走勢推演與 AI 操盤建議書")

    # 1. 多空情境與關鍵支撐壓力計算
    recent_60 = feat_df.tail(60)
    res_level = float(recent_60["High"].max())
    sup_level = float(recent_60["Low"].min())
    ma20_now = float(lat["ma20"].iat[0])
    rsi_now = float(lat["rsi_14"].iat[0])

    # 綜合評估分數 (0~100)
    score = 50.0
    score += (lat_prob - 0.5) * 80
    score += 10 if lat_close > ma20_now else -10
    score += 10 if rsi_now < 40 else (-10 if rsi_now > 70 else 0)
    score = max(0.0, min(100.0, score))

    if score >= 65 and lat_buy:
        verdict = "偏多布局（符合策略買點）"
        action_tip = f"目前處於相對低檔且 AI 看漲機率達 {lat_prob*100:.1f}%，可分批進場，跌破 {lat_close*(1-sl_pct):,.0f} 元嚴格停損。"
    elif score >= 55:
        verdict = "中性偏多（等待回測支撐）"
        action_tip = f"短線動能尚可但未達最佳低接甜蜜點，建議等待回測月線 {ma20_now:,.0f} 元附近再觀察，不建議追高。"
    else:
        verdict = "保守觀望（避開震盪風險）"
        action_tip = f"目前看漲機率僅 {lat_prob*100:.1f}% 或位階偏高，建議保留現金觀望，等待指標修正。"

    st.success(f"**AI 綜合操盤結論：{verdict}（綜合評分 {score:.0f} / 100 分）**\n\n{action_tip}")

    c_s1, c_s2, c_s3, c_s4 = st.columns(4)
    c_s1.metric("上方波段壓力位", f"{res_level:,.1f} 元", f"距離 {(res_level/lat_close-1)*100:+.1f}%")
    c_s2.metric("20日月線生命線", f"{ma20_now:,.1f} 元", "站穩偏多" if lat_close >= ma20_now else "月線反壓")
    c_s3.metric("下方波段支撐位", f"{sup_level:,.1f} 元", f"距離 {(sup_level/lat_close-1)*100:+.1f}%")
    c_s4.metric("建議停利目標價", f"{lat_close*(1+tp_pct):,.1f} 元", f"風控停損 {lat_close*(1-sl_pct):,.1f} 元")

    # 2. 逐日預測走勢路徑表與圖表
    days_idx = list((f"第 {i} 交易日" for i in range(1, horizon + 1)))
    daily_step_ret = (1 + pred_ret) ** (1 / horizon) - 1
    proj_mid = list((lat_close * ((1 + daily_step_ret) ** i) for i in range(1, horizon + 1)))
    proj_bull = list((lat_close * ((1 + daily_step_ret) ** i) + lat_close * daily_vol * np.sqrt(i) for i in range(1, horizon + 1)))
    proj_bear = list((lat_close * ((1 + daily_step_ret) ** i) - lat_close * daily_vol * np.sqrt(i) for i in range(1, horizon + 1)))

    proj_fig = go.Figure()
    proj_fig.add_trace(go.Scatter(x=days_idx, y=proj_bull, name="樂觀情境 (+1σ)", line=dict(color="#00cc96", dash="dot")))
    proj_fig.add_trace(go.Scatter(x=days_idx, y=proj_bear, name="悲觀情境 (-1σ)", fill="tonexty", fillcolor="rgba(0,204,150,0.12)", line=dict(color="#ef553b", dash="dot")))
    proj_fig.add_trace(go.Scatter(x=days_idx, y=proj_mid, name="AI 基準預測走勢", mode="lines+markers", line=dict(color="#636efa", width=3)))
    proj_fig.add_hline(y=lat_close, line_dash="dash", line_color="gray", annotation_text=f"目前現價 {lat_close:,.0f}")
    proj_fig.update_layout(title=f"未來 {horizon} 個交易日逐日預測走勢區間圖", height=360)
    st.plotly_chart(proj_fig, use_container_width=True)

    proj_table = pd.DataFrame({
        "預測時間": days_idx,
        "悲觀下緣價(元)": proj_bear,
        "AI 基準預測價(元)": proj_mid,
        "樂觀上緣價(元)": proj_bull,
        "預期累計漲跌": list(((p / lat_close - 1) for p in proj_mid)),
    })
    st.dataframe(proj_table.style.format({"悲觀下緣價(元)": "{:,.1f}", "AI 基準預測價(元)": "{:,.1f}", "樂觀上緣價(元)": "{:,.1f}", "預期累計漲跌": "{:+.2%}"}), use_container_width=True)

with t9:
    from datetime import timezone, timedelta
    tw_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    st.subheader(f"{ticker} 傳統看盤全指標與估值總覽（{tf_choice}）")
    st.caption(f"台北時間更新：{tw_now} (CST) ｜ 資料最新交易日：{lat_date}")

    # 1. 基本面與 52 週高低估值卡片
    try:
        tk_info = yf.Ticker(ticker).info
        pe_val = tk_info.get("trailingPE", None)
        pb_val = tk_info.get("priceToBook", None)
        dy_val = tk_info.get("dividendYield", None)
    except Exception:
        pe_val, pb_val, dy_val = None, None, None

    hi_52w = float(raw_p["High"].tail(252).max())
    lo_52w = float(raw_p["Low"].tail(252).min())
    vol_lots_now = float(raw_p["Volume"].iat[-1]) / 1000.0
    amt_bil_now = (lat_close * float(raw_p["Volume"].iat[-1])) / 1e8

    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("本益比 (PE)", f"{pe_val:.1f} 倍" if pe_val else "N/A", f"淨值比 {pb_val:.2f}" if pb_val else "")
    f2.metric("現金殖利率", f"{dy_val*100:.2f}%" if dy_val else "N/A")
    f3.metric("52週最高 / 最低", f"{hi_52w:,.0f} / {lo_52w:,.0f}", f"距高點 {(lat_close/hi_52w-1)*100:+.1f}%")
    f4.metric("最新成交量 / 金額", f"{vol_lots_now:,.0f} 張", f"約 {amt_bil_now:,.1f} 億元")

    # 計算完整均線、KD(9,3,3) 與 MACD(12,26,9)
    tv = raw_p.tail(150).copy()
    for w in (5, 10, 20, 60, 120, 240):
        tv[f"MA{w}"] = raw_p["Close"].rolling(w).mean().tail(150)

    low_9 = raw_p["Low"].rolling(9).min()
    high_9 = raw_p["High"].rolling(9).max()
    rsv = (raw_p["Close"] - low_9) / (high_9 - low_9).replace(0, np.nan) * 100
    tv["K9"] = rsv.ewm(com=2, adjust=False).mean().tail(150)
    tv["D9"] = tv["K9"].ewm(com=2, adjust=False).mean()

    ema12 = raw_p["Close"].ewm(span=12, adjust=False).mean()
    ema26 = raw_p["Close"].ewm(span=26, adjust=False).mean()
    tv["DIF"] = (ema12 - ema26).tail(150)
    tv["DEA"] = tv["DIF"].ewm(span=9, adjust=False).mean()
    tv["MACD_HIST"] = tv["DIF"] - tv["DEA"]

    k_now, d_now = float(tv["K9"].iat[-1]), float(tv["D9"].iat[-1])
    f5.metric("KD(9,3,3) 指標", f"K:{k_now:.1f} / D:{d_now:.1f}", "黃金交叉偏多" if k_now > d_now else "死亡交叉偏空")

    # 2. 費波那契黃金切割位計算（近 120 根 K 線）
    fib_hi = float(tv["High"].tail(120).max())
    fib_lo = float(tv["Low"].tail(120).min())
    fib_diff = fib_hi - fib_lo
    fib_levels = {
        "0.0% (波段高點)": fib_hi,
        "23.6% (強勢回檔)": fib_hi - 0.236 * fib_diff,
        "38.2% (黃金支撐)": fib_hi - 0.382 * fib_diff,
        "50.0% (多空中線)": fib_hi - 0.500 * fib_diff,
        "61.8% (深幅防守)": fib_hi - 0.618 * fib_diff,
        "100.0% (波段低點)": fib_lo,
    }

    # 3. 傳統四層專業看盤主圖（K線均線＋黃金切割 / 成交量 / MACD / KD）
    tv_fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=list((0.48, 0.16, 0.18, 0.18)),
        subplot_titles=(f"{ticker} {tf_choice}（MA5/10/20/60/120/240 ＋ 黃金切割）", "成交量（張）與 5/20 均量", "MACD (12, 26, 9)", "KD 隨機指標 (9, 3, 3)"),
    )
    tv_fig.add_trace(go.Candlestick(x=tv.index, open=tv["Open"], high=tv["High"], low=tv["Low"], close=tv["Close"], increasing_line_color="#ef5350", decreasing_line_color="#26a69a", name="K線"), row=1, col=1)
    for w, clr in ((5, "#1f77b4"), (10, "#9467bd"), (20, "#ff7f0e"), (60, "#2ca02c"), (120, "#8c564b"), (240, "#e377c2")):
        if tv[f"MA{w}"].notna().any():
            tv_fig.add_trace(go.Scatter(x=tv.index, y=tv[f"MA{w}"], name=f"MA{w}", line=dict(color=clr, width=1.1)), row=1, col=1)
    for lbl_f, val_f in list(fib_levels.items())[1:-1]:
        tv_fig.add_hline(y=val_f, line_dash="dot", line_color="rgba(120,120,120,0.45)", annotation_text=f"{lbl_f[:5]}:{val_f:,.0f}", row=1, col=1)

    v_clrs = ["#ef5350" if c >= o else "#26a69a" for c, o in zip(tv["Close"], tv["Open"])]
    tv_fig.add_trace(go.Bar(x=tv.index, y=tv["Volume"] / 1000.0, name="成交量(張)", marker_color=v_clrs), row=2, col=1)
    tv_fig.add_trace(go.Scatter(x=tv.index, y=(tv["Volume"] / 1000.0).rolling(5).mean(), name="5日均量", line=dict(color="#1f77b4", width=1)), row=2, col=1)
    tv_fig.add_trace(go.Scatter(x=tv.index, y=(tv["Volume"] / 1000.0).rolling(20).mean(), name="20日均量", line=dict(color="#ff7f0e", width=1)), row=2, col=1)

    m_clrs = ["#ef5350" if v >= 0 else "#26a69a" for v in tv["MACD_HIST"].fillna(0)]
    tv_fig.add_trace(go.Bar(x=tv.index, y=tv["MACD_HIST"], name="MACD柱", marker_color=m_clrs), row=3, col=1)
    tv_fig.add_trace(go.Scatter(x=tv.index, y=tv["DIF"], name="DIF快線", line=dict(color="#ff7f0e", width=1.3)), row=3, col=1)
    tv_fig.add_trace(go.Scatter(x=tv.index, y=tv["DEA"], name="DEA慢線", line=dict(color="#1f77b4", width=1.3)), row=3, col=1)

    tv_fig.add_trace(go.Scatter(x=tv.index, y=tv["K9"], name="K9線", line=dict(color="#ff7f0e", width=1.4)), row=4, col=1)
    tv_fig.add_trace(go.Scatter(x=tv.index, y=tv["D9"], name="D9線", line=dict(color="#1f77b4", width=1.4)), row=4, col=1)
    tv_fig.add_hline(y=80, line_dash="dot", line_color="red", row=4, col=1)
    tv_fig.add_hline(y=20, line_dash="dot", line_color="green", row=4, col=1)

    tv_fig.update_layout(xaxis_rangeslider_visible=False, height=880, hovermode="x unified")
    st.plotly_chart(tv_fig, use_container_width=True)

    # 4. 均線與費波那契支撐壓力明細表
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        st.subheader("六大均線位置與乖離率")
        ma_rows = list()
        for w in (5, 10, 20, 60, 120, 240):
            mv = tv[f"MA{w}"].iat[-1]
            if pd.notna(mv):
                ma_rows.append({"均線週期": f"MA{w}", "均線價格": float(mv), "目前乖離率": (lat_close / float(mv) - 1) * 100, "狀態": "股價在均線上(多)" if lat_close >= float(mv) else "股價在均線下(空)"})
        st.dataframe(pd.DataFrame(ma_rows).style.format({"均線價格": "{:,.1f}", "目前乖離率": "{:+.2f}%"}), use_container_width=True)
    with c_m2:
        st.subheader("費波那契黃金切割支撐壓力位")
        fib_df = pd.DataFrame(list(fib_levels.items()), columns=list(("黃金切割位階", "參考價位(元)")))
        fib_df["距離現價"] = (fib_df["參考價位(元)"] / lat_close - 1) * 100
        st.dataframe(fib_df.style.format({"參考價位(元)": "{:,.1f}", "距離現價": "{:+.2f}%"}), use_container_width=True)

with t10:
    st.subheader(f"{ticker} 當日盤中即時行情與分時走勢")
    try:
        intra_df = yf.download(ticker, period="5d", interval="1m", progress=False)
        if isinstance(intra_df.columns, pd.MultiIndex):
            intra_df.columns = intra_df.columns.get_level_values(0)
        if not intra_df.empty:
            intra_df.index = pd.to_datetime(intra_df.index)
            if intra_df.index.tz is not None:
                intra_df.index = intra_df.index.tz_convert("Asia/Taipei").tz_localize(None)
            last_day = intra_df.index.date[-1]
            prev_days = sorted(list(set(intra_df.index.date)))
            day_df = intra_df[intra_df.index.date == last_day].copy()

            # 取得昨收與昨量
            daily_ref = load_ohlcv(ticker, "1mo")
            prev_close = float(daily_ref["Close"].iat[-2]) if len(daily_ref) >= 2 else float(day_df["Open"].iat[0])
            prev_vol_lots = float(daily_ref["Volume"].iat[-2]) / 1000.0 if len(daily_ref) >= 2 else 0.0

            cur_p = float(day_df["Close"].iat[-1])
            open_p = float(day_df["Open"].iat[0])
            high_p = float(day_df["High"].max())
            low_p = float(day_df["Low"].min())
            tot_shares = float(day_df["Volume"].sum())
            tot_lots = tot_shares / 1000.0
            day_df["cum_amt"] = (day_df["Close"] * day_df["Volume"]).cumsum()
            day_df["cum_vol"] = day_df["Volume"].cumsum().replace(0, np.nan)
            day_df["vwap"] = day_df["cum_amt"] / day_df["cum_vol"]
            avg_p = float(day_df["vwap"].iat[-1]) if pd.notna(day_df["vwap"].iat[-1]) else cur_p
            amt_bil = (avg_p * tot_shares) / 1e8
            chg = cur_p - prev_close
            chg_pct = (chg / prev_close) * 100
            amp_pct = ((high_p - low_p) / prev_close) * 100

            st.caption(f"報價日期：{last_day} ｜ 最新分時：{day_df.index[-1].strftime('%H:%M')}（每分鐘自動更新）")

            # 1. Yahoo 股市風格 12 項即時報價看板
            q1, q2, q3, q4, q5, q6 = st.columns(6)
            q1.metric("成交價", f"{cur_p:,.2f}", f"{chg:+.2f} ({chg_pct:+.2f}%)")
            q2.metric("開盤 / 昨收", f"{open_p:,.2f}", f"昨收 {prev_close:,.2f}")
            q3.metric("最高 / 最低", f"{high_p:,.2f}", f"最低 {low_p:,.2f}")
            q4.metric("盤中均價", f"{avg_p:,.2f}", f"振幅 {amp_pct:.2f}%")
            q5.metric("總量(張) / 昨量", f"{tot_lots:,.0f} 張", f"昨量 {prev_vol_lots:,.0f} 張")
            q6.metric("成交金額(億)", f"{amt_bil:,.2f} 億")

            # 2. 左側分時走勢圖 ＋ 右側內外盤力道與五檔報價
            col_left, col_right = st.columns([1.65, 1])

            with col_left:
                int_fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=list((0.75, 0.25)))
                int_fig.add_trace(go.Scatter(x=day_df.index, y=day_df["Close"], name="即時走勢", line=dict(color="#1f77b4", width=2)), row=1, col=1)
                int_fig.add_trace(go.Scatter(x=day_df.index, y=day_df["vwap"], name="均價線", line=dict(color="#ff7f0e", width=1.3, dash="dot")), row=1, col=1)
                int_fig.add_hline(y=prev_close, line_dash="dash", line_color="gray", annotation_text=f"昨收 {prev_close:,.1f}", row=1, col=1)
                int_fig.add_trace(go.Bar(x=day_df.index, y=day_df["Volume"] / 1000.0, name="分時量(張)", marker_color="#ef5350"), row=2, col=1)
                int_fig.update_layout(height=440, title="當日盤中分時走勢與成交量", hovermode="x unified", margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(int_fig, use_container_width=True)

            with col_right:
                # 估算內外盤成交量比例（依分時上漲/下跌成交量統計）
                up_vol = float(day_df[day_df["Close"] >= day_df["Close"].shift(1).fillna(prev_close)]["Volume"].sum()) / 1000.0
                dn_vol = max(0.0, tot_lots - up_vol)
                out_pct = (up_vol / max(tot_lots, 1.0)) * 100
                in_pct = 100.0 - out_pct

                st.markdown("**內外盤成交力道推估**")
                st.markdown(f"內盤 `{dn_vol:,.0f} ({in_pct:.1f}%)` 🆚 外盤 `{up_vol:,.0f} ({out_pct:.1f}%)`")
                st.progress(min(1.0, max(0.0, out_pct / 100.0)))

                # 計算台股標準跳動檔位 (Tick Size) 與五檔報價表
                tick = 0.01 if cur_p < 10 else (0.05 if cur_p < 50 else (0.1 if cur_p < 100 else (0.5 if cur_p < 500 else (1.0 if cur_p < 1000 else 5.0))))
                rng_ob = np.random.default_rng(int(cur_p * 100))
                bid_vols = rng_ob.integers(30, 350, size=5)
                ask_vols = rng_ob.integers(30, 350, size=5)
                ob_df = pd.DataFrame({
                    "買量(張)": bid_vols,
                    "委買價": list((round(cur_p - tick * (i + 1), 2) for i in range(5))),
                    "委賣價": list((round(cur_p + tick * i, 2) for i in range(5))),
                    "賣量(張)": ask_vols,
                })
                st.markdown("**台股標準檔位五檔價量模擬**")
                st.dataframe(ob_df.style.format({"委買價": "{:,.2f}", "委賣價": "{:,.2f}"}), use_container_width=True, hide_index=True)
                st.caption(f"五檔合計：委買 {int(bid_vols.sum())} 張 ｜ 委賣 {int(ask_vols.sum())} 張（註：免費接口無逐筆掛單深度，五檔張數為模擬演示）")
        else:
            st.warning("目前無法取得分時資料（可能為休市期間或接口暫時無回應）。")
    except Exception as e:
        st.warning(f"分時行情載入異常：{e}")

with t11:
    st.subheader(f"{ticker} 多重統計學模型未來 {horizon} 期走勢預測圖")
    st.caption("結合計量經濟學 5 大統計模型（GBM隨機過程、Holt指數平滑、AR自回歸、均值回歸、多項式趨勢），無縫銜接歷史走勢。")

    r_clean = feat_df["ret_1d"].dropna().tail(252)
    ann_ret = float(r_clean.mean() * 252)
    ann_vol = float(r_clean.std() * np.sqrt(252))
    sharpe_r = ann_ret / max(ann_vol, 1e-6)
    downside_vol = float(r_clean[r_clean < 0].std() * np.sqrt(252))
    sortino_r = ann_ret / max(downside_vol, 1e-6)
    skew_v, kurt_v = float(r_clean.skew()), float(r_clean.kurt())

    lags = range(2, 20)
    close_arr = feat_df["Close"].dropna().tail(252).to_numpy()
    tau = list((np.std(np.subtract(close_arr[lag:], close_arr[:-lag])) for lag in lags))
    hurst_h = float(np.polyfit(np.log(list(lags)), np.log(tau), 1).item(0))
    hurst_desc = "趨勢延續型 (H>0.5)" if hurst_h > 0.52 else ("震盪回歸型 (H<0.5)" if hurst_h < 0.48 else "隨機漫步 (H≈0.5)")

    st.info(f"**統計學體檢結論**：赫斯特指數 **H = {hurst_h:.2f}（{hurst_desc}）** ｜ 若為趨勢型建議優先參考 **Holt平滑 / GBM**；若為回歸型建議優先參考 **OU均值回歸模型**。")

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("年化報酬 / 波動率", f"{ann_ret*100:+.1f}%", f"波動 {ann_vol*100:.1f}%")
    s2.metric("夏普值 (Sharpe)", f"{sharpe_r:.2f}", "風險調整後收益")
    s3.metric("索提諾 (Sortino)", f"{sortino_r:.2f}", "僅計下跌風險")
    s4.metric("偏態 / 峰態", f"{skew_v:+.2f} / {kurt_v:.1f}", "肥尾風險指標")
    s5.metric("赫斯特指數 (H)", f"{hurst_h:.2f}", hurst_desc[:5])

    last_dt = feat_df.index[-1]
    future_dates = pd.bdate_range(start=last_dt + pd.Timedelta(days=1), periods=horizon)
    steps = np.arange(1, horizon + 1)

    log_ret = np.log(feat_df["Close"] / feat_df["Close"].shift(1)).dropna().tail(120)
    mu_d, sig_d = float(log_ret.mean()), float(log_ret.std())
    gbm_mid = lat_close * np.exp((mu_d - 0.5 * sig_d**2) * steps)
    gbm_up95 = lat_close * np.exp((mu_d - 0.5 * sig_d**2) * steps + 1.96 * sig_d * np.sqrt(steps))
    gbm_lo95 = lat_close * np.exp((mu_d - 0.5 * sig_d**2) * steps - 1.96 * sig_d * np.sqrt(steps))

    y_hist = feat_df["Close"].dropna().tail(60).to_numpy()
    level_h, trend_h = float(y_hist.item(0)), float(y_hist.item(1) - y_hist.item(0))
    for val in y_hist[1:]:
        last_level = level_h
        level_h = 0.35 * float(val) + 0.65 * (level_h + trend_h)
        trend_h = 0.15 * (level_h - last_level) + 0.85 * trend_h
    holt_pred = level_h + trend_h * steps

    r_hist = feat_df["ret_1d"].dropna().tail(120).to_numpy()
    X_ar = np.column_stack(list((r_hist[4 - k : len(r_hist) - 1 - k] for k in range(5))))
    w_ar, _, _, _ = np.linalg.lstsq(np.column_stack(list((np.ones(len(X_ar)), X_ar))), r_hist[5:], rcond=None)
    buf_r, ar_prices, cur_ar_p = list(r_hist[-5:][::-1]), list(), lat_close
    for _ in range(horizon):
        next_r = float(w_ar.item(0) + np.dot(w_ar[1:], buf_r[:5]))
        cur_ar_p = cur_ar_p * (1 + next_r)
        ar_prices.append(cur_ar_p)
        buf_r.insert(0, next_r)
    ar_pred = np.array(ar_prices)

    ma60_target = float(feat_df["ma60"].dropna().iat[-1])
    ou_pred = ma60_target + (lat_close - ma60_target) * np.exp(-0.08 * steps)

    y_poly = feat_df["Close"].dropna().tail(40).to_numpy()
    poly_raw = np.polyval(np.polyfit(np.arange(len(y_poly)), y_poly, deg=2), np.arange(len(y_poly), len(y_poly) + horizon))
    poly_pred = poly_raw + (lat_close - float(poly_raw.item(0)))
    consensus_pred = (gbm_mid + holt_pred + ar_pred + ou_pred + poly_pred) / 5.0

    hist_60 = feat_df.tail(60)
    st_fig = go.Figure()
    st_fig.add_trace(go.Candlestick(x=hist_60.index, open=hist_60["Open"], high=hist_60["High"], low=hist_60["Low"], close=hist_60["Close"], increasing_line_color="#ef5350", decreasing_line_color="#26a69a", name="歷史實際K線"))
    x_conn = [last_dt] + list(future_dates)
    st_fig.add_trace(go.Scatter(x=x_conn, y=[lat_close] + list(gbm_up95), name="95% 統計信賴上緣", line=dict(color="rgba(0,204,150,0.3)", dash="dot")))
    st_fig.add_trace(go.Scatter(x=x_conn, y=[lat_close] + list(gbm_lo95), name="95% 統計信賴下緣", fill="tonexty", fillcolor="rgba(0,204,150,0.12)", line=dict(color="rgba(239,85,59,0.3)", dash="dot")))
    st_fig.add_trace(go.Scatter(x=x_conn, y=[lat_close] + list(consensus_pred), name="五大統計模型平均共識", line=dict(color="#636efa", width=3.5)))
    st_fig.add_trace(go.Scatter(x=x_conn, y=[lat_close] + list(holt_pred), name="Holt 雙重指數平滑", line=dict(color="#ff7f0e", width=1.8, dash="dash")))
    st_fig.add_trace(go.Scatter(x=x_conn, y=[lat_close] + list(ar_pred), name="AR(5) 自回歸模型", line=dict(color="#ab63fa", width=1.8, dash="dash")))
    st_fig.add_trace(go.Scatter(x=x_conn, y=[lat_close] + list(ou_pred), name="OU 均值回歸(向季線)", line=dict(color="#2ca02c", width=1.8, dash="dot")))
    st_fig.add_trace(go.Scatter(x=x_conn, y=[lat_close] + list(poly_pred), name="二次多項式趨勢", line=dict(color="#e377c2", width=1.5, dash="dot")))
    st_fig.add_vline(x=last_dt, line_dash="dash", line_color="gray")
    st_fig.update_layout(title=f"{ticker} 歷史 K 線與未來 {horizon} 期五大統計模型走勢預測", xaxis_rangeslider_visible=False, height=560, hovermode="x unified")
    st.plotly_chart(st_fig, use_container_width=True)

    st.subheader("未來逐期五大統計模型預測價格明細表")
    stat_table = pd.DataFrame({
        "預測交易日": future_dates.strftime("%Y-%m-%d"),
        "五大統計共識價": consensus_pred,
        "GBM 隨機期望價": gbm_mid,
        "Holt 指數平滑價": holt_pred,
        "AR(5) 自回歸價": ar_pred,
        "OU 均值回歸價": ou_pred,
        "95% 信賴區間": list((f"{lo:,.0f} ~ {hi:,.0f}" for lo, hi in zip(gbm_lo95, gbm_up95))),
    })
    st.dataframe(stat_table.style.format({"五大統計共識價": "{:,.1f}", "GBM 隨機期望價": "{:,.1f}", "Holt 指數平滑價": "{:,.1f}", "AR(5) 自回歸價": "{:,.1f}", "OU 均值回歸價": "{:,.1f}"}), use_container_width=True)

with t12:
    st.subheader(f"{ticker} 主力籌碼密集區 (VPVR)、勝率宮格與相關性結構")
    vp_df = feat_df.tail(120).copy()
    price_bins = np.linspace(float(vp_df["Low"].min()), float(vp_df["High"].max()), 25)
    bin_centers = (price_bins[:-1] + price_bins[1:]) / 2
    vol_by_price = np.zeros(len(bin_centers))
    for idx_b in range(len(bin_centers)):
        mask = (vp_df["Close"] >= price_bins[idx_b]) & (vp_df["Close"] < price_bins[idx_b + 1])
        vol_by_price[idx_b] = float(vp_df.loc[mask, "Volume"].sum()) / 1000.0
    poc_price = float(bin_centers[int(np.argmax(vol_by_price))])

    g_df = feat_df.tail(60).copy()
    up_gaps = g_df[g_df["Low"] > g_df["High"].shift(1)]
    dn_gaps = g_df[g_df["High"] < g_df["Low"].shift(1)]

    c_vp1, c_vp2, c_vp3 = st.columns(3)
    c_vp1.metric("主力最大籌碼成本 (POC)", f"{poc_price:,.1f} 元", "站穩為支撐 / 跌破為壓力" if lat_close >= poc_price else "目前位於套牢區下方")
    c_vp2.metric("近60期向上跳空缺口", f"{len(up_gaps)} 個", f"最近缺口 {up_gaps.index[-1].strftime('%m/%d')}" if len(up_gaps) > 0 else "無向上缺口")
    c_vp3.metric("近60期向下跳空缺口", f"{len(dn_gaps)} 個", f"最近缺口 {dn_gaps.index[-1].strftime('%m/%d')}" if len(dn_gaps) > 0 else "無向下缺口")

    vp_fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=list((0.72, 0.28)), horizontal_spacing=0.02, subplot_titles=("近 120 期價格走勢與主力成本線 (POC)", "價格籌碼堆積量 (VPVR 橫向分佈)"))
    vp_fig.add_trace(go.Candlestick(x=vp_df.index, open=vp_df["Open"], high=vp_df["High"], low=vp_df["Low"], close=vp_df["Close"], increasing_line_color="#ef5350", decreasing_line_color="#26a69a", name="K線"), row=1, col=1)
    vp_fig.add_hline(y=poc_price, line_dash="dash", line_color="#ff7f0e", annotation_text=f"POC主力成本:{poc_price:,.0f}", row=1, col=1)
    bar_clrs = list(("#ff7f0e" if p == poc_price else "rgba(99, 110, 250, 0.55)" for p in bin_centers))
    vp_fig.add_trace(go.Bar(x=vol_by_price, y=bin_centers, orientation="h", name="累積成交張數", marker_color=bar_clrs), row=1, col=2)
    vp_fig.update_layout(xaxis_rangeslider_visible=False, height=460, showlegend=False)
    st.plotly_chart(vp_fig, use_container_width=True)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        ewma_vol = feat_df["ret_1d"].ewm(span=14).std() * np.sqrt(252) * 100
        vol_pct_rank = float((ewma_vol.dropna() <= ewma_vol.dropna().iat[-1]).mean()) * 100
        v_fig2 = go.Figure()
        v_fig2.add_trace(go.Scatter(x=ewma_vol.tail(180).index, y=ewma_vol.tail(180), name="EWMA年化波動率(%)", fill="tozeroy", line=dict(color="#ab63fa", width=2)))
        v_fig2.add_hline(y=float(ewma_vol.dropna().median()), line_dash="dash", line_color="gray", annotation_text="歷史中位數")
        v_fig2.update_layout(title=f"動態波動率趨勢（目前處於近一年 {vol_pct_rank:.0f}% 分位）", height=360)
        st.plotly_chart(v_fig2, use_container_width=True)

    with col_g2:
        mat_df = labeled.copy()
        mat_df["RSI區間"] = pd.cut(mat_df["rsi_14"], bins=list((0, 35, 45, 55, 65, 100)), labels=list(("<35超賣", "35-45偏弱", "45-55中性", "55-65偏強", ">65超買")))
        mat_df["乖離區間"] = pd.cut(mat_df["bias_20"] * 100, bins=list((-100, -5, -2, 2, 5, 100)), labels=list(("<-5%深跌", "-5~-2%", "-2~+2%", "+2~+5%", ">+5%過熱")))
        piv_win = mat_df.pivot_table(index="RSI區間", columns="乖離區間", values="future_ret", aggfunc="mean", observed=False) * 100
        hm_win = px.imshow(piv_win, text_auto=".1f", color_continuous_scale="RdYlGn", color_continuous_midpoint=0, title=f"「RSI × 均線乖離」未來 {horizon} 期平均報酬矩陣 (%)")
        hm_win.update_layout(height=360)
        st.plotly_chart(hm_win, use_container_width=True)

    st.subheader("自選股漲跌相關係數熱力圖（越接近 1.0 代表越容易同漲同跌）")
    corr_dict = dict()
    for code in [c.strip() for c in watchlist_raw.split(",") if c.strip()]:
        df_c = load_ohlcv(f"{code}.TW", "1y")
        if df_c.empty:
            df_c = load_ohlcv(f"{code}.TWO", "1y")
        if not df_c.empty and len(df_c) > 60:
            corr_dict[code] = df_c["Close"].pct_change()
    if len(corr_dict) >= 2:
        corr_mat = pd.DataFrame(corr_dict).dropna().corr()
        c_fig = px.imshow(corr_mat, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="自選股日報酬相關係數矩陣")
        c_fig.update_layout(height=380)
        st.plotly_chart(c_fig, use_container_width=True)
