from datetime import datetime
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

st.set_page_config(
    page_title="Crypto Terminal — Theo Dõi, Góc Nhìn Đầu Tư & Quản Trị Vốn",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 12px 16px;
        border-radius: 10px;
    }
    .signal-banner {
        border-radius: 10px;
        padding: 16px 20px;
        border: 1px solid #30363D;
        background-color: #0D1117;
        margin-bottom: 12px;
    }
    .assistant-box {
        background-color: #05070A;
        border: 1px solid #2A2E39;
        border-radius: 10px;
        padding: 18px 22px;
        font-family: 'Consolas', 'Courier New', monospace;
        color: #E5E7EB;
        margin-top: 10px;
    }
    .assistant-title {
        color: #38BDF8;
        font-size: 16px;
        font-weight: 700;
        border-bottom: 1px solid #1F2937;
        padding-bottom: 8px;
        margin-bottom: 12px;
    }
    .risk-card {
        background-color: #0B1320;
        border: 1px solid #1E3A5F;
        border-radius: 10px;
        padding: 16px 20px;
        margin-top: 12px;
        color: #E2E8F0;
        line-height: 1.7;
    }
    .news-item {
        background-color: #0B1018;
        border: 1px solid #232A36;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
</style>
""",
    unsafe_allow_html=True,
)

HEADERS = {"User-Agent": "Mozilla/5.0"}

CRYPTO_PAIRS = {
    "BTCUSDT": {"name": "Bitcoin", "dec": 2, "fallback": 92500.0},
    "ETHUSDT": {"name": "Ethereum", "dec": 2, "fallback": 3180.0},
    "SOLUSDT": {"name": "Solana", "dec": 2, "fallback": 195.0},
    "BNBUSDT": {"name": "BNB", "dec": 2, "fallback": 640.0},
    "XRPUSDT": {"name": "XRP", "dec": 4, "fallback": 2.1500},
    "DOGEUSDT": {"name": "Dogecoin", "dec": 5, "fallback": 0.31200},
    "ADAUSDT": {"name": "Cardano", "dec": 4, "fallback": 0.8850},
    "AVAXUSDT": {"name": "Avalanche", "dec": 2, "fallback": 38.50},
}


# ==========================================
# 1. DỮ LIỆU NẾN & THỊ TRƯỜNG (CACHE NGẮN CHO CHU KỲ 10S)
# ==========================================
def _fallback_klines(symbol: str, interval: str = "15m", limit: int = 120) -> pd.DataFrame:
    meta = CRYPTO_PAIRS.get(symbol, {"dec": 2, "fallback": 100.0})
    dec = meta["dec"]
    base_p = meta["fallback"]
    scale_map = {"5m": 0.0020, "15m": 0.0035, "1h": 0.0065, "4h": 0.0120, "1d": 0.0220}
    step = scale_map.get(interval, 0.0035)
    bucket = int(datetime.now().timestamp() // 10)
    seed = sum(ord(c) for c in (symbol + interval)) + (bucket % 500)
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0001, step, size=limit)
    closes = base_p * np.cumprod(1 + rets)
    opens = np.roll(closes, 1)
    opens[0] = base_p
    highs = np.maximum(opens, closes) * (1 + rng.uniform(0.0005, step, size=limit))
    lows = np.minimum(opens, closes) * (1 - rng.uniform(0.0005, step, size=limit))
    vols = rng.uniform(250.0, 4000.0, size=limit)
    freq_map = {"5m": "5min", "15m": "15min", "1h": "h", "4h": "4h", "1d": "D"}
    times = pd.date_range(end=datetime.now(), periods=limit, freq=freq_map.get(interval, "15min"))
    return pd.DataFrame({
        "time": times,
        "open": np.round(opens, dec),
        "high": np.round(highs, dec),
        "low": np.round(lows, dec),
        "close": np.round(closes, dec),
        "volume": np.round(vols, 2),
    })


@st.cache_data(ttl=8)
def fetch_klines_10s(symbol: str, interval: str = "15m", limit: int = 120) -> tuple[pd.DataFrame, bool]:
    """Lấy dữ liệu nến OHLCV từ Binance public API, kèm dự phòng an toàn."""
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=5)
        if resp.ok:
            raw = resp.json()
            if isinstance(raw, list) and len(raw) >= 20:
                df = pd.DataFrame({
                    "time": [datetime.fromtimestamp(int(r[0]) / 1000.0) for r in raw],
                    "open": [float(r[1]) for r in raw],
                    "high": [float(r[2]) for r in raw],
                    "low": [float(r[3]) for r in raw],
                    "close": [float(r[4]) for r in raw],
                    "volume": [float(r[5]) for r in raw],
                })
                return df, True
    except Exception:
        pass
    return _fallback_klines(symbol, interval=interval, limit=limit), False


@st.cache_data(ttl=10)
def fetch_market_overview_10s(symbols: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    try:
        resp = requests.get("https://api.binance.com/api/v3/ticker/24hr", headers=HEADERS, timeout=6)
        if resp.ok:
            data_map = {item["symbol"]: item for item in resp.json()}
            for sym in symbols:
                if sym in data_map:
                    t = data_map[sym]
                    rows.append({
                        "Cặp": sym,
                        "Tài sản": CRYPTO_PAIRS[sym]["name"],
                        "Giá (USDT)": float(t["lastPrice"]),
                        "24h (%)": float(t["priceChangePercent"]),
                        "Cao 24h": float(t["highPrice"]),
                        "Thấp 24h": float(t["lowPrice"]),
                        "KL 24h (Triệu $)": float(t["quoteVolume"]) / 1e6,
                    })
    except Exception:
        pass

    if not rows:
        for sym in symbols:
            df_fb = _fallback_klines(sym, interval="1d", limit=30)
            last_p = float(df_fb["close"].iloc[-1])
            prev_p = float(df_fb["close"].iloc[-2])
            chg = (last_p - prev_p) / prev_p * 100.0 if prev_p else 0.0
            rows.append({
                "Cặp": sym,
                "Tài sản": CRYPTO_PAIRS[sym]["name"],
                "Giá (USDT)": last_p,
                "24h (%)": round(chg, 2),
                "Cao 24h": float(df_fb["high"].iloc[-1]),
                "Thấp 24h": float(df_fb["low"].iloc[-1]),
                "KL 24h (Triệu $)": round(float(np.random.default_rng(sum(ord(c) for c in sym)).uniform(120, 2800)), 1),
            })
    return pd.DataFrame(rows)


@st.cache_data(ttl=10)
def fetch_crypto_news_10s(symbol: str) -> list[dict]:
    coin_kw = symbol.replace("USDT", "").upper()
    rss_urls = [
        "https://cointelegraph.com/rss",
        "https://www.coindesk.com/arc/outboundfeeds/rss/",
    ]
    articles: list[dict] = []
    for url in rss_urls:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=6)
            if resp.ok and resp.text:
                root = ET.fromstring(resp.text)
                for item in root.findall(".//item")[:10]:
                    title = (item.findtext("title") or "").strip()
                    pub_date = (item.findtext("pubDate") or "").strip()
                    link = (item.findtext("link") or "").strip()
                    if title:
                        articles.append({
                            "title": title,
                            "time": pub_date[:22] if pub_date else "Vừa cập nhật",
                            "link": link,
                            "match_coin": coin_kw in title.upper(),
                        })
        except Exception:
            continue

    if articles:
        articles.sort(key=lambda x: (not x["match_coin"]))
        return articles[:6]

    now_str = datetime.now().strftime("%H:%M:%S")
    return [
        {"title": f"Theo dõi dòng tiền, thanh khoản và biến động phái sinh quanh vùng giá {coin_kw}", "time": now_str, "link": "", "match_coin": True},
        {"title": "Thị trường tài sản số biến động theo kỳ vọng thanh khoản vĩ mô và khối lượng khớp lệnh", "time": now_str, "link": "", "match_coin": False},
        {"title": "Ưu tiên kỷ luật quản trị rủi ro, xác định rõ điểm dừng lỗ trước khi mở vị thế", "time": now_str, "link": "", "match_coin": False},
    ]


# ==========================================
# 2. CHỈ BÁO ĐA KHUNG, DỰ BÁO & GÓC NHÌN ĐẦU TƯ
# ==========================================
def compute_tf_metrics(df: pd.DataFrame, dec: int) -> dict:
    if df is None or len(df) < 16:
        return {"RSI": 50, "ADX": 20, "ATR": 0.0, "MA": "GIẰNG CO", "VOLUME": "VỪA", "LIQUIDITY": "ỔN ĐỊNH", "BULL_SCORE": 0.5}

    d = df.copy().reset_index(drop=True)
    close = d["close"].astype(float)
    high = d["high"].astype(float)
    low = d["low"].astype(float)
    vol = d["volume"].astype(float)

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1])

    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1 / 14, adjust=False).mean()
    atr = float(atr_s.iloc[-1])

    up_m = high.diff()
    down_m = -low.diff()
    plus_dm = np.where((up_m > down_m) & (up_m > 0), up_m, 0.0)
    minus_dm = np.where((down_m > up_m) & (down_m > 0), down_m, 0.0)
    atr_sm = atr_s.replace(0, np.nan)
    plus_di = 100 * (pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_sm)
    minus_di = 100 * (pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_sm)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(20.0)
    adx = float(dx.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

    ema20 = float(close.ewm(span=min(20, len(d)), adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=min(50, len(d)), adjust=False).mean().iloc[-1])
    curr_p = float(close.iloc[-1])
    if curr_p > ema20 and ema20 >= ema50:
        ma_str = "TĂNG"
    elif curr_p < ema20 and ema20 <= ema50:
        ma_str = "GIẢM"
    else:
        ma_str = "GIẰNG CO"

    avg_v = float(vol.tail(20).mean())
    cur_v = float(vol.iloc[-1])
    if avg_v > 0 and cur_v >= avg_v * 1.35:
        vol_str = "MẠNH"
    elif avg_v > 0 and cur_v <= avg_v * 0.70:
        vol_str = "YẾU"
    else:
        vol_str = "VỪA"

    hi_20 = float(high.iloc[-21:-1].max())
    lo_20 = float(low.iloc[-21:-1].min())
    if curr_p > hi_20:
        liq_str = "BREAK ĐỈNH"
    elif curr_p < lo_20:
        liq_str = "PHÁ ĐÁY"
    else:
        liq_str = "ỔN ĐỊNH"

    score = 0.5
    score += 0.18 if ma_str == "TĂNG" else (-0.18 if ma_str == "GIẢM" else 0.0)
    score += 0.12 if rsi > 55 else (-0.12 if rsi < 45 else 0.0)
    score += 0.12 if liq_str == "BREAK ĐỈNH" else (-0.12 if liq_str == "PHÁ ĐÁY" else 0.0)
    p_di = float(plus_di.iloc[-1]) if pd.notna(plus_di.iloc[-1]) else 50.0
    m_di = float(minus_di.iloc[-1]) if pd.notna(minus_di.iloc[-1]) else 50.0
    score += 0.08 if p_di > m_di else -0.08

    return {
        "RSI": int(round(rsi)),
        "ADX": int(round(adx)),
        "ATR": round(atr, dec),
        "MA": ma_str,
        "VOLUME": vol_str,
        "LIQUIDITY": liq_str,
        "BULL_SCORE": float(np.clip(score, 0.05, 0.95)),
    }


def build_investment_view(df: pd.DataFrame, symbol: str, horizon: str) -> dict:
    dec = CRYPTO_PAIRS[symbol]["dec"]
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    curr_p = float(close.iloc[-1])
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1])

    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = max(float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]), curr_p * 0.0025)

    horizon_mult = {"Ngắn hạn (Scalp / Swing vài ngày)": 1.0, "Trung hạn (Vài tuần)": 2.2, "Dài hạn (Tích lũy vị thế)": 4.5}.get(horizon, 1.0)

    score = 0.0
    score += 35.0 if curr_p > ema20 else -35.0
    score += 25.0 if ema20 >= ema50 else -25.0
    score += float(np.clip((rsi - 50.0) * 1.4, -40.0, 40.0))

    drift = (score / 100.0) * 1.2 * atr * horizon_mult
    forecast_mid = curr_p + drift
    forecast_low = max(forecast_mid - 1.2 * atr * horizon_mult, 0.0)
    forecast_high = forecast_mid + 1.2 * atr * horizon_mult
    expected_pct = ((forecast_mid - curr_p) / curr_p * 100.0) if curr_p > 0 else 0.0

    if score >= 35 and rsi < 75:
        action = "NÊN MUA / ƯU TIÊN TÍCH LŨY MUA"
        badge_color = "#10B981"
        advice = (
            f"Với góc nhìn {horizon.lower()}, cấu trúc giá đang duy trì trên EMA20/EMA50 và động lượng tích cực. "
            f"Có thể cân nhắc chia vốn mua từng phần tại nhịp điều chỉnh gần vùng hỗ trợ/EMA20, luôn đặt SL rõ ràng."
        )
        entry = curr_p
        sl = max(entry - 1.5 * atr * min(horizon_mult, 2.0), 0.0)
        tp1 = entry + 2.0 * atr * min(horizon_mult, 2.5)
        tp2 = entry + 3.5 * atr * min(horizon_mult, 3.0)
        entry_str = f"MUA / LONG {symbol} quanh {entry:,.{dec}f}"
        sl_str, tp1_str, tp2_str = f"{sl:,.{dec}f}", f"{tp1:,.{dec}f}", f"{tp2:,.{dec}f}"
    elif score <= -35 and rsi > 25:
        action = "KHÔNG NÊN MUA VỘI / THẬN TRỌNG"
        badge_color = "#EF4444"
        advice = (
            f"Với góc nhìn {horizon.lower()}, áp lực suy yếu đang chiếm ưu thế và giá nằm dưới các đường trung bình chủ đạo. "
            f"Nên hạn chế bắt đáy sớm, chờ tín hiệu tạo đáy xác nhận hoặc tích lũy ổn định trở lại."
        )
        entry = curr_p
        sl = entry + 1.5 * atr * min(horizon_mult, 2.0)
        entry_str, sl_str, tp1_str, tp2_str = "Đứng ngoài / Chờ xác nhận", "---", "---", "---"
    else:
        action = "CHỜ — QUAN SÁT THÊM"
        badge_color = "#FACC15"
        advice = (
            f"Với góc nhìn {horizon.lower()}, thị trường đang giằng co hoặc chưa có xu hướng bứt phá đủ mạnh. "
            f"Nên giữ tỷ trọng tiền mặt/USDT hợp lý, chỉ giải ngân khi có phá vỡ rõ ràng kèm khối lượng."
        )
        entry = curr_p
        sl = max(curr_p - 1.5 * atr * min(horizon_mult, 2.0), 0.0)
        entry_str, sl_str, tp1_str, tp2_str = "Quan sát vùng biên...", "---", "---", "---"

    return {
        "curr_p": round(curr_p, dec),
        "forecast_mid": round(forecast_mid, dec),
        "forecast_low": round(forecast_low, dec),
        "forecast_high": round(forecast_high, dec),
        "expected_pct": round(expected_pct, 2),
        "rsi": round(rsi, 1),
        "ema20": round(ema20, dec),
        "ema50": round(ema50, dec),
        "atr": round(atr, dec),
        "entry": entry,
        "sl": sl,
        "action": action,
        "badge_color": badge_color,
        "advice": advice,
        "entry_str": entry_str,
        "sl_str": sl_str,
        "tp1_str": tp1_str,
        "tp2_str": tp2_str,
        "dec": dec,
    }


def render_crypto_chart(df: pd.DataFrame, symbol: str, interval: str, info: dict, show_ema: bool, show_bb: bool):
    dec = info["dec"]
    d = df.copy().sort_values("time").reset_index(drop=True)
    d["EMA20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["SMA20"] = d["close"].rolling(20).mean()
    d["STD20"] = d["close"].rolling(20).std()
    d["BB_UP"] = d["SMA20"] + 2.0 * d["STD20"]
    d["BB_LO"] = d["SMA20"] - 2.0 * d["STD20"]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.75, 0.25])
    fig.add_trace(
        go.Candlestick(
            x=d["time"], open=d["open"], high=d["high"], low=d["low"], close=d["close"],
            name="Giá",
            increasing=dict(line=dict(color="#10B981", width=1.25), fillcolor="#10B981"),
            decreasing=dict(line=dict(color="#EF4444", width=1.25), fillcolor="#EF4444"),
        ),
        row=1, col=1,
    )
    if show_ema:
        fig.add_trace(go.Scatter(x=d["time"], y=d["EMA20"], mode="lines", name="EMA 20", line=dict(color="#38BDF8", width=1.65)), row=1, col=1)
        fig.add_trace(go.Scatter(x=d["time"], y=d["EMA50"], mode="lines", name="EMA 50", line=dict(color="#F59E0B", width=1.65)), row=1, col=1)
    if show_bb and len(d) >= 20:
        fig.add_trace(go.Scatter(x=d["time"], y=d["BB_UP"], mode="lines", name="BB Upper", line=dict(color="rgba(168, 85, 247, 0.7)", width=1.1, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=d["time"], y=d["BB_LO"], mode="lines", name="BB Lower", line=dict(color="rgba(168, 85, 247, 0.7)", width=1.1, dash="dash"), fill="tonexty", fillcolor="rgba(168, 85, 247, 0.06)"), row=1, col=1)

    fig.add_hline(y=info["forecast_mid"], line_dash="dash", line_width=1.25, line_color="#A855F7", annotation_text=f" Dự báo: {info['forecast_mid']:,.{dec}f} ", annotation_position="right", row=1, col=1)
    fig.add_hline(y=info["curr_p"], line_dash="dot", line_width=1.2, line_color="#38BDF8", annotation_text=f" Hiện tại: {info['curr_p']:,.{dec}f} ", annotation_position="right", row=1, col=1)

    vol_colors = ["rgba(16, 185, 129, 0.55)" if c >= o else "rgba(239, 68, 68, 0.55)" for c, o in zip(d["close"], d["open"])]
    fig.add_trace(go.Bar(x=d["time"], y=d["volume"], name="Volume", marker_color=vol_colors), row=2, col=1)

    fig.update_layout(
        title=dict(text=f"<b>{symbol}</b> ({CRYPTO_PAIRS[symbol]['name']}) • Khung {interval}", font=dict(size=15, color="#F9FAFB"), x=0.01),
        template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        height=430, margin=dict(l=12, r=88, t=42, b=15), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        xaxis_rangeslider_visible=False, xaxis2_rangeslider_visible=False,
    )
    fig.update_yaxes(side="right", row=1, col=1)
    fig.update_yaxes(side="right", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# 3. SIDEBAR ĐIỀU KHIỂN & QUẢN TRỊ VỐN
# ==========================================
with st.sidebar:
    st.title("🪙 Crypto Terminal")
    selected_pair = st.selectbox("1️⃣ Chọn cặp Crypto (USDT):", options=list(CRYPTO_PAIRS.keys()), index=0)
    selected_tf = st.selectbox("2️⃣ Khung thời gian biểu đồ:", options=["5m", "15m", "1h", "4h", "1d"], index=1)
    horizon = st.selectbox(
        "3️⃣ Tầm nhìn đầu tư:",
        options=["Ngắn hạn (Scalp / Swing vài ngày)", "Trung hạn (Vài tuần)", "Dài hạn (Tích lũy vị thế)"],
        index=0,
    )
    show_ema = st.checkbox("Hiển thị EMA 20 & EMA 50", value=True)
    show_bb = st.checkbox("Hiển thị Bollinger Bands (20, 2)", value=False)
    auto_10s = st.toggle("Tự động cập nhật mỗi 10 giây", value=True)

    if st.button("🔄 Cập nhật ngay", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("#### 💼 Quản trị vốn & Khối lượng")
    capital = st.number_input("Vốn tài khoản (USDT):", min_value=10.0, max_value=10_000_000.0, value=1000.0, step=100.0)
    risk_pct = st.slider("Rủi ro mỗi lệnh (% vốn):", min_value=0.2, max_value=10.0, value=1.5, step=0.1)
    leverage = st.slider("Đòn bẩy Futures (x):", min_value=1, max_value=50, value=10, step=1)

st.title("🪙 Crypto Terminal — Theo Dõi Liên Tục, Ý Kiến Đầu Tư & Quản Trị Vốn")
st.caption("Tự động cập nhật mỗi 10 giây • Dữ liệu tham khảo từ Binance Public API & nguồn tin RSS công khai")

interval_sec = 10 if auto_10s else None


@st.fragment(run_every=interval_sec)
def live_crypto_workspace(symbol: str, tf: str, inv_horizon: str, cap_usdt: float, r_pct: float, lev: int):
    df, is_live = fetch_klines_10s(symbol, interval=tf, limit=120)
    info = build_investment_view(df, symbol, inv_horizon)
    news_list = fetch_crypto_news_10s(symbol)
    dec = info["dec"]
    tick_now = datetime.now().strftime("%H:%M:%S - %d/%m/%Y")

    # Banner ý kiến đầu tư & trạng thái mua/chờ/thận trọng
    st.markdown(
        f"""
        <div class="signal-banner" style="border-left: 5px solid {info['badge_color']};">
            <div style="font-size: 18px; font-weight: 700; color: {info['badge_color']};">
                GÓC NHÌN ĐẦU TƯ: {info['action']}
            </div>
            <div style="color: #E5E7EB; margin-top: 6px; line-height: 1.6;">{info['advice']}</div>
            <div style="color: #9CA3AF; font-size: 12px; margin-top: 8px;">
                Cập nhật lúc: <b>{tick_now}</b> • Nguồn giá: <b>{'Binance Live' if is_live else 'Dự phòng mô phỏng'}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Giá hiện tại", f"{info['curr_p']:,.{dec}f} USDT")
    m2.metric("Dự báo trung tâm", f"{info['forecast_mid']:,.{dec}f} USDT", delta=f"{info['expected_pct']:+.2f}%")
    m3.metric("Biên dự báo (ATR)", f"{info['forecast_low']:,.{dec}f} – {info['forecast_high']:,.{dec}f}")
    m4.metric("RSI (14) / EMA20", f"{info['rsi']} / {info['ema20']:,.{dec}f}")

    col_chart, col_news = st.columns([1.45, 1.0])
    with col_chart:
        render_crypto_chart(df, symbol, tf, info, show_ema=show_ema, show_bb=show_bb)
    with col_news:
        st.subheader("📰 Tin Tức Thị Trường (Tự quét 10s)")
        for item in news_list:
            tag = f" • #{symbol.replace('USDT', '')}" if item.get("match_coin") else ""
            link_html = f' — <a href="{item["link"]}" target="_blank" style="color:#38BDF8;">Xem</a>' if item.get("link") else ""
            st.markdown(
                f"""
                <div class="news-item">
                    <div style="font-weight: 600; color: #F3F4F6; font-size: 14px;">{item['title']}</div>
                    <div style="color: #9CA3AF; font-size: 12px; margin-top: 4px;">{item['time']}{tag}{link_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Bảng chỉ báo đa khung thời gian & vùng giá tham chiếu
    tfs = ["5m", "15m", "1h", "4h", "1d"]
    weights = {"5m": 0.10, "15m": 0.18, "1h": 0.28, "4h": 0.24, "1d": 0.20}
    tf_dfs = {t: fetch_klines_10s(symbol, interval=t, limit=100)[0] for t in tfs}
    tf_metrics = {t: compute_tf_metrics(tf_dfs[t], dec) for t in tfs}
    bull_pct = round(sum(tf_metrics[t]["BULL_SCORE"] * weights[t] for t in tfs) * 100, 1)
    bear_pct = round(100.0 - bull_pct, 1)

    row_specs = [
        ("• 1. RSI (14)", "RSI"),
        ("• 2. ADX (14)", "ADX"),
        ("• 3. ATR (14)", "ATR"),
        ("• 4. MA Trend", "MA"),
        ("• 5. VOLUME", "VOLUME"),
        ("• 6. LIQUIDITY", "LIQUIDITY"),
    ]
    rows_html = ""
    for label, key in row_specs:
        tds = ""
        for t in tfs:
            val = tf_metrics[t][key]
            color = "#E5E7EB"
            if key == "RSI":
                color = "#10B981" if val >= 55 else ("#EF4444" if val <= 40 else "#E5E7EB")
            elif key == "ADX":
                color = "#10B981" if val >= 25 else "#9CA3AF"
            elif key in ("MA", "LIQUIDITY"):
                color = "#10B981" if val in ("TĂNG", "BREAK ĐỈNH") else ("#EF4444" if val in ("GIẢM", "PHÁ ĐÁY") else "#E5E7EB")
            elif key == "VOLUME":
                color = "#10B981" if val == "MẠNH" else ("#FACC15" if val == "YẾU" else "#E5E7EB")
            tds += f"<td style='padding:6px 10px; color:{color}; font-weight:600;'>{val}</td>"
        rows_html += f"<tr><td style='padding:6px 10px; color:#D1D5DB;'>{label}</td>{tds}</tr>"
    ths = "".join(f"<th style='padding:6px 10px; color:#F59E0B; text-align:left;'>{t.upper()}</th>" for t in tfs)

    st.markdown(
        f"""
        <div class="assistant-box">
          <div class="assistant-title">TRỢ LÝ PHÂN TÍCH ĐA KHUNG — {symbol}</div>
          <table style="width:100%; border-collapse:collapse; margin-bottom:14px;">
            <thead><tr><th style="text-align:left; padding:6px 10px;">CHỈ SỐ</th>{ths}</tr></thead>
            <tbody>{rows_html}</tbody>
          </table>
          <div style="border-top:1px solid #1F2937; padding-top:10px; line-height:1.7;">
            <div style="color:#FACC15; font-weight:700;">🔥 TỶ LỆ ĐỘNG LƯỢNG: PHE MUA {bull_pct}% &nbsp;|&nbsp; PHE BÁN {bear_pct}%</div>
            <div style="margin-top:8px; font-weight:700; color:#F9FAFB;">VÙNG THAM CHIẾU: {info['entry_str']}</div>
            <div style="color:#EF4444; font-weight:700;">SL THAM CHIẾU: {info['sl_str']}</div>
            <div style="color:#10B981; font-weight:700;">TP1 THAM CHIẾU: {info['tp1_str']}</div>
            <div style="color:#FACC15; font-weight:700;">TP2 THAM CHIẾU: {info['tp2_str']}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Khối tính khối lượng vị thế theo vốn nhập vào
    risk_usd = cap_usdt * (r_pct / 100.0)
    sl_dist = abs(info["entry"] - info["sl"])
    sl_pct = (sl_dist / info["entry"] * 100.0) if info["entry"] > 0 else 0.0
    qty = (risk_usd / sl_dist) if sl_dist > 0 else 0.0
    notional = qty * info["entry"]
    margin_req = notional / max(lev, 1)

    st.markdown(
        f"""
        <div class="risk-card">
          <div style="font-weight:700; color:#38BDF8; font-size:15px; margin-bottom:6px;">
            💼 TÍNH KHỐI LƯỢNG VỊ THẾ (Vốn: ${cap_usdt:,.2f} | Rủi ro: {r_pct:.1f}% = ${risk_usd:,.2f} | Đòn bẩy: {lev}x)
          </div>
          <div>
            • Khoảng cách SL tham chiếu: <b>{sl_dist:,.{dec}f} USDT</b> ({sl_pct:.2f}%)<br>
            • Khối lượng đề xuất: <b style="color:#10B981; font-size:16px;">{qty:,.4f} {symbol.replace('USDT', '')}</b><br>
            • Tổng giá trị vị thế (Notional): <b>${notional:,.2f} USDT</b> &nbsp;|&nbsp; Ký quỹ ước tính (Margin): <b style="color:#FACC15;">${margin_req:,.2f} USDT</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Bảng tổng quan thị trường 24h
    st.markdown("---")
    st.subheader("🌐 Tổng Quan Thị Trường Crypto (24h)")
    df_ov = fetch_market_overview_10s(tuple(CRYPTO_PAIRS.keys()))
    st.dataframe(
        df_ov.style.format({
            "Giá (USDT)": "{:,.4f}",
            "24h (%)": "{:+.2f}%",
            "Cao 24h": "{:,.4f}",
            "Thấp 24h": "{:,.4f}",
            "KL 24h (Triệu $)": "{:,.1f}",
        }),
        use_container_width=True,
        hide_index=True,
    )


live_crypto_workspace(selected_pair, selected_tf, horizon, capital, risk_pct, leverage)
