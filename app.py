from datetime import datetime
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Crypto Assistant 10s — Signal, Risk & Session Log",
    page_icon="⚡",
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
    .signal-box {
        border-radius: 10px;
        padding: 16px 20px;
        border: 1px solid #30363D;
        background-color: #0D1117;
        margin-bottom: 12px;
    }
    .matrix-box {
        background-color: #05070A;
        border: 1px solid #2A2E39;
        border-radius: 10px;
        padding: 16px 20px;
        font-family: 'Consolas', 'Courier New', monospace;
        color: #E5E7EB;
        margin-top: 8px;
    }
    .risk-box {
        background-color: #0B1320;
        border: 1px solid #1E3A5F;
        border-radius: 10px;
        padding: 16px 20px;
        margin-top: 10px;
        color: #E2E8F0;
        line-height: 1.75;
    }
    .news-card {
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

# Top 10 đồng coin vốn hóa lớn biến động (tách riêng stablecoin neo giá USD)
CRYPTO_PAIRS = {
    "BTCUSDT": {"name": "Bitcoin", "mcap": "$990.4B", "dec": 2, "fallback": 49254.0},
    "ETHUSDT": {"name": "Ethereum", "mcap": "$190.8B", "dec": 2, "fallback": 1560.0},
    "BNBUSDT": {"name": "BNB", "mcap": "$60.9B", "dec": 2, "fallback": 463.0},
    "XRPUSDT": {"name": "XRP", "mcap": "$51.7B", "dec": 4, "fallback": 0.8110},
    "SOLUSDT": {"name": "Solana", "mcap": "$36.6B", "dec": 2, "fallback": 61.28},
    "TRXUSDT": {"name": "TRON", "mcap": "$27.2B", "dec": 5, "fallback": 0.28600},
    "HYPEUSDT": {"name": "Hyperliquid", "mcap": "$17.5B", "dec": 2, "fallback": 70.21},
    "ZECUSDT": {"name": "Zcash", "mcap": "$13.7B", "dec": 2, "fallback": 806.0},
    "LEOUSDT": {"name": "UNUS SED LEO", "mcap": "$8.2B", "dec": 2, "fallback": 8.89},
    "DOGEUSDT": {"name": "Dogecoin", "mcap": "$7.9B", "dec": 5, "fallback": 0.05000},
}

if "trade_log" not in st.session_state:
    st.session_state.trade_log = []


# ==========================================
# 1. DỮ LIỆU NẾN & TIN TỨC (CACHE NGẮN CHO CHU KỲ 10S)
# ==========================================
def _fallback_klines(symbol: str, interval: str = "15m", limit: int = 100) -> pd.DataFrame:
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
def fetch_klines_10s(symbol: str, interval: str = "15m", limit: int = 100) -> tuple[pd.DataFrame, bool]:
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
def fetch_news_10s(symbol: str) -> list[dict]:
    coin_kw = symbol.replace("USDT", "").upper()
    rss_urls = [
        "https://cointelegraph.com/rss",
        "https://www.coindesk.com/arc/outboundfeeds/rss/",
    ]
    articles: list[dict] = []
    for url in rss_urls:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=5)
            if resp.ok and resp.text:
                root = ET.fromstring(resp.text)
                for item in root.findall(".//item")[:8]:
                    title = (item.findtext("title") or "").strip()
                    pub_date = (item.findtext("pubDate") or "").strip()
                    link = (item.findtext("link") or "").strip()
                    if title:
                        articles.append({
                            "title": title,
                            "time": pub_date[:22] if pub_date else datetime.now().strftime("%H:%M:%S"),
                            "link": link,
                            "match": coin_kw in title.upper(),
                        })
        except Exception:
            continue

    if articles:
        articles.sort(key=lambda x: (not x["match"]))
        return articles[:5]

    now_str = datetime.now().strftime("%H:%M:%S")
    return [
        {"title": f"Theo dõi thanh khoản, dòng tiền và khối lượng giao dịch {coin_kw}", "time": now_str, "link": "", "match": True},
        {"title": "Thị trường tài sản số biến động theo kỳ vọng thanh khoản vĩ mô và phái sinh", "time": now_str, "link": "", "match": False},
        {"title": "Giữ kỷ luật dừng lỗ và kiểm soát đòn bẩy khi biên độ biến động giãn mạnh", "time": now_str, "link": "", "match": False},
    ]


# ==========================================
# 2. ĐỘNG CƠ TÍN HIỆU, LỌC HTF & RỦI RO CÁ NHÂN
# ==========================================
def compute_tf_snapshot(df: pd.DataFrame, dec: int) -> dict:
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
    vol_str = "MẠNH" if (avg_v > 0 and cur_v >= avg_v * 1.35) else ("YẾU" if (avg_v > 0 and cur_v <= avg_v * 0.70) else "VỪA")

    hi_20 = float(high.iloc[-21:-1].max())
    lo_20 = float(low.iloc[-21:-1].min())
    liq_str = "BREAK ĐỈNH" if curr_p > hi_20 else ("PHÁ ĐÁY" if curr_p < lo_20 else "ỔN ĐỊNH")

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


def analyze_symbol(
    symbol: str,
    tf: str,
    horizon: str,
    capital: float,
    risk_pct: float,
    leverage: int,
    use_risk_filter: bool,
    max_sl_pct: float,
    max_lev: int,
    min_adx: int,
    htf_align_on: bool,
) -> dict:
    meta = CRYPTO_PAIRS[symbol]
    dec = meta["dec"]
    df, is_live = fetch_klines_10s(symbol, interval=tf, limit=100)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    curr_p = float(close.iloc[-1])
    prev_p = float(close.iloc[-2]) if len(close) >= 2 else curr_p
    chg_pct = ((curr_p - prev_p) / prev_p * 100.0) if prev_p > 0 else 0.0

    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1])

    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr_series = tr.ewm(alpha=1 / 14, adjust=False).mean()
    atr = max(float(atr_series.iloc[-1]), curr_p * 0.002)
    atr_avg = max(float(atr_series.tail(25).mean()), curr_p * 0.002)
    atr_spike = atr >= atr_avg * 1.45

    up_m = high.diff()
    down_m = -low.diff()
    plus_dm = np.where((up_m > down_m) & (up_m > 0), up_m, 0.0)
    minus_dm = np.where((down_m > up_m) & (down_m > 0), down_m, 0.0)
    plus_di = 100 * (pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr)
    minus_di = 100 * (pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(20.0)
    adx = float(dx.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

    # Xu hướng khung lớn (1h hoặc 4h)
    htf_df, _ = fetch_klines_10s(symbol, interval="4h" if tf in ("5m", "15m", "1h") else "1d", limit=80)
    htf_c = htf_df["close"].astype(float)
    htf_ema20 = float(htf_c.ewm(span=20, adjust=False).mean().iloc[-1])
    htf_ema50 = float(htf_c.ewm(span=50, adjust=False).mean().iloc[-1])
    htf_bull = float(htf_c.iloc[-1]) > htf_ema20 and htf_ema20 >= htf_ema50

    h_mult = {"Ngắn hạn (Scalp / Swing)": 1.0, "Trung hạn (Vài tuần)": 2.0, "Dài hạn (Tích lũy)": 4.0}.get(horizon, 1.0)

    mom_score = 0.0
    mom_score += 35.0 if curr_p > ema20 else -35.0
    mom_score += 25.0 if ema20 >= ema50 else -25.0
    mom_score += float(np.clip((rsi - 50.0) * 1.4, -40.0, 40.0))

    drift = (mom_score / 100.0) * 1.2 * atr * h_mult
    forecast_mid = curr_p + drift
    forecast_low = max(forecast_mid - 1.2 * atr * h_mult, 0.0)
    forecast_high = forecast_mid + 1.2 * atr * h_mult
    expected_pct = ((forecast_mid - curr_p) / curr_p * 100.0) if curr_p > 0 else 0.0

    sl_dist = 1.5 * atr * min(h_mult, 1.8)
    sl_pct = (sl_dist / curr_p * 100.0) if curr_p > 0 else 0.0

    buy_price = max(min(curr_p, ema20) - 0.35 * atr, 0.0) if mom_score >= 0 else max(curr_p - 0.85 * atr, 0.0)
    sell_price = max(forecast_high, curr_p + 0.85 * atr) if mom_score >= 0 else max(curr_p + 0.35 * atr, 0.0)

    buy_ratio = float(np.clip(50.0 + 0.40 * mom_score, 15.0, 85.0))
    sell_ratio = round(100.0 - buy_ratio, 1)
    buy_ratio = round(buy_ratio, 1)

    if mom_score >= 35 and rsi < 75:
        if htf_align_on and not htf_bull:
            action = "CHỜ (NGƯỢC XU HƯỚNG KHUNG LỚN)"
            color = "#F59E0B"
            advice = "Tín hiệu khung nhỏ nghiêng mua nhưng khung lớn chưa đồng thuận tăng; ưu tiên chờ xác nhận thêm."
        else:
            action = "NÊN MUA"
            color = "#10B981"
            advice = "Cấu trúc giá và động lượng ưu tiên phe mua. Có thể cân nhắc chia phần tại nhịp điều chỉnh gần hỗ trợ."
        sl_price = max(curr_p - sl_dist, 0.0)
        tp1_price = curr_p + 2.0 * atr * min(h_mult, 2.2)
        tp2_price = curr_p + 3.5 * atr * min(h_mult, 2.8)
    elif mom_score <= -35 and rsi > 25:
        action = "KHÔNG NÊN MUA"
        color = "#EF4444"
        sl_price = curr_p + sl_dist
        tp1_price = max(curr_p - 2.0 * atr * min(h_mult, 2.2), 0.0)
        tp2_price = max(curr_p - 3.5 * atr * min(h_mult, 2.8), 0.0)
        advice = "Xu hướng suy yếu dưới đường trung bình chủ đạo. Không nên mua đuổi hoặc bắt đáy vội."
    else:
        action = "CHỜ - QUAN SÁT"
        color = "#FACC15"
        sl_price = max(curr_p - sl_dist, 0.0)
        tp1_price = curr_p + 1.5 * atr
        tp2_price = curr_p + 2.5 * atr
        advice = "Động lượng giằng co chưa đủ mạnh. Nên quan sát thêm và chờ phá vỡ rõ ràng."

    risk_reasons = []
    if use_risk_filter:
        if sl_pct > max_sl_pct:
            risk_reasons.append(f"SL {sl_pct:.2f}% > ngưỡng tối đa {max_sl_pct:.1f}%")
        if leverage > max_lev:
            risk_reasons.append(f"Đòn bẩy {leverage}x > giới hạn {max_lev}x")
        if adx < min_adx:
            risk_reasons.append(f"ADX {adx:.1f} < ngưỡng tối thiểu {min_adx}")
        if atr_spike:
            risk_reasons.append("ATR giãn đột biến (biến động giật mạnh)")

    risk_passed = len(risk_reasons) == 0
    if use_risk_filter and not risk_passed and action == "NÊN MUA":
        action = "CHỜ (VƯỢT NGƯỠNG RỦI RO)"
        color = "#F59E0B"

    risk_usd = capital * (risk_pct / 100.0)
    qty = (risk_usd / sl_dist) if sl_dist > 0 else 0.0
    notional = qty * curr_p
    margin = notional / max(leverage, 1)

    return {
        "symbol": symbol,
        "name": meta["name"],
        "mcap": meta["mcap"],
        "dec": dec,
        "is_live": is_live,
        "curr_p": round(curr_p, dec),
        "chg_pct": round(chg_pct, 2),
        "buy_price": round(buy_price, dec),
        "sell_price": round(sell_price, dec),
        "buy_ratio": buy_ratio,
        "sell_ratio": sell_ratio,
        "forecast_mid": round(forecast_mid, dec),
        "forecast_low": round(forecast_low, dec),
        "forecast_high": round(forecast_high, dec),
        "expected_pct": round(expected_pct, 2),
        "rsi": round(rsi, 1),
        "adx": round(adx, 1),
        "atr": round(atr, dec),
        "atr_spike": atr_spike,
        "htf_bull": htf_bull,
        "sl_dist": sl_dist,
        "sl_pct": round(sl_pct, 2),
        "sl_price": round(sl_price, dec),
        "tp1_price": round(tp1_price, dec),
        "tp2_price": round(tp2_price, dec),
        "action": action,
        "color": color,
        "advice": advice,
        "risk_passed": risk_passed,
        "risk_reasons": risk_reasons,
        "risk_usd": round(risk_usd, 2),
        "qty": qty,
        "notional": notional,
        "margin": margin,
    }


# ==========================================
# 3. SIDEBAR ĐIỀU KHIỂN, BỘ LỌC RỦI RO & QUẢN TRỊ VỐN
# ==========================================
with st.sidebar:
    st.title("⚡ Crypto Assistant 10s")
    selected_pair = st.selectbox("1️⃣ Cặp Crypto trọng tâm:", options=list(CRYPTO_PAIRS.keys()), index=0)
    selected_tf = st.selectbox("2️⃣ Khung thời gian phân tích:", options=["5m", "15m", "1h", "4h", "1d"], index=1)
    horizon = st.selectbox(
        "3️⃣ Tầm nhìn đầu tư:",
        options=["Ngắn hạn (Scalp / Swing)", "Trung hạn (Vài tuần)", "Dài hạn (Tích lũy)"],
        index=0,
    )
    auto_10s = st.toggle("Tự động cập nhật mỗi 10 giây", value=True)
    if st.button("🔄 Quét lại ngay", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("#### 🛡️ Bộ Lọc Ngưỡng Rủi Ro Cá Nhân")
    use_risk_filter = st.checkbox("Áp dụng bộ lọc ngưỡng rủi ro", value=True)
    htf_align_on = st.checkbox("Yêu cầu đồng thuận xu hướng khung lớn", value=True)
    max_sl_pct = st.slider("Ngưỡng SL tối đa (%):", min_value=0.5, max_value=15.0, value=3.0, step=0.5)
    max_lev = st.slider("Đòn bẩy tối đa cá nhân (x):", min_value=1, max_value=50, value=10, step=1)
    min_adx = st.slider("Ngưỡng ADX tối thiểu:", min_value=10, max_value=45, value=20, step=1)

    st.divider()
    st.markdown("#### 💼 Quản Trị Vốn & Mục Tiêu Ngày")
    capital = st.number_input("Vốn tài khoản (USDT):", min_value=10.0, max_value=10_000_000.0, value=1000.0, step=100.0)
    risk_pct = st.slider("Rủi ro mỗi lệnh (% vốn):", min_value=0.2, max_value=10.0, value=1.5, step=0.1)
    leverage = st.slider("Đòn bẩy lệnh hiện tại (x):", min_value=1, max_value=50, value=10, step=1)
    daily_target_usd = st.number_input("Mục tiêu lợi nhuận ngày (USDT):", min_value=1.0, max_value=1_000_000.0, value=20.0, step=5.0)
    realized_today_usd = st.number_input("Lợi nhuận đã ghi nhận hôm nay (USDT):", min_value=-100_000.0, max_value=1_000_000.0, value=0.0, step=5.0)

st.title("⚡ Trợ Lý Market Tiền Mã Hóa — Tín Hiệu 10s, Bộ Lọc Rủi Ro & Nhật Ký Phiên")
st.caption("Không biểu đồ nặng nề • Tối ưu tốc độ quét 10s, lọc khung lớn & ngưỡng rủi ro cá nhân, tính khối lượng và xuất dữ liệu CSV.")

interval_sec = 10 if auto_10s else None


@st.fragment(run_every=interval_sec)
def live_assistant_workspace(
    symbol: str,
    tf: str,
    inv_horizon: str,
    cap_usdt: float,
    r_pct: float,
    lev: int,
    filter_on: bool,
    htf_on: bool,
    sl_cap_pct: float,
    lev_cap: int,
    adx_floor: int,
    target_day: float,
    pnl_day: float,
):
    all_analyses = {
        sym: analyze_symbol(sym, tf, inv_horizon, cap_usdt, r_pct, lev, filter_on, sl_cap_pct, lev_cap, adx_floor, htf_on)
        for sym in CRYPTO_PAIRS
    }
    res = all_analyses[symbol]
    news_items = fetch_news_10s(symbol)
    dec = res["dec"]
    now_str = datetime.now().strftime("%H:%M:%S - %d/%m/%Y")

    # Cảnh báo khi đạt mục tiêu lợi nhuận ngày
    if pnl_day >= target_day:
        st.success(f"🎯 **ĐÃ ĐẠT MỤC TIÊU LỢI NHUẬN NGÀY (${pnl_day:+,.2f} / ${target_day:,.2f} USDT)!** Cân nhắc dừng giao dịch hoặc giảm rủi ro để bảo toàn thành quả phiên hôm nay.")

    # 1. Banner ý kiến đầu tư & trạng thái
    st.markdown(
        f"""
        <div class="signal-box" style="border-left: 5px solid {res['color']};">
            <div style="font-size: 18px; font-weight: 700; color: {res['color']};">
                TRẠNG THÁI {symbol} ({tf.upper()}): {res['action']}
            </div>
            <div style="color: #E5E7EB; margin-top: 6px; line-height: 1.6;">{res['advice']}</div>
            <div style="color: #9CA3AF; font-size: 12px; margin-top: 8px;">
                Cập nhật 10s lúc: <b>{now_str}</b> • Khung lớn: <b>{'Đồng thuận tăng' if res['htf_bull'] else 'Chưa xác nhận tăng'}</b> • Nguồn giá: <b>{'Binance Live' if res['is_live'] else 'Dự phòng mô phỏng'}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. 4 thẻ chỉ số trọng tâm
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Giá hiện tại", f"{res['curr_p']:,.{dec}f} USDT", delta=f"{res['chg_pct']:+.2f}%")
    c2.metric("Dự báo trung tâm", f"{res['forecast_mid']:,.{dec}f} USDT", delta=f"{res['expected_pct']:+.2f}%")
    c3.metric("Biên dự báo (ATR)", f"{res['forecast_low']:,.{dec}f} – {res['forecast_high']:,.{dec}f}")
    c4.metric("RSI (14) / ADX (14)", f"{res['rsi']} / {res['adx']}")

    # 3. Khối tính khối lượng + Kiểm tra ngưỡng rủi ro + Tiến độ mục tiêu ngày
    target_reach_pct = (pnl_day / target_day * 100.0) if target_day > 0 else 0.0
    target_status = "ĐÃ ĐẠT MỤC TIÊU NGÀY" if pnl_day >= target_day else f"Còn thiếu {max(target_day - pnl_day, 0.0):,.2f} USDT"

    st.markdown(
        f"""
        <div class="risk-box">
          <div style="font-weight:700; color:#38BDF8; font-size:15px; margin-bottom:6px;">
            💼 TÍNH KHỐI LƯỢNG & QUẢN TRỊ RỦI RO (Vốn: ${cap_usdt:,.2f} | Rủi ro lệnh: {r_pct:.1f}% = ${res['risk_usd']:,.2f} | Đòn bẩy: {lev}x)
          </div>
          <div>
            • Vùng tham chiếu: <b>{res['curr_p']:,.{dec}f}</b> &nbsp;|&nbsp;
            <span style="color:#EF4444; font-weight:700;">SL: {res['sl_price']:,.{dec}f} ({res['sl_pct']:.2f}%)</span> &nbsp;|&nbsp;
            <span style="color:#10B981; font-weight:700;">TP1: {res['tp1_price']:,.{dec}f}</span> &nbsp;|&nbsp;
            <span style="color:#FACC15; font-weight:700;">TP2: {res['tp2_price']:,.{dec}f}</span><br>
            • Khối lượng đề xuất: <b style="color:#10B981; font-size:16px;">{res['qty']:,.4f} {symbol.replace('USDT', '')}</b> &nbsp;|&nbsp;
            Giá trị vị thế: <b>${res['notional']:,.2f}</b> &nbsp;|&nbsp;
            Ký quỹ ước tính: <b style="color:#FACC15;">${res['margin']:,.2f}</b><br>
            • Mục tiêu lợi nhuận ngày: <b>${pnl_day:+,.2f} / ${target_day:,.2f} USDT</b> ({target_reach_pct:.1f}% — <i>{target_status}</i>)
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if filter_on:
        if res["risk_passed"]:
            st.success("✅ Bộ lọc ngưỡng rủi ro cá nhân: ĐẠT (SL %, đòn bẩy, ADX và biên độ ATR nằm trong giới hạn cho phép).")
        else:
            st.warning("⚠️ Bộ lọc ngưỡng rủi ro cá nhân phát hiện cảnh báo: " + " • ".join(res["risk_reasons"]))

    # Nút lưu nhanh tín hiệu vào nhật ký phiên
    if st.button(f"📝 Lưu kèo {symbol} ({res['action']}) vào nhật ký phiên"):
        st.session_state.trade_log.append({
            "Thời gian": datetime.now().strftime("%H:%M:%S"),
            "Cặp": symbol,
            "Khung": tf,
            "Trạng thái": res["action"],
            "Giá tham chiếu": res["curr_p"],
            "SL": res["sl_price"],
            "TP1": res["tp1_price"],
            "Khối lượng": round(res["qty"], 4),
            "Rủi ro ($)": res["risk_usd"],
        })
        st.toast(f"Đã lưu kèo {symbol} vào nhật ký phiên.")

    # 4. Ma trận đa khung thời gian & Tin tức cập nhật 10s
    col_mtf, col_news = st.columns([1.35, 1.0])
    with col_mtf:
        tfs = ["5m", "15m", "1h", "4h", "1d"]
        weights = {"5m": 0.10, "15m": 0.18, "1h": 0.28, "4h": 0.24, "1d": 0.20}
        snaps = {t: compute_tf_snapshot(fetch_klines_10s(symbol, interval=t, limit=100)[0], dec) for t in tfs}
        bull_pct = round(sum(snaps[t]["BULL_SCORE"] * weights[t] for t in tfs) * 100, 1)
        bear_pct = round(100.0 - bull_pct, 1)

        rows_spec = [("RSI", "RSI"), ("ADX", "ADX"), ("ATR", "ATR"), ("MA", "MA"), ("VOL", "VOLUME"), ("LIQ", "LIQUIDITY")]
        tbody = ""
        for lbl, k in rows_spec:
            tds = "".join(f"<td style='padding:5px 8px; font-weight:600; color:#E5E7EB;'>{snaps[t][k]}</td>" for t in tfs)
            tbody += f"<tr><td style='padding:5px 8px; color:#9CA3AF;'>{lbl}</td>{tds}</tr>"
        ths = "".join(f"<th style='padding:5px 8px; color:#F59E0B; text-align:left;'>{t.upper()}</th>" for t in tfs)

        st.markdown(
            f"""
            <div class="matrix-box">
              <div style="color:#38BDF8; font-weight:700; margin-bottom:8px;">MA TRẬN ĐA KHUNG — {symbol} (PHE MUA {bull_pct}% | PHE BÁN {bear_pct}%)</div>
              <table style="width:100%; border-collapse:collapse;">
                <thead><tr><th style="text-align:left; padding:5px 8px;">CHỈ SỐ</th>{ths}</tr></thead>
                <tbody>{tbody}</tbody>
              </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_news:
        st.subheader("📰 Tin Tức Thị Trường (10s)")
        for item in news_items:
            tag = f" • #{symbol.replace('USDT', '')}" if item.get("match") else ""
            link_html = f' — <a href="{item["link"]}" target="_blank" style="color:#38BDF8;">Xem</a>' if item.get("link") else ""
            st.markdown(
                f"""
                <div class="news-card">
                    <div style="font-weight:600; color:#F3F4F6; font-size:13.5px;">{item['title']}</div>
                    <div style="color:#9CA3AF; font-size:11.5px; margin-top:3px;">{item['time']}{tag}{link_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 5. Bảng radar quét toàn bộ danh sách Top 10 coin
    st.markdown("---")
    st.subheader("📡 Radar Quét Đa Cặp Crypto (Cập Nhật 10s)")
    radar_rows = []
    for sym in CRYPTO_PAIRS:
        item_res = all_analyses[sym]
        radar_rows.append({
            "Cặp": sym,
            "Giá": f"{item_res['curr_p']:,.{item_res['dec']}f}",
            "Biến động": f"{item_res['chg_pct']:+.2f}%",
            "Dự báo": f"{item_res['forecast_mid']:,.{item_res['dec']}f} ({item_res['expected_pct']:+.2f}%)",
            "RSI": item_res["rsi"],
            "ADX": item_res["adx"],
            "SL %": f"{item_res['sl_pct']:.2f}%",
            "Khối lượng đề xuất": f"{item_res['qty']:,.4f}",
            "Trạng thái": item_res["action"],
            "Ngưỡng rủi ro": "Đạt" if item_res["risk_passed"] else "Vượt ngưỡng",
        })
    df_radar = pd.DataFrame(radar_rows)
    st.dataframe(df_radar, use_container_width=True, hide_index=True)

    # 6. Bảng 10 đồng coin vốn hóa thị trường: Giá hiện tại, Giá mua, Giá bán, Tỷ trọng mua / bán & Vốn phân bổ
    st.markdown("---")
    st.subheader("🏆 Top 10 Coin Vốn Hóa Lớn — Giá Hiện Tại, Giá Mua/Bán & Tỷ Trọng Mua/Bán")
    mcap_rows = []
    base_slot_usd = cap_usdt / max(len(CRYPTO_PAIRS), 1)
    for idx, sym in enumerate(CRYPTO_PAIRS, start=1):
        item_res = all_analyses[sym]
        d_c = item_res["dec"]
        buy_alloc_usd = base_slot_usd * (item_res["buy_ratio"] / 100.0)
        sell_alloc_usd = base_slot_usd * (item_res["sell_ratio"] / 100.0)
        mcap_rows.append({
            "Hạng": idx,
            "Đồng coin": f"{item_res['name']} ({sym.replace('USDT', '')})",
            "Vốn hóa thị trường": item_res["mcap"],
            "Giá hiện tại": f"{item_res['curr_p']:,.{d_c}f}",
            "Giá mua": f"{item_res['buy_price']:,.{d_c}f}",
            "Giá bán": f"{item_res['sell_price']:,.{d_c}f}",
            "Tỷ trọng mua / bán": f"Mua {item_res['buy_ratio']:.1f}% / Bán {item_res['sell_ratio']:.1f}%",
            "Vốn phân bổ Mua / Bán": f"${buy_alloc_usd:,.1f} / ${sell_alloc_usd:,.1f}",
        })
    df_mcap = pd.DataFrame(mcap_rows)
    st.dataframe(df_mcap, use_container_width=True, hide_index=True)

    # 7. Nhật ký phiên giao dịch & xuất CSV
    st.markdown("---")
    st.subheader("📓 Nhật Ký Kèo / Lệnh Trong Phiên & Xuất Dữ Liệu CSV")
    if st.session_state.trade_log:
        df_log = pd.DataFrame(st.session_state.trade_log)
        st.dataframe(df_log, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Tải Nhật ký phiên (.csv)",
            data=df_log.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"crypto_session_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )
    else:
        st.caption("Chưa có kèo nào được lưu trong phiên. Bấm nút **Lưu kèo** ở phía trên khi thấy tín hiệu phù hợp.")

    d_col1, d_col2 = st.columns(2)
    with d_col1:
        st.download_button(
            "⬇️ Tải bảng Radar 10s (.csv)",
            data=df_radar.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"crypto_radar_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d_col2:
        st.download_button(
            "⬇️ Tải bảng Top 10 Vốn hóa (.csv)",
            data=df_mcap.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"crypto_top10_mcap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )


live_assistant_workspace(
    selected_pair,
    selected_tf,
    horizon,
    capital,
    risk_pct,
    leverage,
    use_risk_filter,
    htf_align_on,
    max_sl_pct,
    max_lev,
    min_adx,
    daily_target_usd,
    realized_today_usd,
)
