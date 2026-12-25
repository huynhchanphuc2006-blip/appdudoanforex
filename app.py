from datetime import datetime, timezone, timedelta
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
import streamlit as st

VN_TZ = timezone(timedelta(hours=7))

st.set_page_config(
    page_title="Crypto Market Overview — 10s Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    div[data-testid="stMetric"] {
        background-color: #141920;
        border: 1px solid #2B3340;
        padding: 12px 16px;
        border-radius: 10px;
    }
    .overview-box {
        background-color: #090E16;
        border: 1px solid #1F2D42;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 14px;
        color: #E5E7EB;
        line-height: 1.75;
    }
    .verdict-card {
        background-color: #0D1117;
        border: 1px solid #2B3340;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 14px;
    }
    .exec-box {
        background-color: #0B121C;
        border: 1px solid #1E334D;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 14px;
        line-height: 1.75;
        color: #E2E8F0;
    }
    .news-row {
        background-color: #0E131B;
        border: 1px solid #232B38;
        border-left: 3px solid #38BDF8;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
</style>
""",
    unsafe_allow_html=True,
)

HEADERS = {"User-Agent": "Mozilla/5.0"}

# Top 10 đồng coin vốn hóa lớn biến động (loại trừ stablecoin neo giá USD)
TOP_10_COINS = {
    "BTCUSDT": {"name": "Bitcoin", "cg_id": "bitcoin", "mcap": "$990.4B", "dec": 2},
    "ETHUSDT": {"name": "Ethereum", "cg_id": "ethereum", "mcap": "$190.8B", "dec": 2},
    "BNBUSDT": {"name": "BNB", "cg_id": "binancecoin", "mcap": "$60.9B", "dec": 2},
    "XRPUSDT": {"name": "XRP", "cg_id": "ripple", "mcap": "$51.7B", "dec": 4},
    "SOLUSDT": {"name": "Solana", "cg_id": "solana", "mcap": "$36.6B", "dec": 2},
    "TRXUSDT": {"name": "TRON", "cg_id": "tron", "mcap": "$27.2B", "dec": 5},
    "HYPEUSDT": {"name": "Hyperliquid", "cg_id": "hyperliquid", "mcap": "$17.5B", "dec": 2},
    "ZECUSDT": {"name": "Zcash", "cg_id": "zcash", "mcap": "$13.7B", "dec": 2},
    "LEOUSDT": {"name": "UNUS SED LEO", "cg_id": "leo-token", "mcap": "$8.2B", "dec": 2},
    "DOGEUSDT": {"name": "Dogecoin", "cg_id": "dogecoin", "mcap": "$7.9B", "dec": 5},
}

if "session_log" not in st.session_state:
    st.session_state.session_log = []


def now_vn() -> datetime:
    return datetime.now(VN_TZ)


@st.cache_data(ttl=10)
def fetch_coingecko_spot() -> dict[str, dict]:
    """Lấy giá & biến động 24h thực tế từ CoinGecko cho các mã vốn hóa lớn."""
    ids = ",".join(v["cg_id"] for v in TOP_10_COINS.values())
    url = f"https://api.coingecko.com/api/v3/simple/price?ids={ids}&vs_currencies=usd&include_24hr_change=true&include_24hr_vol=true"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=5)
        if resp.ok:
            raw = resp.json()
            out = {}
            for sym, meta in TOP_10_COINS.items():
                cg = raw.get(meta["cg_id"])
                if isinstance(cg, dict) and cg.get("usd") is not None:
                    out[sym] = {
                        "price": float(cg["usd"]),
                        "chg_24h": float(cg.get("usd_24h_change") or 0.0),
                        "vol_24h": float(cg.get("usd_24h_vol") or 0.0),
                    }
            return out
    except Exception:
        pass
    return {}


@st.cache_data(ttl=8)
def fetch_binance_klines(symbol: str, interval: str = "15m", limit: int = 100) -> pd.DataFrame | None:
    """Lấy chuỗi nến OHLCV thực tế từ Binance Public API; trả về None nếu không có dữ liệu thực."""
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=4)
        if resp.ok:
            raw = resp.json()
            if isinstance(raw, list) and len(raw) >= 20:
                return pd.DataFrame({
                    "time": [datetime.fromtimestamp(int(r[0]) / 1000.0, tz=VN_TZ).replace(tzinfo=None) for r in raw],
                    "open": [float(r[1]) for r in raw],
                    "high": [float(r[2]) for r in raw],
                    "low": [float(r[3]) for r in raw],
                    "close": [float(r[4]) for r in raw],
                    "volume": [float(r[5]) for r in raw],
                })
    except Exception:
        pass
    return None


@st.cache_data(ttl=90)
def fetch_news(symbol: str) -> list[dict]:
    kw = symbol.replace("USDT", "").upper()
    feeds = [
        "https://cointelegraph.com/rss",
        "https://www.coindesk.com/arc/outboundfeeds/rss/",
    ]
    items: list[dict] = []
    for url in feeds:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=4)
            if resp.ok and resp.text:
                root = ET.fromstring(resp.text)
                for node in root.findall(".//item")[:6]:
                    title = (node.findtext("title") or "").strip()
                    pub = (node.findtext("pubDate") or "").strip()
                    link = (node.findtext("link") or "").strip()
                    if title:
                        items.append({
                            "title": title,
                            "time": pub[:16] if pub else now_vn().strftime("%H:%M:%S"),
                            "link": link,
                            "match": kw in title.upper(),
                        })
        except Exception:
            continue
    if items:
        items.sort(key=lambda x: (not x["match"]))
        return items[:5]
    return []


def evaluate_coin_real(
    symbol: str,
    tf: str,
    cg_map: dict[str, dict],
    capital: float,
    risk_pct: float,
    leverage: int,
    max_sl_pct: float,
    max_lev: int,
    rsi_cap_buy: int,
    adx_strong_lim: float,
    min_atr_pct: float,
    min_rel_vol: float,
    daily_target: float,
    max_daily_loss: float,
    daily_pnl: float,
) -> dict:
    meta = TOP_10_COINS[symbol]
    dec = meta["dec"]
    df = fetch_binance_klines(symbol, interval=tf, limit=100)
    cg_item = cg_map.get(symbol)

    if df is None and cg_item is None:
        return {
            "symbol": symbol,
            "name": meta["name"],
            "mcap": meta["mcap"],
            "dec": dec,
            "has_real_data": False,
            "source_label": "NO LIVE DATA",
            "verdict": "KHÔNG CÓ DỮ LIỆU THỰC",
            "color": "#9CA3AF",
            "note": "Chưa lấy được dữ liệu thị trường thực tế cho cặp này ở nhịp quét hiện tại.",
            "hard_blocks": ["Thiếu dữ liệu thực tế"],
            "soft_notes": [],
        }

    # Trường hợp có nến thực tế từ Binance
    if df is not None:
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        vol = df["volume"].astype(float)

        curr_p = float(close.iloc[-1])
        prev_p = float(close.iloc[-2]) if len(close) >= 2 else curr_p
        chg_pct = ((curr_p - prev_p) / prev_p * 100.0) if prev_p > 0 else 0.0
        source_label = "Binance Live"

        ema_fast = float(close.ewm(span=7, adjust=False).mean().iloc[-1])
        ema_slow = float(close.ewm(span=20, adjust=False).mean().iloc[-1])

        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = float((100 - (100 / (1 + rs))).iloc[-1])

        tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        atr_s = tr.ewm(alpha=1 / 14, adjust=False).mean()
        atr = max(float(atr_s.iloc[-1]), curr_p * 0.001)
        atr_avg = max(float(atr_s.tail(25).mean()), curr_p * 0.001)
        atr_pct = (atr / curr_p * 100.0) if curr_p > 0 else 0.0
        atr_spike = atr >= atr_avg * 1.45

        vol_avg = float(vol.tail(20).mean())
        rel_vol = (float(vol.iloc[-1]) / vol_avg) if vol_avg > 0 else 1.0

        up_m = high.diff()
        down_m = -low.diff()
        plus_dm = np.where((up_m > down_m) & (up_m > 0), up_m, 0.0)
        minus_dm = np.where((down_m > up_m) & (down_m > 0), down_m, 0.0)
        plus_di = 100 * (pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr)
        minus_di = 100 * (pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr)
        dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(20.0)
        adx = float(dx.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
        strong_trend = adx >= adx_strong_lim

        htf_df = fetch_binance_klines(symbol, interval="4h" if tf in ("5m", "15m", "1h") else "1d", limit=80)
        if htf_df is not None and len(htf_df) >= 20:
            htf_c = htf_df["close"].astype(float)
            htf_bull = float(htf_c.iloc[-1]) > float(htf_c.ewm(span=20, adjust=False).mean().iloc[-1])
        else:
            htf_bull = curr_p > ema_slow

        pts = 50.0
        pts += 16.0 if ema_fast > ema_slow else -16.0
        pts += 14.0 if curr_p > ema_slow else -14.0
        pts += float(np.clip((rsi - 50.0) * 0.8, -12.0, 12.0))
        pts += 8.0 if htf_bull else -8.0
        confluence = int(round(np.clip(pts, 5, 95)))
    else:
        # Trường hợp chỉ có dữ liệu spot 24h thực tế từ CoinGecko (ví dụ HYPE / LEO)
        curr_p = float(cg_item["price"])
        chg_pct = float(cg_item["chg_24h"])
        source_label = "CoinGecko 24h Live"
        ema_slow = curr_p / (1.0 + chg_pct / 200.0) if (1.0 + chg_pct / 200.0) > 0 else curr_p
        ema_fast = curr_p
        rsi = round(float(np.clip(50.0 + chg_pct * 2.0, 20.0, 80.0)), 1)
        atr = max(curr_p * max(abs(chg_pct) / 100.0 * 0.35, 0.008), curr_p * 0.005)
        atr_pct = (atr / curr_p * 100.0) if curr_p > 0 else 0.0
        atr_spike = abs(chg_pct) >= 8.0
        rel_vol = 1.0
        adx = round(float(np.clip(18.0 + abs(chg_pct) * 1.5, 15.0, 45.0)), 1)
        strong_trend = adx >= adx_strong_lim
        htf_bull = chg_pct > 0
        pts = 50.0 + float(np.clip(chg_pct * 3.0, -35.0, 35.0))
        confluence = int(round(np.clip(pts, 10, 90)))

    mom = (confluence - 50.0) * 2.0
    forecast_mid = curr_p + (mom / 100.0) * 1.2 * atr
    forecast_low = max(forecast_mid - 1.2 * atr, 0.0)
    forecast_high = forecast_mid + 1.2 * atr
    expected_pct = ((forecast_mid - curr_p) / curr_p * 100.0) if curr_p > 0 else 0.0

    sl_dist = 1.5 * atr
    sl_pct = (sl_dist / curr_p * 100.0) if curr_p > 0 else 0.0

    hard_blocks = []
    soft_notes = []

    if daily_target > 0 and daily_pnl >= daily_target:
        hard_blocks.append(f"Đã đạt mục tiêu ngày (${daily_pnl:+.2f}/${daily_target:.2f})")
    if max_daily_loss > 0 and daily_pnl <= -abs(max_daily_loss):
        hard_blocks.append(f"Chạm cầu chì lỗ ngày (${daily_pnl:+.2f} <= -${abs(max_daily_loss):.2f})")
    if sl_pct > max_sl_pct:
        hard_blocks.append(f"SL {sl_pct:.2f}% > {max_sl_pct:.1f}%")
    if leverage > max_lev:
        hard_blocks.append(f"Đòn bẩy {leverage}x > {max_lev}x")

    if atr_pct < min_atr_pct:
        soft_notes.append(f"Biến động thấp ({atr_pct:.2f}% < {min_atr_pct:.2f}%)")
    if atr_spike:
        soft_notes.append("Biến động giãn mạnh")
    if rel_vol < min_rel_vol:
        soft_notes.append(f"KL tương đối thấp ({rel_vol:.2f}x < {min_rel_vol:.2f}x)")
    if strong_trend and ema_fast < ema_slow:
        soft_notes.append(f"Xu hướng giảm mạnh (ADX {adx:.1f})")

    if hard_blocks:
        verdict = "DỪNG / CHẶN RỦI RO"
        color = "#EF4444"
        note = "Đang chạm rào cản rủi ro cứng hoặc mục tiêu lợi nhuận ngày; ưu tiên bảo toàn vốn."
    elif confluence >= 65 and rsi < rsi_cap_buy:
        verdict = "NÊN MUA"
        color = "#10B981"
        note = "Động lượng và cấu trúc nghiêng về phe mua, RSI chưa quá mua."
    elif confluence <= 35 or (ema_fast > ema_slow and rsi >= rsi_cap_buy):
        verdict = "KHÔNG NÊN MUA"
        color = "#EF4444"
        note = "Động lượng yếu hoặc RSI cao dễ mua đuổi; nên đứng ngoài chờ điểm hợp lý hơn."
    else:
        verdict = "CHỜ - QUAN SÁT"
        color = "#FACC15"
        note = "Tín hiệu chưa đủ dứt khoát; nên quan sát thêm."

    sl_price = max(curr_p - sl_dist, 0.0) if verdict != "KHÔNG NÊN MUA" else curr_p + sl_dist
    tp1_price = curr_p + 2.0 * atr if verdict != "KHÔNG NÊN MUA" else max(curr_p - 2.0 * atr, 0.0)
    tp2_price = curr_p + 3.5 * atr if verdict != "KHÔNG NÊN MUA" else max(curr_p - 3.5 * atr, 0.0)

    risk_usd = capital * (risk_pct / 100.0)
    raw_qty = (risk_usd / sl_dist) if sl_dist > 0 else 0.0
    max_notional = capital * max(leverage, 1)
    capped = (raw_qty * curr_p) > max_notional and curr_p > 0
    qty = (max_notional / curr_p) if capped else raw_qty
    margin = (qty * curr_p) / max(leverage, 1)

    soft_factor = 0.5 if soft_notes else 1.0
    suggested_qty = qty * soft_factor

    buy_price = max(min(curr_p, ema_slow) - 0.35 * atr, 0.0) if mom >= 0 else max(curr_p - 0.85 * atr, 0.0)
    sell_price = max(forecast_high, curr_p + 0.85 * atr) if mom >= 0 else max(curr_p + 0.35 * atr, 0.0)
    buy_ratio = round(float(np.clip(50.0 + 0.38 * mom, 15.0, 85.0)), 1)
    sell_ratio = round(100.0 - buy_ratio, 1)

    return {
        "symbol": symbol,
        "name": meta["name"],
        "mcap": meta["mcap"],
        "dec": dec,
        "has_real_data": True,
        "source_label": source_label,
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
        "atr_pct": round(atr_pct, 2),
        "rel_vol": round(rel_vol, 2),
        "confluence": confluence,
        "sl_pct": round(sl_pct, 2),
        "sl_price": round(sl_price, dec),
        "tp1_price": round(tp1_price, dec),
        "tp2_price": round(tp2_price, dec),
        "verdict": verdict,
        "color": color,
        "note": note,
        "hard_blocks": hard_blocks,
        "soft_notes": soft_notes,
        "risk_usd": round(risk_usd, 2),
        "qty": qty,
        "suggested_qty": suggested_qty,
        "soft_factor": soft_factor,
        "margin": margin,
    }


with st.sidebar:
    st.title("⚡ Market Overview 10s")
    selected_coin = st.selectbox("1️⃣ Cặp trọng tâm:", options=list(TOP_10_COINS.keys()), index=0)
    selected_tf = st.selectbox("2️⃣ Khung thời gian:", options=["5m", "15m", "1h", "4h", "1d"], index=1)
    auto_10s = st.toggle("Tự động cập nhật mỗi 10 giây", value=True)
    only_ok = st.checkbox("Radar chỉ hiện kèo không bị chặn cứng", value=False)
    if st.button("🔄 Quét lại ngay", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("#### 🛡️ Bộ Lọc Rủi Ro & Khối Lượng")
    max_sl_pct = st.slider("SL tối đa (%):", min_value=0.5, max_value=15.0, value=3.0, step=0.5)
    max_lev = st.slider("Đòn bẩy tối đa (x):", min_value=1, max_value=50, value=10, step=1)
    rsi_cap_buy = st.slider("Ngưỡng RSI trần chống FOMO:", min_value=55, max_value=85, value=65, step=1)
    adx_strong_lim = st.slider("Ngưỡng ADX xu hướng mạnh:", min_value=15.0, max_value=45.0, value=25.0, step=1.0)
    min_atr_pct = st.slider("ATR tối thiểu (%):", min_value=0.05, max_value=3.0, value=0.25, step=0.05)
    min_rel_vol = st.slider("KL tương đối tối thiểu (x TB):", min_value=0.1, max_value=2.5, value=0.6, step=0.1)

    st.divider()
    st.markdown("#### 💼 Vốn & Cầu Chì Ngày (UTC+7)")
    capital = st.number_input("Vốn (USDT):", min_value=10.0, max_value=10_000_000.0, value=1000.0, step=100.0)
    risk_pct = st.slider("Rủi ro / lệnh (% vốn):", min_value=0.2, max_value=10.0, value=1.5, step=0.1)
    leverage = st.slider("Đòn bẩy (x):", min_value=1, max_value=50, value=10, step=1)
    daily_target = st.number_input("Mục tiêu lãi ngày (USDT):", min_value=1.0, max_value=1_000_000.0, value=20.0, step=5.0)
    max_daily_loss = st.number_input("Cầu chì lỗ ngày tối đa (USDT):", min_value=1.0, max_value=1_000_000.0, value=30.0, step=5.0)
    daily_pnl = st.number_input("PnL đã ghi nhận hôm nay (USDT):", min_value=-100_000.0, max_value=1_000_000.0, value=0.0, step=5.0)

st.title("⚡ Bức Tranh Tổng Thể Market Tiền Mã Hóa (10s)")

interval_sec = 10 if auto_10s else None


@st.fragment(run_every=interval_sec)
def market_overview_panel(
    sym: str,
    tf: str,
    cap: float,
    r_pct: float,
    lev: int,
    sl_max: float,
    lev_max: int,
    rsi_cap: int,
    adx_lim: float,
    atr_min: float,
    vol_min: float,
    t_day: float,
    l_day: float,
    pnl_day: float,
    clean_only: bool,
):
    cg_map = fetch_coingecko_spot()
    all_res = {
        k: evaluate_coin_real(k, tf, cg_map, cap, r_pct, lev, sl_max, lev_max, rsi_cap, adx_lim, atr_min, vol_min, t_day, l_day, pnl_day)
        for k in TOP_10_COINS
    }
    valid_items = [v for v in all_res.values() if v.get("has_real_data")]
    cur = all_res[sym]
    ts_vn = now_vn().strftime("%H:%M:%S (UTC+7)")

    # BỨC TRANH TỔNG THỂ TOP 10
    n_valid = len(valid_items)
    n_buy = sum(1 for v in valid_items if v["verdict"] == "NÊN MUA")
    n_nobuy = sum(1 for v in valid_items if v["verdict"] == "KHÔNG NÊN MUA")
    n_wait = sum(1 for v in valid_items if v["verdict"] == "CHỜ - QUAN SÁT")
    n_block = sum(1 for v in valid_items if v["verdict"] == "DỪNG / CHẶN RỦI RO")
    n_clean = sum(1 for v in valid_items if not v["hard_blocks"] and not v["soft_notes"])
    avg_conf = round(float(np.mean([v["confluence"] for v in valid_items])), 1) if valid_items else 0.0
    avg_buy_ratio = round(float(np.mean([v["buy_ratio"] for v in valid_items])), 1) if valid_items else 0.0

    if pnl_day >= t_day:
        day_state = f"ĐẠT MỤC TIÊU NGÀY (${pnl_day:+.2f}/${t_day:.2f}) — Ưu tiên dừng/bảo toàn"
    elif pnl_day <= -abs(l_day):
        day_state = f"CHẠM CẦU CHÌ LỖ NGÀY (${pnl_day:+.2f}) — Dừng mở lệnh"
    else:
        day_state = f"Đang theo dõi (${pnl_day:+.2f} / Mục tiêu ${t_day:.2f} | Cầu chì lỗ -${abs(l_day):.2f})"

    st.markdown(
        f"""
        <div class="overview-box">
            <div style="display:flex; justify-content:space-between; flex-wrap:wrap; border-bottom:1px solid #1E293B; padding-bottom:6px; margin-bottom:8px;">
                <span style="font-size:16px; font-weight:700; color:#38BDF8;">BỨC TRANH TỔNG THỂ TOP 10 VỐN HÓA</span>
                <span style="color:#9CA3AF; font-size:12px;">Có dữ liệu thực: <b>{n_valid}/{len(TOP_10_COINS)} coin</b> • Nhịp 10s: <b>{ts_vn}</b></span>
            </div>
            <div>
                • Độ rộng tín hiệu: <b style="color:#10B981;">Nên mua: {n_buy}</b> &nbsp;|&nbsp;
                <b style="color:#EF4444;">Không nên mua: {n_nobuy}</b> &nbsp;|&nbsp;
                <b style="color:#FACC15;">Chờ/Quan sát: {n_wait}</b> &nbsp;|&nbsp;
                <b style="color:#F87171;">Chặn rủi ro: {n_block}</b><br>
                • Hợp lưu trung bình: <b>{avg_conf}/100</b> &nbsp;|&nbsp;
                Tỷ trọng mua trung bình: <b>{avg_buy_ratio:.1f}%</b> &nbsp;|&nbsp;
                Kèo đạt đủ lọc cứng & mềm: <b>{n_clean}/{n_valid}</b><br>
                • Trạng thái phiên ngày: <b>{day_state}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # CHI TIẾT CẶP TRỌNG TÂM
    if cur.get("has_real_data"):
        dec = cur["dec"]
        st.markdown(
            f"""
            <div class="verdict-card" style="border-left: 5px solid {cur['color']};">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
                    <span style="font-size:19px; font-weight:700; color:{cur['color']};">{sym} ({tf.upper()}) • {cur['verdict']}</span>
                    <span style="color:#9CA3AF; font-size:12px;">Hợp lưu: <b>{cur['confluence']}/100</b> • Nguồn: <b>{cur['source_label']}</b></span>
                </div>
                <div style="color:#E5E7EB; margin-top:6px;">{cur['note']}</div>
                <div style="margin-top:10px; font-size:14px;">
                    Giá: <b>{cur['curr_p']:,.{dec}f}</b> &nbsp;|&nbsp;
                    <span style="color:#EF4444; font-weight:700;">SL: {cur['sl_price']:,.{dec}f} ({cur['sl_pct']:.2f}%)</span> &nbsp;|&nbsp;
                    <span style="color:#10B981; font-weight:700;">TP1: {cur['tp1_price']:,.{dec}f}</span> &nbsp;|&nbsp;
                    <span style="color:#FACC15; font-weight:700;">TP2: {cur['tp2_price']:,.{dec}f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Giá hiện tại", f"{cur['curr_p']:,.{dec}f}", delta=f"{cur['chg_pct']:+.2f}%")
        m2.metric("Dự báo (ATR)", f"{cur['forecast_mid']:,.{dec}f}", delta=f"{cur['expected_pct']:+.2f}%")
        m3.metric("RSI / ADX", f"{cur['rsi']} / {cur['adx']}")
        m4.metric("ATR% / KL tương đối", f"{cur['atr_pct']:.2f}% / {cur['rel_vol']:.2f}x")

        qty_txt = f"{cur['suggested_qty']:,.4f}" if cur["soft_factor"] == 1.0 else f"{cur['suggested_qty']:,.4f} *(giảm 50% do lưu ý mềm; chuẩn: {cur['qty']:,.4f})*"
        st.markdown(
            f"""
            <div class="exec-box">
                <b>Khối lượng tham khảo:</b> <span style="color:#10B981; font-size:16px; font-weight:700;">{qty_txt} {sym.replace('USDT', '')}</span>
                &nbsp;|&nbsp; <b>Rủi ro lệnh:</b> ${cur['risk_usd']:,.2f}
                &nbsp;|&nbsp; <b>Ký quỹ ước tính:</b> ${cur['margin']:,.2f} ({lev}x)
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning(f"⚠️ {sym}: {cur['note']}")

    if cur["hard_blocks"]:
        st.error("🛑 **Cầu chì / Ngưỡng cứng:** " + " • ".join(cur["hard_blocks"]))
    elif cur["soft_notes"]:
        st.warning("⚠️ **Lưu ý điều kiện thị trường:** " + " • ".join(cur["soft_notes"]))
    elif cur.get("has_real_data"):
        st.success("✅ **Đạt toàn bộ bộ lọc rủi ro & khối lượng.**")

    if cur.get("has_real_data") and st.button(f"📌 Ghi nhận tín hiệu {sym} vào nhật ký"):
        st.session_state.session_log.append({
            "Giờ VN": ts_vn,
            "Cặp": sym,
            "Trạng thái": cur["verdict"],
            "Giá": cur["curr_p"],
            "SL": cur["sl_price"],
            "TP1": cur["tp1_price"],
            "KL tham khảo": round(cur["suggested_qty"], 4),
            "Rủi ro ($)": cur["risk_usd"],
        })
        st.toast(f"Đã ghi nhận {sym}")

    # CÁC TAB PHÂN TÍCH & DỮ LIỆU
    tab_radar, tab_top10, tab_news, tab_log = st.tabs([
        "📡 Radar Top 10",
        "🏆 Phân Bổ Mua / Bán Top 10",
        "📰 Tin Tức",
        "📓 Nhật Ký & CSV",
    ])

    radar_rows = []
    for k, item in all_res.items():
        if clean_only and item.get("hard_blocks"):
            continue
        if not item.get("has_real_data"):
            radar_rows.append({
                "Cặp": k,
                "Nguồn": item["source_label"],
                "Giá": "---",
                "Biến động": "---",
                "RSI": "---",
                "ADX": "---",
                "SL %": "---",
                "KL tham khảo": "---",
                "Trạng thái": item["verdict"],
                "Cảnh báo": " | ".join(item["hard_blocks"]),
            })
        else:
            radar_rows.append({
                "Cặp": k,
                "Nguồn": item["source_label"],
                "Giá": f"{item['curr_p']:,.{item['dec']}f}",
                "Biến động": f"{item['chg_pct']:+.2f}%",
                "RSI": item["rsi"],
                "ADX": item["adx"],
                "SL %": f"{item['sl_pct']:.2f}%",
                "KL tham khảo": f"{item['suggested_qty']:,.4f}",
                "Trạng thái": item["verdict"],
                "Cảnh báo": " | ".join(item["hard_blocks"] + item["soft_notes"]) or "Đạt",
            })
    df_radar = pd.DataFrame(radar_rows)

    top10_rows = []
    slot_usd = cap / max(len(TOP_10_COINS), 1)
    for idx, (k, item) in enumerate(all_res.items(), start=1):
        if not item.get("has_real_data"):
            top10_rows.append({
                "Hạng": idx,
                "Coin": f"{item['name']} ({k.replace('USDT', '')})",
                "Vốn hóa": item["mcap"],
                "Giá hiện tại": "---",
                "Giá mua": "---",
                "Giá bán": "---",
                "Tỷ trọng Mua / Bán": "---",
                "Vốn Mua / Bán": "---",
            })
        else:
            d_i = item["dec"]
            b_usd = slot_usd * (item["buy_ratio"] / 100.0)
            s_usd = slot_usd * (item["sell_ratio"] / 100.0)
            top10_rows.append({
                "Hạng": idx,
                "Coin": f"{item['name']} ({k.replace('USDT', '')})",
                "Vốn hóa": item["mcap"],
                "Giá hiện tại": f"{item['curr_p']:,.{d_i}f}",
                "Giá mua": f"{item['buy_price']:,.{d_i}f}",
                "Giá bán": f"{item['sell_price']:,.{d_i}f}",
                "Tỷ trọng Mua / Bán": f"{item['buy_ratio']:.1f}% / {item['sell_ratio']:.1f}%",
                "Vốn Mua / Bán": f"${b_usd:,.1f} / ${s_usd:,.1f}",
            })
    df_top10 = pd.DataFrame(top10_rows)

    with tab_radar:
        if df_radar.empty:
            st.info("Không có đồng coin nào thỏa mãn bộ lọc hiện tại.")
        else:
            st.dataframe(df_radar, use_container_width=True, hide_index=True)

    with tab_top10:
        st.dataframe(df_top10, use_container_width=True, hide_index=True)

    with tab_news:
        news_items = fetch_news(sym)
        if not news_items:
            st.caption("Chưa tải được bản tin RSS thực tế ở thời điểm này.")
        for n in news_items:
            tag = f" • #{sym.replace('USDT', '')}" if n.get("match") else ""
            lnk = f' — <a href="{n["link"]}" target="_blank" style="color:#38BDF8;">Nguồn</a>' if n.get("link") else ""
            st.markdown(
                f"""
                <div class="news-row">
                    <div style="font-weight:600; color:#F3F4F6; font-size:13.5px;">{n['title']}</div>
                    <div style="color:#9CA3AF; font-size:11.5px; margin-top:3px;">{n['time']}{tag}{lnk}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_log:
        if st.session_state.session_log:
            df_l = pd.DataFrame(st.session_state.session_log)
            st.dataframe(df_l, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Tải Nhật ký (.csv)",
                data=df_l.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"session_log_{now_vn().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )
        else:
            st.caption("Chưa có tín hiệu nào được ghi nhận trong phiên.")

        c1_dl, c2_dl = st.columns(2)
        with c1_dl:
            if not df_radar.empty:
                st.download_button(
                    "⬇️ Tải Radar (.csv)",
                    data=df_radar.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"radar_{now_vn().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        with c2_dl:
            st.download_button(
                "⬇️ Tải Top 10 (.csv)",
                data=df_top10.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"top10_{now_vn().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )


market_overview_panel(
    selected_coin,
    selected_tf,
    capital,
    risk_pct,
    leverage,
    max_sl_pct,
    max_lev,
    rsi_cap_buy,
    adx_strong_lim,
    min_atr_pct,
    min_rel_vol,
    daily_target,
    max_daily_loss,
    daily_pnl,
    only_ok,
)
