from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

st.set_page_config(
    page_title="Forex Market Assistant - Capital & Lot Calculator",
    page_icon="💱",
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
    .assistant-box {
        background-color: #05070A;
        border: 1px solid #2A2E39;
        border-radius: 8px;
        padding: 18px 20px;
        font-family: 'Consolas', 'Courier New', monospace;
        color: #E5E7EB;
        margin-top: 10px;
    }
    .assistant-title {
        color: #38BDF8;
        font-size: 17px;
        font-weight: 700;
        border-bottom: 1px solid #1F2937;
        padding-bottom: 8px;
        margin-bottom: 12px;
    }
    .lot-box {
        background-color: #0B1320;
        border: 1px solid #1E3A5F;
        border-radius: 8px;
        padding: 14px 18px;
        margin-top: 12px;
        color: #E2E8F0;
    }
</style>
""",
    unsafe_allow_html=True,
)

FOREX_PAIRS = {
    "XAUUSD (Vàng / USD)": {"base": "XAU", "quote": "USD", "pip": 0.1, "dec": 2, "spread_pips": 18.0},
    "EURUSD": {"base": "EUR", "quote": "USD", "pip": 0.0001, "dec": 5, "spread_pips": 1.2},
    "AUDUSD": {"base": "AUD", "quote": "USD", "pip": 0.0001, "dec": 5, "spread_pips": 1.4},
    "GBPUSD": {"base": "GBP", "quote": "USD", "pip": 0.0001, "dec": 5, "spread_pips": 1.6},
    "USDJPY": {"base": "USD", "quote": "JPY", "pip": 0.01, "dec": 3, "spread_pips": 1.5},
    "USDCAD": {"base": "USD", "quote": "CAD", "pip": 0.0001, "dec": 5, "spread_pips": 1.8},
}


def calculate_position_size(
    pair_key: str,
    capital_usd: float,
    risk_pct: float,
    entry_price: float,
    sl_price: float,
) -> dict:
  """Tính số tiền rủi ro ($) và khối lượng (lot chuẩn) theo khoảng cách Entry - SL."""
  risk_usd = max(0.0, capital_usd * (risk_pct / 100.0))
  sl_dist = abs(entry_price - sl_price)
  if sl_dist <= 0 or entry_price <= 0 or risk_usd <= 0:
    return {
        "risk_usd": round(risk_usd, 2),
        "sl_dist": 0.0,
        "sl_pips": 0.0,
        "lot_std": 0.0,
        "lot_cent": 0.0,
    }

  meta = FOREX_PAIRS[pair_key]
  pip_size = meta["pip"]
  sl_pips = sl_dist / pip_size

  if pair_key.startswith("XAUUSD"):
    # 1 lot vàng = 100 oz -> biến động $1/oz = $100/lot
    usd_per_lot_for_dist = sl_dist * 100.0
  elif meta["quote"] == "USD":
    # 1 lot forex quote USD = 100,000 đơn vị -> 1 pip (0.0001) = $10/lot
    usd_per_lot_for_dist = sl_pips * 10.0
  else:
    # Quy đổi xấp xỉ cho cặp có quote không phải USD (VD: USDJPY, USDCAD)
    pip_val_in_quote = sl_pips * (1000.0 if meta["quote"] == "JPY" else 10.0)
    usd_per_lot_for_dist = pip_val_in_quote / entry_price

  lot_std = risk_usd / usd_per_lot_for_dist if usd_per_lot_for_dist > 0 else 0.0
  lot_std_rounded = round(float(np.clip(lot_std, 0.01, 100.0)), 2)
  # Tài khoản Cent (100 cent = $1) quy ước lot cent tương ứng
  lot_cent_rounded = round(lot_std_rounded * 100.0, 2)

  return {
      "risk_usd": round(risk_usd, 2),
      "sl_dist": round(sl_dist, meta["dec"]),
      "sl_pips": round(sl_pips, 1),
      "lot_std": lot_std_rounded,
      "lot_cent": lot_cent_rounded,
  }


# ==========================================
# 1. LẤY DỮ LIỆU OHLCV FOREX & DỰ PHÒNG AN TOÀN
# ==========================================
def _generate_forex_fallback(pair_key: str, bars: int = 120, step_scale: float = 0.004) -> pd.DataFrame:
  meta = FOREX_PAIRS[pair_key]
  base_map = {
      "XAUUSD (Vàng / USD)": 2650.0,
      "EURUSD": 1.0850,
      "AUDUSD": 0.6580,
      "GBPUSD": 1.2720,
      "USDJPY": 152.40,
      "USDCAD": 1.3920,
  }
  seed = sum(ord(c) for c in pair_key) + int(step_scale * 1000)
  rng = np.random.default_rng(seed)
  start_p = base_map.get(pair_key, 1.0)
  rets = rng.normal(0.0001, step_scale, size=bars)
  closes = start_p * np.cumprod(1 + rets)
  opens = np.roll(closes, 1)
  opens[0] = start_p
  highs = np.maximum(opens, closes) * (1 + rng.uniform(0.0005, step_scale * 1.2, size=bars))
  lows = np.minimum(opens, closes) * (1 - rng.uniform(0.0005, step_scale * 1.2, size=bars))
  vols = rng.integers(500, 12000, size=bars)
  times = pd.date_range(end=datetime.now(), periods=bars, freq="h")
  dec = meta["dec"]
  return pd.DataFrame({
      "time": times,
      "open": np.round(opens, dec),
      "high": np.round(highs, dec),
      "low": np.round(lows, dec),
      "close": np.round(closes, dec),
      "volume": vols,
  })


@st.cache_data(ttl=90)
def fetch_forex_ohlc(pair_key: str, tf: str = "H1", bars: int = 120) -> pd.DataFrame:
  meta = FOREX_PAIRS[pair_key]
  fsym = meta["base"]
  tsym = meta["quote"]

  tf_config = {
      "M5": ("histominute", 5, 0.0015),
      "M15": ("histominute", 15, 0.0022),
      "M30": ("histominute", 30, 0.0028),
      "H1": ("histohour", 1, 0.0038),
      "H4": ("histohour", 4, 0.0065),
      "D1": ("histoday", 1, 0.0110),
  }
  endpoint, agg, fallback_scale = tf_config.get(tf, ("histohour", 1, 0.0038))
  url = f"https://min-api.cryptocompare.com/data/v2/{endpoint}?fsym={fsym}&tsym={tsym}&limit={bars}&aggregate={agg}"

  try:
    resp = requests.get(url, timeout=8)
    resp.raise_for_status()
    rows = resp.json().get("Data", {}).get("Data", [])
    if rows:
      df = pd.DataFrame({
          "time": [datetime.fromtimestamp(int(r["time"])) for r in rows],
          "open": [float(r["open"]) for r in rows],
          "high": [float(r["high"]) for r in rows],
          "low": [float(r["low"]) for r in rows],
          "close": [float(r["close"]) for r in rows],
          "volume": [float(r.get("volumefrom") or r.get("volumeto") or 100.0) for r in rows],
      })
      df = df[df["close"] > 0].reset_index(drop=True)
      if len(df) >= 20:
        return df.tail(bars).reset_index(drop=True)
  except Exception:
    pass

  return _generate_forex_fallback(pair_key, bars=bars, step_scale=fallback_scale)


# ==========================================
# 2. TÍNH CHỈ BÁO KỸ THUẬT ĐA KHUNG & TRỢ LÝ MARKET
# ==========================================
def compute_forex_tf_metrics(df: pd.DataFrame, pair_key: str) -> dict:
  meta = FOREX_PAIRS[pair_key]
  dec = meta["dec"]
  pip = meta["pip"]
  spread_pips = meta["spread_pips"]

  if df is None or len(df) < 16:
    return {
        "RSI": 50,
        "ADX": 20,
        "ATR": round(pip * 25, dec),
        "MA": "SIDEWAY",
        "VOLUME": "VỪA",
        "LIQUIDITY": "ỔN ĐỊNH",
        "SPREAD": f"{spread_pips:.1f}",
        "BULL_SCORE": 0.5,
    }

  d = df.copy().reset_index(drop=True)
  close = d["close"].astype(float)
  high = d["high"].astype(float)
  low = d["low"].astype(float)
  vol = d["volume"].astype(float)

  delta = close.diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  rs = gain / loss.replace(0, np.nan)
  rsi_s = 100 - (100 / (1 + rs))
  rsi = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0

  tr = pd.concat(
      [(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
      axis=1,
  ).max(axis=1)
  atr_s = tr.ewm(alpha=1 / 14, adjust=False).mean()
  atr = float(atr_s.iloc[-1]) if pd.notna(atr_s.iloc[-1]) else pip * 20

  up_m = high.diff()
  down_m = -low.diff()
  plus_dm = np.where((up_m > down_m) & (up_m > 0), up_m, 0.0)
  minus_dm = np.where((down_m > up_m) & (down_m > 0), down_m, 0.0)
  atr_sm = atr_s.replace(0, np.nan)
  plus_di = 100 * (pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_sm)
  minus_di = 100 * (pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_sm)
  dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(20.0)
  adx_s = dx.ewm(alpha=1 / 14, adjust=False).mean()
  adx = float(adx_s.iloc[-1]) if pd.notna(adx_s.iloc[-1]) else 20.0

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
  elif avg_v > 0 and cur_v <= avg_v * 0.75:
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
  score = float(np.clip(score, 0.05, 0.95))

  return {
      "RSI": int(round(rsi)),
      "ADX": int(round(adx)),
      "ATR": round(atr, dec),
      "MA": ma_str,
      "VOLUME": vol_str,
      "LIQUIDITY": liq_str,
      "SPREAD": f"{spread_pips:.1f}",
      "BULL_SCORE": score,
  }


def render_forex_assistant_board(pair_key: str, capital_usd: float, risk_pct: float):
  meta = FOREX_PAIRS[pair_key]
  dec = meta["dec"]
  tfs = ["M5", "M15", "M30", "H1", "H4", "D1"]
  weights = {"M5": 0.10, "M15": 0.15, "M30": 0.15, "H1": 0.25, "H4": 0.20, "D1": 0.15}

  tf_dfs = {tf: fetch_forex_ohlc(pair_key, tf=tf, bars=100) for tf in tfs}
  metrics = {tf: compute_forex_tf_metrics(tf_dfs[tf], pair_key) for tf in tfs}

  curr_p = float(tf_dfs["H1"]["close"].iloc[-1]) if not tf_dfs["H1"].empty else 0.0
  bull_pct = round(sum(metrics[tf]["BULL_SCORE"] * weights[tf] for tf in tfs) * 100, 1)
  bear_pct = round(100.0 - bull_pct, 1)

  h1_adx = metrics["H1"]["ADX"]
  h1_atr = metrics["H1"]["ATR"]

  has_setup = False
  entry = curr_p
  sl = curr_p

  if bull_pct >= 60 and h1_adx >= 22:
    has_setup = True
    state = "XU HƯỚNG TĂNG (PHE MUA ƯU THẾ)"
    adv1 = "Đa khung ưu tiên phe Mua, cấu trúc động lượng hỗ trợ kịch bản tăng."
    adv2 = "Khuyến nghị: Canh nhịp hồi về hỗ trợ / EMA20 khung M15-H1 để vào BUY."
    entry = round(curr_p, dec)
    sl = round(entry - 1.5 * h1_atr, dec)
    tp1 = round(entry + 2.0 * h1_atr, dec)
    tp2 = round(entry + 3.5 * h1_atr, dec)
    entry_str = f"BUY {pair_key.split()[0]} @ {entry:,.{dec}f}"
    sl_str, tp1_str, tp2_str = f"{sl:,.{dec}f}", f"{tp1:,.{dec}f}", f"{tp2:,.{dec}f}"
  elif bear_pct >= 60 and h1_adx >= 22:
    has_setup = True
    state = "XU HƯỚNG GIẢM (PHE BÁN ƯU THẾ)"
    adv1 = "Áp lực bán chiếm ưu thế trên các khung thời gian chủ đạo."
    adv2 = "Khuyến nghị: Canh nhịp hồi lên vùng kháng cự / EMA20 để vào SELL."
    entry = round(curr_p, dec)
    sl = round(entry + 1.5 * h1_atr, dec)
    tp1 = round(entry - 2.0 * h1_atr, dec)
    tp2 = round(entry - 3.5 * h1_atr, dec)
    entry_str = f"SELL {pair_key.split()[0]} @ {entry:,.{dec}f}"
    sl_str, tp1_str, tp2_str = f"{sl:,.{dec}f}", f"{tp1:,.{dec}f}", f"{tp2:,.{dec}f}"
  else:
    state = "TRANH CHẤP / SIDEWAY"
    adv1 = "Thị trường mất xu hướng rõ ràng, Phe Mua/Bán đang giằng co."
    adv2 = "Khuyến nghị: Đứng ngoài quan sát cấu trúc mới hoặc giao dịch Scalping tại biên Range."
    entry_str, sl_str, tp1_str, tp2_str = "Đang quét...", "---", "---", "---"

  row_specs = [
      ("• 1. RSI", "RSI"),
      ("• 2. ADX", "ADX"),
      ("• 3. ATR", "ATR"),
      ("• 4. MA", "MA"),
      ("• 5. VOLUME", "VOLUME"),
      ("• 6. LIQUIDITY", "LIQUIDITY"),
      ("• 7. SPREAD (pips)", "SPREAD"),
  ]
  rows_html = ""
  for label, key in row_specs:
    tds = ""
    for tf in tfs:
      val = metrics[tf][key]
      color = "#E5E7EB"
      if key == "RSI":
        color = "#00C853" if val >= 55 else ("#FF3B30" if val <= 40 else "#E5E7EB")
      elif key == "ADX":
        color = "#00C853" if val >= 25 else "#9CA3AF"
      elif key in ("MA", "LIQUIDITY"):
        color = "#00C853" if val in ("TĂNG", "BREAK ĐỈNH") else ("#FF3B30" if val in ("GIẢM", "PHÁ ĐÁY") else "#E5E7EB")
      elif key == "VOLUME":
        color = "#00C853" if val == "MẠNH" else ("#FACC15" if val == "YẾU" else "#E5E7EB")
      elif key == "SPREAD":
        color = "#FF3B30"
      tds += f"<td style='padding:5px 10px; color:{color}; font-weight:600;'>{val}</td>"
    rows_html += f"<tr><td style='padding:5px 10px; color:#D1D5DB;'>{label}</td>{tds}</tr>"

  ths = "".join(f"<th style='padding:6px 10px; color:#F59E0B; text-align:left;'>{tf}</th>" for tf in tfs)

  st.markdown(
      f"""
      <div class="assistant-box">
        <div class="assistant-title">TRỢ LÝ MARKET - {pair_key.split()[0]} - {datetime.now().strftime('%d.%m.%Y')}</div>
        <table style="width:100%; border-collapse:collapse; margin-bottom:14px;">
          <thead><tr><th style="text-align:left; padding:6px 10px;">CHỈ SỐ</th>{ths}</tr></thead>
          <tbody>{rows_html}</tbody>
        </table>
        <div style="border-top:1px solid #1F2937; padding-top:10px; line-height:1.7;">
          <div style="color:#FACC15; font-weight:700;">🔥 TỈ LỆ : PHE MUA {bull_pct}% &nbsp;|&nbsp; PHE BÁN {bear_pct}%</div>
          <div style="color:#FACC15; font-weight:700;">⚖️ TRẠNG THÁI: {state}</div>
          <div style="color:#D1D5DB; font-size:13px; margin-top:4px;">• {adv1}</div>
          <div style="color:#D1D5DB; font-size:13px;">• {adv2}</div>
          <div style="color:#D1D5DB; font-size:13px;">• Chỉ giao dịch Scalping tại biên của vùng Range.</div>
          <div style="margin-top:10px; font-weight:700; color:#F9FAFB;">ENTRY: {entry_str}</div>
          <div style="color:#FF3B30; font-weight:700;">SL: {sl_str}</div>
          <div style="color:#00C853; font-weight:700;">TP1: {tp1_str}</div>
          <div style="color:#FACC15; font-weight:700;">TP2: {tp2_str}</div>
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )

  # Khối tính khối lượng theo vốn nhập vào
  sl_ref = sl if has_setup else round(curr_p - 1.5 * h1_atr, dec)
  lot_info = calculate_position_size(pair_key, capital_usd, risk_pct, curr_p, sl_ref)

  st.markdown(
      f"""
      <div class="lot-box">
        <div style="font-weight:700; color:#38BDF8; margin-bottom:6px;">
          💼 TÍNH KHỐI LƯỢNG THEO VỐN (${capital_usd:,.2f} | Rủi ro {risk_pct:.1f}% = ${lot_info['risk_usd']:,.2f})
        </div>
        <div>
          • Khoảng cách SL tham chiếu: <b>{lot_info['sl_dist']:.{dec}f}</b> ({lot_info['sl_pips']:.1f} pips)<br>
          • Khối lượng đề xuất (Tài khoản USD chuẩn): <b style="color:#00C853; font-size:16px;">{lot_info['lot_std']:.2f} Lot</b><br>
          • Quy đổi tương đương (Tài khoản Cent): <b style="color:#FACC15;">{lot_info['lot_cent']:.2f} Cent Lot</b>
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )


# ==========================================
# 3. BIỂU ĐỒ NẾN PLOTLY FOREX
# ==========================================
def render_forex_chart(df: pd.DataFrame, pair_key: str, tf: str, show_ema: bool = True):
  if df is None or df.empty:
    st.info("Chưa có dữ liệu biểu đồ.")
    return

  dec = FOREX_PAIRS[pair_key]["dec"]
  d = df.copy().sort_values("time").reset_index(drop=True)
  d["EMA20"] = d["close"].ewm(span=20, adjust=False).mean()
  d["EMA50"] = d["close"].ewm(span=50, adjust=False).mean()

  vol_colors = [
      "rgba(0, 200, 83, 0.55)" if c >= o else "rgba(255, 59, 48, 0.55)"
      for c, o in zip(d["close"], d["open"])
  ]

  fig = make_subplots(
      rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.74, 0.26]
  )
  fig.add_trace(
      go.Candlestick(
          x=d["time"], open=d["open"], high=d["high"], low=d["low"], close=d["close"],
          name="Giá",
          increasing=dict(line=dict(color="#00C853", width=1.2), fillcolor="#00C853"),
          decreasing=dict(line=dict(color="#FF3B30", width=1.2), fillcolor="#FF3B30"),
      ),
      row=1, col=1,
  )
  if show_ema and len(d) >= 5:
    fig.add_trace(go.Scatter(x=d["time"], y=d["EMA20"], mode="lines", name="EMA 20", line=dict(color="#38BDF8", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["time"], y=d["EMA50"], mode="lines", name="EMA 50", line=dict(color="#F59E0B", width=1.6)), row=1, col=1)
  fig.add_trace(go.Bar(x=d["time"], y=d["volume"], name="Tick Volume", marker_color=vol_colors), row=2, col=1)

  last_c = float(d["close"].iloc[-1])
  prev_c = float(d["close"].iloc[-2]) if len(d) >= 2 else last_c
  l_col = "#00C853" if last_c >= prev_c else "#FF3B30"
  fig.add_hline(
      y=last_c, line_dash="dot", line_width=1.2, line_color=l_col,
      annotation_text=f" {last_c:,.{dec}f} ", annotation_position="right",
      annotation_font=dict(color="#FFFFFF", size=11), annotation_bgcolor=l_col,
      row=1, col=1,
  )

  fig.update_layout(
      title=dict(text=f"<b>{pair_key}</b> • Khung {tf}", font=dict(size=15, color="#F3F4F6"), x=0.01),
      template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
      height=430, margin=dict(l=12, r=68, t=42, b=15), hovermode="x unified",
      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
      xaxis_rangeslider_visible=False, xaxis2_rangeslider_visible=False,
  )
  for r in [1, 2]:
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", row=r, col=1)
  fig.update_yaxes(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.06)", row=1, col=1)
  fig.update_yaxes(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.04)", row=2, col=1)
  st.plotly_chart(fig, use_container_width=True)


# ==========================================
# SIDEBAR & GIAO DIỆN CHÍNH
# ==========================================
with st.sidebar:
  st.title("💱 Forex Terminal")
  st.caption(f"Cập nhật: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")
  if st.button("🔄 Quét lại dữ liệu Forex", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

  st.divider()
  selected_pair = st.selectbox("Chọn cặp tiền / Vàng:", options=list(FOREX_PAIRS.keys()), index=0)
  chart_tf = st.selectbox("Khung thời gian biểu đồ:", options=["M5", "M15", "M30", "H1", "H4", "D1"], index=3)
  show_ema = st.checkbox("Hiển thị EMA 20 & EMA 50", value=True)

  st.divider()
  st.markdown("#### 💼 Quản Trị Vốn & Khối Lượng")
  capital_usd = st.number_input(
      "Vốn tài khoản (USD):",
      min_value=1.0,
      max_value=10_000_000.0,
      value=1000.0,
      step=50.0,
  )
  risk_pct = st.slider(
      "Rủi ro mỗi lệnh (% vốn):",
      min_value=0.1,
      max_value=10.0,
      value=1.0,
      step=0.1,
  )

st.title("💱 Web App Phân Tích Forex & Trợ Lý Market Đa Khung Thời Gian")

df_chart = fetch_forex_ohlc(selected_pair, tf=chart_tf, bars=120)
dec_p = FOREX_PAIRS[selected_pair]["dec"]

if not df_chart.empty:
  cur_val = float(df_chart["close"].iloc[-1])
  prev_val = float(df_chart["close"].iloc[-2]) if len(df_chart) >= 2 else cur_val
  chg_val = cur_val - prev_val
  chg_pct = (chg_val / prev_val * 100.0) if prev_val else 0.0

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Cặp giao dịch", selected_pair)
  m2.metric("Giá hiện tại", f"{cur_val:,.{dec_p}f}", delta=f"{chg_val:+.{dec_p}f} ({chg_pct:+.2f}%)")
  m3.metric("Vốn / Rủi ro lệnh", f"${capital_usd:,.0f}", delta=f"{risk_pct:.1f}% (${capital_usd*risk_pct/100:,.2f})")
  m4.metric("Spread tham chiếu", f"{FOREX_PAIRS[selected_pair]['spread_pips']:.1f} pips")

render_forex_chart(df_chart, selected_pair, chart_tf, show_ema=show_ema)
st.markdown("---")
render_forex_assistant_board(selected_pair, capital_usd=capital_usd, risk_pct=risk_pct)
