# ============================================================
# NEUMORPHISM — Soft UI Energy Dashboard
# Soft 3D extruded cards · Single-color palette · Tactile feel
# ============================================================

import io
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import joblib
import streamlit as st
import plotly.graph_objects as go
import streamlit.components.v1 as components

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Soft UI · Energy",
    page_icon="🫧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# NEUMORPHISM CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

    /* ---------- BASE ---------- */
    .stApp {
        background: #e0e5ec;
        color: #4a5568;
        font-family: 'Poppins', -apple-system, sans-serif;
    }

    #MainMenu, footer, header {visibility: hidden;}

    /* ---------- TYPOGRAPHY ---------- */
    h1, h2, h3, h4 {
        color: #2d3748 !important;
        font-family: 'Poppins', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.3px;
    }

    /* ---------- HEADER ---------- */
    .neu-header {
        background: #e0e5ec;
        border-radius: 30px;
        padding: 36px 40px;
        margin-bottom: 30px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow:
            12px 12px 24px rgba(163, 177, 198, 0.6),
            -12px -12px 24px rgba(255, 255, 255, 0.9);
    }

    .neu-title {
        font-family: 'Poppins', sans-serif;
        font-size: 38px;
        font-weight: 800;
        color: #2d3748;
        margin: 0;
        letter-spacing: -1px;
        line-height: 1.1;
    }

    .neu-title-accent {
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .neu-subtitle {
        color: #718096;
        font-size: 13px;
        margin-top: 10px;
        font-weight: 500;
        letter-spacing: 0.3px;
    }

    .neu-status {
        display: inline-flex;
        align-items: center;
        gap: 10px;
        background: #e0e5ec;
        padding: 8px 18px;
        border-radius: 100px;
        margin-top: 16px;
        font-size: 11px;
        font-weight: 700;
        color: #38a169;
        letter-spacing: 1px;
        text-transform: uppercase;
        box-shadow:
            inset 3px 3px 6px rgba(163, 177, 198, 0.6),
            inset -3px -3px 6px rgba(255, 255, 255, 0.9);
    }
    .neu-dot {
        width: 8px; height: 8px;
        background: #48bb78;
        border-radius: 50%;
        box-shadow: 0 0 10px #48bb78;
        animation: neuPulse 1.8s infinite;
    }
    @keyframes neuPulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50%      { transform: scale(1.3); opacity: 0.6; }
    }

    /* ---------- CLOCK ---------- */
    .neu-clock-time {
        font-family: 'Poppins', sans-serif;
        font-size: 42px;
        font-weight: 700;
        color: #2d3748;
        letter-spacing: -2px;
        line-height: 1;
        text-align: right;
    }
    .neu-clock-date {
        color: #718096;
        font-size: 12px;
        margin-top: 8px;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        text-align: right;
    }

    /* ---------- NEUMORPHIC CARD (Outer) ---------- */
    .neu-card {
        background: #e0e5ec;
        border-radius: 24px;
        padding: 26px 24px;
        height: 100%;
        transition: all 0.3s ease;
        box-shadow:
            8px 8px 16px rgba(163, 177, 198, 0.6),
            -8px -8px 16px rgba(255, 255, 255, 0.9);
        position: relative;
    }

    .neu-card:hover {
        box-shadow:
            12px 12px 24px rgba(163, 177, 198, 0.7),
            -12px -12px 24px rgba(255, 255, 255, 1);
        transform: translateY(-2px);
    }

    /* Pressed / inset variant for values */
    .neu-inset {
        background: #e0e5ec;
        border-radius: 16px;
        padding: 14px 18px;
        box-shadow:
            inset 4px 4px 8px rgba(163, 177, 198, 0.6),
            inset -4px -4px 8px rgba(255, 255, 255, 0.9);
        margin-top: 14px;
    }

    .neu-icon {
        width: 48px;
        height: 48px;
        border-radius: 14px;
        background: #e0e5ec;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        box-shadow:
            4px 4px 8px rgba(163, 177, 198, 0.6),
            -4px -4px 8px rgba(255, 255, 255, 0.9);
        margin-bottom: 18px;
    }

    .neu-label {
        font-size: 11px;
        color: #718096;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .neu-value {
        font-family: 'Poppins', sans-serif;
        font-size: 30px;
        font-weight: 700;
        color: #2d3748;
        line-height: 1;
        letter-spacing: -1px;
    }
    .neu-value-unit {
        font-size: 14px;
        color: #a0aec0;
        font-weight: 500;
        margin-left: 4px;
        letter-spacing: 0;
    }

    .neu-sub {
        font-size: 11px;
        color: #a0aec0;
        margin-top: 8px;
        font-weight: 500;
        letter-spacing: 0.3px;
    }

    /* ---------- AI CARD ---------- */
    .neu-ai {
        background: #e0e5ec;
        border-radius: 24px;
        padding: 26px;
        height: 100%;
        box-shadow:
            8px 8px 16px rgba(163, 177, 198, 0.6),
            -8px -8px 16px rgba(255, 255, 255, 0.9);
        position: relative;
        overflow: hidden;
        transition: all 0.3s;
    }
    .neu-ai::after {
        content: "";
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 4px;
        background: linear-gradient(90deg, #667eea, #764ba2, #f093fb);
        opacity: 0.85;
    }
    .neu-ai:hover {
        transform: translateY(-3px);
        box-shadow:
            12px 12px 24px rgba(163, 177, 198, 0.7),
            -12px -12px 24px rgba(255, 255, 255, 1);
    }

    /* ---------- SECTION TITLE ---------- */
    .neu-section {
        font-family: 'Poppins', sans-serif;
        font-size: 22px;
        font-weight: 700;
        color: #2d3748;
        margin: 36px 0 20px 0;
        letter-spacing: -0.5px;
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .neu-section::before {
        content: "";
        width: 12px; height: 12px;
        border-radius: 50%;
        background: #e0e5ec;
        box-shadow:
            3px 3px 6px rgba(163, 177, 198, 0.7),
            -3px -3px 6px rgba(255, 255, 255, 0.9);
    }

    /* ---------- BUTTON ---------- */
    .stButton > button {
        background: #e0e5ec;
        color: #2d3748 !important;
        border: none;
        border-radius: 16px;
        font-weight: 700;
        padding: 12px 24px;
        letter-spacing: 0.5px;
        font-size: 13px;
        font-family: 'Poppins', sans-serif;
        transition: all 0.25s;
        box-shadow:
            6px 6px 12px rgba(163, 177, 198, 0.6),
            -6px -6px 12px rgba(255, 255, 255, 0.9);
    }
    .stButton > button:hover {
        box-shadow:
            8px 8px 16px rgba(163, 177, 198, 0.75),
            -8px -8px 16px rgba(255, 255, 255, 1);
        color: #2d3748 !important;
        transform: translateY(-1px);
    }
    .stButton > button:active {
        box-shadow:
            inset 4px 4px 8px rgba(163, 177, 198, 0.6),
            inset -4px -4px 8px rgba(255, 255, 255, 0.9);
        transform: translateY(1px);
    }

    /* ---------- CHECKBOX ---------- */
    .stCheckbox label {
        color: #4a5568 !important;
        font-weight: 600;
        font-size: 13px;
    }

    /* ---------- DATAFRAME ---------- */
    .stDataFrame {
        background: #e0e5ec !important;
        border-radius: 18px !important;
        overflow: hidden;
        border: none !important;
        box-shadow:
            inset 4px 4px 10px rgba(163, 177, 198, 0.5),
            inset -4px -4px 10px rgba(255, 255, 255, 0.9);
    }

    /* ---------- EXPANDER ---------- */
    .streamlit-expanderHeader {
        background: #e0e5ec !important;
        color: #2d3748 !important;
        font-weight: 700 !important;
        border-radius: 16px !important;
        border: none !important;
        padding: 14px 22px !important;
        font-family: 'Poppins', sans-serif !important;
        box-shadow:
            6px 6px 12px rgba(163, 177, 198, 0.6),
            -6px -6px 12px rgba(255, 255, 255, 0.9) !important;
    }

    /* ---------- ALERT ---------- */
    .stAlert {
        background: #e0e5ec !important;
        border-radius: 18px !important;
        border: none !important;
        color: #4a5568 !important;
        box-shadow:
            6px 6px 12px rgba(163, 177, 198, 0.5),
            -6px -6px 12px rgba(255, 255, 255, 0.9) !important;
    }

    /* ---------- DIVIDER ---------- */
    hr {
        border-color: rgba(163, 177, 198, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# CONFIG
# ============================================================
CHANNEL_ID = "3511835"
READ_API   = "7R61DWCCX2M3BNF8"
URL = f"https://api.thingspeak.com/channels/{CHANNEL_ID}/feeds.json"

# ============================================================
# LOAD MODELS
# ============================================================
@st.cache_resource
def load_models():
    return (
        joblib.load("models/occupancy_model.pkl"),
        joblib.load("models/occupancy_features.pkl"),
        joblib.load("models/power_model.pkl"),
        joblib.load("models/power_features.pkl"),
    )

try:
    occ_model, occ_feat, pwr_model, pwr_feat = load_models()
    models_ok = True
except:
    models_ok = False

# ============================================================
# FETCH
# ============================================================
@st.cache_data(ttl=15)
def fetch(results=500):
    try:
        r = requests.get(
            URL,
            params={"api_key": READ_API, "results": results},
            timeout=15,
        )
        r.raise_for_status()
        feeds = r.json().get("feeds", [])
        if not feeds: return pd.DataFrame()
        df = pd.DataFrame(feeds)
        df["created_at"] = pd.to_datetime(df["created_at"])
        for c in [f"field{i}" for i in range(1,9)]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.rename(columns={
            "field1":"occupancy","field2":"temperature","field3":"humidity",
            "field4":"ldr","field5":"voltage1","field6":"current1",
            "field7":"power","field8":"energy_kwh"
        })
        return df.dropna(subset=["power"]).reset_index(drop=True)
    except:
        return pd.DataFrame()

def demo(n=200):
    np.random.seed(int(time.time()) % 999)
    h = np.arange(n) / 30.0
    return pd.DataFrame({
        "created_at": [datetime.now() - timedelta(seconds=20*i) for i in range(n)][::-1],
        "occupancy": np.random.randint(0, 2, n),
        "temperature": 26 + 3*np.sin(h) + np.random.randn(n)*0.3,
        "humidity": 60 - 8*np.sin(h) + np.random.randn(n)*2,
        "ldr": np.random.randint(300, 3900, n),
        "voltage1": 230 + np.random.randn(n)*2,
        "current1": 0.5 + np.random.rand(n)*1.5,
        "power": 120 + np.random.rand(n)*180,
        "energy_kwh": np.cumsum(np.random.rand(n))/500,
    })

def predict_occ(df):
    last = df.iloc[-1]
    row = {
        "hour": last["created_at"].hour,
        "dayofweek": last["created_at"].dayofweek,
        "temperature": last.get("temperature",25),
        "humidity": last.get("humidity",60),
        "ldr": last.get("ldr",2000),
        "power_lag1": df["power"].iloc[-1] if len(df)>0 else 0,
        "occ_lag1": int(df["occupancy"].iloc[-2]) if len(df)>1 else 0,
    }
    X = pd.DataFrame([{f: row.get(f,0) for f in occ_feat}])
    return int(occ_model.predict(X)[0]), float(occ_model.predict_proba(X)[0][1])

def predict_pwr(df):
    last = df.iloc[-1]
    row = {
        "hour": last["created_at"].hour,
        "dayofweek": last["created_at"].dayofweek,
        "temperature": last.get("temperature",25),
        "humidity": last.get("humidity",60),
        "ldr": last.get("ldr",2000),
        "occupancy": int(last.get("occupancy",0)),
        "power_lag1": df["power"].iloc[-1] if len(df)>0 else 0,
        "power_lag2": df["power"].iloc[-2] if len(df)>1 else 0,
        "power_roll3": df["power"].tail(3).mean() if len(df)>=3 else 0,
    }
    X = pd.DataFrame([{f: row.get(f,0) for f in pwr_feat}])
    return float(pwr_model.predict(X)[0])

# ============================================================
# HEADER
# ============================================================
st.markdown("""
<div class="neu-header">
    <div>
        <h1 class="neu-title">Soft <span class="neu-title-accent">Energy</span> UI</h1>
        <div class="neu-subtitle">Building occupancy · Real-time intelligence</div>
        <div class="neu-status">
            <span class="neu-dot"></span>
            SYSTEM ACTIVE
        </div>
    </div>
    <div>
        <div class="neu-clock-time" id="neu-clock">--:--:--</div>
        <div class="neu-clock-date" id="neu-date">---</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# LIVE CLOCK
# ============================================================
components.html("""
<script>
    function updateNeuClock() {
        const now = new Date();
        const hour = now.getHours();
        const hh = String(hour % 12 || 12).padStart(2,'0');
        const mm = String(now.getMinutes()).padStart(2,'0');
        const ss = String(now.getSeconds()).padStart(2,'0');
        const period = hour < 12 ? 'AM' : 'PM';

        try {
            const pd = window.parent.document;
            const c = pd.getElementById('neu-clock');
            const d = pd.getElementById('neu-date');
            if (c) c.textContent = hh + ':' + mm + ':' + ss + ' ' + period;

            const days = ['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'];
            const months = ['January','February','March','April','May','June',
                            'July','August','September','October','November','December'];
            if (d) d.textContent =
                days[now.getDay()] + ' · ' +
                months[now.getMonth()] + ' ' +
                String(now.getDate()).padStart(2,'0');
        } catch(e) {}
    }
    updateNeuClock();
    setInterval(updateNeuClock, 1000);
</script>
""", height=0)

# ============================================================
# CONTROLS
# ============================================================
c1, c2, c3, _ = st.columns([1, 1, 1, 4])
with c1:
    if st.button("↻ Refresh"):
        st.cache_data.clear()
        st.rerun()
with c2:
    auto = st.checkbox("Auto · 15s", value=True)
with c3:
    if models_ok:
        st.markdown("**AI** · ✅ Ready")
    else:
        st.markdown("**AI** · ❌ Not loaded")

# ============================================================
# DATA
# ============================================================
df = fetch(8000)
demo_mode = False
if df.empty or len(df) < 5:
    df = demo(200)
    demo_mode = True
    st.info("📡 Live device not detected — showing sample data.")

local_timestamps = pd.to_datetime(df["created_at"])
if local_timestamps.dt.tz is None:
    local_timestamps = local_timestamps.dt.tz_localize("Asia/Kolkata")
else:
    local_timestamps = local_timestamps.dt.tz_convert("Asia/Kolkata")

hourly_by_date = (
    df.assign(
        date=local_timestamps.dt.strftime("%Y-%m-%d"),
        hour=local_timestamps.dt.hour,
    )
    .groupby(["date", "hour"])["power"]
    .mean()
    .unstack("hour")
    .reindex(columns=range(24))
)

last = df.iloc[-1]

if models_ok:
    occ_pred, occ_prob = predict_occ(df)
    pwr_pred = predict_pwr(df)
else:
    occ_pred, occ_prob, pwr_pred = 0, 0.0, 0.0

# ============================================================
# LIVE METRICS — NEUMORPHIC
# ============================================================
st.markdown('<div class="neu-section">Live Status</div>', unsafe_allow_html=True)

k1, k2, k3, k4, k5 = st.columns(5)

def neu_card(icon, label, value, unit, sub):
    return f"""
    <div class="neu-card">
        <div class="neu-icon">{icon}</div>
        <div class="neu-label">{label}</div>
        <div class="neu-inset">
            <div class="neu-value">{value}<span class="neu-value-unit">{unit}</span></div>
        </div>
        <div class="neu-sub">{sub}</div>
    </div>
    """

occ_txt = "Occupied" if int(last["occupancy"]) else "Empty"

k1.markdown(neu_card("👤", "Presence", occ_txt, "", "PIR sensor"), unsafe_allow_html=True)
k2.markdown(neu_card("⚡", "Power", f"{last['power']:.0f}", "W", "Live load"), unsafe_allow_html=True)
k3.markdown(neu_card("🌡️", "Warmth", f"{last['temperature']:.1f}", "°C", "DHT11"), unsafe_allow_html=True)
k4.markdown(neu_card("💧", "Moisture", f"{last['humidity']:.0f}", "%", "DHT11"), unsafe_allow_html=True)
k5.markdown(neu_card("🔋", "Energy", f"{last['energy_kwh']:.3f}", "kWh", "Total"), unsafe_allow_html=True)

# ============================================================
# AI PREDICTIONS
# ============================================================
st.markdown('<div class="neu-section">AI Predictions</div>', unsafe_allow_html=True)

p1, p2, p3 = st.columns(3)

with p1:
    st.markdown(f"""
    <div class="neu-ai">
        <div class="neu-label">🔮 Next Occupancy</div>
        <div class="neu-inset">
            <div class="neu-value" style="font-size:26px;">{'Someone' if occ_pred else 'No one'}</div>
        </div>
        <div class="neu-sub">{occ_prob*100:.0f}% confidence</div>
    </div>
    """, unsafe_allow_html=True)

with p2:
    delta = pwr_pred - float(last["power"])
    arrow = "↑" if delta >= 0 else "↓"
    st.markdown(f"""
    <div class="neu-ai">
        <div class="neu-label">📈 Predicted Power</div>
        <div class="neu-inset">
            <div class="neu-value" style="font-size:26px;">{pwr_pred:.0f}<span class="neu-value-unit">W</span></div>
        </div>
        <div class="neu-sub">{arrow} {abs(delta):.0f} W expected</div>
    </div>
    """, unsafe_allow_html=True)

with p3:
    if occ_pred and pwr_pred > 150:
        msg = "Anticipate load"
    elif occ_pred:
        msg = "Steady rhythm"
    else:
        msg = "Quiet period"
    st.markdown(f"""
    <div class="neu-ai">
        <div class="neu-label">💡 Recommendation</div>
        <div class="neu-inset">
            <div class="neu-value" style="font-size:22px;">{msg}</div>
        </div>
        <div class="neu-sub">AI-powered insight</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# CHARTS
# ============================================================
st.markdown('<div class="neu-section">Analytics</div>', unsafe_allow_html=True)

def neu_chart(fig, title):
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(color="#2d3748", size=14, family="Poppins", weight=600),
            x=0, xanchor="left"
        ),
        paper_bgcolor="#e0e5ec",
        plot_bgcolor="#e0e5ec",
        font=dict(color="#4a5568", family="Poppins", size=11),
        xaxis=dict(
            gridcolor="rgba(163, 177, 198, 0.25)",
            zeroline=False,
            linecolor="rgba(163, 177, 198, 0.4)",
            tickfont=dict(color="#718096", size=10)
        ),
        yaxis=dict(
            gridcolor="rgba(163, 177, 198, 0.25)",
            zeroline=False,
            linecolor="rgba(163, 177, 198, 0.4)",
            tickfont=dict(color="#718096", size=10)
        ),
        margin=dict(l=20, r=20, t=50, b=20),
        height=300,
        showlegend=False,
        hoverlabel=dict(
            bgcolor="#e0e5ec",
            font_size=11,
            font_color="#2d3748",
            bordercolor="rgba(163, 177, 198, 0.5)",
            font_family="Poppins"
        )
    )
    return fig

c1, c2 = st.columns(2)

with c1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["created_at"], y=df["power"],
        mode="lines",
        line=dict(color="#667eea", width=3, shape="spline", smoothing=1.3),
        fill="tozeroy",
        fillcolor="rgba(102, 126, 234, 0.12)"
    ))
    st.plotly_chart(neu_chart(fig, "⚡ Power Trend"), use_container_width=True)

with c2:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["created_at"], y=df["temperature"],
        mode="lines", name="Temperature",
        line=dict(color="#ed8936", width=2.5, shape="spline", smoothing=1.3)
    ))
    fig.add_trace(go.Scatter(
        x=df["created_at"], y=df["humidity"],
        mode="lines", name="Humidity",
        line=dict(color="#4299e1", width=2.5, shape="spline", smoothing=1.3)
    ))
    st.plotly_chart(neu_chart(fig, "🌡️ Climate"), use_container_width=True)

c3, c4 = st.columns(2)

with c3:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["created_at"], y=df["ldr"],
        mode="lines",
        line=dict(color="#ecc94b", width=2.5, shape="spline", smoothing=1.3),
        fill="tozeroy",
        fillcolor="rgba(236, 201, 75, 0.12)"
    ))
    st.plotly_chart(neu_chart(fig, "💡 Light Level"), use_container_width=True)

with c4:
    hourly = (
        df.assign(hour=local_timestamps.dt.hour)
        .groupby("hour")["power"]
        .mean()
        .reset_index()
    )
    fig = go.Figure(go.Bar(
        x=hourly["hour"], y=hourly["power"],
        marker=dict(
            color=hourly["power"],
            colorscale=[[0, "#c3dafe"], [0.5, "#667eea"], [1, "#764ba2"]],
            line=dict(width=0)
        )
    ))
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(24)),
        ticktext=[f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}" for hour in range(24)]
    )
    st.plotly_chart(neu_chart(fig, "📊 Average Power by Hour"), use_container_width=True)

st.markdown('<div class="neu-section">Compare Average Power by Date</div>', unsafe_allow_html=True)
hour_labels = [
    f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"
    for hour in range(24)
]
fig = go.Figure(go.Heatmap(
    z=hourly_by_date.to_numpy(),
    x=hour_labels,
    y=hourly_by_date.index,
    colorscale=[[0, "#c3dafe"], [0.5, "#667eea"], [1, "#764ba2"]],
    colorbar=dict(title="Power (W)"),
    hovertemplate="Date: %{y}<br>Hour: %{x}<br>Average power: %{z:.1f} W<extra></extra>",
))
st.plotly_chart(
    neu_chart(fig, "📅 Hourly Power Comparison Across Dates"),
    use_container_width=True,
)

# ============================================================
# BOTTOM
# ============================================================
b1, b2 = st.columns([1, 2])

with b1:
    occ_counts = df["occupancy"].value_counts().rename({0:"Empty", 1:"Occupied"})
    fig = go.Figure(go.Pie(
        labels=occ_counts.index, values=occ_counts.values, hole=0.68,
        marker=dict(
            colors=["#cbd5e0", "#667eea"],
            line=dict(color="#e0e5ec", width=4)
        ),
        textinfo="label+percent",
        textfont=dict(color="#2d3748", size=12, family="Poppins", weight=600)
    ))
    st.plotly_chart(neu_chart(fig, "🥧 Occupancy Balance"), use_container_width=True)

with b2:
    st.markdown("**📋 Summary**")
    stats = pd.DataFrame({
        "Metric": ["Avg Power","Peak Power","Avg Temp","Avg Humidity","Records"],
        "Value":  [
            f"{df['power'].mean():.1f} W",
            f"{df['power'].max():.1f} W",
            f"{df['temperature'].mean():.1f} °C",
            f"{df['humidity'].mean():.1f} %",
            f"{len(df)}"
        ]
    })
    st.dataframe(stats, use_container_width=True, hide_index=True)

# ============================================================
# RAW DATA
# ============================================================
with st.expander("📂 View raw telemetry"):
    excel_buffer = io.BytesIO()
    telemetry_export = df.copy()
    telemetry_export["created_at"] = local_timestamps.dt.tz_localize(None)
    comparison_export = hourly_by_date.rename(columns={
        hour: hour_labels[hour] for hour in range(24)
    }).rename_axis("Date").reset_index()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        telemetry_export.to_excel(writer, index=False, sheet_name="Telemetry")
        comparison_export.to_excel(writer, index=False, sheet_name="Hourly Comparison")
    excel_buffer.seek(0)
    st.download_button(
        "Download Excel (readings + comparison)",
        data=excel_buffer,
        file_name=f"energy_telemetry_{datetime.now():%Y%m%d_%H%M%S}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    if demo_mode:
        st.caption("The workbook contains sample data because live ThingSpeak data was unavailable.")
    else:
        st.caption(f"Export includes {len(df)} recent ThingSpeak readings and their hourly averages by date.")
    st.dataframe(df.tail(30), use_container_width=True)

# ============================================================
# FOOTER
# ============================================================
st.markdown(f"""
<div style="text-align:center; color:#a0aec0; padding:50px 0 20px 0; font-size:11px;
            font-weight:600; letter-spacing:1px;
            border-top:1px solid rgba(163, 177, 198, 0.3); margin-top:50px;
            font-family:'Poppins', sans-serif;">
    {datetime.now().strftime('%A, %d %B %Y · %I:%M %p')}
    &nbsp;·&nbsp; {'SAMPLE DATA' if demo_mode else 'LIVE DATA'}
    &nbsp;·&nbsp; ESP32 · ML · STREAMLIT
</div>
""", unsafe_allow_html=True)

# ============================================================
# AUTO REFRESH
# ============================================================
if auto:
    time.sleep(15)
    st.rerun()
