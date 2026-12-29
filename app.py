from pathlib import Path
import base64
from io import BytesIO

import numpy as np
import plotly.graph_objects as go
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="AeroViz | A350 Simulator",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM COCKPIT / GLASSMORPHISM CSS ---
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0f1c2e 0%, #070b14 60%, #05080f 100%);
        color: #e2e8f0;
    }
    header[data-testid="stHeader"] { background: transparent; }
    section[data-testid="stSidebar"] {
        background: rgba(11, 18, 32, 0.88);
        border-right: 1px solid rgba(56, 189, 248, 0.16);
    }
    .hero-wrap {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1.05rem 1.4rem;
        border-radius: 16px;
        background: linear-gradient(120deg, rgba(14, 165, 233, 0.16), rgba(99, 102, 241, 0.10));
        border: 1px solid rgba(56, 189, 248, 0.25);
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #e0f2fe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.15;
    }
    .hero-sub { font-size: 0.9rem; color: #94a3b8; margin-top: 0.25rem; }
    .status-pill {
        padding: 0.5rem 1.1rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .status-ok {
        color: #4ade80;
        background: rgba(34, 197, 94, 0.14);
        border: 1px solid rgba(74, 222, 128, 0.45);
        box-shadow: 0 0 18px rgba(34, 197, 94, 0.25);
    }
    .status-warn {
        color: #fbbf24;
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(251, 191, 36, 0.45);
        box-shadow: 0 0 18px rgba(245, 158, 11, 0.25);
    }
    .status-stall {
        color: #f87171;
        background: rgba(239, 68, 68, 0.18);
        border: 1px solid rgba(248, 113, 113, 0.55);
        box-shadow: 0 0 22px rgba(239, 68, 68, 0.35);
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.68);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 0.85rem 1rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(56, 189, 248, 0.45);
        transform: translateY(-2px);
    }
    div[data-testid="stMetricLabel"] { color: #94a3b8 !important; font-weight: 600; font-size: 0.82rem; }
    div[data-testid="stMetricValue"] { color: #f8fafc !important; font-weight: 700; }
    .panel-label {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #7dd3fc;
        margin: 0.4rem 0 0.2rem 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- PHYSICS ENGINE ---
def isa_density(altitude_m: float) -> float:
    rho_0, t_0, lapse, g, r = 1.225, 288.15, 0.0065, 9.80665, 287.05
    t = max(t_0 - lapse * altitude_m, 216.65)
    return rho_0 * (t / t_0) ** ((g / (r * lapse)) - 1.0)

AIRFOIL_SPECS = {
    "A350-900 (Supercritical Wing)": {"alpha_0": -2.2, "alpha_crit": 15.5, "cd_0": 0.017, "cl_max_post": 1.25},
    "A350-1000 (Extended Wing)": {"alpha_0": -2.5, "alpha_crit": 15.0, "cd_0": 0.018, "cl_max_post": 1.28},
}

def aero_coeffs(alpha_deg: float, profile_name: str):
    spec = AIRFOIL_SPECS[profile_name]
    alpha_0, alpha_crit, cd_0 = spec["alpha_0"], spec["alpha_crit"], spec["cd_0"]
    a0 = 0.095
    alpha_rad = np.radians(alpha_deg)

    blend = 1.0 / (1.0 + np.exp(1.15 * (abs(alpha_deg) - alpha_crit)))
    cl_attached = a0 * (alpha_deg - alpha_0)
    cl_post = spec["cl_max_post"] * np.sin(2.0 * alpha_rad)
    cl = blend * cl_attached + (1.0 - blend) * cl_post

    cd_attached = cd_0 + 0.032 * (cl ** 2)
    cd_post = 1.35 * (np.sin(alpha_rad) ** 2) + cd_0
    cd = blend * cd_attached + (1.0 - blend) * cd_post

    if alpha_deg >= alpha_crit:
        state = "STALLED"
    elif alpha_deg >= alpha_crit - 2.5:
        state = "PRE-STALL"
    else:
        state = "ATTACHED"

    return cl, cd, state, alpha_crit

@st.cache_data
def load_transparent_aircraft(image_path: str, tint_rgb: tuple[int, int, int]) -> tuple[str, float]:
    img = Image.open(image_path).convert("RGBA")
    arr = np.array(img, dtype=np.uint8)

    # Remove near-white background pixels
    r, g, b, _ = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
    is_bg = (r > 235) & (g > 235) & (b > 235)
    arr[is_bg, 3] = 0

    # Tint dark linework so it pops on the dark tunnel
    fg = arr[:, :, 3] > 0
    arr[fg, 0] = tint_rgb[0]
    arr[fg, 1] = tint_rgb[1]
    arr[fg, 2] = tint_rgb[2]

    cleaned = Image.fromarray(arr, mode="RGBA")
    aspect = cleaned.height / max(cleaned.width, 1)
    buf = BytesIO()
    cleaned.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", aspect

# --- SIDEBAR CONTROLS ---
st.sidebar.markdown("### 🎛️ Flight Controls")
profile = st.sidebar.selectbox("Aircraft Variant", list(AIRFOIL_SPECS.keys()), index=0)
alpha = st.sidebar.slider("Angle of Attack α (°)", -6.0, 26.0, 4.0, 0.5)
airspeed = st.sidebar.slider("Airspeed V (m/s)", 50, 260, 140, 5)
altitude = st.sidebar.slider("Altitude h (m)", 0, 12000, 3000, 250)
area_s = st.sidebar.slider("Reference Wing Area S (m²)", 200, 500, 442, 2)

st.sidebar.divider()
st.sidebar.markdown("### Visual Overlays")
show_vectors = st.sidebar.checkbox("Force Vectors (L & D)", value=True)
show_wake = st.sidebar.checkbox("Separation Wake", value=True)
show_streams = st.sidebar.checkbox("Flow Streamlines", value=True)

# --- COMPUTE ---
rho = isa_density(altitude)
q = 0.5 * rho * (airspeed ** 2)
cl, cd, state, alpha_crit = aero_coeffs(alpha, profile)
lift = q * area_s * cl
drag = q * area_s * cd
ld = lift / drag if abs(drag) > 1e-6 else 0.0

if state == "STALLED":
    pill_html = '<span class="status-pill status-stall">⚠ Stall Active</span>'
    tint = (248, 113, 113)
elif state == "PRE-STALL":
    pill_html = '<span class="status-pill status-warn">△ Near Stall</span>'
    tint = (251, 191, 36)
else:
    pill_html = '<span class="status-pill status-ok">● Attached Flow</span>'
    tint = (226, 232, 240)

# --- HERO HEADER ---
st.markdown(
    f"""
    <div class="hero-wrap">
        <div>
            <div class="hero-title">AeroViz · Airbus A350 Wind Tunnel</div>
            <div class="hero-sub">Real-time pitch & aerodynamic telemetry · {profile} · α<sub>crit</sub> = {alpha_crit:.1f}°</div>
        </div>
        <div>{pill_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- TELEMETRY HUD ---
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Lift (L)", f"{lift / 1e3:,.1f} kN", f"Cl {cl:+.2f}")
m2.metric("Drag (D)", f"{drag / 1e3:,.1f} kN", f"Cd {cd:.3f}", delta_color="inverse")
m3.metric("Glide Ratio (L/D)", f"{ld:.1f}")
m4.metric("Air Density (ρ)", f"{rho:.3f} kg/m³", f"{rho / 1.225 * 100:.0f}% ISA")
m5.metric("Dynamic Pressure (q)", f"{q / 1e3:,.1f} kPa")

st.write("")

# --- SIMULATOR CANVASES ---
col_tunnel, col_curves = st.columns([1.4, 1.0], gap="medium")

with col_tunnel:
    st.markdown('<div class="panel-label">Live A350 Pitch & Flow View</div>', unsafe_allow_html=True)
    fig = go.Figure()

    if show_streams:
        xs = np.linspace(-1.25, 1.25, 65)
        stream_color = "rgba(248, 113, 113, 0.30)" if state == "STALLED" else "rgba(125, 211, 252, 0.32)"
        for y0 in np.linspace(-0.62, 0.62, 11):
            bump = np.exp(-((xs + 0.05) ** 2) / 0.28)
            deflection = (0.08 if y0 >= 0 else -0.05) * np.exp(-abs(y0) * 2.8) * bump
            turbulence = 0.03 * np.sin(11 * xs) * (xs > 0.2) if (state == "STALLED" and y0 > 0) else 0.0
            downwash = 0.07 * np.sin(np.radians(alpha)) * (xs > 0.15) * (xs - 0.15) if state != "STALLED" else 0.0
            ys = y0 + deflection - downwash + turbulence
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines",
                line=dict(color=stream_color, width=1.4),
                hoverinfo="skip", showlegend=False,
            ))

    if show_wake and state != "ATTACHED":
        wake_spread = 0.48 if state == "STALLED" else 0.20
        fig.add_trace(go.Scatter(
            x=[0.65, 1.28, 1.28, 0.65],
            y=[0.05, 0.05 + wake_spread, 0.05 - wake_spread, 0.05],
            fill="toself",
            fillcolor="rgba(239, 68, 68, 0.20)" if state == "STALLED" else "rgba(245, 158, 11, 0.15)",
            line=dict(width=0),
            hoverinfo="skip", showlegend=False,
        ))

    base_dir = Path(__file__).parent
    candidates = [
        base_dir / "assets" / "assets350.png",
        base_dir / "assets350.png",
        base_dir / "assets" / "a350.png",
    ]
    img_path = next((p for p in candidates if p.exists()), None)

    if img_path is not None:
        data_uri, aspect = load_transparent_aircraft(str(img_path), tint)
        width = 2.05
        height = width * aspect
        pitch_rad = np.radians(alpha)
        dy_pitch = 0.45 * np.sin(pitch_rad)
        fig.add_layout_image(
            dict(
                source=data_uri,
                xref="x",
                yref="y",
                x=-width / 2,
                y=height / 2 + dy_pitch,
                sizex=width,
                sizey=height,
                sizing="stretch",
                opacity=0.96,
                layer="above",
            )
        )
    else:
        st.warning("Place `assets350.png` inside `aeroviz` or `aeroviz/assets` to display it.")

    if show_vectors:
        l_len = float(np.clip(lift / 4.5e6, -0.55, 0.58))
        d_len = float(np.clip(drag / 6.0e5, 0.12, 0.85))

        fig.add_annotation(
            x=0, y=l_len, ax=0, ay=0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowwidth=4, arrowcolor="#4ade80",
        )
        fig.add_annotation(
            x=0.05, y=l_len, text=f"<b>L {lift / 1e3:,.0f} kN</b>",
            showarrow=False, xanchor="left", font=dict(color="#4ade80", size=12),
        )

        fig.add_annotation(
            x=d_len, y=0, ax=0, ay=0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowwidth=4, arrowcolor="#fb923c",
        )
        fig.add_annotation(
            x=d_len, y=-0.08, text=f"<b>D {drag / 1e3:,.0f} kN</b>",
            showarrow=False, xanchor="left", font=dict(color="#fb923c", size=12),
        )

    fig.update_layout(
        paper_bgcolor="rgba(15, 23, 42, 0.65)",
        plot_bgcolor="rgba(7, 11, 20, 0.85)",
        xaxis=dict(range=[-1.25, 1.25], visible=False),
        yaxis=dict(range=[-0.72, 0.72], visible=False, scaleanchor="x", scaleratio=1),
        height=445,
        margin=dict(l=8, r=8, t=8, b=8),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

with col_curves:
    st.markdown('<div class="panel-label">Aerodynamic Curves</div>', unsafe_allow_html=True)
    alphas = np.linspace(-6, 26, 180)
    curve_data = [aero_coeffs(a, profile) for a in alphas]
    cls = [d[0] for d in curve_data]
    cds = [d[1] for d in curve_data]

    tab_cl, tab_polar = st.tabs(["Lift Curve (Cl vs α)", "Drag Polar (Cl vs Cd)"])

    with tab_cl:
        fig_cl = go.Figure()
        fig_cl.add_trace(go.Scatter(
            x=alphas, y=cls, mode="lines",
            line=dict(color="#38bdf8", width=3),
            fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.10)", name="Cl",
        ))
        fig_cl.add_vline(
            x=alpha_crit, line_dash="dash", line_color="#f87171",
            annotation_text=f"α_crit ({alpha_crit}°)", annotation_font_color="#f87171",
        )
        fig_cl.add_trace(go.Scatter(
            x=[alpha], y=[cl], mode="markers",
            marker=dict(size=14, color="#ef4444" if state == "STALLED" else "#4ade80", line=dict(color="#ffffff", width=2)),
            name="Operating point",
        ))
        fig_cl.update_layout(
            paper_bgcolor="rgba(15, 23, 42, 0.65)",
            plot_bgcolor="rgba(7, 11, 20, 0.85)",
            xaxis=dict(title="Angle of Attack α (deg)", gridcolor="rgba(148,163,184,0.12)"),
            yaxis=dict(title="Lift Coefficient Cl", gridcolor="rgba(148,163,184,0.12)"),
            height=385,
            margin=dict(l=12, r=12, t=18, b=12),
            showlegend=False,
        )
        st.plotly_chart(fig_cl, use_container_width=True)

    with tab_polar:
        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(
            x=cds, y=cls, mode="lines",
            line=dict(color="#a78bfa", width=3),
            fill="tozeroy", fillcolor="rgba(167, 139, 250, 0.10)", name="Polar",
        ))
        fig_p.add_trace(go.Scatter(
            x=[cd], y=[cl], mode="markers",
            marker=dict(size=14, color="#ef4444" if state == "STALLED" else "#4ade80", line=dict(color="#ffffff", width=2)),
            name="Operating point",
        ))
        fig_p.update_layout(
            paper_bgcolor="rgba(15, 23, 42, 0.65)",
            plot_bgcolor="rgba(7, 11, 20, 0.85)",
            xaxis=dict(title="Drag Coefficient Cd", gridcolor="rgba(148,163,184,0.12)"),
            yaxis=dict(title="Lift Coefficient Cl", gridcolor="rgba(148,163,184,0.12)"),
            height=385,
            margin=dict(l=12, r=12, t=18, b=12),
            showlegend=False,
        )
        st.plotly_chart(fig_p, use_container_width=True)
