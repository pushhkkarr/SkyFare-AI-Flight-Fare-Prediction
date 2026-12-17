"""Interactive Streamlit Web Application (visionOS-Inspired Liquid Glass UI)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_preprocessing import STOPS_MAPPING
from src.prediction import (
    FlightFareValidationError,
    load_metadata,
    load_model,
    predict_fare,
)

ASSETS_DIR = Path("assets")

CITY_CODES = {
    "Banglore": "BLR",
    "Chennai": "MAA",
    "Delhi": "DEL",
    "Kolkata": "CCU",
    "Mumbai": "BOM",
    "Cochin": "COK",
    "Hyderabad": "HYD",
}

KNOWN_TRAINING_CORRIDORS = {
    ("Delhi", "Cochin"),
    ("Kolkata", "Banglore"),
    ("Banglore", "Delhi"),
    ("Mumbai", "Hyderabad"),
    ("Chennai", "Kolkata"),
}

NAV_ITEMS = [
    "Flight Estimator",
    "Model & Data Insights",
    "Methodology",
]

NAV_LABELS = {
    "Flight Estimator": "✈️  Flight Estimator",
    "Model & Data Insights": "📊  Model & Data Insights",
    "Methodology": "🧭  Methodology",
}

PRESETS: Dict[str, Dict[str, Any]] = {
    "IndiGo · BLR → DEL (Non-stop)": {
        "airline": "IndiGo",
        "source": "Banglore",
        "destination": "Delhi",
        "journey_date": dt.date(2019, 3, 24),
        "dep_time": dt.time(22, 20),
        "arr_time": dt.time(1, 10),
        "next_day": True,
        "stops": "non-stop",
        "dur_hours": 2,
        "dur_mins": 50,
        "additional_info": "No info",
    },
    "Jet Airways · DEL → COK (2 Stops)": {
        "airline": "Jet Airways",
        "source": "Delhi",
        "destination": "Cochin",
        "journey_date": dt.date(2019, 6, 9),
        "dep_time": dt.time(9, 25),
        "arr_time": dt.time(4, 25),
        "next_day": True,
        "stops": "2 stops",
        "dur_hours": 19,
        "dur_mins": 0,
        "additional_info": "No info",
    },
    "SpiceJet · BOM → HYD (Budget)": {
        "airline": "SpiceJet",
        "source": "Mumbai",
        "destination": "Hyderabad",
        "journey_date": dt.date(2019, 5, 15),
        "dep_time": dt.time(10, 20),
        "arr_time": dt.time(11, 50),
        "next_day": False,
        "stops": "non-stop",
        "dur_hours": 1,
        "dur_mins": 30,
        "additional_info": "No check-in baggage included",
    },
    "Jet Business · BLR → DEL (Premium)": {
        "airline": "Jet Airways Business",
        "source": "Banglore",
        "destination": "Delhi",
        "journey_date": dt.date(2019, 3, 1),
        "dep_time": dt.time(5, 45),
        "arr_time": dt.time(11, 25),
        "next_day": False,
        "stops": "1 stop",
        "dur_hours": 5,
        "dur_mins": 40,
        "additional_info": "Business class",
    },
}


@st.cache_resource(show_spinner="Loading trained prediction model...")
def get_cached_model() -> Any:
    """Load and cache the persisted Extra Trees pipeline."""
    return load_model()


@st.cache_data
def get_cached_metadata() -> Dict[str, Any]:
    """Load and cache model metadata and dropdown options."""
    return load_metadata()


def apply_preset(preset_name: str) -> None:
    """Populate persisted form state and widget keys from a chosen sample preset."""
    preset = PRESETS[preset_name]
    if "flight_form" not in st.session_state:
        st.session_state["flight_form"] = {}
    for key, value in preset.items():
        st.session_state["flight_form"][key] = value
        st.session_state[key] = value
    st.session_state["active_nav"] = "Flight Estimator"


def sync_duration_from_times() -> None:
    """Compute flight duration hours and minutes from departure and arrival times."""
    dep_t: dt.time = st.session_state.dep_time
    arr_t: dt.time = st.session_state.arr_time
    next_day: bool = st.session_state.next_day

    dep_total = dep_t.hour * 60 + dep_t.minute
    arr_total = arr_t.hour * 60 + arr_t.minute
    if next_day or arr_total <= dep_total:
        arr_total += 24 * 60
        st.session_state.next_day = True
    diff = arr_total - dep_total
    st.session_state.dur_hours = diff // 60
    st.session_state.dur_mins = diff % 60
    if "flight_form" in st.session_state:
        st.session_state["flight_form"]["next_day"] = st.session_state.next_day
        st.session_state["flight_form"]["dur_hours"] = st.session_state.dur_hours
        st.session_state["flight_form"]["dur_mins"] = st.session_state.dur_mins


def init_session_state(metadata: Dict[str, Any]) -> None:
    """Initialize default form and navigation state on first page load."""
    if "flight_form" not in st.session_state:
        st.session_state["flight_form"] = dict(PRESETS["IndiGo · BLR → DEL (Non-stop)"])
    if "active_nav" not in st.session_state:
        st.session_state["active_nav"] = "Flight Estimator"
    cats = metadata.get("feature_categories", {})
    if cats.get("Airline") and st.session_state["flight_form"]["airline"] not in cats["Airline"]:
        st.session_state["flight_form"]["airline"] = cats["Airline"][0]


def hydrate_form_widgets() -> None:
    """Restore form widget keys from persisted flight_form when returning from another tab."""
    for key, value in st.session_state["flight_form"].items():
        if key not in st.session_state:
            st.session_state[key] = value


def persist_form_widgets() -> None:
    """Save current form widget values so switching tabs preserves user inputs."""
    for key in PRESETS["IndiGo · BLR → DEL (Non-stop)"]:
        if key in st.session_state:
            st.session_state["flight_form"][key] = st.session_state[key]


def inject_liquid_glass_css() -> None:
    """Inject visionOS / macOS-inspired translucent Liquid Glass CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

        :root {
            --glass-bg: rgba(255, 255, 255, 0.045);
            --glass-bg-soft: rgba(255, 255, 255, 0.032);
            --glass-bg-hover: rgba(255, 255, 255, 0.07);
            --glass-border: rgba(255, 255, 255, 0.12);
            --glass-border-strong: rgba(255, 255, 255, 0.20);
            --glass-specular: inset 0 1px 0 rgba(255, 255, 255, 0.20);
            --glass-shadow: 0 18px 48px rgba(0, 0, 0, 0.36);
            --text-main: #F8FAFC;
            --text-muted: #94A3B8;
            --text-soft: #CBD5E1;
            --accent-blue: #3B82F6;
            --accent-violet: #8B5CF6;
            --accent-cyan: #22D3EE;
        }

        html, body, [class*="css"] {
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif;
            color: var(--text-main);
        }

        /* =========================================================
           ATMOSPHERIC DEPTH CANVAS
           ========================================================= */
        .stApp {
            background-color: #050812;
            background-image:
                radial-gradient(ellipse 68% 50% at 14% 8%, rgba(56, 189, 248, 0.18) 0%, transparent 62%),
                radial-gradient(ellipse 58% 48% at 88% 14%, rgba(139, 92, 246, 0.20) 0%, transparent 62%),
                radial-gradient(ellipse 52% 44% at 52% 58%, rgba(37, 99, 235, 0.12) 0%, transparent 65%),
                radial-gradient(ellipse 60% 42% at 24% 92%, rgba(6, 182, 212, 0.12) 0%, transparent 60%);
            background-attachment: fixed;
            overflow-x: hidden;
        }

        /* Ambient Floating Light Orbs behind Glass Surfaces */
        .stApp::before,
        .stApp::after {
            content: "";
            position: fixed;
            pointer-events: none;
            border-radius: 50%;
            filter: blur(85px);
            z-index: 0;
            opacity: 0.42;
            animation: ambientDrift 24s ease-in-out infinite alternate;
        }
        .stApp::before {
            width: 440px;
            height: 440px;
            top: -110px;
            left: 16%;
            background: radial-gradient(circle, rgba(59, 130, 246, 0.55) 0%, rgba(34, 211, 238, 0.15) 60%, transparent 100%);
        }
        .stApp::after {
            width: 480px;
            height: 480px;
            bottom: -140px;
            right: 10%;
            background: radial-gradient(circle, rgba(139, 92, 246, 0.48) 0%, rgba(59, 130, 246, 0.12) 60%, transparent 100%);
            animation-delay: -11s;
        }

        @keyframes ambientDrift {
            0%   { transform: translate3d(0px, 0px, 0) scale(1); }
            50%  { transform: translate3d(28px, 18px, 0) scale(1.06); }
            100% { transform: translate3d(-18px, 28px, 0) scale(0.97); }
        }

        @keyframes fadeSlideUp {
            from { opacity: 0; transform: translateY(12px) scale(0.992); }
            to   { opacity: 1; transform: translateY(0) scale(1); }
        }

        @keyframes softFade {
            from { opacity: 0; }
            to   { opacity: 1; }
        }

        header[data-testid="stHeader"] {
            background: rgba(5, 8, 18, 0.25) !important;
            backdrop-filter: blur(18px) saturate(150%);
            -webkit-backdrop-filter: blur(18px) saturate(150%);
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        }

        .main .block-container {
            position: relative;
            z-index: 1;
            padding-top: 2.1rem;
            padding-bottom: 3.5rem;
            max-width: 1140px;
        }

        /* =========================================================
           FLOATING GLASS SIDEBAR
           ========================================================= */
        section[data-testid="stSidebar"] {
            background: rgba(255, 255, 255, 0.026) !important;
            backdrop-filter: blur(30px) saturate(175%);
            -webkit-backdrop-filter: blur(30px) saturate(175%);
            border-right: 1px solid rgba(255, 255, 255, 0.10) !important;
            box-shadow: 12px 0 40px rgba(0, 0, 0, 0.28);
        }
        section[data-testid="stSidebar"] > div {
            background: transparent !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding: 1.5rem 1.05rem 2rem 1.05rem;
        }

        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            margin-bottom: 1.05rem;
        }
        .sidebar-orb {
            width: 38px;
            height: 38px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.15rem;
            background: linear-gradient(145deg, rgba(59, 130, 246, 0.24), rgba(139, 92, 246, 0.18));
            border: 1px solid rgba(255, 255, 255, 0.18);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.25), 0 8px 20px rgba(0, 0, 0, 0.22);
        }
        .sidebar-brand-title {
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .sidebar-brand-sub {
            font-size: 0.74rem;
            color: #94A3B8;
        }

        .sidebar-float-card {
            background: rgba(255, 255, 255, 0.038);
            backdrop-filter: blur(20px) saturate(160%);
            -webkit-backdrop-filter: blur(20px) saturate(160%);
            border: 1px solid rgba(255, 255, 255, 0.10);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14), 0 8px 22px rgba(0, 0, 0, 0.18);
            border-radius: 16px;
            padding: 0.68rem 0.85rem;
            margin-bottom: 0.5rem;
            transition: background 0.22s ease, border-color 0.22s ease, transform 0.22s ease;
        }
        .sidebar-float-card:hover {
            background: rgba(255, 255, 255, 0.06);
            border-color: rgba(255, 255, 255, 0.18);
            transform: translateY(-1px);
        }
        .sidebar-card-label {
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            font-weight: 600;
        }
        .sidebar-card-value {
            font-size: 0.98rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-top: 0.14rem;
        }
        .sidebar-hairline {
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.12), transparent);
            margin: 0.85rem 0;
        }
        .sidebar-disclaimer {
            background: rgba(56, 189, 248, 0.055);
            border: 1px solid rgba(125, 211, 252, 0.16);
            border-radius: 15px;
            padding: 0.72rem 0.85rem;
            font-size: 0.77rem;
            line-height: 1.48;
            color: #CBD5E1;
            margin: 0.35rem 0 0.2rem 0;
        }

        /* =========================================================
           HERO SECTION — TRANSLUCENT FLOATING GLASS
           ========================================================= */
        .hero-glass {
            position: relative;
            overflow: hidden;
            background: rgba(255, 255, 255, 0.038);
            backdrop-filter: blur(28px) saturate(180%);
            -webkit-backdrop-filter: blur(28px) saturate(180%);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 28px;
            padding: 2.25rem 2.4rem 2.1rem 2.4rem;
            margin-bottom: 1.5rem;
            box-shadow:
                0 22px 55px rgba(0, 0, 0, 0.34),
                inset 0 1px 0 rgba(255, 255, 255, 0.24),
                inset 0 -1px 0 rgba(255, 255, 255, 0.04);
            animation: softFade 0.45s ease-out;
        }
        /* Subtle ambient lighting behind hero content */
        .hero-glass::before {
            content: "";
            position: absolute;
            top: -55%;
            left: -10%;
            width: 65%;
            height: 175%;
            background: radial-gradient(circle, rgba(59, 130, 246, 0.16) 0%, transparent 65%);
            pointer-events: none;
        }
        .hero-glass::after {
            content: "";
            position: absolute;
            top: -45%;
            right: -8%;
            width: 55%;
            height: 165%;
            background: radial-gradient(circle, rgba(139, 92, 246, 0.15) 0%, transparent 65%);
            pointer-events: none;
        }
        .hero-top {
            position: relative;
            z-index: 1;
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 1.25rem;
        }
        .hero-emblem {
            flex-shrink: 0;
            width: 58px;
            height: 58px;
            border-radius: 18px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.65rem;
            background: linear-gradient(145deg, rgba(255, 255, 255, 0.11), rgba(255, 255, 255, 0.03));
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid rgba(255, 255, 255, 0.20);
            box-shadow:
                0 12px 28px rgba(0, 0, 0, 0.28),
                inset 0 1px 0 rgba(255, 255, 255, 0.28);
            transition: transform 0.3s ease;
        }
        .hero-glass:hover .hero-emblem {
            transform: translateY(-2px) rotate(-3deg);
        }
        .hero-eyebrow {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #7DD3FC;
            margin-bottom: 0.45rem;
        }
        .hero-title {
            font-size: clamp(1.9rem, 3.3vw, 2.75rem);
            font-weight: 800;
            letter-spacing: -0.032em;
            line-height: 1.08;
            margin: 0 0 0.55rem 0;
            background: linear-gradient(100deg, #FFFFFF 0%, #E2E8F0 58%, #BAE6FD 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-subtitle {
            font-size: 1.02rem;
            font-weight: 400;
            color: #CBD5E1;
            line-height: 1.58;
            max-width: 720px;
            margin: 0 0 1.35rem 0;
        }
        .badge-row {
            position: relative;
            z-index: 1;
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }
        .glass-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: rgba(255, 255, 255, 0.048);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.13);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16);
            padding: 0.38rem 0.9rem;
            border-radius: 999px;
            font-size: 0.81rem;
            font-weight: 500;
            color: #CBD5E1;
            transition: all 0.22s ease;
        }
        .glass-badge:hover {
            background: rgba(255, 255, 255, 0.085);
            border-color: rgba(125, 211, 252, 0.38);
            transform: translateY(-1px);
        }
        .glass-badge strong {
            color: #FFFFFF;
            font-weight: 600;
        }

        /* =========================================================
           FLOATING PILL NAVIGATION (st.segmented_control)
           ========================================================= */
        div[data-testid="stSegmentedControl"],
        div[data-testid="stSegmentedControl"] > div,
        div[data-testid="stSegmentedControl"] [data-baseweb="button-group"] {
            border-radius: 999px !important;
        }
        div[data-testid="stSegmentedControl"] {
            background: rgba(255, 255, 255, 0.042) !important;
            backdrop-filter: blur(24px) saturate(175%) !important;
            -webkit-backdrop-filter: blur(24px) saturate(175%) !important;
            border: 1px solid rgba(255, 255, 255, 0.13) !important;
            padding: 0.34rem !important;
            box-shadow:
                0 12px 32px rgba(0, 0, 0, 0.28),
                inset 0 1px 0 rgba(255, 255, 255, 0.18) !important;
            margin-bottom: 1.45rem !important;
        }
        div[data-testid="stSegmentedControl"] [data-baseweb="button-group"],
        div[data-testid="stSegmentedControl"] [role="radiogroup"] {
            background: transparent !important;
            border: none !important;
            gap: 0.35rem !important;
        }
        div[data-testid="stSegmentedControl"] button {
            border-radius: 999px !important;
            border: 1px solid transparent !important;
            background: transparent !important;
            color: #94A3B8 !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            padding: 0.58rem 1.2rem !important;
            transition: all 0.26s cubic-bezier(0.22, 1, 0.36, 1) !important;
            box-shadow: none !important;
        }
        div[data-testid="stSegmentedControl"] button:hover {
            color: #F8FAFC !important;
            background: rgba(255, 255, 255, 0.06) !important;
            border-color: rgba(255, 255, 255, 0.10) !important;
        }
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.28), rgba(139, 92, 246, 0.24)) !important;
            border: 1px solid rgba(147, 197, 253, 0.40) !important;
            color: #FFFFFF !important;
            box-shadow:
                0 6px 20px rgba(59, 130, 246, 0.22),
                inset 0 1px 0 rgba(255, 255, 255, 0.30) !important;
        }

        /* =========================================================
           SINGLE FLOATING GLASS PANELS (st.container(border=True))
           ========================================================= */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(255, 255, 255, 0.04) !important;
            backdrop-filter: blur(26px) saturate(175%) !important;
            -webkit-backdrop-filter: blur(26px) saturate(175%) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 26px !important;
            padding: 1.5rem 1.7rem 1.55rem 1.7rem !important;
            box-shadow:
                0 18px 46px rgba(0, 0, 0, 0.30),
                inset 0 1px 0 rgba(255, 255, 255, 0.18) !important;
            margin-bottom: 1.2rem !important;
            transition: border-color 0.25s ease, box-shadow 0.25s ease !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: rgba(255, 255, 255, 0.18) !important;
            box-shadow:
                0 22px 54px rgba(0, 0, 0, 0.36),
                inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
        }

        .glass-section-label {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 0.15rem 0 0.85rem 0;
        }
        .glass-section-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.01em;
        }
        .glass-section-chip {
            font-size: 0.72rem;
            font-weight: 600;
            color: #93C5FD;
            background: rgba(59, 130, 246, 0.10);
            border: 1px solid rgba(147, 197, 253, 0.22);
            padding: 0.2rem 0.68rem;
            border-radius: 999px;
        }
        .glass-hairline {
            height: 1px;
            background: linear-gradient(90deg, rgba(255,255,255,0.03), rgba(255,255,255,0.12), rgba(255,255,255,0.03));
            margin: 1.25rem 0 1.1rem 0;
        }

        /* =========================================================
           INTEGRATED TRANSLUCENT FORM INPUTS
           ========================================================= */
        label[data-testid="stWidgetLabel"] p {
            color: #CBD5E1 !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            letter-spacing: 0.01em;
            margin-bottom: 0.2rem !important;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-testid="stDateInput"] > div > div,
        div[data-testid="stTimeInput"] > div > div {
            background: rgba(255, 255, 255, 0.045) !important;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.11) !important;
            border-radius: 14px !important;
            color: #F8FAFC !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
            transition: border-color 0.22s ease, background 0.22s ease, box-shadow 0.22s ease !important;
        }
        div[data-baseweb="select"] > div:hover,
        div[data-baseweb="input"] > div:hover,
        div[data-testid="stDateInput"] > div > div:hover,
        div[data-testid="stTimeInput"] > div > div:hover {
            background: rgba(255, 255, 255, 0.075) !important;
            border-color: rgba(147, 197, 253, 0.36) !important;
        }
        div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="input"] > div:focus-within {
            background: rgba(255, 255, 255, 0.08) !important;
            border-color: rgba(96, 165, 250, 0.65) !important;
            box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.18), inset 0 1px 0 rgba(255, 255, 255, 0.14) !important;
        }
        div[data-baseweb="select"] svg {
            color: #94A3B8 !important;
            opacity: 0.78;
        }
        div[data-testid="stNumberInput"] button {
            border-radius: 999px !important;
            background: rgba(255, 255, 255, 0.05) !important;
            border: 1px solid rgba(255, 255, 255, 0.09) !important;
            color: #E2E8F0 !important;
            transition: background 0.18s ease !important;
        }
        div[data-testid="stNumberInput"] button:hover {
            background: rgba(255, 255, 255, 0.12) !important;
        }

        /* =========================================================
           PILL BUTTONS (ALL MAJOR ACTIONS)
           ========================================================= */
        div[data-testid="stButton"] > button,
        div[data-testid="stFormSubmitButton"] > button {
            border-radius: 999px !important;
            font-weight: 600 !important;
            letter-spacing: 0.01em !important;
            min-height: 2.75rem !important;
            padding: 0.55rem 1.35rem !important;
            transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }

        /* Secondary & Sidebar Translucent Glass Pills */
        div[data-testid="stButton"] > button[kind="secondary"] {
            background: rgba(255, 255, 255, 0.045) !important;
            backdrop-filter: blur(16px) saturate(160%);
            -webkit-backdrop-filter: blur(16px) saturate(160%);
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            color: #E2E8F0 !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14), 0 6px 18px rgba(0, 0, 0, 0.18) !important;
        }
        div[data-testid="stButton"] > button[kind="secondary"]:hover {
            background: rgba(255, 255, 255, 0.095) !important;
            border-color: rgba(125, 211, 252, 0.42) !important;
            color: #FFFFFF !important;
            transform: translateY(-1px);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.24), 0 10px 24px rgba(59, 130, 246, 0.16) !important;
        }
        div[data-testid="stButton"] > button[kind="secondary"]:active {
            transform: scale(0.98) !important;
        }

        /* Primary Prediction CTA Pill (Blue-to-Violet with subtle luminous shadow) */
        div[data-testid="stButton"] > button[kind="primary"] {
            background: linear-gradient(135deg, #3B82F6 0%, #5B5CE6 54%, #8B5CF6 100%) !important;
            border: 1px solid rgba(224, 242, 254, 0.36) !important;
            color: #FFFFFF !important;
            font-size: 1.03rem !important;
            font-weight: 700 !important;
            min-height: 3.3rem !important;
            box-shadow:
                0 12px 32px rgba(79, 70, 229, 0.34),
                0 2px 10px rgba(56, 189, 248, 0.18),
                inset 0 1px 0 rgba(255, 255, 255, 0.38) !important;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #4F8FF7 0%, #6D6DF0 54%, #996CF8 100%) !important;
            border-color: rgba(224, 242, 254, 0.56) !important;
            transform: translateY(-2px);
            box-shadow:
                0 16px 40px rgba(99, 102, 241, 0.42),
                0 4px 18px rgba(56, 189, 248, 0.24),
                inset 0 1px 0 rgba(255, 255, 255, 0.46) !important;
        }
        div[data-testid="stButton"] > button[kind="primary"]:active {
            transform: scale(0.986) !important;
            box-shadow: 0 8px 20px rgba(79, 70, 229, 0.30) !important;
        }

        /* =========================================================
           FLOATING GLASS CONFIRMATION RESULT CARD
           ========================================================= */
        .fare-result-glass {
            position: relative;
            overflow: hidden;
            background: rgba(255, 255, 255, 0.048);
            backdrop-filter: blur(28px) saturate(185%);
            -webkit-backdrop-filter: blur(28px) saturate(185%);
            border: 1px solid rgba(147, 197, 253, 0.28);
            border-radius: 26px;
            padding: 1.9rem 2.15rem;
            margin-top: 1.3rem;
            margin-bottom: 0.9rem;
            box-shadow:
                0 24px 56px rgba(0, 0, 0, 0.38),
                inset 0 1px 0 rgba(255, 255, 255, 0.26),
                inset 0 -1px 0 rgba(255, 255, 255, 0.04);
            animation: fadeSlideUp 0.42s cubic-bezier(0.22, 1, 0.36, 1);
        }
        .fare-result-glass::before {
            content: "";
            position: absolute;
            top: -50%;
            right: -12%;
            width: 55%;
            height: 170%;
            background: radial-gradient(circle, rgba(56, 189, 248, 0.14) 0%, rgba(59, 130, 246, 0.06) 45%, transparent 72%);
            pointer-events: none;
        }
        .fare-top-row {
            position: relative;
            z-index: 1;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.35rem;
        }
        .fare-kicker {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.13em;
            color: #7DD3FC;
        }
        .fare-model-pill {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16);
            border-radius: 999px;
            padding: 0.24rem 0.82rem;
            font-size: 0.76rem;
            font-weight: 600;
            color: #E0F2FE;
        }
        .fare-price-main {
            position: relative;
            z-index: 1;
            font-size: clamp(2.45rem, 4.8vw, 3.6rem);
            font-weight: 800;
            letter-spacing: -0.035em;
            line-height: 1.06;
            margin: 0.3rem 0 1.05rem 0;
            background: linear-gradient(100deg, #FFFFFF 0%, #E0F2FE 65%, #93C5FD 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .fare-currency {
            font-size: 1.05rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            -webkit-text-fill-color: #93C5FD;
            margin-left: 0.4rem;
            vertical-align: middle;
        }
        .itinerary-strip {
            position: relative;
            z-index: 1;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.65rem;
            padding: 0.88rem 1.15rem;
            background: rgba(255, 255, 255, 0.036);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 16px;
            margin-bottom: 0.95rem;
        }
        .airport-code {
            font-size: 1.2rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: 0.04em;
        }
        .airport-city {
            font-size: 0.85rem;
            color: #94A3B8;
            font-weight: 500;
        }
        .route-arrow {
            color: #38BDF8;
            font-weight: 600;
            padding: 0 0.25rem;
        }
        .fare-meta-grid {
            position: relative;
            z-index: 1;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
            gap: 0.65rem;
        }
        .fare-meta-item {
            background: rgba(255, 255, 255, 0.032);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 14px;
            padding: 0.65rem 0.9rem;
        }
        .fare-meta-label {
            font-size: 0.69rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            font-weight: 600;
        }
        .fare-meta-val {
            font-size: 0.93rem;
            font-weight: 600;
            color: #F8FAFC;
            margin-top: 0.18rem;
        }

        /* =========================================================
           INSIGHTS KPI FLOATING GLASS TILES
           ========================================================= */
        .kpi-glass-card {
            background: rgba(255, 255, 255, 0.042);
            backdrop-filter: blur(22px) saturate(170%);
            -webkit-backdrop-filter: blur(22px) saturate(170%);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 20px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.18);
            transition: transform 0.24s ease, border-color 0.24s ease, background 0.24s ease;
        }
        .kpi-glass-card:hover {
            transform: translateY(-2px);
            background: rgba(255, 255, 255, 0.065);
            border-color: rgba(147, 197, 253, 0.34);
        }
        .kpi-title {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 800;
            color: #FFFFFF;
            margin-top: 0.28rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #7DD3FC;
            margin-top: 0.18rem;
        }

        /* Expanders & Images */
        div[data-testid="stExpander"] {
            background: rgba(255, 255, 255, 0.032) !important;
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid rgba(255, 255, 255, 0.11) !important;
            border-radius: 16px !important;
            overflow: hidden;
        }
        div[data-testid="stImage"] img {
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.10);
        }

        /* Fallback when backdrop-filter is unsupported */
        @supports not ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))) {
            .hero-glass,
            div[data-testid="stVerticalBlockBorderWrapper"],
            div[data-testid="stSegmentedControl"],
            .fare-result-glass,
            .kpi-glass-card,
            .sidebar-float-card,
            section[data-testid="stSidebar"] {
                background: rgba(12, 18, 34, 0.88) !important;
            }
        }

        /* Responsive Breakpoints */
        @media (max-width: 768px) {
            .main .block-container {
                padding-top: 1.1rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            .hero-glass {
                padding: 1.35rem 1.2rem;
                border-radius: 22px;
            }
            .hero-emblem {
                width: 46px;
                height: 46px;
                font-size: 1.3rem;
                border-radius: 14px;
            }
            div[data-testid="stVerticalBlockBorderWrapper"] {
                padding: 1.1rem 1rem !important;
                border-radius: 20px !important;
            }
            .fare-result-glass {
                padding: 1.3rem 1.2rem;
                border-radius: 20px;
            }
            div[data-testid="stSegmentedControl"] button {
                font-size: 0.80rem !important;
                padding: 0.45rem 0.65rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(metadata: Dict[str, Any]) -> None:
    """Render floating translucent glass sidebar with metrics, disclaimer, and pill presets."""
    val_metrics = metadata.get("val_metrics", {})
    model_name = metadata.get("best_model_name", "Extra Trees (Tuned)")
    train_rows = metadata.get("dataset_rows_total", 10462)

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-orb">✈️</div>
                <div>
                    <div class="sidebar-brand-title">SkyFare AI</div>
                    <div class="sidebar-brand-sub">Aviation Fare Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="sidebar-float-card">
                <div class="sidebar-card-label">Active Model</div>
                <div class="sidebar-card-value">{model_name}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                f"""
                <div class="sidebar-float-card">
                    <div class="sidebar-card-label">Val R²</div>
                    <div class="sidebar-card-value">{val_metrics.get('r2', 0.0):.4f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_b:
            st.markdown(
                f"""
                <div class="sidebar-float-card">
                    <div class="sidebar-card-label">Val RMSE</div>
                    <div class="sidebar-card-value">₹ {val_metrics.get('rmse', 0.0):,.0f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown(
                f"""
                <div class="sidebar-float-card">
                    <div class="sidebar-card-label">Val MAE</div>
                    <div class="sidebar-card-value">₹ {val_metrics.get('mae', 0.0):,.0f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_d:
            st.markdown(
                f"""
                <div class="sidebar-float-card">
                    <div class="sidebar-card-label">Records</div>
                    <div class="sidebar-card-value">{train_rows:,}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="sidebar-disclaimer">
                <strong>Estimate Disclaimer:</strong> Predicted fares are statistical estimates from
                historical 2019 flight records, not guaranteed live airline ticket prices.
            </div>
            <div class="sidebar-hairline"></div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            "<div style='font-size:0.84rem;font-weight:700;color:#F8FAFC;margin-bottom:0.2rem;'>⚡ Quick Sample Flights</div>"
            "<div style='font-size:0.75rem;color:#94A3B8;margin-bottom:0.55rem;'>Populate an itinerary with one click</div>",
            unsafe_allow_html=True,
        )
        for preset_label in PRESETS:
            st.button(
                preset_label,
                key=f"preset_{preset_label}",
                width="stretch",
                on_click=apply_preset,
                args=(preset_label,),
            )


def render_hero(metadata: Dict[str, Any]) -> None:
    """Render the transparent Liquid Glass SkyFare AI hero section."""
    val_metrics = metadata.get("val_metrics", {})
    model_name = metadata.get("best_model_name", "Extra Trees (Tuned)")
    train_rows = metadata.get("dataset_rows_total", 10462)

    st.markdown(
        f"""
        <div class="hero-glass">
            <div class="hero-top">
                <div>
                    <div class="hero-eyebrow">SKYFARE AI · AVIATION FARE INTELLIGENCE</div>
                    <div class="hero-title">Flight Fare Prediction System</div>
                    <div class="hero-subtitle">
                        Estimate domestic flight ticket fares in INR through an airy Liquid Glass interface,
                        powered by our tuned Extra Trees ensemble trained across carriers, routes, and flight schedules.
                    </div>
                </div>
                <div class="hero-emblem" aria-hidden="true">✈️</div>
            </div>
            <div class="badge-row">
                <span class="glass-badge">Model: <strong>{model_name}</strong></span>
                <span class="glass-badge">Validation R²: <strong>{val_metrics.get('r2', 0.0):.4f}</strong></span>
                <span class="glass-badge">Validation RMSE: <strong>₹ {val_metrics.get('rmse', 0.0):,.2f}</strong></span>
                <span class="glass-badge">Validation MAE: <strong>₹ {val_metrics.get('mae', 0.0):,.2f}</strong></span>
                <span class="glass-badge">Training Records: <strong>{train_rows:,}</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_fare_estimator(model: Any, metadata: Dict[str, Any]) -> None:
    """Render integrated floating glass booking workspace and fare prediction output."""
    hydrate_form_widgets()
    cats = metadata.get("feature_categories", {})
    airlines = cats.get("Airline", ["IndiGo", "Jet Airways", "Air India", "SpiceJet"])
    sources = cats.get("Source", ["Banglore", "Chennai", "Delhi", "Kolkata", "Mumbai"])
    destinations = cats.get("Destination", ["Banglore", "Cochin", "Delhi", "Hyderabad", "Kolkata"])
    additional_infos = cats.get("Additional_Info", ["No info"])
    stop_options = list(STOPS_MAPPING.keys())

    # Unified spacious Liquid Glass flight booking surface
    with st.container(border=True):
        st.markdown(
            """
            <div class="glass-section-label">
                <span class="glass-section-title">🛫 A. Carrier & Route Details</span>
                <span class="glass-section-chip">Itinerary</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1.3])
        with c1:
            airline = st.selectbox("Airline", options=airlines, key="airline")
        with c2:
            source = st.selectbox("Source City", options=sources, key="source")
        with c3:
            destination = st.selectbox("Destination City", options=destinations, key="destination")
        with c4:
            additional_info = st.selectbox("Fare / Cabin Info", options=additional_infos, key="additional_info")

        if source == destination:
            st.warning("⚠️ Source and Destination cities cannot be the same. Please select two different cities.")
        elif (source, destination) not in KNOWN_TRAINING_CORRIDORS:
            st.info(
                f"ℹ️ `{source} → {destination}` was not among the 5 corridors in the 2019 training dataset; "
                "the model will extrapolate from learned carrier, schedule, and city features."
            )

        st.markdown('<div class="glass-hairline"></div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div class="glass-section-label">
                <span class="glass-section-title">🕒 B. Schedule, Stops & Duration</span>
                <span class="glass-section-chip">Timing</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        s1, s2, s3, s4 = st.columns([1.15, 1, 1, 1])
        with s1:
            journey_date = st.date_input(
                "Journey Date",
                min_value=dt.date(2019, 1, 1),
                max_value=dt.date(2030, 12, 31),
                key="journey_date",
            )
        with s2:
            total_stops = st.selectbox("Total Stops", options=stop_options, key="stops")
        with s3:
            dep_time = st.time_input("Departure Time", key="dep_time")
        with s4:
            arr_time = st.time_input("Arrival Time", key="arr_time")

        d1, d2, d3, d4 = st.columns([1, 1, 1, 1.25])
        with d1:
            st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)
            next_day = st.checkbox(
                "Arrives next day",
                key="next_day",
                help="Check if the flight lands on a date after the departure date.",
            )
        with d2:
            dur_hours = st.number_input("Duration (Hours)", min_value=0, max_value=72, step=1, key="dur_hours")
        with d3:
            dur_mins = st.number_input("Duration (Minutes)", min_value=0, max_value=59, step=5, key="dur_mins")
        with d4:
            st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
            st.button(
                "⏱️ Auto-Calculate Duration",
                width="stretch",
                on_click=sync_duration_from_times,
                help="Calculate flight duration from Departure and Arrival times.",
            )

        if journey_date.year != 2019 or journey_date.month not in {3, 4, 5, 6}:
            st.info(
                "ℹ️ This model was trained on historical Indian domestic flight data from March–June 2019. "
                "Predictions for other years or months are extrapolations and may not reflect current airline "
                "prices, inflation, seasonal demand or live availability. This is an educational estimate, "
                "not a live fare quotation."
            )

    total_duration_mins = int(dur_hours) * 60 + int(dur_mins)
    duration_str = f"{int(dur_hours)}h {int(dur_mins)}m" if dur_mins > 0 else f"{int(dur_hours)}h"
    persist_form_widgets()

    predict_clicked = st.button("✈️ Predict Flight Fare", type="primary", width="stretch")

    if predict_clicked:
        flight_payload = {
            "Airline": airline,
            "Source": source,
            "Destination": destination,
            "Date_of_Journey": journey_date,
            "Dep_Time": dep_time,
            "Arrival_Time": arr_time,
            "Arrival_Next_Day": next_day,
            "Duration": duration_str,
            "Total_Stops": total_stops,
            "Additional_Info": additional_info,
        }

        try:
            with st.spinner("Computing fare estimate via Extra Trees pipeline..."):
                result = predict_fare(flight_payload, model=model, metadata=metadata)

            fare = float(result["predicted_fare_inr"])
            mae = float(result.get("val_mae") or 636.90)
            low_est = max(0.0, fare - mae)
            high_est = fare + mae

            src_code = CITY_CODES.get(source, source[:3].upper())
            dst_code = CITY_CODES.get(destination, destination[:3].upper())
            date_disp = journey_date.strftime("%d %b %Y (%a)")
            arr_suffix = " (+1d)" if next_day else ""

            st.markdown(
                f"""
                <div class="fare-result-glass">
                    <div class="fare-top-row">
                        <span class="fare-kicker">Estimated Ticket Fare</span>
                        <span class="fare-model-pill">{result['model_name']}</span>
                    </div>
                    <div class="fare-price-main">
                        ₹ {fare:,.0f}<span class="fare-currency">INR</span>
                    </div>
                    <div class="itinerary-strip">
                        <span class="airport-code">{src_code}</span>
                        <span class="airport-city">({source})</span>
                        <span class="route-arrow">─── ✈️ ───▶</span>
                        <span class="airport-code">{dst_code}</span>
                        <span class="airport-city">({destination})</span>
                        <span style="margin-left:auto;color:#E2E8F0;font-size:0.88rem;font-weight:600;">
                            {airline} · {total_stops} · {duration_str}
                        </span>
                    </div>
                    <div class="fare-meta-grid">
                        <div class="fare-meta-item">
                            <div class="fare-meta-label">Journey Date</div>
                            <div class="fare-meta-val">{date_disp}</div>
                        </div>
                        <div class="fare-meta-item">
                            <div class="fare-meta-label">Schedule</div>
                            <div class="fare-meta-val">{dep_time.strftime('%H:%M')} ➔ {arr_time.strftime('%H:%M')}{arr_suffix}</div>
                        </div>
                        <div class="fare-meta-item">
                            <div class="fare-meta-label">Cabin / Info</div>
                            <div class="fare-meta-val">{additional_info}</div>
                        </div>
                        <div class="fare-meta-item">
                            <div class="fare-meta-label">Typical Band (± MAE)</div>
                            <div class="fare-meta-val">₹ {low_est:,.0f} – ₹ {high_est:,.0f}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.caption(
                f"Estimate generated by **{result['model_name']}** "
                f"(Validation R² = {result['val_r2']:.4f}, RMSE = ₹ {result['val_rmse']:,.2f}). "
                "Predictions are estimates based on historical 2019 data, not guaranteed live airline prices."
            )

            with st.expander("View Engineered Features Sent to Model"):
                st.dataframe(pd.DataFrame(result["features_used"]), width="stretch", hide_index=True)

        except FlightFareValidationError as exc:
            st.error(f"Invalid Flight Input: {exc}")
        except Exception as exc:
            st.error(f"Unable to generate prediction: {exc}")
    elif total_duration_mins == 0:
        st.warning("Duration is currently 0 minutes. Enter a valid flight duration before predicting.")


def render_model_insights(metadata: Dict[str, Any]) -> None:
    """Render floating glass KPI cards, dark-mode feature importance chart, and EDA/eval plots."""
    val_metrics = metadata.get("val_metrics", {})
    model_name = metadata.get("best_model_name", "Extra Trees (Tuned)")
    cv_rmse = metadata.get("cv_rmse_mean", 1480.37)

    m1, m2, m3, m4 = st.columns(4)
    kpis = [
        (m1, "Production Model", model_name, f"Refit on {metadata.get('dataset_rows_total', 10462):,} rows"),
        (m2, "Validation R²", f"{val_metrics.get('r2', 0.0):.4f}", "89.6% variance explained"),
        (m3, "Validation RMSE", f"₹ {val_metrics.get('rmse', 0.0):,.2f}", f"5-Fold CV: ₹ {cv_rmse:,.2f}"),
        (m4, "Validation MAE", f"₹ {val_metrics.get('mae', 0.0):,.2f}", f"MAPE: {val_metrics.get('mape_pct', 0.0):.2f}%"),
    ]
    for col, title, val, sub in kpis:
        with col:
            st.markdown(
                f"""
                <div class="kpi-glass-card">
                    <div class="kpi-title">{title}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

    top_feats = metadata.get("top_features", [])
    if top_feats:
        with st.container(border=True):
            st.markdown(
                """
                <div class="glass-section-label">
                    <span class="glass-section-title">📈 Top 15 Most Influential Features</span>
                    <span class="glass-section-chip">Extra Trees Importance</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            feat_df = pd.DataFrame(top_feats).sort_values("importance", ascending=True)
            feat_df["importance_pct"] = (feat_df["importance"] * 100).round(2)

            fig = px.bar(
                feat_df,
                x="importance_pct",
                y="feature",
                orientation="h",
                color="importance_pct",
                color_continuous_scale=["#22D3EE", "#3B82F6", "#8B5CF6"],
                labels={"importance_pct": "Relative Importance (%)", "feature": ""},
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0", size=12),
                coloraxis_showscale=False,
                margin=dict(l=10, r=20, t=10, b=20),
                height=440,
                xaxis=dict(gridcolor="rgba(255,255,255,0.07)", zeroline=False),
                yaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
            )
            fig.update_traces(
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>",
                marker_line_width=0,
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with st.container(border=True):
        st.markdown(
            """
            <div class="glass-section-label">
                <span class="glass-section-title">🖼️ Phase 4 Evaluation & Phase 2 EDA Visuals</span>
                <span class="glass-section-chip">Artifacts</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        chart_files = [
            ("Model Benchmark Comparison (11 Models)", ASSETS_DIR / "model_01_comparison.png"),
            ("Actual vs. Predicted & Residuals", ASSETS_DIR / "model_02_actual_vs_predicted.png"),
            ("Feature Importances (Static Plot)", ASSETS_DIR / "model_03_feature_importance.png"),
            ("Airline Price Distribution", ASSETS_DIR / "eda_02_airline_prices.png"),
            ("Total Stops & Schedule Patterns", ASSETS_DIR / "eda_04_journey_analysis.png"),
        ]
        for title, path in chart_files:
            if path.exists():
                with st.expander(title):
                    st.image(str(path), width="stretch")


def render_about_tab() -> None:
    """Render beginner-friendly methodology overview inside a Liquid Glass container."""
    with st.container(border=True):
        st.markdown(
            """
            <div class="glass-section-label">
                <span class="glass-section-title">🧭 End-to-End Machine Learning Methodology</span>
                <span class="glass-section-chip">5-Phase Architecture</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            SkyFare AI predicts domestic Indian flight ticket fares (in INR) through a reproducible five-phase ML workflow:

            1. **Phase 1 — Dataset Inspection:** Audited `Data_Train.xlsx` (10,683 rows) and `Test_set.xlsx` (2,671 rows) in read-only mode.
            2. **Phase 2 — Exploratory Data Analysis (EDA):** Uncovered right-skewed ticket prices, the `Delhi` vs. `New Delhi` seasonal split,
               the `"5m"` multi-stop duration anomaly, and primary price drivers (`Total_Stops`, `Airline`, `Duration`, `Journey_Month`).
            3. **Phase 3 — Data Cleaning & Feature Engineering (`src/data_preprocessing.py`):** Standardized labels, dropped missing/duplicate
               training records, imputed implausible `< 30m` multi-stop durations using training-only medians, and engineered 15 structured features.
            4. **Phase 4 — Model Benchmarking & Tuning (`src/model_training.py`):** Evaluated 11 regression models on identical 80/20 splits and
               5-fold cross-validation with leak-free `ColumnTransformer` pipelines. **Extra Trees (Tuned)** achieved the top validation performance
               (**R² = 0.8958**, **RMSE = ₹1,473.86**, **MAE = ₹636.90**).
            5. **Phase 5 & 6 — Prediction Pipeline & Liquid Glass Web UI (`src/prediction.py`, `app.py`):** Validated inference pipeline
               connected to this visionOS-inspired Liquid Glass interface.
            """
        )


def main() -> None:
    """Main entrypoint for the Streamlit web application."""
    st.set_page_config(
        page_title="SkyFare AI — Flight Fare Prediction",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_liquid_glass_css()

    try:
        metadata = get_cached_metadata()
        model = get_cached_model()
    except Exception as exc:
        st.error(f"Startup Error: Could not load model artifacts ({exc}).")
        st.stop()

    init_session_state(metadata)
    render_sidebar(metadata)
    render_hero(metadata)

    selected_nav = st.segmented_control(
        "Navigation",
        options=NAV_ITEMS,
        selection_mode="single",
        required=True,
        format_func=lambda opt: NAV_LABELS[opt],
        key="active_nav",
        label_visibility="collapsed",
        width="stretch",
    )

    if selected_nav == "Flight Estimator":
        render_fare_estimator(model, metadata)
    elif selected_nav == "Model & Data Insights":
        render_model_insights(metadata)
    else:
        render_about_tab()


if __name__ == "__main__":
    main()
