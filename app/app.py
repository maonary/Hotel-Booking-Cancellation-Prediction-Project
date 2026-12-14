from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

MODEL_DIR = Path(__file__).parent / "models"

TARGET = "is_canceled"  # 1 = canceled, 0 = not canceled

DATA_FILE = Path(__file__).parent / "data.csv"  # your data, used to fill the dropdowns

# Value sent when the agent box is left empty. Use 0 if you filled missing agents with 0. 

NO_AGENT = np.nan 

# Inputs for your data. The dropdown choices below are replaced by those in data.csv.
CHOICES = {
    "hotel": ["Resort Hotel - Chandigarh", "Resort Hotel - Mumbai", "Resort Hotel - Delhi",
    "Resort Hotel - Kolkata", "Resort Hotel - Lucknow"],
    "meal": ["BB", "HB", "FB", "SC", "Undefined"],
    "country": ["PRT"],
    "market_segment": ["Online TA", "Offline TA/TO", "Direct", "Corporate", "Groups", "Complementary", "Aviation"],
    "distribution_channel": ["TA/TO", "Direct", "Corporate", "GDS"],
    "reserved_room_type": list("ABCDEFGHLP"),
    "deposit_type": ["No Deposit", "Non Refund", "Refundable"],
    "customer_type": ["Transient", "Transient-Party", "Contract", "Group"],
}
NUMBERS = {  # name: default value
    "lead_time": 30, "stays_in_weekend_nights": 1, "stays_in_week_nights": 2,
    "adults": 2, "children": 0, "babies": 0, "is_repeated_guest": 0,
    "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
    "days_in_waiting_list": 0, "adr": 100.0,
    "required_car_parking_spaces": 0, "total_of_special_requests": 0,
}
DATE_COLS = ["arrival_date_month", "arrival_date_week_number", "arrival_date_day_of_month"]
ALL_COLS = list(CHOICES) + list(NUMBERS) + DATE_COLS + ["agent", "city"]


@st.cache_data
def load_choices():
    """Read the dropdown values from data.csv, if it is there."""
    if not DATA_FILE.exists():
        return {}
    data = pd.read_csv(DATA_FILE, usecols=lambda c: c in CHOICES)
    return {c: sorted(data[c].dropna().unique().tolist()) for c in data}


@st.cache_resource
def load_models():
    """Load every .joblib / .pkl file in models/. Only load files you trust."""
    models = {}
    for path in sorted(MODEL_DIR.glob("*")):
        if path.suffix in {".joblib", ".pkl"}:
            models[path.stem] = joblib.load(path)
    return models


def columns_for(model):
    return list(getattr(model, "feature_names_in_", ALL_COLS))


def predict(model, df):
    """Return (predicted labels, cancellation probabilities or None)."""
    X = df[columns_for(model)]
    labels = model.predict(X)
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, list(model.classes_).index(1)]
    return labels, proba


st.set_page_config(page_title="Booking Cancellation Tester", layout="wide")

# Custom look: edit the colors and sizes here
st.markdown("""
<style>
.block-container { max-width: 1100px; padding-top: 4.5rem; }
.banner {
    background: linear-gradient(135deg, #0f4c81, #1f8a8a);
    color: white; padding: 1.5rem 2rem; border-radius: 16px; margin-bottom: 1.5rem;
}
.banner h1 { color: white; margin: 0; padding: 0; font-size: 2rem; }
.banner p { margin: 0.4rem 0 0; opacity: 0.9; }
[data-testid="stForm"] {
    border-radius: 16px; padding: 1.5rem;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.12);
}
[data-testid="stFormSubmitButton"] button {
    background: #0f4c81; color: white;
    border: none; border-radius: 10px; padding: 0.7rem 2.5rem;
}
[data-testid="stFormSubmitButton"] button:hover { background: #1f8a8a; color: white; }
</style>
<div class="banner">
    <h1>&#127976; Hotel Booking Cancellation Tester</h1>
    <p>Compare your models on one booking or a whole CSV file</p>
</div>
""", unsafe_allow_html=True)

CHOICES.update(load_choices())
if not DATA_FILE.exists():
    st.warning("data.csv not found, so the dropdowns show only sample values.")
models = load_models()
if not models:
    st.error("No models found. Put your .joblib or .pkl files in the 'models' folder.")
    st.stop()

selected = st.multiselect("Models to test", list(models), default=list(models))
needed = list(dict.fromkeys(c for m in models.values() for c in columns_for(m)))

single_tab, batch_tab = st.tabs(["Single booking", "Test with a CSV file"])

with single_tab:
    with st.form("booking"):
        row = {}
        cols = st.columns(3)
        arrival = cols[0].date_input("Arrival date", date.today() + timedelta(days=30))
        row.update(
            arrival_date_month=arrival.strftime("%B"),
            arrival_date_week_number=arrival.isocalendar()[1],
            arrival_date_day_of_month=arrival.day,
        )
        for i, name in enumerate((c for c in needed if c not in DATE_COLS + ["city"]), start=1):
            box = cols[i % 3]
            label = name.replace("_", " ").capitalize()
            if name in CHOICES:
                row[name] = box.selectbox(label, CHOICES[name])
            elif name in NUMBERS:
                default = NUMBERS[name]
                row[name] = box.number_input(label, min_value=type(default)(0), value=default)
            elif name == "agent":
                agent = box.number_input("Agent ID (empty = no agent)", min_value=0, value=None, step=1)
                row[name] = NO_AGENT if agent is None else agent
            else:  # a feature not listed above (e.g. one you engineered)
                row[name] = box.number_input(label, value=0.0)
        if "city" in needed:  # taken from the hotel name, e.g. "Resort Hotel - Mumbai"
            hotel = row.get("hotel") or cols[0].selectbox("Hotel", CHOICES["hotel"])
            row["city"] = hotel.split(" - ")[-1]
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        results = []
        for name in selected:
            try:
                labels, proba = predict(models[name], pd.DataFrame([row]))
                results.append({
                    "Model": name,
                    "Prediction": "Will cancel" if labels[0] == 1 else "Will not cancel",
                    "Cancel probability (%)": None if proba is None else round(float(proba[0]) * 100, 1),
                })
            except Exception as e:
                st.error(f"{name}: {e}")
        if results:
            table = pd.DataFrame(results)
            st.dataframe(table, hide_index=True)
            votes = (table["Prediction"] == "Will cancel").sum()
            st.info(f"{votes} of {len(table)} models predict cancellation.")

with batch_tab:
    file = st.file_uploader(f"Upload bookings (add an '{TARGET}' column to see scores)", type="csv")
    if file:
        data = pd.read_csv(file)
        output, scores = data.copy(), []
        for name in selected:
            try:
                labels, proba = predict(models[name], data)
            except Exception as e:
                st.error(f"{name}: {e}")
                continue
            output[f"{name}_prediction"] = labels
            if TARGET in data:
                y = data[TARGET]
                scores.append({
                    "Model": name,
                    "Accuracy": accuracy_score(y, labels),
                    "Precision": precision_score(y, labels, zero_division=0),
                    "Recall": recall_score(y, labels, zero_division=0),
                    "F1": f1_score(y, labels, zero_division=0),
                    "ROC AUC": roc_auc_score(y, proba) if proba is not None and y.nunique() == 2 else None,
                })
        if scores:
            st.subheader("Model comparison")
            st.dataframe(pd.DataFrame(scores).round(3), hide_index=True)
        st.subheader("Predictions")
        st.dataframe(output.head(100))
        st.download_button("Download all predictions", output.to_csv(index=False), "predictions.csv")
        