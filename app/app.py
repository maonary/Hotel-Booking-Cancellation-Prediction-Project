
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pycountry
import streamlit as st

from sklearn.model_selection import train_test_split


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Hotel Booking Predictor",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data/raw/hotel_bookings_updated_2024.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_FILES = {
    "Random Forest": "best_model.joblib",
    "Decision Tree": "cheanchannika_tuned_decision_tree_sklearn191.joblib",
    "K-Nearest Neighbors (KNN)": "knn_model.joblib",
    "Gradient Boosting": "Mao_Nary_Gradient_Boosting.joblib",
    "Logistic Regression": "Mony_Kosalthida_logistic_regression.joblib",
}

RECOMMENDED_MODEL = "Random Forest"

FEATURE_NAMES = {
    "country": "🌍 Guest Country",
    "lead_time": "📅 Lead Time",
    "deposit_type": "💳 Deposit Type",
    "agent": "🏢 Booking Agent",
    "market_segment": "📢 Market Segment",
    "total_of_special_requests": "⭐ Special Requests",
    "customer_type": "👤 Customer Type",
    "previous_cancellations": "🔄 Previous Cancellations",
    "required_car_parking_spaces": "🚗 Parking Spaces",
    "adr": "💰 Average Daily Rate"
}


# Exact user-facing columns accepted by the multiple-booking upload.
REQUIRED_UPLOAD_COLUMNS = [
    "country",
    "lead_time",
    "deposit_type",
    "agent",
    "market_segment",
    "total_of_special_requests",
    "customer_type",
    "previous_cancellations",
    "required_car_parking_spaces",
    "adr",
]
UPLOAD_NUMERIC_COLUMNS = [
    "lead_time",
    "total_of_special_requests",
    "previous_cancellations",
    "required_car_parking_spaces",
    "adr",
]


# =====================================================
# 2. CUSTOM DASHBOARD STYLE
# =====================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #F7F9FD 0%, #EEF3FA 100%);
    color: #1E293B;
}

.block-container {
    max-width: 1360px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

header {
    visibility: visible !important;
    background: transparent !important;
}

[data-testid="stToolbar"] {
    visibility: visible !important;
}

[data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
}

[data-testid="collapsedControl"] button {
    color: #17365D !important;
    background-color: white !important;
    border: 1px solid #DCE5F0 !important;
    border-radius: 8px !important;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background-color: #102B50 !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] strong,
section[data-testid="stSidebar"] span {
    color: #FFFFFF;
}

section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] small {
    color: #BFD3EA !important;
}

section[data-testid="stSidebar"] label {
    color: #DCE9F8 !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border-color: #DCE5F0 !important;
    border-radius: 9px !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] *,
section[data-testid="stSidebar"] input {
    color: #17365D !important;
    -webkit-text-fill-color: #17365D !important;
}

div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li,
div[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
    color: #17365D !important;
}

div[data-baseweb="popover"] li * {
    color: #17365D !important;
}

section[data-testid="stSidebar"] hr {
    border-color: #345477 !important;
}

/* MAIN TEXT */

h1, h2, h3, h4, h5 {
    color: #17365D;
}

p, label, .stMarkdown, .stCaption {
    color: #334155;
}

/* HERO */

.hero {
    background: radial-gradient(circle at top right, rgba(99, 169, 255, .35), transparent 35%), linear-gradient(120deg, #0B1F3A 0%, #174A82 58%, #286DB3 100%);
    padding: 38px 40px;
    border-radius: 22px;
    box-shadow: 0 16px 38px rgba(16, 43, 80, .16);
    color: #FFFFFF;
    margin-bottom: 25px;
}

.hero-eyebrow {
    color: #B9D8FA !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

.hero-title {
    font-size: 34px;
    font-weight: 800;
    letter-spacing: -0.7px;
    margin-bottom: 8px;
    color: #FFFFFF !important;
}

.hero-description {
    font-size: 15px;
    color: #DCE9F8 !important;
    margin-bottom: 0;
}

/* HEADINGS */

.dashboard-title {
    font-size: 32px;
    font-weight: 800;
    color: #17365D !important;
    margin-bottom: 5px;
}

.dashboard-subtitle {
    color: #64748B !important;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #17365D !important;
    font-size: 21px;
    font-weight: 750;
    margin-top: 15px;
    margin-bottom: 15px;
}

/* METRIC CARDS */

div[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 20px;
    border-radius: 18px;
    border: 1px solid #E5ECF5;
    box-shadow: 0 8px 24px rgba(15, 40, 75, 0.055);
    transition: transform .18s ease, box-shadow .18s ease;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] * {
    color: #64748B !important;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {
    color: #17365D !important;
}

/* FORM */

div[data-testid="stForm"] {
    background: #FFFFFF;
    padding: 25px;
    border-radius: 17px;
    border: 1px solid #E2E8F0;
}

div[data-testid="stForm"] label {
    color: #334155 !important;
    font-weight: 600;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    border-radius: 9px !important;
    border-color: #CBD5E1 !important;
}

div[data-baseweb="select"] *,
div[data-baseweb="input"] input {
    color: #17365D !important;
    -webkit-text-fill-color: #17365D !important;
}

/* HIGH-VISIBILITY ACTION BUTTONS */

div[data-testid="stFormSubmitButton"] button,
.stButton > button[kind="primary"] {
    background: linear-gradient(110deg, #1769D2 0%, #3689F5 100%) !important;
    color: #FFFFFF !important;
    font-size: 17px !important;
    font-weight: 800 !important;
    letter-spacing: .2px !important;
    border: 0 !important;
    border-radius: 13px !important;
    min-height: 58px !important;
    box-shadow: 0 9px 20px rgba(34, 113, 218, .28) !important;
    transition: all .18s ease !important;
}

div[data-testid="stFormSubmitButton"] button p,
.stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
    font-size: 17px !important;
    font-weight: 800 !important;
}

div[data-testid="stFormSubmitButton"] button:hover,
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(110deg, #1054AE 0%, #226FD0 100%) !important;
    box-shadow: 0 12px 25px rgba(34, 113, 218, .36) !important;
    transform: translateY(-2px);
}

div[data-testid="stFormSubmitButton"] button:focus,
.stButton > button[kind="primary"]:focus {
    outline: 3px solid rgba(54, 137, 245, .25) !important;
    outline-offset: 3px !important;
}

.stButton > button:not([kind="primary"]) {
    border-radius: 11px !important;
    border: 1px solid #CBD8E8 !important;
    font-weight: 650 !important;
}

/* RESULT CARD */

.result-card {
    background: #FFFFFF;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #E2E8F0;
    margin-top: 10px;
}

.result-card h4 {
    color: #17365D !important;
}

.result-card p {
    color: #64748B !important;
}

/* PROGRESS BAR */

div[data-testid="stProgress"] {
    width: 100% !important;
    margin: 0 auto !important;
}

div[data-testid="stProgress"] > div {
    width: 100% !important;
}

/* BUSINESS INSIGHTS */

.insight-note {
    background: #EAF3FF;
    border: 1px solid #CFE2FA;
    border-left: 4px solid #2878D0;
    color: #23466F !important;
    padding: 16px 18px;
    border-radius: 12px;
    line-height: 1.6;
    margin: 12px 0 22px 0;
}

.insight-note strong {
    color: #17365D !important;
}

div[role="radiogroup"] {
    gap: 10px;
}

div[role="radiogroup"] label {
    background: #FFFFFF;
    border: 1px solid #DCE6F2;
    border-radius: 12px;
    padding: 10px 16px;
}

div[data-testid="stExpander"] {
    border: 1px solid #E1E9F3;
    border-radius: 13px;
    background: rgba(255,255,255,.78);
}

/* FOOTER */

.footer {
    color: #64748B !important;
    text-align: center;
    font-size: 13px;
    margin-top: 45px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD AND PREPARE REFERENCE DATA
# =====================================================

@st.cache_resource
def load_reference_data():

    df = pd.read_csv(DATA_PATH)

    drop_cols = [
        "reservation_status",
        "reservation_status_date",
        "company",
        "arrival_date_year",
        "assigned_room_type",
        "booking_changes"
    ]

    df = df.drop(columns=drop_cols)

    text_cols = df.select_dtypes(include="object").columns

    for col in text_cols:
        df[col] = df[col].str.strip()
        df[col] = df[col].replace("", np.nan)

    df["country"] = df["country"].fillna("Unknown")

    df["agent"] = df["agent"].astype("string")
    df["agent"] = df["agent"].fillna("Unknown")

    numeric_cols = [
        "is_canceled",
        "lead_time",
        "arrival_date_week_number",
        "arrival_date_day_of_month",
        "stays_in_weekend_nights",
        "stays_in_week_nights",
        "adults",
        "children",
        "babies",
        "previous_cancellations",
        "previous_bookings_not_canceled",
        "days_in_waiting_list",
        "required_car_parking_spaces",
        "total_of_special_requests"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    def country_full_name(code):

        if pd.isna(code):
            return "Unknown"

        country = pycountry.countries.get(
            alpha_3=str(code).strip().upper()
        )

        return country.name if country else str(code)

    df["country"] = df["country"].apply(country_full_name)

    df = df.drop_duplicates()

    df["children"] = df["children"].fillna(
        df["children"].median()
    ).astype(int)

    df["total_nights"] = (
        df["stays_in_weekend_nights"]
        + df["stays_in_week_nights"]
    )

    df["total_guests"] = (
        df["adults"]
        + df["children"]
        + df["babies"]
    )

    df["total_previous_bookings"] = (
        df["previous_cancellations"]
        + df["previous_bookings_not_canceled"]
    )

    df["is_family"] = (
        (df["children"] > 0) | (df["babies"] > 0)
    ).astype(int)

    df["previous_cancellation_group"] = np.where(
        df["previous_cancellations"] == 0,
        "No Previous Cancellations",
        "Has Previous Cancellations"
    )

    df["lead_time_group"] = pd.cut(
        df["lead_time"],
        bins=[-1, 7, 30, 90, 180, float("inf")],
        labels=[
            "0-7 days",
            "8-30 days",
            "31-90 days",
            "91-180 days",
            "180+ days"
        ]
    )

    return df


# =====================================================
# 4. LOAD MODELS AND PREPROCESSING ARTIFACTS
# =====================================================

@st.cache_resource
def load_models():

    models = {
        name: joblib.load(MODEL_DIR / filename)
        for name, filename in MODEL_FILES.items()
    }

    artifacts = joblib.load(
        MODEL_DIR / "preprocessing_artifacts.joblib"
    )

    return models, artifacts


try:
    df = load_reference_data()
    models, artifacts = load_models()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


X = df.drop(columns=["is_canceled"])
y = df["is_canceled"]

# Keep a training reference split for default form values and categories.
X_train, _ = train_test_split(
    X,
    test_size=0.2,
    random_state=42,
    stratify=y
)

numerical_cols = artifacts["numerical_cols"]
feature_columns = artifacts["feature_columns"]
scaler = artifacts["scaler"]

categorical_cols = X_train.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

# =====================================================
# 5. CREATE DEFAULT BOOKING
# =====================================================

def create_default_booking():

    booking = {}

    for col in X_train.columns:

        if col in categorical_cols:

            mode = X_train[col].mode(dropna=True)

            booking[col] = (
                mode.iloc[0] if not mode.empty else "Unknown"
            )

        else:

            booking[col] = X_train[col].median()

    return pd.DataFrame([booking])


# =====================================================
# 6. PREPROCESSING FUNCTIONS
# =====================================================

def prepare_input_data(booking_values):

    input_df = create_default_booking()

    for col, value in booking_values.items():
        input_df[col] = value

    input_df["total_nights"] = (
        input_df["stays_in_weekend_nights"]
        + input_df["stays_in_week_nights"]
    )

    input_df["total_guests"] = (
        input_df["adults"]
        + input_df["children"]
        + input_df["babies"]
    )

    input_df["total_previous_bookings"] = (
        input_df["previous_cancellations"]
        + input_df["previous_bookings_not_canceled"]
    )

    input_df["is_family"] = (
        (input_df["children"] > 0)
        | (input_df["babies"] > 0)
    ).astype(int)

    input_df["previous_cancellation_group"] = np.where(
        input_df["previous_cancellations"] == 0,
        "No Previous Cancellations",
        "Has Previous Cancellations"
    )

    input_df["lead_time_group"] = pd.cut(
        input_df["lead_time"],
        bins=[-1, 7, 30, 90, 180, float("inf")],
        labels=[
            "0-7 days",
            "8-30 days",
            "31-90 days",
            "91-180 days",
            "180+ days"
        ]
    )

    input_df = pd.get_dummies(
        input_df,
        columns=categorical_cols,
        drop_first=True,
        dtype=int
    )

    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    input_df[numerical_cols] = scaler.transform(
        input_df[numerical_cols]
    )

    if list(input_df.columns) != list(feature_columns):
        raise ValueError(
            "Feature columns do not match the trained model."
        )

    return input_df


def normalize_uploaded_country(value):
    """Convert ISO-3 country codes to the full country names used by training."""
    text_value = str(value).strip()
    if len(text_value) == 3 and text_value.isalpha():
        country = pycountry.countries.get(alpha_3=text_value.upper())
        if country:
            return country.name
    return text_value


def normalize_uploaded_agent(value):
    """Match Excel numeric agent IDs to the string format used by the app."""
    text_value = str(value).strip()
    try:
        numeric_value = float(text_value)
        if np.isfinite(numeric_value):
            return str(numeric_value)
    except (TypeError, ValueError):
        pass
    return text_value


def validate_uploaded_bookings(uploaded_df):
    """Validate required columns and values; return cleaned rows and warnings."""
    if uploaded_df.empty:
        raise ValueError("The uploaded file does not contain any booking rows.")

    if uploaded_df.columns.duplicated().any():
        duplicates = uploaded_df.columns[uploaded_df.columns.duplicated()].tolist()
        raise ValueError(
            "Duplicate column names were found: " + ", ".join(map(str, duplicates))
        )

    missing_columns = [
        column for column in REQUIRED_UPLOAD_COLUMNS
        if column not in uploaded_df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing_columns)
            + ". Please use the exact column names shown in the template."
        )

    # Keep the ten supported inputs. Any additional columns are intentionally ignored.
    clean_df = uploaded_df[REQUIRED_UPLOAD_COLUMNS].copy()
    clean_df = clean_df.dropna(how="all")

    if clean_df.empty:
        raise ValueError("No booking rows with data were found in the uploaded file.")

    for column in UPLOAD_NUMERIC_COLUMNS:
        original_values = clean_df[column].copy()
        clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")
        invalid_mask = clean_df[column].isna()
        if invalid_mask.any():
            bad_rows = (clean_df.index[invalid_mask] + 2).tolist()[:10]
            raise ValueError(
                f"Column '{column}' contains blank or non-numeric values "
                f"in spreadsheet row(s): {bad_rows}."
            )
        if not np.isfinite(clean_df[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Column '{column}' contains an infinite value.")
        if (clean_df[column] < 0).any():
            raise ValueError(f"Column '{column}' cannot contain negative values.")

    categorical_columns = [
        "country", "deposit_type", "agent", "market_segment", "customer_type"
    ]
    for column in categorical_columns:
        clean_df[column] = clean_df[column].astype("string").str.strip()
        if clean_df[column].isna().any() or clean_df[column].eq("").any():
            raise ValueError(f"Column '{column}' contains blank values.")

    clean_df["country"] = clean_df["country"].apply(normalize_uploaded_country)
    clean_df["agent"] = clean_df["agent"].apply(normalize_uploaded_agent)

    warnings = []
    for column in categorical_columns:
        known_values = set(X_train[column].dropna().astype(str).unique())
        uploaded_values = set(clean_df[column].astype(str).unique())
        unseen_values = sorted(uploaded_values - known_values)
        if unseen_values:
            preview = ", ".join(unseen_values[:5])
            if len(unseen_values) > 5:
                preview += ", ..."
            warnings.append(
                f"'{column}' contains value(s) not seen during training: {preview}. "
                "The model can still run, but those categories may be encoded as unseen values."
            )

    return clean_df.reset_index(drop=True), warnings


def predict_uploaded_bookings(uploaded_df, model_name):
    """Prepare and predict uploaded bookings in a batch."""
    prepared_rows = [
        prepare_input_data(row.to_dict())
        for _, row in uploaded_df.iterrows()
    ]
    batch_input = pd.concat(prepared_rows, ignore_index=True)
    predictions, probabilities = predict_booking(model_name, batch_input)

    results = uploaded_df.copy()
    results.insert(0, "Booking Number", np.arange(1, len(results) + 1))
    results["Predicted Status"] = np.where(
        predictions == 1, "Canceled", "Not Canceled"
    )
    if probabilities is not None:
        results["Cancellation Probability (%)"] = np.round(probabilities, 2)

    return results, predictions, probabilities


# =====================================================
# 7. PREDICTION AND EXPLANATION FUNCTIONS
# =====================================================

def predict_booking(model_name, input_data):

    model = models[model_name]

    predictions = model.predict(input_data).astype(int)

    probabilities = None

    if hasattr(model, "predict_proba"):

        all_probabilities = model.predict_proba(input_data)

        class_index = list(model.classes_).index(1)

        probabilities = (
            all_probabilities[:, class_index] * 100
        )

    return predictions, probabilities


def get_typical_value(column):

    if column in categorical_cols:

        mode = X_train[column].mode(dropna=True)

        return mode.iloc[0] if not mode.empty else "Unknown"

    return X_train[column].median()


def explain_prediction(model_name, booking_values):

    current_data = prepare_input_data(booking_values)

    current_predictions, current_probabilities = predict_booking(
        model_name,
        current_data
    )

    if current_probabilities is None:
        return []

    current_probability = float(current_probabilities[0])

    explanations = []

    for feature, selected_value in booking_values.items():

        typical_value = get_typical_value(feature)

        if selected_value == typical_value:

            impact = 0.0

        else:

            changed_booking = booking_values.copy()
            changed_booking[feature] = typical_value

            comparison_data = prepare_input_data(changed_booking)

            _, comparison_probabilities = predict_booking(
                model_name,
                comparison_data
            )

            if comparison_probabilities is None:
                continue

            comparison_probability = float(
                comparison_probabilities[0]
            )

            impact = (
                current_probability - comparison_probability
            )

        explanations.append({
            "feature": feature,
            "selected_value": selected_value,
            "typical_value": typical_value,
            "impact": impact
        })

    explanations.sort(
        key=lambda item: abs(item["impact"]),
        reverse=True
    )

    return explanations


# =====================================================
# =====================================================
# 8. BUSINESS INSIGHTS FUNCTIONS
# =====================================================

def categorize_insight_feature(feature, series):
    """Create readable groups for business-facing cancellation analysis."""
    values = series.copy()

    if feature == "lead_time":
        return pd.cut(
            values,
            bins=[-1, 7, 30, 90, 180, float("inf")],
            labels=["0–7 days", "8–30 days", "31–90 days", "91–180 days", "180+ days"]
        ).astype(str)

    if feature == "total_of_special_requests":
        return pd.cut(
            values,
            bins=[-1, 0, 1, 2, float("inf")],
            labels=["0", "1", "2", "3+"]
        ).astype(str)

    if feature == "previous_cancellations":
        return pd.cut(
            values,
            bins=[-1, 0, 1, float("inf")],
            labels=["0", "1", "2+"]
        ).astype(str)

    if feature == "required_car_parking_spaces":
        return np.where(values.fillna(0) == 0, "0 spaces", "1+ spaces")

    if feature == "adr":
        return pd.cut(
            values,
            bins=[-float("inf"), 50, 100, 150, 200, float("inf")],
            labels=["Under $50", "$50–$100", "$100–$150", "$150–$200", "Over $200"]
        ).astype(str)

    return values.fillna("Unknown").astype(str)


def get_business_insight_data(data, feature):
    """Summarize observed cancellation rate and booking volume by feature group."""
    grouped = categorize_insight_feature(feature, data[feature])
    temp = pd.DataFrame({
        "Category": grouped,
        "is_canceled": data["is_canceled"].astype(int).to_numpy()
    })

    if feature in ["country", "agent"]:
        top_categories = temp["Category"].value_counts().head(8).index
        temp["Category"] = temp["Category"].where(
            temp["Category"].isin(top_categories), "Other"
        )

    summary = (
        temp.groupby("Category", observed=False)
        .agg(
            Bookings=("is_canceled", "size"),
            Canceled=("is_canceled", "sum"),
            Cancellation_Rate=("is_canceled", "mean")
        )
        .reset_index()
    )

    summary = summary[summary["Bookings"] > 0].copy()
    summary["Cancellation Rate (%)"] = (summary["Cancellation_Rate"] * 100).round(2)
    summary["Not Canceled"] = summary["Bookings"] - summary["Canceled"]
    summary = summary.sort_values("Bookings", ascending=False)

    return summary[[
        "Category", "Bookings", "Canceled", "Not Canceled", "Cancellation Rate (%)"
    ]]


# 9. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:white;'>🏨 HotelPredict</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='color:#BFD3EA;font-size:13px;'>"
        "MACHINE LEARNING DASHBOARD"
        "</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 📊 Project Information")

    st.markdown(
        """
        **Project**

        Hotel Booking Cancellation Prediction

        **Technology**

        - Python
        - Streamlit
        - Scikit-learn
        - Machine Learning
        """
    )

    st.divider()

    st.markdown("### 🤖 Trained Models")

    trained_models = [
        "🌳 Random Forest",
        "🌲 Decision Tree",
        "📍 K-Nearest Neighbors (KNN)",
        "📈 Gradient Boosting",
        "📊 Logistic Regression"
    ]

    for model in trained_models:
        st.markdown(f"- {model}")

    st.divider()

    st.markdown("### 🏆 Best Model")

    st.markdown(
        """
        <div style="
            background-color:#1D4775;
            padding:15px;
            border-radius:10px;
            border:1px solid #4A78A8;
        ">
            <p style="
                color:#FFFFFF;
                font-size:17px;
                font-weight:700;
                margin:0;
            ">
                🌳 Random Forest
            </p>
            <p style="
                color:#BFD3EA;
                font-size:12px;
                margin:5px 0 0 0;
            ">
                Recommended Model
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.caption("Machine Learning Team Project")


# =====================================================
# =====================================================
# 10. DASHBOARD HEADER
# =====================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow">HOTEL ANALYTICS • MACHINE LEARNING</div>
        <div class="hero-title">Hotel Booking Cancellation Prediction</div>
        <p class="hero-description">
            Understand booking cancellation risk and explore the patterns
            behind hotel booking behavior.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-title">Explore Hotel Booking Data</div>',
    unsafe_allow_html=True
)


# =====================================================
# =====================================================
# 13. SELECT APPLICATION SECTION
# =====================================================


prediction_mode = st.radio(
    "Choose single-booking prediction or multiple-booking analysis.",
    ["Single Booking", "Multiple Booking"],
    horizontal=True,
    key="prediction_mode"
)

st.divider()


# 14. SINGLE BOOKING MODE
# =====================================================

if prediction_mode == "Single Booking":

    st.markdown(
        '<div class="section-title">Single Booking Overview</div>',
        unsafe_allow_html=True
    )
    overview_cols = st.columns(3)
    overview_cards = [
        ("Available Models", str(len(MODEL_FILES)), "Five trained machine learning models"),
        ("Important Features", "10", "Booking details used by the prediction form"),
        ("Recommended Model", RECOMMENDED_MODEL, "Best overall model based on project evaluation"),
    ]
    for col, (label, value, help_text) in zip(overview_cols, overview_cards):
        with col:
            st.metric(label, value, help=help_text)

    with st.expander("📖 Understand the 10 Important Booking Features"):
        st.markdown(
            "Learn what each booking feature means before entering your information."
        )
        feature_explanations = [
            ("🌍 1. Guest Country", "The country where the hotel guest comes from.", "Example: Cambodia, Portugal, United Kingdom."),
            ("📅 2. Lead Time", "The number of days between booking and arrival."),
            ("💳 3. Deposit Type", "The deposit or payment condition attached to the booking."),
            ("🏢 4. Booking Agent", "The ID of the travel agent or intermediary that made the booking."),
            ("📢 5. Market Segment", "The category describing how the booking was obtained."),
            ("⭐ 6. Total Special Requests", "The number of additional requests made by the guest."),
            ("👤 7. Customer Type", "The category describing the guest's booking."),
            ("🔄 8. Previous Cancellations", "The number of previous hotel bookings canceled by the guest."),
            ("🚗 9. Parking Spaces Required", "The number of car parking spaces requested."),
            ("💰 10. Average Daily Rate (ADR)", "The average room revenue per occupied room per day."),
        ]
        for item in feature_explanations:
            st.markdown(f"**{item[0]}**")
            st.write(item[1])
            if len(item) > 2:
                st.caption(item[2])
            st.divider()

    st.divider()

    st.markdown(
        '<div class="section-title">📋 Booking Information</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Enter the following 10 important booking details "
        "to generate a cancellation prediction."
    )

    booking_input = {}

    with st.form("booking_form"):

        st.markdown("### 🌍 Guest & Booking Information")

        col1, col2 = st.columns(2)

        countries = sorted(
            X_train["country"].dropna().astype(str).unique().tolist()
        )

        with col1:

            booking_input["country"] = st.selectbox(
                "Guest Country",
                countries,
                index=(
                    countries.index("Portugal")
                    if "Portugal" in countries else 0
                )
            )

        deposit_options = sorted(
            X_train["deposit_type"].dropna().unique().tolist()
        )

        with col2:

            booking_input["deposit_type"] = st.selectbox(
                "Deposit Type",
                deposit_options,
                index=(
                    deposit_options.index("No Deposit")
                    if "No Deposit" in deposit_options else 0
                )
            )

        agents = sorted(
            X_train["agent"].dropna().astype(str).unique().tolist()
        )

        with col1:

            booking_input["agent"] = st.selectbox(
                "Booking Agent",
                agents,
                index=(
                    agents.index("9.0")
                    if "9.0" in agents else 0
                )
            )

        segments = sorted(
            X_train["market_segment"].dropna().unique().tolist()
        )

        with col2:

            booking_input["market_segment"] = st.selectbox(
                "Market Segment",
                segments,
                index=(
                    segments.index("Online TA")
                    if "Online TA" in segments else 0
                )
            )

        customer_types = sorted(
            X_train["customer_type"].dropna().unique().tolist()
        )

        with col1:

            booking_input["customer_type"] = st.selectbox(
                "Customer Type",
                customer_types,
                index=(
                    customer_types.index("Transient")
                    if "Transient" in customer_types else 0
                )
            )

        st.divider()

        st.markdown("### 📊 Booking Statistics")

        col1, col2 = st.columns(2)

        with col1:

            booking_input["lead_time"] = st.number_input(
                "Lead Time (days)",
                min_value=0,
                max_value=1000,
                value=50,
                step=1
            )

            booking_input["total_of_special_requests"] = st.number_input(
                "Total Special Requests",
                min_value=0,
                max_value=20,
                value=1,
                step=1
            )

            booking_input["previous_cancellations"] = st.number_input(
                "Previous Cancellations",
                min_value=0,
                max_value=100,
                value=0,
                step=1
            )

        with col2:

            booking_input["required_car_parking_spaces"] = st.number_input(
                "Parking Spaces Required",
                min_value=0,
                max_value=10,
                value=0,
                step=1
            )

            booking_input["adr"] = st.number_input(
                "Average Daily Rate (ADR)",
                min_value=0.0,
                max_value=10000.0,
                value=100.0,
                step=10.0
            )

        predict_button = st.form_submit_button(
            "🔮 Predict Booking Cancellation",
            use_container_width=True
        )

    # Process single booking

    if predict_button:

        try:

            input_df = prepare_input_data(booking_input)

            st.session_state["input_data"] = input_df.copy()
            st.session_state["booking_values"] = booking_input.copy()

            st.session_state["selected_model"] = RECOMMENDED_MODEL
            st.session_state["result_model_selector"] = RECOMMENDED_MODEL

            predictions, probabilities = predict_booking(
                RECOMMENDED_MODEL,
                input_df
            )

            st.session_state["prediction"] = int(predictions[0])

            st.session_state["probability"] = (
                float(probabilities[0])
                if probabilities is not None else None
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")

    # Single booking results

    if "prediction" in st.session_state:

        st.divider()

        col_title, col_change = st.columns([2, 1])

        with col_title:

            st.markdown(
                '<div class="section-title">📈 Prediction Results</div>',
                unsafe_allow_html=True
            )

        with col_change:

            result_model = st.selectbox(
                "Change Model",
                list(MODEL_FILES.keys()),
                index=list(MODEL_FILES.keys()).index(
                    st.session_state["selected_model"]
                ),
                key="result_model_selector"
            )

        if result_model != st.session_state["selected_model"]:

            try:

                predictions, probabilities = predict_booking(
                    result_model,
                    st.session_state["input_data"]
                )

                st.session_state["prediction"] = int(predictions[0])

                st.session_state["probability"] = (
                    float(probabilities[0])
                    if probabilities is not None else None
                )

                st.session_state["selected_model"] = result_model

            except Exception as e:

                st.error(f"Model prediction failed: {e}")

        prediction = st.session_state["prediction"]
        probability = st.session_state["probability"]
        model_name = st.session_state["selected_model"]

        if prediction == 1:

            st.error(
                "⚠️ Cancellation Predicted — "
                "This booking is predicted to be canceled."
            )

        else:

            st.success(
                "✅ Not Canceled — "
                "This booking is predicted to be retained."
            )

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Selected Model", model_name)

        with col2:

            if probability is not None:

                st.metric(
                    "Cancellation Probability",
                    f"{probability:.2f}%"
                )

                st.progress(
                    min(max(probability / 100, 0.0), 1.0)
                )

                st.markdown(
                    f"""
                    <style>
                    div[data-testid="stProgress"] > div > div > div {{
                        background-color: {
                            "#DC2626" if probability > 50 else "#16A34A"
                        } !important;
                    }}
                    </style>
                    """,
                    unsafe_allow_html=True
                )

        st.markdown(
            """
            <div class="result-card">
                <h4>💡 About This Prediction</h4>
                <p>
                    This prediction is generated using the selected
                    machine learning model and the booking information
                    provided.
                </p>
                <p style="margin-bottom:0;">
                    Note: Other booking details not included in the
                    10-input form are filled with typical values from
                    the training dataset. Therefore, the prediction
                    is an estimate, not a guarantee.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">🔍 Why This Prediction?</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "See how changing each booking input to its typical "
            "training-dataset value affects the model's cancellation probability."
        )

        try:

            explanations = explain_prediction(
                model_name,
                st.session_state["booking_values"]
            )

            if explanations:

                st.markdown("**Key factors affecting this prediction**")
                st.caption(
                    "The details below compare the selected booking with typical "
                    "training-dataset values. They explain how the model responds "
                    "to each input, not the confirmed reason a guest may cancel."
                )

                st.markdown("**Detailed explanation of each factor**")

                for item in explanations:

                    feature = item["feature"]
                    impact = item["impact"]

                    with st.container(border=True):

                        col_name, col_impact = st.columns([2, 1])

                        with col_name:
                            st.markdown(f"**{FEATURE_NAMES.get(feature, feature)}**")

                        with col_impact:
                            st.markdown(
                                f"**{abs(impact):.2f} percentage points**"
                            )

                        st.caption(
                            f"Selected value: {item['selected_value']}"
                        )

                        st.caption(
                            f"Typical value: {item['typical_value']}"
                        )

                        if impact > 0.05:
                            st.error("↑ Increases cancellation risk")

                        elif impact < -0.05:
                            st.success("↓ Decreases cancellation risk")

                        else:
                            st.info("— Almost no change")

            else:

                st.info(
                    "This model does not provide cancellation probabilities, "
                    "so a probability-based explanation is unavailable."
                )

        except Exception as e:

            st.warning(f"Unable to generate the explanation: {e}")

        st.caption(
            "Note: These comparisons show model sensitivity, not proven causes "
            "of guest cancellations."
        )


# =====================================================
# =====================================================
# 15. MULTIPLE BOOKING ANALYSIS
# =====================================================

else:

    st.markdown(
        '<div class="section-title">Multiple Booking Analysis</div>',
        unsafe_allow_html=True
    )
    st.caption(
        "Upload your own booking spreadsheet to predict multiple bookings."
    )

    st.markdown("### Upload Your Booking Dataset")
    st.write(
        "Upload an Excel (.xlsx) or CSV file. Your file must contain all 10 "
        "required columns using the exact names below:"
    )
    st.markdown("\n".join(f"- `{column}`" for column in REQUIRED_UPLOAD_COLUMNS))
    st.caption("Additional columns are allowed, but they will be ignored.")
    st.info(
        "The model uses these 10 uploaded fields. Other original booking fields "
        "are filled with the same typical reference values used by the single-booking form. "
        "Extra uploaded columns do not affect the prediction."
    )

    uploaded_file = st.file_uploader(
        "Choose an Excel or CSV file",
        type=["xlsx", "csv"],
        key="multiple_booking_upload"
    )

    if uploaded_file is not None:
        try:
            file_name = uploaded_file.name.lower()
            if file_name.endswith(".xlsx"):
                uploaded_raw_df = pd.read_excel(uploaded_file, engine="openpyxl")
            else:
                uploaded_raw_df = pd.read_csv(uploaded_file)

            cleaned_upload_df, upload_warnings = validate_uploaded_bookings(
                uploaded_raw_df
            )

            extra_columns = [
                column for column in uploaded_raw_df.columns
                if column not in REQUIRED_UPLOAD_COLUMNS
            ]
            if extra_columns:
                st.success(
                    f"Found all 10 required columns. {len(extra_columns)} extra "
                    "column(s) will be ignored."
                )
            else:
                st.success("Found all 10 required columns.")

            st.caption(
                f"Ready to predict {len(cleaned_upload_df):,} booking record(s)."
            )
            for warning in upload_warnings:
                st.warning(warning)

            with st.expander("Preview uploaded booking data"):
                st.dataframe(
                    cleaned_upload_df.head(20),
                    use_container_width=True,
                    hide_index=True
                )

            upload_model = st.selectbox(
                "Choose prediction model",
                list(MODEL_FILES.keys()),
                index=list(MODEL_FILES.keys()).index(RECOMMENDED_MODEL),
                key="multiple_upload_model"
            )

            if st.button(
                "Predict Uploaded Bookings",
                type="primary",
                use_container_width=True,
                key="predict_uploaded_bookings"
            ):
                with st.spinner("Predicting booking cancellations..."):
                    result_df, upload_predictions, upload_probabilities = (
                        predict_uploaded_bookings(cleaned_upload_df, upload_model)
                    )

                total_uploaded = len(upload_predictions)
                canceled_count = int((upload_predictions == 1).sum())
                not_canceled_count = total_uploaded - canceled_count
                predicted_rate = (
                    canceled_count / total_uploaded * 100 if total_uploaded else 0
                )

                st.session_state["uploaded_prediction_results"] = result_df
                st.session_state["uploaded_prediction_model"] = upload_model
                st.session_state["uploaded_prediction_summary"] = {
                    "total": total_uploaded,
                    "canceled": canceled_count,
                    "not_canceled": not_canceled_count,
                    "rate": predicted_rate,
                    "mean_probability": (
                        float(np.mean(upload_probabilities))
                        if upload_probabilities is not None else None
                    ),
                }

            if "uploaded_prediction_results" in st.session_state:
                saved_results = st.session_state["uploaded_prediction_results"]
                saved_summary = st.session_state["uploaded_prediction_summary"]
                st.divider()
                st.markdown("#### Uploaded Dataset Prediction Results")
                st.caption(
                    f"Model used: {st.session_state['uploaded_prediction_model']}"
                )

                result_metrics = st.columns(4)
                result_metrics[0].metric("Total Bookings", f"{saved_summary['total']:,}")
                result_metrics[1].metric("Predicted Canceled", f"{saved_summary['canceled']:,}")
                result_metrics[2].metric("Predicted Not Canceled", f"{saved_summary['not_canceled']:,}")
                result_metrics[3].metric("Predicted Cancellation Rate", f"{saved_summary['rate']:.1f}%")

                if saved_summary["mean_probability"] is not None:
                    st.metric(
                        "Average Cancellation Risk Probability",
                        f"{saved_summary['mean_probability']:.1f}%"
                    )

                # -------------------------------------------------
                # CANCELLATION PATTERNS & BUSINESS STRATEGIES
                # -------------------------------------------------
                st.divider()
                st.markdown("### Cancellation Patterns & Business Strategies")
                st.caption(
                    "Explore which booking groups receive higher cancellation-risk predictions. "
                    "These are patterns in the model's predictions, not confirmed customer reasons "
                    "or proof that a feature causes cancellation."
                )

                analysis_df = saved_results.copy()
                analysis_df["Predicted_Canceled_Flag"] = (
                    analysis_df["Predicted Status"] == "Canceled"
                ).astype(int)

                factor_configs = [
                    ("deposit_type", "Deposit Type"),
                    ("market_segment", "Market Segment"),
                    ("customer_type", "Customer Type"),
                    ("lead_time", "Lead Time"),
                ]

                chart_cols = st.columns(2)
                strategy_signals = []

                for factor_index, (factor, factor_title) in enumerate(factor_configs):
                    grouped_values = categorize_insight_feature(
                        factor, analysis_df[factor]
                    )
                    factor_data = pd.DataFrame({
                        "Category": grouped_values,
                        "Predicted_Canceled_Flag": analysis_df["Predicted_Canceled_Flag"]
                    })
                    factor_summary = (
                        factor_data.groupby("Category", observed=False)
                        .agg(
                            Bookings=("Predicted_Canceled_Flag", "size"),
                            Predicted_Canceled=("Predicted_Canceled_Flag", "sum"),
                            Predicted_Cancellation_Rate=("Predicted_Canceled_Flag", "mean")
                        )
                        .reset_index()
                    )
                    factor_summary = factor_summary[factor_summary["Bookings"] > 0].copy()
                    factor_summary["Predicted Cancellation Rate (%)"] = (
                        factor_summary["Predicted_Cancellation_Rate"] * 100
                    ).round(1)
                    factor_summary = factor_summary.sort_values(
                        "Predicted Cancellation Rate (%)", ascending=False
                    )

                    with chart_cols[factor_index % 2]:
                        st.markdown(f"**{factor_title}**")
                        st.bar_chart(
                            factor_summary.set_index("Category")[
                                ["Predicted Cancellation Rate (%)"]
                            ],
                            use_container_width=True
                        )
                        st.dataframe(
                            factor_summary[[
                                "Category", "Bookings", "Predicted_Canceled",
                                "Predicted Cancellation Rate (%)"
                            ]].rename(columns={
                                "Predicted_Canceled": "Predicted Canceled"
                            }),
                            use_container_width=True,
                            hide_index=True
                        )

                    if not factor_summary.empty:
                        highest_group = factor_summary.iloc[0]
                        if int(highest_group["Bookings"]) >= 3:
                            strategy_signals.append((
                                factor, str(highest_group["Category"]),
                                float(highest_group["Predicted Cancellation Rate (%)"]),
                                int(highest_group["Bookings"])
                            ))

                st.markdown("#### Suggested Actions for Hotel Management")
                strategy_text = {
                    "deposit_type": (
                        "Review the deposit and payment policy for this group. Consider a clearly explained "
                        "deposit, flexible options for eligible guests, and reminders before payment deadlines."
                    ),
                    "market_segment": (
                        "Review the booking channel's cancellation terms and customer journey. Test clearer "
                        "policy messages and channel-specific confirmation reminders."
                    ),
                    "customer_type": (
                        "Compare repeat and first-time guest behavior. Consider loyalty benefits for reliable "
                        "guests and earlier confirmation checks for higher-risk groups."
                    ),
                    "lead_time": (
                        "For bookings made far in advance, send scheduled reminders and offer easy date-change "
                        "options so guests can update plans instead of canceling."
                    ),
                }

                if strategy_signals:
                    for factor, category, rate, volume in strategy_signals:
                        factor_label = dict(factor_configs)[factor]
                        st.markdown(
                            f"- **{factor_label}: {category}** — {rate:.1f}% of this group "
                            f"is predicted to cancel ({volume:,} booking(s)). {strategy_text[factor]}"
                        )
                else:
                    st.info(
                        "There are not enough bookings in each group to identify stable patterns. "
                        "Upload a larger sample to explore segment-level signals."
                    )

                st.info(
                    "Strategy guidance: treat these results as decision-support signals. Before changing "
                    "pricing or deposit rules, compare predictions with actual cancellation outcomes over time "
                    "and run a small controlled test."
                )

                st.dataframe(
                    saved_results,
                    use_container_width=True,
                    hide_index=True
                )

                csv_bytes = saved_results.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "Download Prediction Results (CSV)",
                    data=csv_bytes,
                    file_name="hotel_booking_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

                st.caption(
                    "These are model predictions, not confirmed booking outcomes. "
                    "Cancellation probability is an estimate from the selected model."
                )

        except Exception as e:
            st.error(f"Unable to process the uploaded file: {e}")



# 16. FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        Hotel Booking Cancellation Prediction
        <br>
        Machine Learning Team Project
    </div>
    """,
    unsafe_allow_html=True
)
