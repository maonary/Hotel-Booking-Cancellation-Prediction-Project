
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pycountry
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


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

BATCH_FEATURES = [
    "country",
    "lead_time",
    "deposit_type",
    "agent",
    "market_segment",
    "total_of_special_requests",
    "customer_type",
    "previous_cancellations",
    "required_car_parking_spaces",
    "adr"
]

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


# =====================================================
# 2. CUSTOM DASHBOARD STYLE
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FC;
    color: #1E293B;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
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
    background: linear-gradient(120deg, #102B50, #2865A8);
    padding: 30px;
    border-radius: 18px;
    color: #FFFFFF;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 29px;
    font-weight: 800;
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
    border-radius: 15px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(15, 40, 75, 0.04);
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

/* PREDICTION BUTTON */

div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #245A9B, #3478C5) !important;
    color: #FFFFFF !important;
    font-size: 22px !important;
    font-weight: 750 !important;
    border: none !important;
    border-radius: 11px !important;
    min-height: 55px !important;
}

div[data-testid="stFormSubmitButton"] button p {
    color: #FFFFFF !important;
    font-size: 22px !important;
    font-weight: 750 !important;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: #17365D !important;
    color: #FFFFFF !important;
    transform: translateY(-2px);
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

# Keep the actual test records and labels for batch prediction.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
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

# Make a fixed order so that 100, 200, 500, etc. use
# progressively larger portions of the same test-record order.
ordered_test_indices = X_test.sample(
    frac=1,
    random_state=42
).index.tolist()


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


def prepare_batch_data(raw_data):

    batch_df = raw_data.copy()

    batch_df = pd.get_dummies(
        batch_df,
        columns=categorical_cols,
        drop_first=True,
        dtype=int
    )

    batch_df = batch_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    batch_df[numerical_cols] = scaler.transform(
        batch_df[numerical_cols]
    )

    if list(batch_df.columns) != list(feature_columns):
        raise ValueError(
            "Batch feature columns do not match the trained model."
        )

    return batch_df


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
# 8. MULTIPLE BOOKING ANALYSIS FUNCTIONS
# =====================================================

def categorize_batch_feature(feature, series):

    values = series.copy()

    if feature == "lead_time":

        return pd.cut(
            values,
            bins=[-1, 7, 30, 90, 180, float("inf")],
            labels=[
                "0-7 days",
                "8-30 days",
                "31-90 days",
                "91-180 days",
                "180+ days"
            ]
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

        return np.where(values == 0, "0 spaces", "1+ spaces")

    if feature == "adr":

        return pd.cut(
            values,
            bins=[-float("inf"), 50, 100, 150, 200, float("inf")],
            labels=[
                "Under $50",
                "$50-$100",
                "$100-$150",
                "$150-$200",
                "Over $200"
            ]
        ).astype(str)

    return values.fillna("Unknown").astype(str)


def create_feature_analysis(batch_data):

    analysis_data = batch_data.copy()

    analysis_data["Predicted Status"] = np.where(
        analysis_data["Prediction"] == 1,
        "Predicted Canceled",
        "Predicted Not Canceled"
    )

    analysis_results = {}

    for feature in BATCH_FEATURES:

        grouped_values = categorize_batch_feature(
            feature,
            analysis_data[feature]
        )

        temp = pd.DataFrame({
            "Category": grouped_values,
            "Predicted Status": analysis_data["Predicted Status"]
        })

        # Limit high-cardinality features to the 8 most common
        # categories, combining the remaining categories as Other.
        if feature in ["country", "agent"]:

            top_categories = (
                temp["Category"]
                .value_counts()
                .head(8)
                .index
            )

            temp["Category"] = temp["Category"].where(
                temp["Category"].isin(top_categories),
                "Other"
            )

        percentages = pd.crosstab(
            temp["Category"],
            temp["Predicted Status"],
            normalize="columns"
        ) * 100

        if "Predicted Canceled" not in percentages.columns:
            percentages["Predicted Canceled"] = 0.0

        if "Predicted Not Canceled" not in percentages.columns:
            percentages["Predicted Not Canceled"] = 0.0

        percentages = percentages[
            ["Predicted Canceled", "Predicted Not Canceled"]
        ]

        analysis_results[feature] = percentages.round(2)

    return analysis_results


# =====================================================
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
# 10. DASHBOARD HEADER
# =====================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">
            🏨 Hotel Booking Cancellation Predictor
        </div>
        <p class="hero-description">
            Predict hotel booking cancellations using
            machine learning models.
            Analyze individual bookings or multiple bookings.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-title">Dashboard Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Analyze booking information and predict cancellation risk.'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# 11. DASHBOARD OVERVIEW CARDS
# =====================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Available Models",
        value="05",
        delta="5 trained models"
    )

with col2:
    st.metric(
        label="Input Features",
        value="10",
        delta="Important features"
    )

with col3:
    st.metric(
        label="Recommended Model",
        value="Random Forest",
        delta="Team's selected best model"
    )


# =====================================================
# 12. FEATURE GUIDE
# =====================================================

with st.expander("📖 Understand the 10 Booking Features"):

    st.markdown(
        "Learn what each booking feature means before entering your information."
    )

    feature_explanations = [
        (
            "🌍 1. Guest Country",
            "The country where the hotel guest comes from.",
            "Example: Cambodia, Portugal, United Kingdom."
        ),
        (
            "📅 2. Lead Time",
            "The number of days between booking and arrival."
        ),
        (
            "💳 3. Deposit Type",
            "The deposit or payment condition attached to the booking."
        ),
        (
            "🏢 4. Booking Agent",
            "The ID of the travel agent or intermediary that made the booking."
        ),
        (
            "📢 5. Market Segment",
            "The category describing how the booking was obtained."
        ),
        (
            "⭐ 6. Total Special Requests",
            "The number of additional requests made by the guest."
        ),
        (
            "👤 7. Customer Type",
            "The category describing the guest's booking."
        ),
        (
            "🔄 8. Previous Cancellations",
            "The number of previous hotel bookings canceled by the guest."
        ),
        (
            "🚗 9. Parking Spaces Required",
            "The number of car parking spaces requested."
        ),
        (
            "💰 10. Average Daily Rate (ADR)",
            "The average room revenue per occupied room per day."
        ),
    ]

    for item in feature_explanations:

        st.markdown(f"**{item[0]}**")
        st.write(item[1])

        if len(item) > 2:
            st.caption(item[2])

        st.divider()


# =====================================================
# 13. SELECT PREDICTION MODE
# =====================================================

st.markdown(
    '<div class="section-title">🔎 Choose Prediction Mode</div>',
    unsafe_allow_html=True
)

prediction_mode = st.radio(
    "Select how you want to predict bookings:",
    ["Single Booking", "Multiple Bookings"],
    horizontal=True,
    key="prediction_mode"
)

st.divider()


# =====================================================
# 14. SINGLE BOOKING MODE
# =====================================================

if prediction_mode == "Single Booking":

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

                st.markdown("**Top factors affecting this prediction**")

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
            "Note: These are sensitivity comparisons, not proof of cause "
            "and effect. Each feature is changed individually."
        )


# =====================================================
# 15. MULTIPLE BOOKINGS MODE
# =====================================================

else:

    st.markdown(
        '<div class="section-title">📊 Multiple Booking Prediction</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Predict cancellations for real booking records from the existing "
        "hotel dataset. Uploading external datasets is not supported."
    )

    available_bookings = len(X_test)

    booking_options = [
        count for count in [100, 200, 500, 1000, 2000, 5000]
        if count <= available_bookings
    ]

    booking_options.append(available_bookings)

    booking_options = list(dict.fromkeys(booking_options))

    # Number of bookings and model on one line

    col_count, col_model = st.columns([1, 1])

    with col_count:

        booking_choice = st.selectbox(
            "Number of Bookings",
            [
                f"{count:,} bookings"
                for count in booking_options[:-1]
            ] + [
                f"All Available ({available_bookings:,})"
            ],
            key="batch_booking_count"
        )

    with col_model:

        batch_model = st.selectbox(
            "Select Model",
            list(MODEL_FILES.keys()),
            index=list(MODEL_FILES.keys()).index(RECOMMENDED_MODEL),
            key="batch_model_selector"
        )

    if booking_choice.startswith("All Available"):

        selected_count = available_bookings

    else:

        selected_count = int(
            booking_choice.split()[0].replace(",", "")
        )

    st.info(
        f"Your selection contains **{selected_count:,} real bookings** "
        f"from the available test dataset of **{available_bookings:,} bookings**."
    )

    run_batch = st.button(
        "🔮 Predict Multiple Bookings",
        use_container_width=True,
        type="primary"
    )

    # Recalculate when the user clicks or changes model/count

    previous_batch_settings = st.session_state.get(
        "batch_settings"
    )

    current_batch_settings = (
        selected_count,
        batch_model
    )

    should_run_batch = (
        run_batch
        or (
            "batch_results" in st.session_state
            and previous_batch_settings != current_batch_settings
        )
    )

    if should_run_batch:

        try:

            with st.spinner(
                f"Predicting {selected_count:,} bookings..."
            ):

                selected_indices = ordered_test_indices[:selected_count]

                batch_raw = X_test.loc[selected_indices].copy()
                batch_actual = y_test.loc[selected_indices].copy()

                # Preprocess the exact selected test records.
                batch_processed = prepare_batch_data(batch_raw)

                batch_predictions, batch_probabilities = predict_booking(
                    batch_model,
                    batch_processed
                )

                batch_results = batch_raw[BATCH_FEATURES].copy()

                batch_results["Prediction"] = batch_predictions

                batch_results["Predicted Status"] = np.where(
                    batch_predictions == 1,
                    "Canceled",
                    "Not Canceled"
                )

                if batch_probabilities is not None:

                    batch_results["Cancellation Probability (%)"] = (
                        np.round(batch_probabilities, 2)
                    )

                batch_results["Actual Status"] = np.where(
                    batch_actual.to_numpy() == 1,
                    "Canceled",
                    "Not Canceled"
                )

                batch_results["Correct Prediction"] = (
                    batch_predictions == batch_actual.to_numpy()
                )

                st.session_state["batch_results"] = batch_results
                st.session_state["batch_actual"] = batch_actual
                st.session_state["batch_settings"] = current_batch_settings
                st.session_state["batch_model_used"] = batch_model

        except Exception as e:

            st.error(f"Multiple booking prediction failed: {e}")

    # Display batch results

    if (
        "batch_results" in st.session_state
        and st.session_state.get("batch_settings") == current_batch_settings
    ):

        batch_results = st.session_state["batch_results"]
        batch_actual = st.session_state["batch_actual"]

        total = len(batch_results)

        canceled_count = int(
            (batch_results["Prediction"] == 1).sum()
        )

        not_canceled_count = total - canceled_count

        cancellation_rate = (
            canceled_count / total * 100
            if total > 0 else 0
        )

        st.divider()

        st.markdown(
            '<div class="section-title">📈 Prediction Summary</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Bookings", f"{total:,}")

        with col2:
            st.metric(
                "Predicted Canceled",
                f"{canceled_count:,}"
            )

        with col3:
            st.metric(
                "Predicted Not Canceled",
                f"{not_canceled_count:,}"
            )

        with col4:
            st.metric(
                "Cancellation Rate",
                f"{cancellation_rate:.2f}%"
            )

        st.markdown(
            '<div class="section-title">📊 Prediction Distribution</div>',
            unsafe_allow_html=True
        )

        distribution = pd.DataFrame({
            "Prediction": [
                "Canceled",
                "Not Canceled"
            ],
            "Bookings": [
                canceled_count,
                not_canceled_count
            ]
        })

        st.bar_chart(
            distribution.set_index("Prediction")
        )

        # Model evaluation using actual test labels.
        # Actual labels are not supplied to the model.

        st.markdown(
            '<div class="section-title">🎯 Model Performance on Selected Test Records</div>',
            unsafe_allow_html=True
        )

        accuracy = accuracy_score(
            batch_actual,
            batch_results["Prediction"]
        )

        precision = precision_score(
            batch_actual,
            batch_results["Prediction"],
            zero_division=0
        )

        recall = recall_score(
            batch_actual,
            batch_results["Prediction"],
            zero_division=0
        )

        f1 = f1_score(
            batch_actual,
            batch_results["Prediction"],
            zero_division=0
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Accuracy", f"{accuracy * 100:.2f}%")

        with col2:
            st.metric("Precision", f"{precision * 100:.2f}%")

        with col3:
            st.metric("Recall", f"{recall * 100:.2f}%")

        with col4:
            st.metric("F1 Score", f"{f1 * 100:.2f}%")

        st.caption(
            "Performance metrics compare predictions with the actual "
            "cancellation labels of these held-out test records."
        )

        # Feature analysis

        st.divider()

        st.markdown(
            '<div class="section-title">🔍 Analysis of the 10 Booking Features</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Percentages show how each category is distributed within "
            "the predicted-canceled and predicted-not-canceled groups. "
            "They describe the selected bookings, not causal effects."
        )

        try:

            feature_analysis = create_feature_analysis(
                batch_results
            )

            for feature in BATCH_FEATURES:

                with st.expander(
                    FEATURE_NAMES.get(feature, feature),
                    expanded=False
                ):

                    analysis_table = feature_analysis[feature].copy()

                    analysis_table = analysis_table.rename(
                        columns={
                            "Predicted Canceled": "Predicted Canceled (%)",
                            "Predicted Not Canceled": "Predicted Not Canceled (%)"
                        }
                    )

                    st.dataframe(
                        analysis_table,
                        use_container_width=True
                    )

        except Exception as e:

            st.warning(
                f"Unable to generate feature analysis: {e}"
            )

        # Individual booking results

        st.divider()

        st.markdown(
            '<div class="section-title">📋 Individual Booking Predictions</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Each row represents an actual booking from the selected test records."
        )

        display_columns = (
            BATCH_FEATURES
            + [
                "Predicted Status",
                "Actual Status",
                "Correct Prediction"
            ]
        )

        if "Cancellation Probability (%)" in batch_results.columns:

            display_columns.insert(
                -3,
                "Cancellation Probability (%)"
            )

        st.dataframe(
            batch_results[display_columns],
            use_container_width=True,
            height=450
        )

       
        # Download

        import io

        st.markdown(
            '<div class="section-title">📥 Download Prediction Results</div>',
            unsafe_allow_html=True
        )

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:

            batch_results.to_excel(
                writer,
                index=False,
                sheet_name="Prediction Records"
            )

            worksheet = writer.sheets["Prediction Records"]

            # Format the header
            from openpyxl.styles import Font, PatternFill, Alignment

            for cell in worksheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(
                    start_color="17365D",
                    end_color="17365D",
                    fill_type="solid"
                )
                cell.alignment = Alignment(horizontal="center")

            # Adjust column widths
            for column in worksheet.columns:
                max_length = max(
                    len(str(cell.value or ""))
                    for cell in column
                )
                worksheet.column_dimensions[
                    column[0].column_letter
                ].width = min(max_length + 3, 35)

            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions

        st.download_button(
            label="⬇️ Download All Booking Results (Excel)",
            data=excel_buffer.getvalue(),
            file_name="hotel_booking_batch_predictions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )



# =====================================================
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
