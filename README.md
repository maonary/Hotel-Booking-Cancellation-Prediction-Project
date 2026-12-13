# Hotel Booking Cancellation Prediction 

## 1. Project Overview

### Business Question

How can hotels use machine learning to predict whether a hotel booking will be cancelled?

The goal of this project is to build and compare different machine learning classification models to predict booking cancellations. By identifying bookings with a higher risk of cancellation, hotels can make better decisions, manage reservations, and improve business operations.

### Project Objectives

- Explore and understand the hotel booking dataset.
- Preprocess the data for machine learning.
- Train and evaluate five classification algorithms.
- Compare model performance using accuracy, precision, recall, and F1-score.
- Recommend the best-performing model.
- Develop a simple web application for making predictions.

## 2. Dataset

**Dataset name:** Hotel Booking Reservation

**Dataset source:** Kaggle

**Dataset link:** https://www.kaggle.com/datasets/kundanbedmutha/hotel-booking-reservation

The Hotel Booking Reservation dataset contains 33 columns of hotel reservation information, including hotel type, customer details, booking dates, length of stay, number of guests, deposit types, customer type, and reservation status. It also includes the target variable `is_canceled`, which indicates whether a booking was cancelled (1) or not cancelled (0).

This dataset is used to analyze hotel booking patterns and develop machine learning classification models to predict booking cancellations.

**Target variable:** `is_canceled`

- `0` = Booking Not Cancelled
- `1` = Booking Cancelled

## 3. Project Structure

```text
Machine-Learning-Team-Project/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
        ├── hotal_booking_update_2024.csv                  
│   └── processed/
        ├── X_test.csv
        ├── X_train.csv.gz
        ├── y_test.csv
        ├── y_train.csv   
│
├── notebooks/
│   ├── eda_preprocessing.ipynb
│   ├── Mao_Nary_Gradient_Boosting.ipynb
│   ├── Mony_Kosalthida_logistic_regression.ipynb
    └── CheaTournsokunkeo_random_forest.ipynb
    └── Eam_Linsophary_KNN.ipynb
    └── Chean_Channika_.ipynb 
│   └── comparison.ipynb
│
├── results/
│   ├── Nary_Gradient_Boosting.csv
│   └── CheaThournkeo_random_forest.csv
    ├── Mony_kosalthida_logistic_regression.csv
    └── Eam_Linsophary_KNN.csv
    └── Chean_Channika_Decision_Tree.csv
├── models/
│   └── best_model.joblib
│
├── app/
│   └── app.py
│
└── slides/
    └── slides.pdf
```

## 4. Installation and Usage

### Step 1: Clone the repository

```bash
git clone https://github.com/maonary/Hotel-Booking-Cancellation-Prediction-Project.git
cd Maching-Learning-Team-Project
```

### Step 2: Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it: 

**Windows:**
```bash
.venv\Scripts\activate
```

**Mac/Linux:**
```bash
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the notebooks

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` folder.

Recommended order:

1. `eda_preprocessing.ipynb` – Explore and preprocess the dataset.
2. Individual model notebooks – Train and evaluate each algorithm.
3. `comparison.ipynb` – Compare all models and select the recommended model.

### Step 5: Run the Demo Application

Start the Streamlit application:

```bash
streamlit run app/app.py
```

The application allows users to enter hotel booking information and receive a prediction of whether the booking is likely to be cancelled.

### Demo Screenshot

Add a screenshot of your working application below.

![Hotel Cancellation Prediction Demo](docs/demo_screenshot.png)

*Replace this image path with the actual screenshot location in your repository.*

## 5. Team Members and Responsibilities

| Name | GitHub Username | Algorithm | Notebook | Shared Tasks |
|---|---|---|---|---|
| Mao Nary | @maonary | Gradient Boosting | Mao_Nary_Gradient_Boosting.ipynb |  |
| Chea Thournsokukeo | @sokunkeo | Random Forest | CheaThournsokunkeo_random_forest.ipynb | Data preprocessing |
| Chean Channika | @cheanchannika-sudo | Decision Tree | Chean_Channika_Decision_Tree.ipynb | Model comparison |
| Mony Kosalthida | @Kosalthida | Logistic Regression | Mony_Kosalthida_logistic_regression.ipynb | Demo development |
| Eam Linsophary | @eamlinsophary | KNN | Eam_Linsophary_knn.ipynb | Presentation and documentation |



## 6. Model Results and Comparison

The team evaluates models using the following metrics:

- **Accuracy:** Overall percentage of correct predictions.
- **Precision:** How reliable the model's cancellation predictions are.
- **Recall:** How many actual cancelled bookings the model successfully identifies.
- **F1-score:** Balance between precision and recall.

### Gradient Boosting Results

The following results are from the Gradient Boosting model:

| Metric | Baseline | Tuned |
|---|---:|---:|
| Accuracy | 84.29% | 84.96% |
| Precision | 83.58% | 83.71% |
| Recall | 71.65% | 73.72% |
| F1-score | 77.15% | 78.40% |

The tuned Gradient Boosting model performed better than its baseline version across all four evaluation metrics.

 ###Gradient Boosting Results

### Recommended Model

**Final recommendation: To be determined after comparing all five algorithms.**

The team will select the recommended model based on its overall performance, especially its ability to identify cancelled bookings, while considering precision, recall, F1-score, and generalization performance.

## 7. AI Tools Usage

The team used AI tools to support learning, development, and documentation.

| AI Tool | Purpose |
|---|---|
| ChatGPT | Understanding machine learning concepts, explaining algorithms, debugging code, and improving project documentation. |
| Copilot |  |

AI tools were used as supporting resources. The team reviewed, tested, and evaluated the code and model results as part of the project.





