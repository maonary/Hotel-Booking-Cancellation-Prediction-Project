# Hotel Booking Cancellation Prediction

## 1. Project Overview

### Business Question

How can hotels use machine learning to predict whether a hotel booking will be cancelled?

The goal of this project is to build and compare different machine learning classification models to predict hotel booking cancellations. By identifying bookings with a higher risk of cancellation, hotels can make better decisions, manage reservations more effectively, and improve business operations.

### Project Objectives

- Explore and understand the hotel booking dataset.
- Preprocess the data for machine learning.
- Train and evaluate five classification algorithms.
- Compare model performance using accuracy, precision, recall, ROC-AUC, F1-Score and training time .
-  Recommend the best-performing model.
- Develop a simple web application for testing and making predictions.

## 2. Dataset

**Dataset Name:** Hotel Booking Reservation

**Dataset Source:** Kaggle

**Dataset Link:** https://www.kaggle.com/datasets/kundanbedmutha/hotel-booking-reservation

The Hotel Booking Reservation dataset contains 33 columns of hotel reservation information, including hotel type, customer details, booking dates, length of stay, number of guests, deposit types, customer types, and reservation status.

The dataset also includes the target variable `is_canceled`, which indicates whether a booking was cancelled or not.

**Target Variable:** `is_canceled`

- `0` = Booking Not Cancelled
- `1` = Booking Cancelled

This dataset is used to analyze hotel booking patterns and develop machine learning classification models to predict booking cancellations.

## 3. Project Structure

```text
Hotel-Booking-Cancellation-Prediction-Project/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── hotel_booking_update_2024.csv
│   └── processed/
│       ├── X_test.csv
│       ├── X_train.csv.gz
│       ├── y_test.csv
│       └── y_train.csv
│
├── notebooks/
│   ├── eda_preprocessing.ipynb
│   ├── Mao_Nary_Gradient_Boosting.ipynb
│   ├── Mony_Kosalthida_logistic_regression.ipynb
│   ├── CheaThournsokunkeo_random_forest.ipynb
│   ├── Eam_Linsophary_KNN.ipynb
│   ├── cheanchannika.ipynb
│   └── comparison.ipynb
│
├── results/
│   ├── Nary_Gradient_Boosting.csv
│   ├── CheaThournkeo_random_forest.csv
│   ├── Mony_kosalthida_logistic_regression.csv
│   ├── knn_results_eam_linsophary.csv
│   └── cheanchannika_decision_tree.csv
│
├── models/
│   ├── best_model.joblib
│   └── preprocessing_artifacts.joblib
    └── knn_model.joblib
    └── cheanchannika_tuned_decision_tree_sklearn191.joblib
    └── cheanchannika_tuned_decision_tree.joblib
    └── Mony_Kosalthida_logistic_regression.joblib
    └── Mao_Nary_Gradient_Boosting.joblib
    └── random_forest_model.joblib

│
├── app/
│   └── app.py
│
└── slides/
    └── slides.pdf
```

## 4. How to run notebooks

### Step 1: Clone the Repository

```bash
git clone https://github.com/maonary/Hotel-Booking-Cancellation-Prediction-Project.git
cd Hotel-Booking-Cancellation-Prediction-Project
```

### Step 2: Create a Virtual Environment

Creating a virtual environment is recommended to keep project dependencies separate.

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**Mac/Linux:**

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

### Step 4: Run the Notebooks

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` folder.

**Recommended order:**

1. `eda_preprocessing.ipynb` : For exploring and preprocessing the dataset.
2. Individual model notebooks : For training and evaluating each classification algorithm(5 models).
3. `comparison.ipynb`  : Compare 5 models performance and select the best one.

## 5: Run the Demo Application

The application is deployed on Streamlit Community Cloud. Users can access and test the Hotel Booking Cancellation Prediction application directly through the following link

**Live Demo:** https://team-hotel-booking-cancellation-prediction.streamlit.app/

No local installation or additional setup is required.

**Note:** If you want to run the application locally for development or testing. Run on terminal by using this code

```bash
streamlit run app/app.py
```

The application allows users to enter 10 important features hotel booking information and receive a prediction of whether a booking is likely to be cancelled. Users can also select the machine learning model and test multiple bookings using the demo application.
 Moreover, users can upload file (excel or csv) which contain the same 10 columns name to make predition.




## 6. Team Members and Responsibilities

| Name | GitHub Username | Algorithm | Notebook | Shared Responsibilities |
|---|---|---|---|---|
| Mao Nary | @maonary | Gradient Boosting | Mao_Nary_Gradient_Boosting.ipynb | README , Web-app   |
| Chea Thournsokukeo | @sokunkeo | Random Forest | CheaThournsokunkeo_random_forest.ipynb | EDA , Slides  , Model Comparing  |
| Chean Channika | @cheanchannika-sudo | Decision Tree | cheanchannika_decision_tree.ipynb | Data Cleaning ,  Web-app  |
| Mony Kosalthida | @Kosalthida | Logistic Regression | Mony_Kosalthida_logistic_regression.ipynb | Data Collection , EDA , Model Comparing  |
| Eam Linsophary | @eamlinsophary | K-Nearest Neighbors (KNN) | Eam_Linsophary_KNN_model.ipynb | Data Collection , Data Cleaning , Slides  |



## 7. Model Results and Comparison

The team trained and evaluated five machine learning classification algorithms.

The following evaluation metrics were used to compare model performance:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many predicted cancellations were actually cancelled.
- **Recall:** Measures how many actual cancelled bookings were correctly identified.
- **F1-score:** Measures the balance between precision and recall.
- ROC-AUC : Measures how well the model distinguishes between cancelled and non-cancelled bookings. Higher is better.
- Training : : Measures how long the model takes to train using the training dataset. Shorter is faster.


### Logistic Regression Results

The following table presents Logistic Regression model results.

| Metric | Test Result |
|---|---:|
| Accuracy | 82.67% |
| Precision | 73.91% |
| Recall | 82.22% |
| F1-score | 77.85% |
| ROC-AUC | 91.16% |
| Training time        | 20.6327s      |


### Decision Tree Results

The following table presents the Decision Tree model results.

| Metric | Test Result |
|---|---:|
| Accuracy | 83.23% |
| Precision | 77.47% |
| Recall | 77.13% |
| F1-score | 77.30% |
| ROC-AUC | 81.97% |
| Training time        | 753.3168s       |


### Random Forest Results

The following table presents the Random Forest model results.

| Metric | Test Result |
|---|---:|
| Accuracy | 86.23% |
| Precision | 80.44]% |
| Recall | 82.97% |
| F1-score | 81.68% |
| ROC-AUC | 93.80% |
| Training time        | 1572.26s       |


### K-Nearest Neighbor (KNN)  Results

The following table presents the K-Nearest Neighbor (KNN) model results.

| Metric | Test Result |
|---|---:|
| Accuracy | 82.68% |
| Precision | 79.95% |
| Recall | 71.04% |
| F1-score | 78.40% |
| ROC-AUC | 89.76% |
| Training time        | 541.4544s       |


### Gradient Boosting Results

The following table presents the Gradient Boosting model results.

| Metric | Test Result |
|---|---:|
| Accuracy | 84.96% |
| Precision | 83.71% |
| Recall | 73.72% |
| F1-score | 78.40% |
| ROC-AUC | 92.90% |
| Training time        | 2461.4811s       |



### The Best Performance Model (Random Forest)

**Final Recommendation:** After comparing all five algorithms, we selected Random Forest as the best-performing model.


#### Testing results 

| **Model** | **Accuracy** | **Precision** | **Recall** | **F1-Score** | **ROC-AUC** | **Training Time (s)** |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0.8323 | 0.7747 | 0.7713 | 0.7730 | 0.8196 | 872.1969 |
| Random Forest | **0.8623** | 0.8044 | **0.8297** | **0.8169** | **0.9379** | 1572.2600 |
| KNN | 0.8268 | 0.7995 | 0.7104 | 0.7523 | 0.8976 | 541.4540 |
| Gradient Boosting | 0.8496 | **0.8371** | 0.7372 | 0.7840 | 0.9290 | 2461.4800 |
| Logistic Regression | 0.8268 | 0.7391 | 0.8223 | 0.7785 | 0.9110 | **20.6320** |
| **Baseline** | 0.6298 | 0.0000 | 0.0000 | 0.0000 | — | 0.0000 |



### Model Trade-offs

| Model | Advantage | Disadvantage |
|---|---|---|
| Random Forest | Best overall performance | Longer training time |
| Gradient Boosting | Highest precision | Slowest training time |
| Logistic Regression | Fastest training time | Lower overall F1-score |
| KNN | Good ROC-AUC | Slower prediction |
| Decision Tree | Easy to understand | Lower overall performance |


## 8. AI Tools Usage

The team used AI tools to support learning, development, debugging, and project documentation.

| AI Tool | Purpose |
|---|---|
| ChatGPT | Understanding machine learning concepts, explaining algorithms, debugging code, and improving project documentation. |
| GitHub Copilot | Assisting with code suggestions, code completion, and development. |
| Claude                 | To structure app.                                                                    |

AI tools were used as supporting resources throughout the project. Team members reviewed, tested, and evaluated the code and model results to ensure that the final implementation met the project requirements.

---
