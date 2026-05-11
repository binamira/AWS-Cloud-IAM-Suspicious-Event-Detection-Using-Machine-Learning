# AWS Cloud IAM Suspicious Event Detection Using Machine Learning


## Overview

AWS Cloud IAM Suspicious Event Detection Using Machine Learning is a machine learning based cloud security analysis project designed to classify cloud activity logs as either **normal** or **suspicious**. The project focuses on detecting potentially risky cloud events using event metadata, identity related fields, error indicators, time based features, and engineered behavioral features.

The notebook implements a complete experimental pipeline starting from raw dataset loading and parsing, followed by data cleaning, suspicious event labeling, feature engineering, preprocessing, model training, and model evaluation. The goal is to compare multiple supervised machine learning algorithms and evaluate how well they can identify suspicious cloud events in a cloud IAM and API activity dataset.

This project is implemented in Google Colab using Python and common machine learning libraries such as pandas, NumPy, scikit-learn, XGBoost, and Matplotlib.

---

## Project Objective

The main objective of this project is to build a binary classification pipeline that can distinguish between normal and suspicious cloud events.

The project specifically aims to:

- Load and clean a cloud misconfiguration or cloud IAM activity dataset.
- Parse raw event records into structured tabular format.
- Define suspicious cloud behavior using security relevant rules.
- Engineer useful features from event metadata.
- Train multiple machine learning models for suspicious event detection.
- Compare model performance using standard classification metrics.
- Visualize model performance using confusion matrices and ROC curves.

---

## Problem Context

Cloud environments generate large volumes of logs from identity, access management, API calls, configuration changes, and user activity. Some of these events may indicate risky behavior, misconfiguration, privilege abuse, unauthorized access attempts, or suspicious role usage.

Manual inspection of these logs is difficult because cloud activity data is usually high volume, heterogeneous, and noisy. Machine learning can support security monitoring by learning patterns from event attributes and helping classify whether an event should be treated as suspicious.

This project approaches the problem as a supervised binary classification task:

```text
0 = Normal event
1 = Suspicious event
```

---

## Dataset

The notebook uses an Excel dataset named:

```text
misconfiguration_dataset.xlsx
```

The dataset is loaded from Google Drive inside Google Colab:

```python
/content/drive/MyDrive/cloud-computing-projects/misconfiguration_dataset.xlsx
```

The raw file contains cloud event records that are parsed and converted into a structured pandas DataFrame. Since the data is initially stored in a format that requires additional parsing, the notebook reconstructs the tabular structure using CSV style parsing logic.

### Important Dataset Fields

The project uses several cloud event related fields, including:

- `eventTime`
- `eventSource`
- `eventName`
- `awsRegion`
- `eventType`
- `eventCategory`
- `errorCode`
- `RoleName`
- `readOnly`
- `requestParameters`
- `responseElements`
- `userAgent`

These fields are used either directly as model inputs or indirectly for feature engineering and suspicious label generation.

---

## Suspicious Event Labeling Logic

The target variable is created as a binary label named:

```text
is_suspicious
```

An event is labeled as suspicious if at least one of the following conditions is true:

1. The event contains an error code.
2. The event name belongs to a predefined list of sensitive IAM related operations.
3. The role name is unknown and the event is not read only.

The suspicious event logic is implemented as:

```python
df["is_suspicious"] = (
    df["errorCode"].notna() |
    df["eventName"].isin(sensitive_events) |
    ((df["RoleName"] == "UnknownRole") & (df["readOnly"] == False))
).astype(int)
```

### Sensitive Events

The sensitive events list includes IAM and policy related actions such as:

- `AssumeRole`
- `PutRolePolicy`
- `AttachRolePolicy`
- `CreatePolicy`
- `CreateRole`
- `UpdateAssumeRolePolicy`
- `DeletePolicy`
- `DeleteRole`
- `PassRole`
- `DetachRolePolicy`
- `PutUserPolicy`
- `AttachUserPolicy`

These operations are security relevant because they may affect permissions, roles, policies, access control, and privilege boundaries inside a cloud environment.

---

## Data Cleaning

The notebook performs basic data cleaning by replacing empty and invalid string values with missing values.

Examples of cleaned values include:

```text
"", " ", "None", "none", "null", "NULL", "nan"
```

These values are replaced with `NaN` to make missing value handling more consistent during preprocessing.

The notebook also checks:

- Dataset shape
- Column names
- Data types
- Missing value counts
- Suspicious versus normal class distribution

---

## Feature Engineering

The project creates multiple additional features to improve model learning.

### Time Based Features

The `eventTime` column is converted into datetime format and used to extract:

- `event_hour`
- `event_day`
- `event_month`
- `event_weekday`

These features help the models capture temporal patterns in cloud activity.

### Error and Role Based Features

The notebook creates security relevant binary indicators:

- `has_error`
- `is_unknown_role`

These features represent whether the event contains an error and whether the role is unknown.

### Text Length Based Features

The project also extracts length based numerical features from semi structured fields:

- `request_len`
- `response_len`
- `useragent_len`

These features help represent the complexity or size of request parameters, response elements, and user agent strings without directly modeling the full raw text.

---

## Model Input Features

The final feature set is divided into categorical and numerical columns.

### Categorical Features

```python
categorical_cols = [
    "eventSource",
    "eventName",
    "awsRegion",
    "eventType",
    "eventCategory"
]
```

### Numerical Features

```python
numerical_cols = [
    "event_hour",
    "event_day",
    "event_month",
    "event_weekday",
    "request_len",
    "response_len",
    "useragent_len"
]
```

The target variable is:

```python
y = df["is_suspicious"]
```

---

## Train Test Split

The dataset is split into training and testing subsets using an 80 percent and 20 percent split.

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

Stratified splitting is used to preserve the class distribution of normal and suspicious events across the training and testing sets.

---

## Preprocessing Pipeline

The project uses a `ColumnTransformer` to apply different preprocessing steps to numerical and categorical features.

### Numerical Preprocessing

Numerical features are processed using:

- Median imputation
- Standard scaling

```python
Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
```

### Categorical Preprocessing

Categorical features are processed using:

- Most frequent value imputation
- One hot encoding

```python
Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
```

The full preprocessing pipeline allows all models to receive clean numerical input while preserving a reproducible workflow.

---

## Machine Learning Models

The notebook trains and evaluates five supervised machine learning models.

### 1. Logistic Regression

Logistic Regression is used as a linear baseline model. It is configured with:

- `max_iter=1000`
- `class_weight="balanced"`

The class weighting helps reduce the effect of class imbalance.

### 2. Decision Tree Classifier

The Decision Tree model is configured with:

- `random_state=42`
- `class_weight="balanced"`
- `max_depth=10`

The maximum depth limits model complexity and helps reduce overfitting.

### 3. Random Forest Classifier

The Random Forest model is configured with:

- `n_estimators=200`
- `random_state=42`
- `class_weight="balanced"`
- `n_jobs=1`

Random Forest improves robustness by combining multiple decision trees.

### 4. XGBoost Classifier

The XGBoost model is configured with:

- `n_estimators=200`
- `max_depth=6`
- `learning_rate=0.1`
- `subsample=0.8`
- `colsample_bytree=0.8`
- `random_state=42`
- `eval_metric="logloss"`
- `scale_pos_weight=9.87`

The `scale_pos_weight` parameter is used to address class imbalance by giving more importance to the minority class.

### 5. Support Vector Machine

The SVM model uses an RBF kernel and is configured with:

- `kernel="rbf"`
- `class_weight="balanced"`
- `probability=True`
- `random_state=42`

Probability estimation is enabled so that ROC curve analysis can be performed.

---

## Evaluation Metrics

Each model is evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1 score
- Confusion matrix
- Classification report
- ROC curve
- AUC score

### Why These Metrics Matter

Accuracy alone can be misleading in security datasets because suspicious events are often less frequent than normal events. For this reason, precision, recall, and F1 score are especially important.

- **Precision** measures how many predicted suspicious events are actually suspicious.
- **Recall** measures how many true suspicious events were successfully detected.
- **F1 score** balances precision and recall.
- **Confusion matrices** show false positives and false negatives directly.
- **ROC curves** show how well each model separates normal and suspicious events across different thresholds.

---

## Visualizations

The notebook generates visual outputs for model comparison.

### Confusion Matrices

A confusion matrix is generated and saved for each model:

```text
confusion_matrix_logistic_regression.png
confusion_matrix_decision_tree.png
confusion_matrix_random_forest.png
confusion_matrix_xgboost.png
confusion_matrix_svm.png
```

### ROC Curve Grid

A combined ROC curve visualization is also generated and saved as:

```text
roc_curves_grid.png
```

These visualizations help compare the classification behavior of different models more clearly.

---

## Repository Structure

A recommended repository structure is:

```text
SuspiciousCloudEventDetector/
│
├── SuspiciousCloudEventDetector.ipynb
├── README.md
├── requirements.txt
├── data/
│   └── misconfiguration_dataset.xlsx
├── outputs/
│   ├── confusion_matrix_logistic_regression.png
│   ├── confusion_matrix_decision_tree.png
│   ├── confusion_matrix_random_forest.png
│   ├── confusion_matrix_xgboost.png
│   ├── confusion_matrix_svm.png
│   └── roc_curves_grid.png
└── .gitignore
```

If the dataset is private or too large, it should not be uploaded directly to GitHub. In that case, include instructions explaining where the dataset should be placed locally.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/SuspiciousCloudEventDetector.git
cd SuspiciousCloudEventDetector
```

Install the required Python packages:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib openpyxl
```

Alternatively, create a `requirements.txt` file with:

```text
pandas
numpy
scikit-learn
xgboost
matplotlib
openpyxl
```

Then install everything using:

```bash
pip install -r requirements.txt
```

---

## How to Run

### Option 1: Run in Google Colab

1. Open the notebook in Google Colab.
2. Mount Google Drive.
3. Place the dataset in the expected path:

```text
/content/drive/MyDrive/cloud-computing-projects/misconfiguration_dataset.xlsx
```

4. Run the notebook cells from top to bottom.

### Option 2: Run Locally

1. Clone the repository.
2. Install the required packages.
3. Place the dataset in a local `data/` folder.
4. Update the dataset path inside the notebook.
5. Run the notebook using Jupyter Notebook or JupyterLab.

---

## Example Workflow

The notebook follows this workflow:

```text
Load dataset
        ↓
Parse raw records
        ↓
Clean missing and invalid values
        ↓
Create suspicious event labels
        ↓
Extract time based and behavioral features
        ↓
Split data into train and test sets
        ↓
Apply preprocessing pipeline
        ↓
Train multiple ML models
        ↓
Evaluate model performance
        ↓
Generate comparison tables and visualizations
```

---

## Important Notes

The feature `readOnly` is not directly used as a final model feature because it may introduce leakage. Since it contributes to the suspicious labeling rule, including it directly as an input feature could make the model learn the labeling rule too easily rather than learning more generalizable event behavior.

This project is intended as an educational and experimental cloud security machine learning pipeline. It should not be used as a production grade detection system without additional validation, real cloud logs, threat intelligence integration, threshold tuning, and monitoring logic.

---

## Future Improvements

Possible improvements include:

- Add cross validation for more reliable performance estimation.
- Tune hyperparameters using grid search or randomized search.
- Add more cloud security specific features from IAM policies, source IPs, user identities, and API categories.
- Evaluate the model on a separate unseen dataset.
- Save the best performing trained model using `joblib`.
- Add explainability using feature importance or SHAP analysis.
- Convert the notebook into a modular Python package.
- Build a simple dashboard for reviewing suspicious events.
- Add automated reporting for high risk cloud activities.

---

## Technologies Used

- Python
- Google Colab
- pandas
- NumPy
- scikit-learn
- XGBoost
- Matplotlib
- openpyxl

---

## Author

Developed by **Amira Malek** as a machine learning based cloud security project for detecting suspicious cloud events from cloud activity logs.

---

## License

This project can be released under the MIT License, unless another license is required by the dataset or course instructions.
