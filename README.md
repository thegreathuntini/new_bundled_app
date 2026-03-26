# Synthetic Streamlit ML Dashboard

This project includes a ready-to-run Streamlit dashboard, a randomized synthetic dataset, and all supporting files needed to explore the data later on your machine.

## What is included

- `app.py`  
  Streamlit dashboard application

- `synthetic_dashboard_dataset.csv`  
  Randomized dataset with **350 records** and **27 columns**
  - **25 feature columns**
  - `target_regression`
  - `target_classification`

- `requirements.txt`  
  Python dependencies

## Included ML pipelines

The dashboard supports model comparison for both **Regression** and **Classification** workflows.

### Regression pipelines
- XGBoost
- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest
- CART (Decision Tree)
- Gradient Boosting
- AdaBoost
- Extra Trees
- KNN
- SVR
- CatBoost

### Classification pipelines
- XGBoost
- Logistic Regression
- Random Forest
- CART (Decision Tree)
- Gradient Boosting
- AdaBoost
- Extra Trees
- KNN
- SVC
- CatBoost

> Note: `XGBoost` and `CatBoost` are optional at runtime. If they are not installed correctly, the app will still run and simply skip those models.

## Dashboard features

- Dataset overview
- Table preview
- Data type summary
- Descriptive statistics
- Interactive histograms
- Category count plots
- Scatter plots
- Correlation heatmap
- Box plots
- Multi-model pipeline comparison
- Regression evaluation metrics:
  - R2
  - RMSE
  - MAE
- Classification evaluation metrics:
  - Accuracy
  - Precision
  - Recall
  - F1
- Best-model diagnostic plots

## Dataset details

The dataset is synthetic and randomized. It is designed for dashboard testing and model experimentation.

### Feature count
There are **25 features**:
- 20 numeric features
- 5 categorical features

### Targets
- `target_regression`
- `target_classification`

## How to run

### 1. Create and activate a virtual environment
#### Windows
```bash
python -m venv .venv
.venv\Scripts\activate
```

#### macOS / Linux
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch Streamlit
```bash
streamlit run app.py
```

## Notes

- The dashboard expects `synthetic_dashboard_dataset.csv` to be in the same folder as `app.py`.
- You can replace the dataset with your own CSV later, but you may need to update the target names or feature expectations in the app.
- This project is set up so you can unzip it and run it directly.

## Suggested next customization ideas

- Add file upload support inside Streamlit
- Add SHAP explainability
- Add feature importance charts
- Add download buttons for filtered data
- Add cross-validation and hyperparameter tuning
