import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, recall_score, r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.ensemble import AdaBoostRegressor, AdaBoostClassifier, ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC

import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Synthetic ML Dashboard", layout="wide")

st.title("Synthetic Streamlit ML Dashboard")
st.caption("Interactive dashboard for data exploration, visualization, and pipeline comparison.")

@st.cache_data
def load_data():
    return pd.read_csv("synthetic_dashboard_dataset.csv")

df = load_data()

st.sidebar.header("Controls")
problem_type = st.sidebar.selectbox("Problem Type", ["Regression", "Classification"])
target = "target_regression" if problem_type == "Regression" else "target_classification"
exclude_targets = ["target_regression", "target_classification"]

feature_columns = [c for c in df.columns if c not in exclude_targets]
selected_features = st.sidebar.multiselect(
    "Features to use",
    feature_columns,
    default=feature_columns
)

test_size = st.sidebar.slider("Test size", 0.15, 0.40, 0.25, 0.05)
random_state = st.sidebar.number_input("Random state", min_value=0, max_value=10000, value=42, step=1)
run_modeling = st.sidebar.button("Run Modeling")

if not selected_features:
    st.error("Select at least one feature to continue.")
    st.stop()

X = df[selected_features].copy()
y = df[target].copy()

numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

def build_preprocessor(scale_numeric=False):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=numeric_steps)
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

def get_models(problem_type):
    models = {}

    if problem_type == "Regression":
        models["Linear Regression"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", LinearRegression())
        ])
        models["Ridge Regression"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", Ridge(alpha=1.0))
        ])
        models["Lasso Regression"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", Lasso(alpha=0.01))
        ])
        models["Random Forest"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestRegressor(n_estimators=250, random_state=random_state, n_jobs=-1))
        ])
        models["CART (Decision Tree)"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", DecisionTreeRegressor(max_depth=8, random_state=random_state))
        ])
        models["Gradient Boosting"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", GradientBoostingRegressor(random_state=random_state))
        ])
        models["AdaBoost"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", AdaBoostRegressor(random_state=random_state))
        ])
        models["Extra Trees"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", ExtraTreesRegressor(n_estimators=250, random_state=random_state, n_jobs=-1))
        ])
        models["KNN"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", KNeighborsRegressor(n_neighbors=7))
        ])
        models["SVR"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", SVR())
        ])
        try:
            from xgboost import XGBRegressor
            models["XGBoost"] = Pipeline([
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("model", XGBRegressor(
                    n_estimators=250,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="reg:squarederror",
                    random_state=random_state
                ))
            ])
        except Exception:
            pass
        try:
            from catboost import CatBoostRegressor
            models["CatBoost"] = Pipeline([
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("model", CatBoostRegressor(verbose=0, random_state=random_state))
            ])
        except Exception:
            pass

    else:
        models["Logistic Regression"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=2000))
        ])
        models["Random Forest"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestClassifier(n_estimators=250, random_state=random_state, n_jobs=-1))
        ])
        models["CART (Decision Tree)"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", DecisionTreeClassifier(max_depth=8, random_state=random_state))
        ])
        models["Gradient Boosting"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", GradientBoostingClassifier(random_state=random_state))
        ])
        models["AdaBoost"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", AdaBoostClassifier(random_state=random_state))
        ])
        models["Extra Trees"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", ExtraTreesClassifier(n_estimators=250, random_state=random_state, n_jobs=-1))
        ])
        models["KNN"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", KNeighborsClassifier(n_neighbors=7))
        ])
        models["SVC"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", SVC(probability=True))
        ])
        try:
            from xgboost import XGBClassifier
            models["XGBoost"] = Pipeline([
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("model", XGBClassifier(
                    n_estimators=250,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    eval_metric="logloss",
                    random_state=random_state
                ))
            ])
        except Exception:
            pass
        try:
            from catboost import CatBoostClassifier
            models["CatBoost"] = Pipeline([
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("model", CatBoostClassifier(verbose=0, random_state=random_state))
            ])
        except Exception:
            pass

    return models

def regression_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": rmse,
        "MAE": float(mean_absolute_error(y_true, y_pred))
    }

def classification_metrics(y_true, y_pred):
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0))
    }

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Data Explorer", "Visualizations", "Modeling"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(df))
    c2.metric("Columns", len(df.columns))
    c3.metric("Selected Features", len(selected_features))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Data Types")
    dtype_df = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(dt) for dt in df.dtypes],
        "missing_values": df.isna().sum().values
    })
    st.dataframe(dtype_df, use_container_width=True)

with tab2:
    st.subheader("Feature Summary")
    st.dataframe(df[selected_features + [target]].describe(include="all").transpose(), use_container_width=True)

    chosen_col = st.selectbox("Pick a column to inspect", selected_features, key="explore_col")
    if pd.api.types.is_numeric_dtype(df[chosen_col]):
        fig = px.histogram(df, x=chosen_col, marginal="box", title=f"Distribution: {chosen_col}")
        st.plotly_chart(fig, use_container_width=True)
    else:
        vc = df[chosen_col].value_counts(dropna=False).reset_index()
        vc.columns = [chosen_col, "count"]
        fig = px.bar(vc, x=chosen_col, y="count", title=f"Category Counts: {chosen_col}")
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Interactive Visualizations")

    num_choices = [c for c in selected_features if pd.api.types.is_numeric_dtype(df[c])]
    cat_choices = [c for c in selected_features if c not in num_choices]

    if len(num_choices) >= 2:
        x_axis = st.selectbox("X-axis", num_choices, index=0)
        y_axis = st.selectbox("Y-axis", num_choices, index=min(1, len(num_choices)-1))
        color_by = st.selectbox("Color by", ["None"] + cat_choices + [target], index=0)
        color_arg = None if color_by == "None" else color_by
        fig = px.scatter(df, x=x_axis, y=y_axis, color=color_arg, hover_data=selected_features[:10], title="Scatter Plot")
        st.plotly_chart(fig, use_container_width=True)

        corr_df = df[num_choices + [target]].corr(numeric_only=True)
        fig_corr = px.imshow(corr_df, text_auto=".2f", aspect="auto", title="Correlation Heatmap")
        st.plotly_chart(fig_corr, use_container_width=True)

    if len(cat_choices) >= 1 and len(num_choices) >= 1:
        box_cat = st.selectbox("Categorical feature for box plot", cat_choices, key="box_cat")
        box_num = st.selectbox("Numeric feature for box plot", num_choices, key="box_num")
        fig_box = px.box(df, x=box_cat, y=box_num, color=box_cat, title="Box Plot by Category")
        st.plotly_chart(fig_box, use_container_width=True)

if run_modeling:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if problem_type == "Classification" else None
    )

    models = get_models(problem_type)
    results = []
    prediction_store = {}

    with tab4:
        st.subheader(f"{problem_type} Pipeline Comparison")
        progress = st.progress(0)
        total_models = max(len(models), 1)

        for idx, (name, model) in enumerate(models.items(), start=1):
            try:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                prediction_store[name] = preds

                metrics = regression_metrics(y_test, preds) if problem_type == "Regression" else classification_metrics(y_test, preds)
                row = {"Model": name}
                row.update(metrics)
                results.append(row)
            except Exception as e:
                results.append({"Model": name, "Error": str(e)})

            progress.progress(idx / total_models)

        results_df = pd.DataFrame(results)

        if problem_type == "Regression":
            sort_metric = "R2" if "R2" in results_df.columns else None
        else:
            sort_metric = "F1" if "F1" in results_df.columns else None

        if sort_metric:
            results_df = results_df.sort_values(sort_metric, ascending=False, na_position="last")

        st.dataframe(results_df, use_container_width=True)

        metric_cols = [c for c in results_df.columns if c != "Model" and c != "Error"]
        if metric_cols:
            melt_df = results_df[["Model"] + metric_cols].melt(id_vars="Model", var_name="Metric", value_name="Value")
            fig = px.bar(melt_df, x="Model", y="Value", color="Metric", barmode="group", title="Model Metric Comparison")
            st.plotly_chart(fig, use_container_width=True)

        valid_models = [m for m in results_df["Model"].tolist() if m in prediction_store]
        if valid_models:
            best_model = results_df.iloc[0]["Model"]
            st.markdown(f"### Best Model: {best_model}")

            preds = prediction_store[best_model]
            if problem_type == "Regression":
                pred_df = pd.DataFrame({"Actual": y_test.reset_index(drop=True), "Predicted": preds})
                fig_pred = px.scatter(pred_df, x="Actual", y="Predicted", trendline="ols", title=f"Actual vs Predicted: {best_model}")
                st.plotly_chart(fig_pred, use_container_width=True)

                residuals = y_test.reset_index(drop=True) - preds
                fig_resid = px.histogram(residuals, nbins=25, title=f"Residual Distribution: {best_model}")
                st.plotly_chart(fig_resid, use_container_width=True)
            else:
                cm = confusion_matrix(y_test, preds)
                fig_cm = go.Figure(data=go.Heatmap(z=cm, x=["Pred 0", "Pred 1"], y=["Actual 0", "Actual 1"]))
                fig_cm.update_layout(title=f"Confusion Matrix: {best_model}")
                st.plotly_chart(fig_cm, use_container_width=True)

                pred_df = pd.DataFrame({
                    "Actual": y_test.reset_index(drop=True).astype(str),
                    "Predicted": pd.Series(preds).astype(str)
                })
                fig_counts = px.histogram(pred_df, x="Predicted", color="Actual", barmode="group", title=f"Prediction Distribution: {best_model}")
                st.plotly_chart(fig_counts, use_container_width=True)
else:
    with tab4:
        st.info("Choose your settings in the sidebar and click **Run Modeling** to compare the pipelines.")
