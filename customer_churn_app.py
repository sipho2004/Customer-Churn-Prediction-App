"""
Customer Churn Prediction App (Streamlit)

Save as: customer_churn_app.py

Usage:
- Upload a CSV with customer rows. Recommended columns (you can have more):
    customer_id, tenure_months, avg_purchase_value, frequency, recency_days, complaints, last_purchase_days_ago, active_days, churn (optional, 1 = churned, 0 = retained)
- If 'churn' column exists the app will train and evaluate a model.
- If no churn column, the app will train on sample data and let you produce predictions for uploaded data by aligning feature names.

Model: RandomForestClassifier (easy, robust)
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             roc_auc_score, confusion_matrix, roc_curve)
from sklearn.preprocessing import StandardScaler
from io import StringIO

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
st.title("🔮 Customer Churn Prediction App")

# ---------------- Sidebar ----------------
st.sidebar.header("Data & Model Options")
use_sample = st.sidebar.checkbox("Use sample dataset", value=True)
uploaded_file = st.sidebar.file_uploader("Upload customer CSV (optional)", type=["csv"])
test_size = st.sidebar.slider("Test set size (%)", 10, 40, 20)
n_estimators = st.sidebar.slider("RandomForest n_estimators", 50, 500, 100, step=50)
random_state = st.sidebar.number_input("Random seed", min_value=0, value=42)
prob_threshold = st.sidebar.slider("Prediction threshold (probability)", 0.1, 0.9, 0.5, step=0.05)

st.sidebar.markdown("---")
st.sidebar.write("App created to help identify customers at risk of churning.")

# ---------------- Sample data generator ----------------
def make_sample_data(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 60, n)  # months
    avg_purchase = np.round(rng.normal(200, 80, n).clip(10), 2)
    frequency = rng.integers(1, 20, n)
    recency = rng.integers(0, 365, n)  # days since last purchase
    complaints = rng.integers(0, 3, n)
    last_purchase_days = rng.integers(0, 400, n)
    active_days = rng.integers(10, 365, n)
    # create churn probability with some rule-ish signal
    prob = ( (recency / 365) * 0.4 + (complaints * 0.15) + ((30 - np.minimum(tenure,30))/30)*0.2 +
            (1 - (frequency / (frequency.max()+1))) * 0.15 )
    prob = np.clip(prob, 0, 1)
    churn = (rng.random(n) < prob).astype(int)
    df = pd.DataFrame({
        "customer_id": [f"C{100000+i}" for i in range(n)],
        "tenure_months": tenure,
        "avg_purchase_value": avg_purchase,
        "frequency": frequency,
        "recency_days": recency,
        "complaints": complaints,
        "last_purchase_days_ago": last_purchase_days,
        "active_days": active_days,
        "churn": churn
    })
    return df

# ---------------- Load data ----------------
df = None
if use_sample:
    df = make_sample_data(800, seed=random_state)
elif uploaded_file:
    try:
        raw = uploaded_file.read().decode("utf-8")
        df = pd.read_csv(StringIO(raw))
    except Exception as e:
        st.error(f"Error reading uploaded file: {e}")
        st.stop()
else:
    st.info("Enable 'Use sample dataset' or upload your own CSV to proceed.")
    st.stop()

st.subheader("Data preview (first 50 rows)")
st.dataframe(df.head(50))

# ---------------- Identify features ----------------
# Suggested numeric features (present in sample). If user's file has different names, user must map them.
default_features = ["tenure_months", "avg_purchase_value", "frequency",
                    "recency_days", "complaints", "last_purchase_days_ago", "active_days"]

available_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
st.sidebar.subheader("Feature selection")
selected_features = st.sidebar.multiselect("Choose features for model", options=[c for c in available_numeric if c != "churn"], default=[c for c in default_features if c in available_numeric])

if len(selected_features) == 0:
    st.error("Select at least one numeric feature to train a model.")
    st.stop()

# ---------------- Prepare training if label present ----------------
has_label = "churn" in df.columns
if has_label:
    st.sidebar.success("Detected churn label in dataset — will train and evaluate model.")
    # drop rows with missing label
    df = df.dropna(subset=["churn"])
    y = df["churn"].astype(int)
else:
    st.sidebar.info("No 'churn' column detected — app will train on sample and allow scoring of uploaded data (if features align).")
    # If user uploaded data without churn, we'll still attempt to score after training on sample (if use_sample True)
    y = None

# ---------------- Train/Test split & modeling ----------------
# If label exists, use this file's data for train/test. Else if using sample, use sample df as training.
if has_label:
    X = df[selected_features].fillna(0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100.0, random_state=int(random_state), stratify=y if y.nunique()>1 else None)
else:
    # No label: if user used sample data we have df and churn; else we trained on the sample earlier, but uploaded data lacks churn -> we need separate train sample
    if use_sample:
        # when using sample and no label? impossible because sample has churn. keep consistent
        X = df[selected_features].fillna(0)
        X_train, X_test, y_train, y_test = train_test_split(X, df["churn"], test_size=test_size/100.0, random_state=int(random_state), stratify=df["churn"])
    else:
        # case: user uploaded unlabeled data. train on a generated sample, then score uploaded
        training_df = make_sample_data(1500, seed=1)
        X_train = training_df[selected_features].fillna(0)
        y_train = training_df["churn"].astype(int)
        # no X_test / y_test available for uploaded file (we'll still score it)
        X_test = None
        y_test = None

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train model
model = RandomForestClassifier(n_estimators=int(n_estimators), random_state=int(random_state))
model.fit(X_train_scaled, y_train)

st.subheader("Model training complete")
st.write(f"Trained RandomForest on {len(X_train)} rows with features: {selected_features}")

# ---------------- Evaluate if test set available ----------------
if X_test is not None and y_test is not None:
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:,1]
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_test, y_proba)
    except:
        auc = float("nan")
    st.subheader("Evaluation on test set")
    st.metric("Accuracy", f"{acc:.3f}")
    st.metric("Precision", f"{prec:.3f}")
    st.metric("Recall", f"{rec:.3f}")
    st.metric("ROC AUC", f"{auc:.3f}" if not np.isnan(auc) else "N/A")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    for (i,j), val in np.ndenumerate(cm):
        ax.text(j, i, int(val), ha="center", va="center", color="black")
    st.pyplot(fig)

    # ROC curve
    if not np.isnan(auc):
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig2, ax2 = plt.subplots()
        ax2.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
        ax2.plot([0,1],[0,1], linestyle="--", color="grey")
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate")
        ax2.set_title("ROC Curve")
        ax2.legend()
        st.pyplot(fig2)

# ---------------- Score uploaded/unseen data ----------------
st.subheader("Score dataset: churn probability & predictions")

# Determine dataset to score: if user uploaded unlabeled file, score that; else score the entire df (if labelled, also show predictions)
if (uploaded_file is not None) and (not has_label):
    score_df = df.copy()  # user's uploaded data when no label present
else:
    # score full dataset (labelled or sample)
    score_df = df.copy()

# prepare features for scoring
missing_feats = [f for f in selected_features if f not in score_df.columns]
if missing_feats:
    st.warning(f"The following selected features are missing from the scored dataset: {missing_feats}. They will be filled with zeros.")
    for f in missing_feats:
        score_df[f] = 0

X_score = score_df[selected_features].fillna(0)
X_score_scaled = scaler.transform(X_score)
probs = model.predict_proba(X_score_scaled)[:,1]
preds = (probs >= prob_threshold).astype(int)

score_df["churn_probability"] = np.round(probs, 3)
score_df["predicted_churn"] = preds

st.dataframe(score_df.head(100))

# Download predictions
download_cols = ["customer_id"] + selected_features + ["churn_probability", "predicted_churn"]
available_download_cols = [c for c in download_cols if c in score_df.columns]
csv_data = score_df[available_download_cols].to_csv(index=False).encode("utf-8")
st.download_button("Download predictions CSV", data=csv_data, file_name="churn_predictions.csv", mime="text/csv")

# ---------------- Feature importance ----------------
st.subheader("Feature importance (Random Forest)")
importances = model.feature_importances_
fi_df = pd.DataFrame({"feature": selected_features, "importance": importances}).sort_values("importance", ascending=False)
st.dataframe(fi_df.reset_index(drop=True))
fig3, ax3 = plt.subplots()
ax3.barh(fi_df["feature"], fi_df["importance"])
ax3.invert_yaxis()
ax3.set_xlabel("Importance")
ax3.set_title("Feature Importances")
st.pyplot(fig3)

st.markdown("---")
st.caption("Notes: This is a learning/demo app. For production use, add cross validation, hyperparameter tuning, and consider imbalanced-class techniques (SMOTE, class weights).")
