# -------------------------------
# Backend Drift Checker
# Computes drift metrics and stores historical trends
# -------------------------------

import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, entropy
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
import datetime
from config import OLD_FILE_PATH, NEW_FILE_PATH, HISTORY_FILE

# from alerts import send_email_alert, send_slack_alert
from config import KS_THRESHOLD, KL_THRESHOLD

# ---------- Helper Functions ----------
def kl_divergence(old, new, bins=30):
    old_hist, _ = np.histogram(old, bins=bins, density=True)
    new_hist, _ = np.histogram(new, bins=bins, density=True)
    return entropy(old_hist + 1e-10, new_hist + 1e-10)

def prior_probability_drift(old_target, new_target):
    old_counts = old_target.value_counts(normalize=True)
    new_counts = new_target.value_counts(normalize=True)
    all_classes = old_counts.index.union(new_counts.index)
    old_counts = old_counts.reindex(all_classes, fill_value=0)
    new_counts = new_counts.reindex(all_classes, fill_value=0)
    return np.sum(np.abs(old_counts - new_counts))

def concept_drift_score(old_df, new_df, target_col):
    old_df = old_df.copy()
    new_df = new_df.copy()

    # Add source column
    old_df['__source__'] = 0
    new_df['__source__'] = 1

    # Combine datasets
    combined = pd.concat([old_df, new_df], axis=0)
    labels = combined['__source__']

    # Drop target column
    combined = combined.drop(columns=[target_col, '__source__'])

    # Encode categorical features using one-hot
    combined = pd.get_dummies(combined, drop_first=True)

    # Split train-test
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    X_train, X_test, y_train, y_test = train_test_split(
        combined, labels, test_size=0.3, random_state=42
    )

    # Fit classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    return accuracy_score(y_test, y_pred)


def compute_feature_drift(feature, old_df, new_df):
    ks_stat, ks_p = ks_2samp(old_df[feature], new_df[feature])
    kl_div = kl_divergence(old_df[feature], new_df[feature])
    if 'target' in old_df.columns and 'target' in new_df.columns:
        prior_drift = prior_probability_drift(old_df['target'], new_df['target'])
        concept_acc = concept_drift_score(old_df, new_df, 'target')
    else:
        prior_drift = None
        concept_acc = None
    return ks_stat, ks_p, kl_div, prior_drift, concept_acc

# ---------- Save Historical Metrics ----------
def save_historical_metrics(results_df):
    if not os.path.exists(os.path.dirname(HISTORY_FILE)):
        os.makedirs(os.path.dirname(HISTORY_FILE))
    results_df["Timestamp"] = datetime.datetime.now()
    if os.path.exists(HISTORY_FILE):
        history_df = pd.read_csv(HISTORY_FILE)
        history_df = pd.concat([history_df, results_df], ignore_index=True)
    else:
        history_df = results_df
    history_df.to_csv(HISTORY_FILE, index=False)
    return history_df

# ---------- Run Drift Check ----------
def run_drift_check(old_file=OLD_FILE_PATH, new_file=NEW_FILE_PATH):
    old_df = pd.read_csv(old_file)
    new_df = pd.read_csv(new_file)
    numeric_features = old_df.select_dtypes(include=[np.number]).columns
    all_results = []

    for feat in numeric_features:
        ks_stat, ks_p, kl_div, prior_drift, concept_acc = compute_feature_drift(feat, old_df, new_df)
        drift_detected = "Yes" if ks_stat > 0.05 or kl_div > 0.05 else "No"
        all_results.append({
            "Feature": feat,
            "KS Statistic": ks_stat,
            "p-value": ks_p,
            "KL Divergence": kl_div,
            "Prior Drift": prior_drift,
            "Concept Drift Accuracy": concept_acc,
            "Drift Detected": drift_detected
        })

    results_df = pd.DataFrame(all_results)
    save_historical_metrics(results_df)
        
    return results_df
