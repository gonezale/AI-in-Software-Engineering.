# ai_suggested_sort.py
from typing import List, Dict, Any

def sort_dicts_by_key_ai(items: List[Dict[str, Any]], key: str, reverse: bool=False) -> List[Dict[str, Any]]:
    """
    AI-suggested approach — concise, uses sorted with key and a safe get.
    Returns a new list sorted by items[i][key] (items missing key are treated as None).
    """
    # Use tuple to provide stable sort when key is missing: (key_is_none, key_value)
    def _sort_key(d):
        v = d.get(key, None)
        return (v is None, v)  # None sorts after actual values

    return sorted(items, key=_sort_key, reverse=reverse)


# manual_sort.py
from typing import List, Dict, Any

def sort_dicts_by_key_manual(items: List[Dict[str, Any]], key: str, reverse: bool=False) -> List[Dict[str, Any]]:
    """
    Manual approach: separate items that have the key and those that don't,
    coerce comparable types where sensible, and then merge.
    """
    with_key = []
    without_key = []
    for d in items:
        if key in d and d[key] is not None:
            with_key.append(d)
        else:
            without_key.append(d)

    # Attempt safe comparison: if numeric strings present convert where possible
    def safe_val(x):
        v = x.get(key)
        # try numeric conversion
        try:
            return float(v)
        except Exception:
            return v

    with_key.sort(key=safe_val, reverse=reverse)
    # decide whether to place missing-key items at end (default)
    return with_key + without_key


# test_login_selenium.py
# Requirements: selenium, pytest (optional), chromedriver in PATH
# pip install selenium pytest

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
import time

CHROME_DRIVER_PATH = None  # if chromedriver in PATH, keep None

LOGIN_URL = "https://example.com/login"   # <-- change to your login page
USERNAME_SELECTOR = "input#username"      # <-- change to actual selector
PASSWORD_SELECTOR = "input#password"
SUBMIT_SELECTOR = "button[type=submit]"
SUCCESS_ASSERT_SELECTOR = "div.dashboard"  # element present after successful login
ERROR_SELECTOR = "div.alert-danger"       # element shown on invalid credentials

def run_login_test(valid_credentials=True):
    opts = Options()
    opts.add_argument("--headless=new")  # remove if you want to see the browser
    driver = webdriver.Chrome(executable_path=CHROME_DRIVER_PATH, options=opts) if CHROME_DRIVER_PATH else webdriver.Chrome(options=opts)
    driver.get(LOGIN_URL)
    time.sleep(1)

    if valid_credentials:
        username = "valid_user"
        password = "correct_password"
    else:
        username = "invalid_user"
        password = "wrong_pass"

    driver.find_element(By.CSS_SELECTOR, USERNAME_SELECTOR).clear()
    driver.find_element(By.CSS_SELECTOR, USERNAME_SELECTOR).send_keys(username)
    driver.find_element(By.CSS_SELECTOR, PASSWORD_SELECTOR).clear()
    driver.find_element(By.CSS_SELECTOR, PASSWORD_SELECTOR).send_keys(password)
    driver.find_element(By.CSS_SELECTOR, SUBMIT_SELECTOR).click()
    time.sleep(2)  # allow for page load / result

    test_passed = False
    try:
        if valid_credentials:
            # check for element present on dashboard to confirm success
            driver.find_element(By.CSS_SELECTOR, SUCCESS_ASSERT_SELECTOR)
            test_passed = True
        else:
            # check for error alert on invalid credentials
            driver.find_element(By.CSS_SELECTOR, ERROR_SELECTOR)
            test_passed = True
    except Exception:
        test_passed = False

    driver.quit()
    return test_passed

if __name__ == "__main__":
    print("Running valid credentials test...")
    print("PASS" if run_login_test(valid_credentials=True) else "FAIL")
    print("Running invalid credentials test...")
    print("PASS" if run_login_test(valid_credentials=False) else "FAIL")


# task3_priority_prediction.ipynb (code cells shown as .py)
# pip install scikit-learn pandas numpy matplotlib

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# 1. Load dataset (assumes 'data.csv' is the Kaggle Breast Cancer dataset)
# Example dataset: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
df = pd.read_csv("data.csv")  # adjust path

# Quick peek
print(df.shape)
print(df.columns)

# 2. Preprocess: drop non-feature columns
if 'id' in df.columns: df = df.drop(columns=['id'])
# If diagnosis present (M/B) -> map to numeric (not used directly), but we'll create priority
if 'diagnosis' in df.columns:
    df['diagnosis_num'] = df['diagnosis'].map({'B':0, 'M':1})

# 3. Create synthetic 'issue priority' target:
# Approach: use 'mean radius' or 'diagnosis_num' if present to derive priority.
# We'll compute a score (e.g., mean of some features) and bin into 3 classes.
feature_for_priority = 'radius_mean' if 'radius_mean' in df.columns else df.columns[0]
score = df[feature_for_priority].astype(float)
# Bin into three quantiles: low(0), medium(1), high(2)
df['priority'] = pd.qcut(score, q=3, labels=['low','medium','high'])

# 4. Feature selection
X = df.select_dtypes(include=[np.number]).drop(columns=['priority'], errors='ignore')
# If 'priority' accidentally numeric, ensure it's excluded
y = df['priority'].astype(str)

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# 6. Scaling (optional for RF not strictly required)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Model training
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_scaled, y_train)

# 8. Predictions & evaluation
y_pred = rf.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
print("Accuracy:", acc)
print("F1 (weighted):", f1)
print(classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))


