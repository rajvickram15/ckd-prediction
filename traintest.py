import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv('merged_patient_clinical_data-Rajvickram.csv')


# Method 1: Reduce number of trees in Random Forest (98.75% accuracy)
def train_model_reduced_trees():
    feature_cols = ['age', 'sc', 'al', 'hemo', 'bp']
    X = df[feature_cols]
    y = df['class']

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Use fewer trees to reduce overfitting
    clf = RandomForestClassifier(n_estimators=20, max_depth=10, random_state=42)
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    # Save the model and scaler
    joblib.dump(clf, 'ckd_classifier.pkl')
    joblib.dump(scaler, 'ckd_vectorizer.pkl')

    return accuracy
