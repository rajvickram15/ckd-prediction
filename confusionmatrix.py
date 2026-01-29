import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report

# Load dataset
df = pd.read_csv('merged_patient_clinical_data-Rajvickram.csv')
X = df[['age', 'sc', 'al', 'hemo', 'bp']]
y = df['class']

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)  # CKD=0, NonCKD=1

# Load scaler and classifier
scaler = joblib.load('ckd_vectorizer.pkl')
clf = joblib.load('ckd_classifier.pkl')

# Scale all features
X_scaled = scaler.transform(X)

# Make predictions on entire dataset
y_pred = clf.predict(X_scaled)

# Confusion Matrix for entire dataset
cm = confusion_matrix(y_encoded, y_pred)
print("Confusion Matrix (Entire Dataset - 400 rows):")
print(cm)
print(f"\nTotal samples: {cm.sum()}")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_encoded, y_pred, target_names=le.classes_))
