import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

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

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
)

# Scale test features
X_test_scaled = scaler.transform(X_test)

# Make predictions
y_pred = clf.predict(X_test_scaled)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy on test set: {accuracy:.4f}")

