"""
Train a CKD classifier pipeline and save the trained model as `trained_ckd_pipeline.joblib`.
Usage:
    python train_ckd_model.py --data sample_ckd.csv
"""
import argparse
import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

MODEL_OUT = os.path.join(os.path.dirname(__file__), 'trained_ckd_pipeline.joblib')


def build_pipeline(numeric_features, categorical_features):
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])
    clf = Pipeline([
        ('pre', preprocessor),
        ('rf', RandomForestClassifier(n_estimators=100, random_state=0))
    ])
    return clf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='sample_ckd.csv', help='CSV path')
    args = parser.parse_args()

    data_path = os.path.join(os.path.dirname(__file__), args.data) if not os.path.isabs(args.data) else args.data
    print('Loading data from', data_path)
    df = pd.read_csv(data_path)

    target_col = 'target'
    X = df.drop(columns=[target_col])
    y = df[target_col]

    numeric_features = X.select_dtypes(include=['number']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

    print('Numeric features:', numeric_features)
    print('Categorical features:', categorical_features)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    model = build_pipeline(numeric_features, categorical_features)
    print('Training model...')
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print('\nEvaluation:')
    print('Accuracy:', accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    joblib.dump(model, MODEL_OUT)
    print('Saved model to', MODEL_OUT)


if __name__ == '__main__':
    main()
