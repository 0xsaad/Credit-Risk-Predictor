from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import os

app = Flask(__name__)
CORS(app)  # Allow requests from Netlify frontend

# ─── Train model exactly as in Jupyter notebook ───────────────────────────────
def train_model():
    df = pd.read_csv('german_credit_data.csv', index_col=0)

    # Fill missing categorical values
    df['Saving accounts'] = df['Saving accounts'].fillna('unknown')
    df['Checking account'] = df['Checking account'].fillna('unknown')

    # Convert target: good=1, bad=0
    df['Risk'] = df['Risk'].map({'good': 1, 'bad': 0})

    # Encode categorical variables
    df_encoded = df.copy()
    categorical_cols = ['Sex', 'Housing', 'Saving accounts', 'Checking account', 'Purpose']
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        encoders[col] = le

    X = df_encoded.drop('Risk', axis=1)
    y = df_encoded['Risk']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Tuned RF (best model from notebook: 77.5% accuracy)
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)

    return rf, encoders, X.columns.tolist()


MODEL, ENCODERS, FEATURE_COLS = train_model()

# Allowed category values (from data)
CATEGORIES = {
    'Sex': ['male', 'female'],
    'Housing': ['free', 'own', 'rent'],
    'Saving accounts': ['little', 'moderate', 'quite rich', 'rich', 'unknown'],
    'Checking account': ['little', 'moderate', 'rich', 'unknown'],
    'Purpose': ['business', 'car', 'domestic appliances', 'education',
                'furniture/equipment', 'radio/TV', 'repairs', 'vacation/others'],
    'Job': [0, 1, 2, 3]
}


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Build input row
        input_data = {
            'Age': int(data['age']),
            'Sex': data['sex'],
            'Job': int(data['job']),
            'Housing': data['housing'],
            'Saving accounts': data['saving_accounts'],
            'Checking account': data['checking_account'],
            'Credit amount': int(data['credit_amount']),
            'Duration': int(data['duration']),
            'Purpose': data['purpose'],
        }

        df_input = pd.DataFrame([input_data])

        # Encode categoricals using fitted encoders
        for col, le in ENCODERS.items():
            val = df_input[col].values[0]
            if val not in le.classes_:
                df_input[col] = le.transform([le.classes_[0]])[0]
            else:
                df_input[col] = le.transform([val])[0]

        # Ensure column order
        df_input = df_input[FEATURE_COLS]

        prob = MODEL.predict_proba(df_input)[0]  # [P(bad), P(good)]
        prediction = int(MODEL.predict(df_input)[0])

        # Feature importances
        importances = MODEL.feature_importances_
        feat_imp = [
            {'feature': f, 'importance': round(float(v), 4)}
            for f, v in sorted(zip(FEATURE_COLS, importances), key=lambda x: -x[1])
        ]

        return jsonify({
            'prediction': 'Good' if prediction == 1 else 'Bad',
            'probability_good': round(float(prob[1]) * 100, 1),
            'probability_bad': round(float(prob[0]) * 100, 1),
            'feature_importances': feat_imp[:6],
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860)
