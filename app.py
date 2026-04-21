from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os, pickle

app = Flask(__name__)

# ── Global model variables ──────────────────────────────────────────────────
model = None
le    = None
features = ["absences", "studytime", "G1", "G2", "failures", "freetime", "goout", "health"]

def train_model():
    """Train Random Forest on student_data.csv and cache to model.pkl"""
    global model, le

    csv_path = os.path.join(os.path.dirname(__file__), "student_data.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError("student_data.csv not found. Place it in the same folder as app.py.")

    df = pd.read_csv(csv_path)

    def classify(g):
        if g < 10: return "Low"
        elif g < 15: return "Medium"
        return "High"

    df["performance"] = df["G3"].apply(classify)

    X = df[features]
    y = df["performance"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    # Cache
    with open("model.pkl", "wb") as f:
        pickle.dump((model, le), f)

    print(f"Model trained. Classes: {le.classes_}")

def load_or_train():
    global model, le
    if os.path.exists("model.pkl"):
        with open("model.pkl", "rb") as f:
            model, le = pickle.load(f)
        print("Model loaded from cache.")
    else:
        train_model()

# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        values = [float(data[f]) for f in features]
        X_input = np.array(values).reshape(1, -1)

        pred_enc   = model.predict(X_input)[0]
        pred_label = le.inverse_transform([pred_enc])[0]
        proba      = model.predict_proba(X_input)[0]

        proba_dict = {cls: round(float(p)*100, 1)
                      for cls, p in zip(le.classes_, proba)}

        return jsonify({
            "prediction": pred_label,
            "probabilities": proba_dict
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/retrain", methods=["POST"])
def retrain():
    try:
        if os.path.exists("model.pkl"):
            os.remove("model.pkl")
        train_model()
        return jsonify({"message": "Model retrained successfully."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Entry ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    load_or_train()
    app.run(debug=True)
