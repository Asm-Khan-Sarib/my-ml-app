
import os
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template

# Load model bundle at startup
BUNDLE_PATH = os.path.join(os.path.dirname(__file__), "model", "model.pkl")

bundle = joblib.load(BUNDLE_PATH)
model = bundle["model"]
FEATURE_NAMES = bundle["feature_names"]
CLASSES = bundle["classes_"]

app = Flask(__name__, template_folder="templates", static_folder="static")

@app.route("/health")
def health():
    return {"status": "ok", "classes": len(CLASSES)}, 200

@app.route("/")
def index():
    return render_template("index.html", feature_names=FEATURE_NAMES)

@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}

    # Case 1: list under 'input'
    if "input" in payload and isinstance(payload["input"], list):
        arr = payload["input"]
        if len(arr) != len(FEATURE_NAMES):
            return jsonify({"error": f"'input' must have {len(FEATURE_NAMES)} values in order {FEATURE_NAMES}"}), 400
        try:
            x = np.array(arr, dtype=float).reshape(1, -1)
        except Exception:
            return jsonify({"error": "All input values must be numeric."}), 400
    else:
        # Case 2: JSON keyed by feature names
        try:
            x = np.array([float(payload[name]) for name in FEATURE_NAMES], dtype=float).reshape(1, -1)
        except Exception:
            return jsonify({"error": f"Send either 'input' list or keys {FEATURE_NAMES} with numeric values."}), 400

    probs = model.predict_proba(x)[0]
    pairs = sorted(zip(CLASSES, probs), key=lambda z: z[1], reverse=True)

    return jsonify({
        "top": {"crop": pairs[0][0], "prob": round(pairs[0][1]*100, 2)},
        "all": [{"crop": c, "prob": round(p*100, 2)} for c, p in pairs]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
