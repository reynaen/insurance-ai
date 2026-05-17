"""
Insurance Charges Prediction Web App
5 ML Algorithms: Linear Regression, ANN, RNN/LSTM, K-Means, Backpropagation
"""

import os, sys, json
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

app = Flask(__name__)

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

# ─── Load all models & scalers ────────────────────────────────────────────────
scaler_X  = joblib.load(f"{MODEL_DIR}/scaler_X.pkl")
scaler_y  = joblib.load(f"{MODEL_DIR}/scaler_y.pkl")
le_sex    = joblib.load(f"{MODEL_DIR}/le_sex.pkl")
le_smoker = joblib.load(f"{MODEL_DIR}/le_smoker.pkl")
le_region = joblib.load(f"{MODEL_DIR}/le_region.pkl")
lr_model  = joblib.load(f"{MODEL_DIR}/linear_regression.pkl")
km_model  = joblib.load(f"{MODEL_DIR}/kmeans.pkl")

# Load Keras models (lazy to avoid startup delay)
_ann_model = None
_rnn_model = None

def get_ann():
    global _ann_model
    if _ann_model is None:
        from tensorflow import keras
        _ann_model = keras.models.load_model(f"{MODEL_DIR}/ann_model.keras")
    return _ann_model

def get_rnn():
    global _rnn_model
    if _rnn_model is None:
        from tensorflow import keras
        _rnn_model = keras.models.load_model(f"{MODEL_DIR}/rnn_model.keras")
    return _rnn_model

# Backprop class
class BackpropNN:
    def __init__(self):
        self.weights = joblib.load(f"{MODEL_DIR}/bp_weights.pkl")
        self.biases  = joblib.load(f"{MODEL_DIR}/bp_biases.pkl")
    def relu(self, z): return np.maximum(0, z)
    def forward(self, X):
        a = X
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            a = self.relu(z) if i < len(self.weights) - 1 else z
        return a
    def predict(self, X): return self.forward(X).ravel()

bp_model = BackpropNN()

# Load metrics & cluster stats
with open(f"{MODEL_DIR}/metrics.json") as f:
    METRICS = json.load(f)
with open(f"{MODEL_DIR}/cluster_stats.json") as f:
    CLUSTER_STATS = json.load(f)
with open(f"{MODEL_DIR}/ann_loss.json") as f:
    ANN_LOSS = json.load(f)
with open(f"{MODEL_DIR}/rnn_loss.json") as f:
    RNN_LOSS = json.load(f)
with open(f"{MODEL_DIR}/bp_loss.json") as f:
    BP_LOSS = json.load(f)


def preprocess_input(age, sex, bmi, children, smoker, region):
    sex_enc    = int(le_sex.transform([sex])[0])
    smoker_enc = int(le_smoker.transform([smoker])[0])
    region_enc = int(le_region.transform([region])[0])
    X = np.array([[age, sex_enc, bmi, children, smoker_enc, region_enc]], dtype=float)
    return scaler_X.transform(X)


def inverse_y(y_scaled):
    return float(scaler_y.inverse_transform([[y_scaled]])[0][0])


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict')
def predict_page():
    return render_template('predict.html')

@app.route('/comparison')
def comparison_page():
    metrics_list = []
    for name, m in METRICS.items():
        metrics_list.append({'name': name, **m})
    return render_template('comparison.html', metrics=metrics_list, metrics_json=json.dumps(METRICS))

@app.route('/clustering')
def clustering_page():
    return render_template('clustering.html',
                           cluster_stats=CLUSTER_STATS,
                           cluster_stats_json=json.dumps(CLUSTER_STATS),
                           k=km_model.n_clusters)

@app.route('/about')
def about_page():
    return render_template('about.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        age      = float(data['age'])
        sex      = data['sex']
        bmi      = float(data['bmi'])
        children = int(data['children'])
        smoker   = data['smoker']
        region   = data['region']

        X_scaled = preprocess_input(age, sex, bmi, children, smoker, region)

        # Linear Regression
        lr_pred = inverse_y(lr_model.predict(X_scaled)[0])

        # ANN
        ann_pred = inverse_y(get_ann().predict(X_scaled, verbose=0)[0][0])

        # RNN
        X_rnn   = X_scaled.reshape(1, 1, 6)
        rnn_pred = inverse_y(get_rnn().predict(X_rnn, verbose=0)[0][0])

        # Backpropagation
        bp_pred = inverse_y(bp_model.predict(X_scaled)[0])

        # K-Means cluster assignment
        cluster_id = int(km_model.predict(X_scaled)[0])
        cluster_info = CLUSTER_STATS[cluster_id]

        results = {
            'status': 'success',
            'predictions': {
                'Linear Regression': round(lr_pred, 2),
                'ANN':               round(ann_pred, 2),
                'RNN/LSTM':          round(rnn_pred, 2),
                'Backpropagation':   round(bp_pred, 2),
            },
            'cluster': {
                'id':           cluster_id,
                'avg_charges':  cluster_info['avg_charges'],
                'avg_age':      cluster_info['avg_age'],
                'avg_bmi':      cluster_info['avg_bmi'],
                'smoker_pct':   cluster_info['smoker_pct'],
                'count':        cluster_info['count'],
            },
            'best_model': 'RNN/LSTM',
            'ensemble':   round(np.mean([lr_pred, ann_pred, rnn_pred, bp_pred]), 2)
        }
        return jsonify(results)

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


@app.route('/api/loss_curves')
def loss_curves():
    return jsonify({
        'ann': ANN_LOSS,
        'rnn': RNN_LOSS,
        'bp':  BP_LOSS
    })


@app.route('/api/metrics')
def api_metrics():
    return jsonify(METRICS)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
