import os
import time
import uuid
from flask import Flask, request, jsonify
from prometheus_client import Histogram, Counter, generate_latest, CONTENT_TYPE_LATEST, CollectorRegistry
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Метрики Prometheus
LATENCY = Histogram("request_latency_seconds", "Время обработки запроса")
REQUESTS = Counter("requests_total", "Общее числа входящих запросов")
PREDICTIONS = Counter("predictions_total", "Количество выполненных предсказаний")

# Обучение модели на старте
iris = load_iris()
X, y = iris.data, iris.target
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Здесь предусматриваю искусственное замедление
SLOW_MODE = os.getenv("SLOW_MODE", "0") == "1"
SLOW_SECONDS = float(os.getenv("SLOW_SECONDS", "2"))

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    REQUESTS.inc()
    start = time.time()
    try:
        # Получение JSON-запроса
        # Для невалидного запроса создаётся пустой словарь
        data = request.get_json(silent=True) or {}
        x = data.get("x", [5.1, 3.5, 1.4, 0.2])

        if len(x) != 4:
            return jsonify({"error": "Требуется 4 параметра"}), 400

        if SLOW_MODE:
            time.sleep(SLOW_SECONDS)

        pred = model.predict([x])[0]
        PREDICTIONS.inc()

        return jsonify({
            "status": "ok",
            "prediction": int(pred),
            "class_name": iris.target_names[int(pred)]
        })
    finally:
        LATENCY.observe(time.time() - start)

@app.route("/metrics", methods=["GET"])
def metrics():
    return app.response_class(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
