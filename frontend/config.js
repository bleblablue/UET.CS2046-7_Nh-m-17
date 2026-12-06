window.GLUCARE_CONFIG = {
    predictionEndpoint: window.location.port === "5500"
        ? "http://127.0.0.1:8000/predict"
        : "/predict"
};