import joblib
import logging
from fastapi import FastAPI
from schemas import PredictionRequest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)

model = joblib.load("model.pkl")

app = FastAPI(
    title = "NHL match prediction API",
    description = (
        "REST API for predicting the outcome of an NHL match "
        "using a trained machine learning model."
    ),
    version = "1.0",
)

@app.get("/")
def root():

    """
    Root endpoint.

    Returns:
        Information that the API is running.
    """
    return {
        "message": "NHL Prediction API is running"
    }

@app.get("/health")
def health():

    """
    Health check endpoint.

    Returns:
        Service status.
    """

    logger.info("Health check requested")
    return {
        "status": "OK"
    }

@app.post("/predict")
def predict(data: PredictionRequest):

    """
    Predicts the outcome of an NHL match.

    Parameters:
        data:
            Team statistics used by the trained model.

    Returns:
        prediction:
            1 - team is predicted to win.
            0 - team is predicted to lose.
    """

    logger.info("Prediction request received")

    logger.info(data.model_dump())

    # Features must be passed to scikit-learn
    # in the same order as during model training.
    features = [[
    data.cum_wins, 
    data.season_win_pct,
    data.rolling_shots_10,
    data.rolling_faceoff_win_pct_10,
    data.opp_season_win_pct,
    data.opp_rolling_shots_10,
    int(data.is_home),
    ]]

    prediction = model.predict(features)

    logger.info(f"Prediction result: {prediction[0]}")

    return {
        "prediction": int(prediction[0])
    }