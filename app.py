from fastapi import FastAPI

app = FastAPI(title="Time Series Forecasting API", description="API for time series forecasting using LSTM model", version="1.0.0")

@app.get("/")
def root():
    return {"message": "Welcome to the Time Series Forecasting API!"}