# ai_agent_tool.py
from stock_predictor import StockPredictor
from datetime import timedelta
import numpy as np

def predict_stock(symbol: str, days: int = 30, retrain=False):
    """Main function usable by your AI agent."""
    predictor = StockPredictor()
    symbol = symbol.upper()

    model_ready = predictor.load_components(symbol) and not retrain
    if not model_ready:
        data = predictor.fetch_stock_data(symbol, "5y")
        X, y, _ = predictor.prepare_training_data(data)
        predictor.train(symbol, X, y)

    data = predictor.fetch_stock_data(symbol, "1y")
    seq = predictor.prepare_prediction_data(data)
    if seq is None:
        return {"error": "Not enough data for prediction"}

    preds = predictor.predict_future(seq, days)
    dates = [data.index[-1] + timedelta(days=i) for i in range(1, days + 1)]
    current_price = data['Close'].iloc[-1]
    predicted_final = preds[-1]
    change_pct = ((predicted_final - current_price) / current_price) * 100

    advice = (
        "📈 The model predicts growth. It might be a good time to consider buying."
        if change_pct > 2 else
        "⚖️ The stock appears stable. You may wait before making big moves."
        if abs(change_pct) <= 2 else
        "📉 The model predicts a decline. Be cautious or consider selling."
    )

    return {
        "symbol": symbol,
        "current_price": float(current_price),
        "predicted_final_price": float(predicted_final),
        "predicted_change_pct": round(change_pct, 2),
        "prediction_days": days,
        "advice": advice,
        "predicted_series": [
            {"date": str(dates[i].date()), "predicted_price": float(preds[i])}
            for i in range(len(preds))
        ]
    }

if __name__ == "__main__":
    print(predict_stock("AAPL", 15))
