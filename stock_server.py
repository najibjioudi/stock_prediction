from mcp.server.fastmcp import FastMCP
from ai_agent_tool import predict_stock
import json

# Initialize FastMCP server
mcp = FastMCP("Stock Predictor")

@mcp.tool()
def predict_stock_price(symbol: str, days: int = 30) -> str:
    """
    Predicts stock price for a given symbol over a number of days.
    
    Args:
        symbol: The stock symbol (e.g., AAPL, NVDA).
        days: Number of days to predict into the future (default: 30).
        
    Returns:
        A JSON string containing the prediction details, advice, and predicted prices.
    """
    try:
        result = predict_stock(symbol, days)
        # Convert result to string if it's a dict, to ensure it's serializable
        return json.dumps(result, indent=2)
    except Exception as e:
        return f"Error predicting stock: {str(e)}"

if __name__ == "__main__":
    mcp.run()
