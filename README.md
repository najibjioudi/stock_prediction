<p align="center">
  <h1 align="center">📈 AI Stock Prediction Agent</h1>
  <p align="center">
    <em>An intelligent, voice-enabled stock prediction assistant powered by LSTM deep learning and local LLMs</em>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/TensorFlow-LSTM-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
    <img src="https://img.shields.io/badge/Ollama-LLM-000000?style=for-the-badge&logo=ollama&logoColor=white" alt="Ollama">
    <img src="https://img.shields.io/badge/MCP-Protocol-8A2BE2?style=for-the-badge" alt="MCP">
  </p>
</p>

---

## 🧠 Overview

This project is an **AI-powered stock market prediction system** that combines:

- **LSTM Neural Networks** for time-series price forecasting
- **Technical Analysis Indicators** (RSI, MACD, Bollinger Bands, SMA, EMA, etc.)
- **Ollama LLM** (Llama 3) for natural language interaction
- **MCP (Model Context Protocol)** for tool-based agent architecture
- **Voice Input/Output** via Google Speech Recognition & gTTS

The agent lets you ask questions like *"Predict AAPL for 10 days"* in text or voice, and it will fetch real market data, run the LSTM model, and return a human-readable prediction with investment advice.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                    User (Text / Voice)              │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│                  agent.py                            │
│  • Chat loop (text / voice mode)                     │
│  • Ollama LLM integration (Llama 3)                  │
│  • MCP Client — connects to stock_server.py          │
│  • Speech Recognition (input) + gTTS (output)        │
└──────────────────────┬───────────────────────────────┘
                       │  MCP Protocol (stdio)
                       ▼
┌──────────────────────────────────────────────────────┐
│               stock_server.py                        │
│  • FastMCP server                                    │
│  • Exposes `predict_stock_price` tool                │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│             ai_agent_tool.py                         │
│  • Orchestrates prediction pipeline                  │
│  • Loads or trains model per symbol                  │
│  • Returns structured JSON (prices + advice)         │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│             stock_predictor.py                       │
│  • Yahoo Finance data fetching                       │
│  • Technical indicator generation                    │
│  • LSTM model (3 layers) — build / train / predict   │
│  • Model & scaler persistence (HDF5 + pickle)        │
└──────────────────────────────────────────────────────┘
```

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **Conversational AI** | Chat with an LLM that understands stock-related queries |
| 🎙️ **Voice Mode** | Speak your queries and hear predictions read aloud |
| 📊 **LSTM Forecasting** | Deep learning model trained on 5 years of historical data |
| 📉 **14 Technical Indicators** | SMA, EMA, RSI, MACD, Bollinger Bands, Volatility, ROC |
| 💾 **Model Caching** | Trained models are saved per symbol and reused automatically |
| 🔌 **MCP Tool Protocol** | Clean agent ↔ tool separation via Model Context Protocol |
| 📈 **Investment Advice** | Buy / Hold / Sell guidance based on predicted price change |

---

## 📁 Project Structure

```
stock_prediction/
├── agent.py              # Main AI agent — chat loop, LLM, voice I/O
├── stock_server.py       # MCP server exposing the prediction tool
├── ai_agent_tool.py      # Bridge between MCP tool and predictor
├── stock_predictor.py    # LSTM model, data fetching, technical indicators
├── requirements.txt      # Python dependencies
├── models/               # Cached trained models (per stock symbol)
│   ├── AAPL/             #   └── best_AAPL_model.h5, scaler, features, etc.
│   ├── GOOGL/
│   ├── NVDA/
│   ├── SPY/
│   └── TSLA/
└── ai_chat.log           # Agent conversation log
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **Ollama** installed and running locally with the `llama3` model pulled
- A working **microphone** (optional, for voice mode)

### 1. Clone the Repository

```bash
git clone https://github.com/najibjioudi/stock_prediction.git
cd stock_prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Pull the LLM Model

Make sure [Ollama](https://ollama.com/) is installed, then:

```bash
ollama pull llama3
```

### 4. Run the Agent

```bash
python agent.py
```

You'll be prompted to choose **text** or **voice** mode. Then start asking:

```
User: Predict NVDA for 15 days
[Agent] 🛠️  Calling tool: predict_stock_price with {'symbol': 'NVDA', 'days': 15}...
[Agent] ✅ Tool output received.

Agent: Based on the prediction, NVDA is expected to rise by 3.2% over the next 15 days...
```

---

## 🎯 Usage Examples

| Input | What Happens |
|---|---|
| `Predict AAPL for 10 days` | Fetches data, runs LSTM, returns 10-day forecast |
| `What will Tesla stock do next month?` | LLM interprets intent → calls tool for TSLA, 30 days |
| `mode` | Switches between text and voice input |
| `exit` | Quits the agent |

---

## 🧪 Technical Details

### LSTM Model

- **Architecture**: 3-layer stacked LSTM (100 → 100 → 50 units) + Dense layers
- **Training data**: 5 years of daily OHLCV data from Yahoo Finance
- **Sequence length**: 60 days lookback window
- **Optimization**: Adam optimizer, MSE loss, early stopping with patience=5
- **Features used** (14 total):

  | Feature | Type |
  |---|---|
  | Open, High, Low, Close, Volume | Raw OHLCV |
  | SMA 20, SMA 50 | Simple Moving Averages |
  | RSI (14-period) | Relative Strength Index |
  | MACD + Signal | Trend indicator |
  | Bollinger Bands (Upper, Middle, Lower) | Volatility bands |
  | ROC (10-period) | Rate of Change |
  | Volatility (20-day) | Rolling std deviation |

### Prediction Pipeline

1. **Data fetch** — Yahoo Finance via `yfinance`
2. **Feature engineering** — 14 technical indicators computed
3. **Scaling** — MinMaxScaler normalization
4. **Model inference** — Autoregressive multi-step prediction
5. **Investment advice** — Based on predicted % change vs current price

---

## ⚠️ Disclaimer

> **This project is for educational and research purposes only.** Stock market predictions generated by this tool should **not** be used as financial advice. The LSTM model's accuracy is not guaranteed, and past performance does not indicate future results. Always consult a qualified financial advisor before making investment decisions.

---

## 🛠️ Tech Stack

- **Python** — Core language
- **TensorFlow / Keras** — LSTM deep learning model
- **Ollama** — Local LLM inference (Llama 3)
- **MCP (Model Context Protocol)** — Agent-tool communication
- **yfinance** — Yahoo Finance market data
- **scikit-learn** — Data preprocessing (MinMaxScaler)
- **SpeechRecognition + gTTS** — Voice input/output
- **NumPy / Pandas** — Data manipulation

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Made with ❤️ by <a href="https://github.com/najibjioudi">Najib Jioudi</a>
</p>
