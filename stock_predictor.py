import os
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import timedelta
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import MinMaxScaler
import pickle
import warnings
warnings.filterwarnings('ignore')

class StockPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.features = None
        self.close_index = None
        self.sequence_length = 60
        self.base_model_dir = "models"
        if not os.path.exists(self.base_model_dir):
            os.makedirs(self.base_model_dir)

    def fetch_stock_data(self, symbol, period="5y"):
        """Fetch stock data from Yahoo Finance"""
        stock_data = yf.download(symbol, period=period)
        if isinstance(stock_data.columns, pd.MultiIndex):
            stock_data.columns = stock_data.columns.get_level_values(0)
        return stock_data

    def create_technical_indicators(self, df):
        """Generate technical indicators"""
        df = df.copy()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['EMA_12'] = df['Close'].ewm(span=12).mean()
        df['EMA_26'] = df['Close'].ewm(span=26).mean()
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['BB_Middle'] = df['Close'].rolling(20).mean()
        bb_std = df['Close'].rolling(20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        df['Volatility'] = df['Close'].rolling(20).std()
        df['ROC'] = df['Close'].pct_change(10)
        return df.dropna()

    def prepare_training_data(self, df):
        """Prepare features for LSTM"""
        df = self.create_technical_indicators(df)
        self.features = ['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_20', 'SMA_50',
                         'RSI', 'MACD', 'BB_Middle', 'BB_Upper', 'BB_Lower', 'ROC', 'Volatility']
        self.close_index = self.features.index('Close')
        data = df[self.features].values
        self.scaler = MinMaxScaler((0, 1))
        scaled = self.scaler.fit_transform(data)
        X, y = [], []
        for i in range(self.sequence_length, len(scaled)):
            X.append(scaled[i - self.sequence_length:i])
            y.append(scaled[i, self.close_index])
        return np.array(X), np.array(y), df

    def build_model(self, input_shape):
        model = Sequential([
            LSTM(100, return_sequences=True, input_shape=input_shape),
            LSTM(100, return_sequences=True),
            LSTM(50),
            Dense(25, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def train(self, symbol, X, y):
        model = self.build_model((X.shape[1], X.shape[2]))
        
        # Ensure directory exists
        model_dir = os.path.join(self.base_model_dir, symbol)
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
            
        model_path = os.path.join(model_dir, f'best_{symbol}_model.h5')
        
        callbacks = [EarlyStopping(monitor='loss', patience=5, restore_best_weights=True),
                     ModelCheckpoint(model_path, monitor='loss', save_best_only=True)]
        model.fit(X, y, epochs=20, batch_size=32, verbose=0, validation_split=0.1, callbacks=callbacks)
        self.model = model
        self.save_components(symbol)

    def save_components(self, symbol):
        model_dir = os.path.join(self.base_model_dir, symbol)
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
            
        self.model.save(os.path.join(model_dir, f'best_{symbol}_model.h5'))
        with open(os.path.join(model_dir, f'{symbol}_scaler.pkl'), 'wb') as f: pickle.dump(self.scaler, f)
        with open(os.path.join(model_dir, f'{symbol}_features.pkl'), 'wb') as f: pickle.dump(self.features, f)
        with open(os.path.join(model_dir, f'{symbol}_close_index.pkl'), 'wb') as f: pickle.dump(self.close_index, f)

    def load_components(self, symbol):
        try:
            model_dir = os.path.join(self.base_model_dir, symbol)
            self.model = load_model(os.path.join(model_dir, f'best_{symbol}_model.h5'))
            with open(os.path.join(model_dir, f'{symbol}_scaler.pkl'), 'rb') as f: self.scaler = pickle.load(f)
            with open(os.path.join(model_dir, f'{symbol}_features.pkl'), 'rb') as f: self.features = pickle.load(f)
            with open(os.path.join(model_dir, f'{symbol}_close_index.pkl'), 'rb') as f: self.close_index = pickle.load(f)
            return True
        except:
            return False

    def prepare_prediction_data(self, df):
        df = self.create_technical_indicators(df)
        scaled = self.scaler.transform(df[self.features])
        if len(scaled) >= self.sequence_length:
            return scaled[-self.sequence_length:]
        return None

    def predict_future(self, sequence, days=30):
        preds = []
        seq = sequence.copy()
        for _ in range(days):
            next_pred = self.model.predict(seq.reshape(1, *seq.shape), verbose=0)
            preds.append(next_pred[0, 0])
            new_row = seq[-1].copy()
            new_row[self.close_index] = next_pred[0, 0]
            seq = np.vstack([seq[1:], new_row])
        temp = np.zeros((len(preds), len(self.features)))
        temp[:, self.close_index] = preds
        return self.scaler.inverse_transform(temp)[:, self.close_index]
