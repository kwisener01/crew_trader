"""
Machine Learning Prediction Engine
Uses K-Means, KNN, and Bayesian models to predict price direction, targets, and stop losses
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class MLPredictor:
    """Multi-model ML predictor for options trading"""

    def __init__(self, lookback_days=60, n_clusters=3):
        self.lookback_days = lookback_days
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()

    def calculate_technical_indicators(self, df):
        """Calculate technical indicators for feature engineering"""
        # Make a copy to avoid modifying original
        data = df.copy()

        # RSI (Relative Strength Index)
        delta = data['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['rsi'] = 100 - (100 / (1 + rs))

        # MACD (Moving Average Convergence Divergence)
        exp1 = data['close'].ewm(span=12, adjust=False).mean()
        exp2 = data['close'].ewm(span=26, adjust=False).mean()
        data['macd'] = exp1 - exp2
        data['macd_signal'] = data['macd'].ewm(span=9, adjust=False).mean()
        data['macd_hist'] = data['macd'] - data['macd_signal']

        # Bollinger Bands
        data['bb_middle'] = data['close'].rolling(window=20).mean()
        bb_std = data['close'].rolling(window=20).std()
        data['bb_upper'] = data['bb_middle'] + (bb_std * 2)
        data['bb_lower'] = data['bb_middle'] - (bb_std * 2)
        data['bb_width'] = (data['bb_upper'] - data['bb_lower']) / data['bb_middle']

        # Moving Averages (using shorter windows for limited data)
        data['sma_10'] = data['close'].rolling(window=10).mean()
        data['sma_20'] = data['close'].rolling(window=20).mean()
        data['ema_9'] = data['close'].ewm(span=9, adjust=False).mean()
        data['ema_21'] = data['close'].ewm(span=21, adjust=False).mean()

        # Price momentum
        data['momentum'] = data['close'].pct_change(periods=10)

        # Volume indicators
        data['volume_sma'] = data['volume'].rolling(window=20).mean()
        data['volume_ratio'] = data['volume'] / data['volume_sma']

        # Volatility (ATR - Average True Range)
        high_low = data['high'] - data['low']
        high_close = np.abs(data['high'] - data['close'].shift())
        low_close = np.abs(data['low'] - data['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        data['atr'] = true_range.rolling(14).mean()

        # Price position in Bollinger Bands
        data['bb_position'] = (data['close'] - data['bb_lower']) / (data['bb_upper'] - data['bb_lower'])

        return data

    def prepare_features(self, df):
        """Prepare feature matrix for ML models"""
        data = self.calculate_technical_indicators(df)

        # Select features for modeling
        feature_cols = [
            'rsi', 'macd', 'macd_hist', 'bb_width', 'bb_position',
            'momentum', 'volume_ratio', 'atr'
        ]

        # Drop NaN values
        data = data.dropna()

        if len(data) < 20:  # Need minimum data points (lowered for limited history)
            return None, None, None

        # Create target variable (1 = price up, 0 = price down)
        data['target'] = (data['close'].shift(-1) > data['close']).astype(int)

        # Get features and target
        X = data[feature_cols].values
        y = data['target'].values[:-1]  # Remove last row (no future price)
        X = X[:-1]  # Align with y

        return X, y, data

    def predict_with_kmeans(self, df, current_price):
        """Use K-Means clustering to identify market regime and predict"""
        X, y, data = self.prepare_features(df)

        if X is None:
            return None

        # Standardize features
        X_scaled = self.scaler.fit_transform(X)

        # K-Means clustering to identify market regimes
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)

        # Get current state
        current_features = X_scaled[-1].reshape(1, -1)
        current_cluster = kmeans.predict(current_features)[0]

        # Analyze cluster behavior using the cleaned data
        cluster_mask = clusters == current_cluster
        # Use data (cleaned df) which aligns with clusters
        data_aligned = data.iloc[:-1].reset_index(drop=True)  # Remove last row to align with X
        # Calculate returns first, then filter to avoid NaN issues
        all_returns = data_aligned['close'].pct_change()
        cluster_returns = all_returns[cluster_mask].dropna()

        # Handle NaN values with fallback
        avg_return = cluster_returns.mean() if len(cluster_returns) > 0 else 0.0
        std_return = cluster_returns.std() if len(cluster_returns) > 1 else 0.01

        # Safety check for NaN
        if pd.isna(avg_return):
            avg_return = 0.0
        if pd.isna(std_return) or std_return == 0:
            std_return = 0.01

        # Predict direction and targets
        if avg_return > 0.001:  # Bullish cluster
            direction = "LONG"
            target = current_price * (1 + avg_return + std_return)
            stop_loss = current_price * (1 - std_return)
        elif avg_return < -0.001:  # Bearish cluster
            direction = "SHORT"
            target = current_price * (1 + avg_return - std_return)
            stop_loss = current_price * (1 + std_return)
        else:  # Neutral cluster
            direction = "HOLD"
            target = current_price
            stop_loss = current_price

        confidence = min(abs(avg_return) / std_return * 100, 100) if std_return > 0 else 50

        return {
            'model': 'K-Means',
            'direction': direction,
            'target': target,
            'stop_loss': stop_loss,
            'confidence': confidence,
            'cluster': int(current_cluster),
            'avg_return': avg_return
        }

    def predict_with_knn(self, df, current_price, k=5):
        """Use K-Nearest Neighbors for pattern matching prediction"""
        X, y, data = self.prepare_features(df)

        if X is None or len(X) < k + 10:
            return None

        # Split data: use all but last point for training
        X_train, y_train = X[:-1], y[:-1]
        X_current = X[-1].reshape(1, -1)

        # Standardize
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_current_scaled = self.scaler.transform(X_current)

        # Train KNN
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_scaled, y_train)

        # Predict
        prediction = knn.predict(X_current_scaled)[0]
        probabilities = knn.predict_proba(X_current_scaled)[0]

        # Get distances to neighbors to estimate move size
        distances, indices = knn.kneighbors(X_current_scaled)
        # Use cleaned data aligned with X
        data_aligned = data.iloc[:-1].reset_index(drop=True)
        # Calculate returns first to avoid NaN issues
        all_returns = data_aligned['close'].pct_change()
        neighbor_returns = all_returns.iloc[indices[0]].dropna().values
        avg_neighbor_return = np.mean(neighbor_returns) if len(neighbor_returns) > 0 else 0.0
        std_neighbor_return = np.std(neighbor_returns) if len(neighbor_returns) > 1 else 0.01

        # Safety check for NaN
        if pd.isna(avg_neighbor_return):
            avg_neighbor_return = 0.0
        if pd.isna(std_neighbor_return) or std_neighbor_return == 0:
            std_neighbor_return = 0.01

        # Calculate target and stop loss
        if prediction == 1:  # Price expected to go up
            direction = "LONG"
            target = current_price * (1 + abs(avg_neighbor_return) + std_neighbor_return)
            stop_loss = current_price * (1 - std_neighbor_return * 0.5)
        else:  # Price expected to go down
            direction = "SHORT"
            target = current_price * (1 - abs(avg_neighbor_return) - std_neighbor_return)
            stop_loss = current_price * (1 + std_neighbor_return * 0.5)

        confidence = max(probabilities) * 100

        return {
            'model': 'KNN',
            'direction': direction,
            'target': target,
            'stop_loss': stop_loss,
            'confidence': confidence,
            'probability_up': probabilities[1] if len(probabilities) > 1 else 0.5
        }

    def predict_with_bayesian(self, df, current_price):
        """Use Naive Bayesian classifier for probabilistic prediction"""
        X, y, data = self.prepare_features(df)

        if X is None:
            return None

        # Split data
        X_train, y_train = X[:-1], y[:-1]
        X_current = X[-1].reshape(1, -1)

        # Train Naive Bayes
        nb = GaussianNB()
        nb.fit(X_train, y_train)

        # Predict
        prediction = nb.predict(X_current)[0]
        probabilities = nb.predict_proba(X_current)[0]

        # Calculate expected returns based on historical data using cleaned data
        up_mask = y_train == 1
        down_mask = y_train == 0

        # Use cleaned data aligned with y_train
        # data.iloc[:-1] gives len(data)-1, pct_change().dropna() gives len(data)-2, same as y_train
        data_aligned = data.iloc[:-1].reset_index(drop=True)
        returns = data_aligned['close'].pct_change().dropna()

        # Ensure masks and returns are same length
        if len(returns) == len(up_mask):
            up_returns = returns[up_mask].mean() if up_mask.sum() > 0 else 0.01
            down_returns = returns[down_mask].mean() if down_mask.sum() > 0 else -0.01
            up_std = returns[up_mask].std() if up_mask.sum() > 1 else 0.005
            down_std = returns[down_mask].std() if down_mask.sum() > 1 else 0.005
        else:
            # Fallback values if alignment fails
            up_returns = 0.01
            down_returns = -0.01
            up_std = 0.005
            down_std = 0.005

        # Weighted prediction based on probabilities
        expected_return = probabilities[1] * up_returns + probabilities[0] * down_returns

        # Safety check for NaN values
        if pd.isna(expected_return):
            expected_return = 0.0
        if pd.isna(up_returns):
            up_returns = 0.01
        if pd.isna(down_returns):
            down_returns = -0.01
        if pd.isna(up_std) or up_std == 0:
            up_std = 0.005
        if pd.isna(down_std) or down_std == 0:
            down_std = 0.005

        if expected_return > 0.001:
            direction = "LONG"
            target = current_price * (1 + up_returns + up_std)
            stop_loss = current_price * (1 - up_std * 0.5)
        elif expected_return < -0.001:
            direction = "SHORT"
            target = current_price * (1 + down_returns - down_std)
            stop_loss = current_price * (1 + down_std * 0.5)
        else:
            direction = "HOLD"
            target = current_price
            stop_loss = current_price

        confidence = max(probabilities) * 100

        return {
            'model': 'Bayesian',
            'direction': direction,
            'target': target,
            'stop_loss': stop_loss,
            'confidence': confidence,
            'probability_up': probabilities[1] if len(probabilities) > 1 else 0.5,
            'expected_return': expected_return
        }

    def get_ensemble_prediction(self, df, current_price):
        """Combine all three models for ensemble prediction"""
        # Get predictions from all models
        kmeans_pred = self.predict_with_kmeans(df, current_price)
        knn_pred = self.predict_with_knn(df, current_price)
        bayesian_pred = self.predict_with_bayesian(df, current_price)

        # Filter out None predictions
        predictions = [p for p in [kmeans_pred, knn_pred, bayesian_pred] if p is not None]

        if not predictions:
            return None

        # Count votes for direction
        directions = [p['direction'] for p in predictions]
        long_votes = directions.count('LONG')
        short_votes = directions.count('SHORT')
        hold_votes = directions.count('HOLD')

        # Determine ensemble direction
        if long_votes > short_votes and long_votes > hold_votes:
            ensemble_direction = 'LONG'
        elif short_votes > long_votes and short_votes > hold_votes:
            ensemble_direction = 'SHORT'
        else:
            ensemble_direction = 'HOLD'

        # Average targets and stop losses (weighted by confidence)
        total_confidence = sum(p['confidence'] for p in predictions)

        if total_confidence > 0:
            ensemble_target = sum(p['target'] * p['confidence'] for p in predictions) / total_confidence
            ensemble_stop = sum(p['stop_loss'] * p['confidence'] for p in predictions) / total_confidence
            ensemble_confidence = total_confidence / len(predictions)
        else:
            ensemble_target = current_price
            ensemble_stop = current_price
            ensemble_confidence = 0

        return {
            'ensemble': {
                'direction': ensemble_direction,
                'target': ensemble_target,
                'stop_loss': ensemble_stop,
                'confidence': ensemble_confidence,
                'votes': {'LONG': long_votes, 'SHORT': short_votes, 'HOLD': hold_votes}
            },
            'individual_predictions': {
                'kmeans': kmeans_pred,
                'knn': knn_pred,
                'bayesian': bayesian_pred
            }
        }


def predict_price_direction(historical_data, current_price, lookback_days=60):
    """
    Main function to get ML predictions

    Parameters:
    - historical_data: DataFrame with columns ['date', 'open', 'high', 'low', 'close', 'volume']
    - current_price: Current market price
    - lookback_days: Number of days to use for training (default: 60)

    Returns:
    - Dictionary with ensemble prediction and individual model predictions
    """
    predictor = MLPredictor(lookback_days=lookback_days)
    return predictor.get_ensemble_prediction(historical_data, current_price)
