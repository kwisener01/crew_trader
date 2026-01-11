
"""
Shadow Mode Logger
Records ML predictions and actual market outcomes to track performance.
"""

import json
import os
import pandas as pd
from datetime import datetime
from ml_predictor import predict_price_direction

class ShadowLogger:
    def __init__(self, log_file='ml_performance.json'):
        self.log_file = log_file
        self.predictions = []
        self._load_log()
        
    def _load_log(self):
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, 'r') as f:
                    self.predictions = json.load(f)
            except Exception as e:
                print(f"Error loading shadow log: {e}")
                self.predictions = []
                
    def _save_log(self):
        try:
            with open(self.log_file, 'w') as f:
                json.dump(self.predictions, f, indent=2)
        except Exception as e:
            print(f"Error saving shadow log: {e}")

    def log_prediction(self, symbol, current_price, prediction_result):
        """
        Log a new prediction
        
        Args:
            symbol: Ticker symbol
            current_price: Price at time of prediction
            prediction_result: Result from MLPredictor.get_ensemble_prediction
        """
        if not prediction_result:
            return
            
        record = {
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol,
            'entry_price': current_price,
            'prediction': prediction_result,
            'outcome': None, # To be filled later
            'resolved': False
        }
        
        self.predictions.append(record)
        self._save_log()
        
    def update_outcomes(self, current_prices):
        """
        Check pending predictions against current prices
        
        Args:
            current_prices: Dict of {symbol: price}
        """
        updated = False
        for record in self.predictions:
            if record['resolved']:
                continue
                
            symbol = record['symbol']
            if symbol not in current_prices:
                continue
                
            current_price = current_prices[symbol]
            entry_price = record['entry_price']
            target = record['prediction']['ensemble']['target']
            stop_loss = record['prediction']['ensemble']['stop_loss']
            direction = record['prediction']['ensemble']['direction']
            
            # Simple outcome check based on target/stop hits
            # This is a simplification; in reality, we'd need high-res data to know what hit first
            
            outcome = None
            if direction == 'LONG':
                if current_price >= target:
                    outcome = 'WIN'
                elif current_price <= stop_loss:
                    outcome = 'LOSS'
            elif direction == 'SHORT':
                if current_price <= target:
                    outcome = 'WIN'
                elif current_price >= stop_loss:
                    outcome = 'LOSS'
            
            if outcome:
                record['outcome'] = outcome
                record['exit_price'] = current_price
                record['exit_time'] = datetime.now().isoformat()
                record['resolved'] = True
                updated = True
                
        if updated:
            self._save_log()

    def get_performance_summary(self):
        """Calculate win rate and stats"""
        resolved = [p for p in self.predictions if p['resolved']]
        if not resolved:
            return {'status': 'No resolved predictions'}
            
        wins = len([p for p in resolved if p['outcome'] == 'WIN'])
        losses = len([p for p in resolved if p['outcome'] == 'LOSS'])
        total = len(resolved)
        
        return {
            'total_trades': total,
            'wins': wins,
            'losses': losses,
            'win_rate': (wins / total * 100) if total > 0 else 0
        }
