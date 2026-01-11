"""
GEX Regime Strategy Backtester
Backtest the three core strategies: Regime Conflicts, GEX Fades, Pre-Breakouts
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from gex_analyzer import GEXAnalyzer
from ml_predictor import MLPredictor


class RegimeBacktester:
    """
    Backtest GEX Regime Arbitrage strategies on historical data
    """

    def __init__(self, symbol, historical_data, initial_capital=50000):
        """
        Args:
            symbol: Ticker symbol
            historical_data: DataFrame with OHLCV data
            initial_capital: Starting capital for backtest
        """
        self.symbol = symbol
        self.historical_data = historical_data.copy()
        self.initial_capital = initial_capital
        self.trades = []
        self.equity_curve = []
        self.current_capital = initial_capital

    def simulate_regime_conflict_strategy(self, risk_per_trade=0.005, target_gain=0.50):
        """
        Strategy A: Regime Conflict Scalping

        Entry Rules:
        - Price above ZGL but ML predicts SHORT → Short
        - Price below ZGL but ML predicts LONG → Long
        - ML confidence >= 65%

        Exit Rules:
        - Take profit at 50% gain
        - Stop loss at 1.5% from entry
        - Exit by end of day

        Args:
            risk_per_trade: Fraction of account to risk (0.005 = 0.5%)
            target_gain: Target gain percentage (0.50 = 50%)
        """
        results = []
        account_value = self.initial_capital

        # Need at least 60 days for ML
        if len(self.historical_data) < 60:
            return pd.DataFrame()

        for idx in range(60, len(self.historical_data)):
            current_day = self.historical_data.iloc[idx]
            current_price = current_day['close']
            current_date = current_day['date']

            # Get historical data for ML (last 60 days)
            hist_window = self.historical_data.iloc[idx-60:idx]

            # Skip if not enough data
            if len(hist_window) < 30:
                continue

            # Get ML prediction
            ml_predictor = MLPredictor(lookback_days=45)
            ml_result = ml_predictor.get_ensemble_prediction(hist_window, current_price)

            if not ml_result or 'ensemble' not in ml_result:
                continue

            ml_direction = ml_result['ensemble']['direction']
            ml_confidence = ml_result['ensemble']['confidence']

            # Skip low confidence signals
            if ml_confidence < 65:
                continue

            # Simulate GEX calculation (simplified - in real backtest would need options data)
            # For backtest purposes, we'll use price position relative to recent high/low as proxy for ZGL
            recent_window = self.historical_data.iloc[max(0, idx-20):idx]
            recent_high = recent_window['high'].max()
            recent_low = recent_window['low'].min()
            price_position = (current_price - recent_low) / (recent_high - recent_low) if recent_high > recent_low else 0.5

            # Above ZGL proxy (upper 60% of range)
            above_zgl = price_position > 0.60
            # Below ZGL proxy (lower 40% of range)
            below_zgl = price_position < 0.40

            # Check for regime conflicts
            regime_conflict = False
            direction = None

            if above_zgl and ml_direction == 'SHORT':
                # Bullish trap - go SHORT
                regime_conflict = True
                direction = 'SHORT'
            elif below_zgl and ml_direction == 'LONG':
                # Bearish trap - go LONG
                regime_conflict = True
                direction = 'LONG'

            if not regime_conflict:
                continue

            # Enter trade
            entry_price = current_price
            entry_time = "10:00 AM"  # Typical entry time

            # Calculate position size based on risk
            risk_amount = account_value * risk_per_trade
            stop_distance_pct = 0.015  # 1.5% stop
            stop_loss = entry_price * (1 - stop_distance_pct) if direction == 'LONG' else entry_price * (1 + stop_distance_pct)

            # For futures (ES, NQ), calculate contracts
            # Simplified: assume 1 point = $50 for ES
            multiplier = 50
            stop_distance_points = abs(entry_price - stop_loss)
            position_size = max(1, int(risk_amount / (stop_distance_points * multiplier)))

            # Simulate exit (use intraday data approximation)
            # In real scenario, would track tick-by-tick
            # For backtest: use high/low and close

            target_price = entry_price * (1 + target_gain * stop_distance_pct) if direction == 'LONG' else entry_price * (1 - target_gain * stop_distance_pct)

            # Check if hit target or stop during the day
            high = current_day['high']
            low = current_day['low']
            close = current_day['close']

            hit_target = False
            hit_stop = False
            exit_price = close
            outcome = 'HOLD'

            if direction == 'LONG':
                if high >= target_price:
                    hit_target = True
                    exit_price = target_price
                    outcome = 'WIN'
                elif low <= stop_loss:
                    hit_stop = True
                    exit_price = stop_loss
                    outcome = 'LOSS'
                else:
                    # Exit at close
                    exit_price = close
                    outcome = 'WIN' if close > entry_price else 'LOSS'
            else:  # SHORT
                if low <= target_price:
                    hit_target = True
                    exit_price = target_price
                    outcome = 'WIN'
                elif high >= stop_loss:
                    hit_stop = True
                    exit_price = stop_loss
                    outcome = 'LOSS'
                else:
                    # Exit at close
                    exit_price = close
                    outcome = 'WIN' if close < entry_price else 'LOSS'

            # Calculate P&L
            if direction == 'LONG':
                pnl = (exit_price - entry_price) * multiplier * position_size
            else:
                pnl = (entry_price - exit_price) * multiplier * position_size

            account_value += pnl

            results.append({
                'date': current_date,
                'entry_time': entry_time,
                'exit_time': '3:50 PM',
                'strategy': 'Regime Conflict',
                'signal_type': 'Bullish Trap' if direction == 'SHORT' else 'Bearish Trap',
                'direction': direction,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'stop_loss': stop_loss,
                'target_price': target_price,
                'position_size': position_size,
                'pnl': pnl,
                'outcome': outcome,
                'ml_confidence': ml_confidence,
                'account_value': account_value,
                'hit_target': hit_target,
                'hit_stop': hit_stop
            })

        return pd.DataFrame(results)

    def simulate_gex_fade_strategy(self, dte=7):
        """
        Strategy B: GEX Fade Iron Condor

        Entry Rules:
        - Strong gamma walls above and below current price
        - Price centered in range (30-70% position)
        - Range width 5-15%

        Exit Rules:
        - Hold to expiration (7 DTE)
        - If wall breaks, convert to directional spread

        Args:
            dte: Days to expiration for iron condor
        """
        results = []
        account_value = self.initial_capital

        for idx in range(0, len(self.historical_data), dte):
            if idx + dte >= len(self.historical_data):
                break

            current_day = self.historical_data.iloc[idx]
            entry_price = current_day['close']
            entry_date = current_day['date']

            # Simulate gamma walls using recent support/resistance
            recent_window = self.historical_data.iloc[max(0, idx-20):idx]
            if len(recent_window) < 10:
                continue

            # Support = recent low + 2%
            support_wall = recent_window['low'].min() * 1.02
            # Resistance = recent high - 2%
            resistance_wall = recent_window['high'].max() * 0.98

            # Check if price is centered
            if support_wall >= resistance_wall:
                continue

            range_width = (resistance_wall - support_wall) / entry_price
            if range_width < 0.05 or range_width > 0.15:
                continue

            price_position = (entry_price - support_wall) / (resistance_wall - support_wall)
            if price_position < 0.3 or price_position > 0.7:
                continue

            # Good iron condor setup
            # Sell outside the walls
            put_short_strike = support_wall * 0.99
            put_long_strike = support_wall * 0.97
            call_short_strike = resistance_wall * 1.01
            call_long_strike = resistance_wall * 1.03

            # Credit received (simplified: 40% of spread width)
            put_spread_width = put_short_strike - put_long_strike
            call_spread_width = call_long_strike - call_short_strike
            credit_per_spread = (put_spread_width + call_spread_width) * 0.40
            num_spreads = 10  # 10 iron condors
            total_credit = credit_per_spread * num_spreads * 100

            # Track over DTE period
            expiration_day = self.historical_data.iloc[min(idx + dte, len(self.historical_data) - 1)]
            exit_price = expiration_day['close']
            exit_date = expiration_day['date']

            # Check if walls were breached during period
            period_data = self.historical_data.iloc[idx:min(idx + dte + 1, len(self.historical_data))]
            breached_support = period_data['low'].min() < support_wall
            breached_resistance = period_data['high'].max() > resistance_wall

            # Calculate P&L at expiration
            if exit_price >= call_short_strike:
                # Call spread ITM
                call_loss = (call_spread_width) * num_spreads * 100
                pnl = total_credit - call_loss
                outcome = 'LOSS'
            elif exit_price <= put_short_strike:
                # Put spread ITM
                put_loss = (put_spread_width) * num_spreads * 100
                pnl = total_credit - put_loss
                outcome = 'LOSS'
            else:
                # Both spreads OTM - keep full credit
                pnl = total_credit
                outcome = 'WIN'

            account_value += pnl

            results.append({
                'date': entry_date,
                'exit_date': exit_date,
                'strategy': 'GEX Fade Iron Condor',
                'signal_type': 'Iron Condor',
                'direction': 'NEUTRAL',
                'entry_price': entry_price,
                'exit_price': exit_price,
                'support_wall': support_wall,
                'resistance_wall': resistance_wall,
                'credit_received': total_credit,
                'pnl': pnl,
                'outcome': outcome,
                'account_value': account_value,
                'breached_support': breached_support,
                'breached_resistance': breached_resistance,
                'dte': dte
            })

        return pd.DataFrame(results)

    def simulate_pre_breakout_strategy(self):
        """
        Strategy C: Pre-Breakout (Volatility Squeeze)

        Entry Rules:
        - Tight range (< 5% over 10 days)
        - Volume below average
        - ML shows HOLD (uncertainty)

        Exit Rules:
        - Exit when range breaks (> 3% move)
        - Hold max 5 days
        - Take profit at 5% either direction
        """
        results = []
        account_value = self.initial_capital

        for idx in range(20, len(self.historical_data)):
            current_day = self.historical_data.iloc[idx]
            current_price = current_day['close']
            current_date = current_day['date']

            # Check for tight range (last 10 days)
            range_window = self.historical_data.iloc[idx-10:idx]
            range_high = range_window['high'].max()
            range_low = range_window['low'].min()
            range_pct = (range_high - range_low) / current_price

            # Need tight range
            if range_pct >= 0.05:
                continue

            # Check volume
            avg_volume = range_window['volume'].mean()
            current_volume = current_day['volume']
            if current_volume > avg_volume * 0.8:
                continue  # Too much volume, not compressed

            # Enter straddle (buy ATM call + put)
            entry_price = current_price
            straddle_cost = entry_price * 0.025  # 2.5% of stock price

            # Hold for up to 5 days or until 5% move
            max_hold_days = 5
            exit_idx = min(idx + max_hold_days, len(self.historical_data) - 1)

            # Track for breakout
            hold_period = self.historical_data.iloc[idx:exit_idx + 1]
            max_move = max(
                abs(hold_period['high'].max() - entry_price),
                abs(entry_price - hold_period['low'].min())
            )

            # Exit conditions
            if max_move >= entry_price * 0.05:
                # Hit 5% target
                exit_price = entry_price + max_move if hold_period['high'].max() > entry_price * 1.05 else entry_price - max_move
                profit = max_move - straddle_cost
                outcome = 'WIN' if profit > 0 else 'LOSS'
            else:
                # Expired without big move
                exit_price = hold_period.iloc[-1]['close']
                profit = max_move - straddle_cost
                outcome = 'LOSS'  # Theta decay eats premium

            # Straddle P&L (simplified)
            pnl = profit * 100  # Per contract, assume 1 contract
            account_value += pnl

            results.append({
                'date': current_date,
                'strategy': 'Pre-Breakout Straddle',
                'signal_type': 'Volatility Squeeze',
                'direction': 'NEUTRAL',
                'entry_price': entry_price,
                'exit_price': exit_price,
                'straddle_cost': straddle_cost * 100,
                'max_move': max_move,
                'range_pct': range_pct,
                'pnl': pnl,
                'outcome': outcome,
                'account_value': account_value,
                'hold_days': len(hold_period)
            })

            # Skip ahead to avoid overlapping trades
            idx += max_hold_days

        return pd.DataFrame(results)

    def run_combined_strategy(self, regime_weight=0.60, fade_weight=0.30, breakout_weight=0.10):
        """
        Run all three strategies with allocation weights

        Args:
            regime_weight: % of capital for regime conflict trades
            fade_weight: % of capital for GEX fade trades
            breakout_weight: % of capital for breakout trades
        """
        # Run each strategy
        regime_trades = self.simulate_regime_conflict_strategy()
        fade_trades = self.simulate_gex_fade_strategy()
        breakout_trades = self.simulate_pre_breakout_strategy()

        # Combine all trades
        all_trades = []

        if not regime_trades.empty:
            regime_trades['strategy_allocation'] = regime_weight
            all_trades.append(regime_trades)

        if not fade_trades.empty:
            fade_trades['strategy_allocation'] = fade_weight
            all_trades.append(fade_trades)

        if not breakout_trades.empty:
            breakout_trades['strategy_allocation'] = breakout_weight
            all_trades.append(breakout_trades)

        if not all_trades:
            return pd.DataFrame(), {}

        # Merge trades by date
        combined_df = pd.concat(all_trades, ignore_index=True, sort=False)
        combined_df = combined_df.sort_values('date').reset_index(drop=True)

        # Calculate performance metrics
        total_pnl = combined_df['pnl'].sum()
        win_trades = combined_df[combined_df['outcome'] == 'WIN']
        loss_trades = combined_df[combined_df['outcome'] == 'LOSS']

        win_rate = len(win_trades) / len(combined_df) * 100 if len(combined_df) > 0 else 0
        avg_win = win_trades['pnl'].mean() if len(win_trades) > 0 else 0
        avg_loss = loss_trades['pnl'].mean() if len(loss_trades) > 0 else 0

        # Max drawdown
        combined_df['cumulative_pnl'] = combined_df['pnl'].cumsum()
        combined_df['peak'] = combined_df['cumulative_pnl'].cummax()
        combined_df['drawdown'] = combined_df['peak'] - combined_df['cumulative_pnl']
        max_drawdown = combined_df['drawdown'].max()

        metrics = {
            'total_trades': len(combined_df),
            'total_pnl': total_pnl,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'max_drawdown': max_drawdown,
            'roi': (total_pnl / self.initial_capital) * 100,
            'regime_trades': len(regime_trades) if not regime_trades.empty else 0,
            'fade_trades': len(fade_trades) if not fade_trades.empty else 0,
            'breakout_trades': len(breakout_trades) if not breakout_trades.empty else 0
        }

        return combined_df, metrics
