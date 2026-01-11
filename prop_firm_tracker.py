"""
Prop Firm Trading Tracker
Tracks daily P&L, trade statistics, and enforces prop firm rules
Supports: FundMyFutures, TopStep, Apex, etc.
"""

import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
import json
import os


class PropFirmRules:
    """Defines rules for different prop firms"""

    FIRMS = {
        'FundMyFutures': {
            'phase_1': {
                'account_size': 50000,
                'profit_target': 3000,  # $3k (6%)
                'max_daily_loss': 1000,  # $1k (2%)
                'max_total_drawdown': 2000,  # $2k (4%)
                'min_trading_days': 5,
                'consistency_required': True
            },
            'phase_2': {
                'account_size': 50000,
                'profit_target': 1500,  # $1.5k (3%)
                'max_daily_loss': 1000,
                'max_total_drawdown': 2000,
                'min_trading_days': 5,
                'consistency_required': True
            }
        },
        'TopStep': {
            'combine': {
                'account_size': 50000,
                'profit_target': 3000,
                'max_daily_loss': 1000,
                'max_total_drawdown': 2000,
                'min_trading_days': 5,
                'consistency_required': False
            }
        },
        'Apex': {
            'evaluation': {
                'account_size': 50000,
                'profit_target': 3000,
                'max_daily_loss': 1250,  # 2.5%
                'max_total_drawdown': 2500,  # 5%
                'min_trading_days': 10,
                'consistency_required': False
            }
        }
    }

    @staticmethod
    def get_rules(firm_name, phase='phase_1'):
        """Get rules for a specific firm and phase"""
        firm = PropFirmRules.FIRMS.get(firm_name, {})
        return firm.get(phase, {})


class PropFirmTracker:
    """
    Track trading activity for prop firm evaluations
    Enforces risk limits and tracks progress toward targets
    """

    def __init__(self, firm_name='FundMyFutures', phase='phase_1', storage_file='prop_tracker.json'):
        """
        Args:
            firm_name: Name of prop firm
            phase: Evaluation phase
            storage_file: JSON file to persist trade data
        """
        self.firm_name = firm_name
        self.phase = phase
        self.rules = PropFirmRules.get_rules(firm_name, phase)
        self.storage_file = storage_file

        # Trading state
        self.account_size = self.rules.get('account_size', 50000)
        self.current_balance = self.account_size
        self.daily_pnl = 0
        self.total_pnl = 0
        self.peak_balance = self.account_size
        self.trades_today = []
        self.trades_all_time = []

        # Load existing data if available
        self._load_data()

    def _load_data(self):
        """Load trade history from file"""
        if os.path.exists(self.storage_file):
            try:
                with open(self.storage_file, 'r') as f:
                    data = json.load(f)
                    self.current_balance = data.get('current_balance', self.account_size)
                    self.total_pnl = data.get('total_pnl', 0)
                    self.peak_balance = data.get('peak_balance', self.account_size)
                    self.trades_all_time = data.get('trades', [])
                    self._load_today_trades()
            except Exception as e:
                print(f"Error loading tracker data: {e}")

    def _save_data(self):
        """Save trade history to file"""
        data = {
            'firm_name': self.firm_name,
            'phase': self.phase,
            'account_size': self.account_size,
            'current_balance': self.current_balance,
            'total_pnl': self.total_pnl,
            'peak_balance': self.peak_balance,
            'trades': self.trades_all_time,
            'last_updated': datetime.now().isoformat()
        }
        try:
            with open(self.storage_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving tracker data: {e}")

    def _load_today_trades(self):
        """Filter today's trades from all-time trades"""
        today = date.today().isoformat()
        self.trades_today = [t for t in self.trades_all_time if t.get('date') == today]
        self.daily_pnl = sum(t.get('pnl', 0) for t in self.trades_today)

    def log_trade(self, symbol, direction, entry_price, exit_price, quantity,
                   instrument_type='futures', futures_contract=None, signal_type=None):
        """
        Log a completed trade

        Args:
            symbol: Ticker symbol
            direction: 'LONG' or 'SHORT'
            entry_price: Entry price
            exit_price: Exit price
            quantity: Number of contracts/shares
            instrument_type: 'futures' or 'options'
            futures_contract: Futures contract name (ES, NQ, etc.)
            signal_type: Type of signal that generated trade

        Returns:
            Trade outcome dict
        """
        # Calculate P&L
        if instrument_type == 'futures':
            from gex_regime_scanner import FuturesMapper
            futures_info = FuturesMapper.get_futures_info(symbol)
            if futures_info:
                multiplier = futures_info['multiplier']
                if direction == 'LONG':
                    pnl = (exit_price - entry_price) * multiplier * quantity
                else:  # SHORT
                    pnl = (entry_price - exit_price) * multiplier * quantity
            else:
                pnl = 0
        else:  # options
            # Simplified: assume each contract = 100 shares
            if direction == 'LONG':
                pnl = (exit_price - entry_price) * 100 * quantity
            else:
                pnl = (entry_price - exit_price) * 100 * quantity

        # Create trade record
        trade = {
            'timestamp': datetime.now().isoformat(),
            'date': date.today().isoformat(),
            'symbol': symbol,
            'direction': direction,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'quantity': quantity,
            'instrument_type': instrument_type,
            'futures_contract': futures_contract,
            'signal_type': signal_type,
            'pnl': pnl,
            'outcome': 'WIN' if pnl > 0 else 'LOSS'
        }

        # Update balances
        self.trades_today.append(trade)
        self.trades_all_time.append(trade)
        self.daily_pnl += pnl
        self.total_pnl += pnl
        self.current_balance = self.account_size + self.total_pnl
        self.peak_balance = max(self.peak_balance, self.current_balance)

        # Save to file
        self._save_data()

        # Check if violated any rules
        self._check_violations()

        return trade

    def can_take_trade(self, risk_amount):
        """
        Check if can take a new trade without violating rules

        Args:
            risk_amount: Potential loss amount for this trade

        Returns:
            (can_trade: bool, reason: str)
        """
        max_daily_loss = self.rules.get('max_daily_loss', 1000)

        # Check if would exceed daily loss limit
        potential_daily_loss = self.daily_pnl - risk_amount
        if potential_daily_loss < -max_daily_loss:
            return False, f"Would exceed daily loss limit (${max_daily_loss})"

        # Check if already at daily loss limit
        if self.daily_pnl <= -max_daily_loss:
            return False, f"Already at daily loss limit (${max_daily_loss})"

        # Check if would exceed total drawdown
        max_drawdown = self.rules.get('max_total_drawdown', 2000)
        current_drawdown = self.peak_balance - self.current_balance
        potential_drawdown = current_drawdown + risk_amount

        if potential_drawdown > max_drawdown:
            return False, f"Would exceed max drawdown (${max_drawdown})"

        return True, "OK"

    def _check_violations(self):
        """Check if any rules were violated"""
        max_daily_loss = self.rules.get('max_daily_loss', 1000)
        max_drawdown = self.rules.get('max_total_drawdown', 2000)

        if self.daily_pnl < -max_daily_loss:
            return {
                'violated': True,
                'rule': 'Daily Loss Limit',
                'limit': max_daily_loss,
                'current': abs(self.daily_pnl)
            }

        current_drawdown = self.peak_balance - self.current_balance
        if current_drawdown > max_drawdown:
            return {
                'violated': True,
                'rule': 'Max Drawdown',
                'limit': max_drawdown,
                'current': current_drawdown
            }

        return {'violated': False}

    def get_daily_stats(self):
        """Get today's trading statistics"""
        if not self.trades_today:
            return {
                'trades_count': 0,
                'win_count': 0,
                'loss_count': 0,
                'win_rate': 0,
                'total_pnl': 0,
                'avg_win': 0,
                'avg_loss': 0,
                'largest_win': 0,
                'largest_loss': 0
            }

        wins = [t['pnl'] for t in self.trades_today if t['pnl'] > 0]
        losses = [t['pnl'] for t in self.trades_today if t['pnl'] < 0]

        return {
            'trades_count': len(self.trades_today),
            'win_count': len(wins),
            'loss_count': len(losses),
            'win_rate': len(wins) / len(self.trades_today) * 100 if self.trades_today else 0,
            'total_pnl': self.daily_pnl,
            'avg_win': np.mean(wins) if wins else 0,
            'avg_loss': np.mean(losses) if losses else 0,
            'largest_win': max(wins) if wins else 0,
            'largest_loss': min(losses) if losses else 0
        }

    def get_evaluation_progress(self):
        """Get progress toward evaluation targets"""
        profit_target = self.rules.get('profit_target', 3000)
        max_daily_loss = self.rules.get('max_daily_loss', 1000)
        max_drawdown = self.rules.get('max_total_drawdown', 2000)
        min_days = self.rules.get('min_trading_days', 5)

        # Count trading days
        trading_dates = set(t['date'] for t in self.trades_all_time)
        trading_days = len(trading_dates)

        # Calculate progress
        profit_progress = (self.total_pnl / profit_target * 100) if profit_target > 0 else 0
        days_progress = (trading_days / min_days * 100) if min_days > 0 else 0

        # Risk utilization
        daily_loss_remaining = max_daily_loss + self.daily_pnl
        daily_loss_used_pct = (1 - daily_loss_remaining / max_daily_loss) * 100 if max_daily_loss > 0 else 0

        current_drawdown = self.peak_balance - self.current_balance
        drawdown_used_pct = (current_drawdown / max_drawdown * 100) if max_drawdown > 0 else 0

        return {
            'firm_name': self.firm_name,
            'phase': self.phase,
            'account_size': self.account_size,
            'current_balance': self.current_balance,
            'total_pnl': self.total_pnl,
            'profit_target': profit_target,
            'profit_progress_pct': profit_progress,
            'trading_days': trading_days,
            'min_trading_days': min_days,
            'days_progress_pct': days_progress,
            'daily_pnl': self.daily_pnl,
            'daily_loss_limit': max_daily_loss,
            'daily_loss_remaining': daily_loss_remaining,
            'daily_risk_used_pct': daily_loss_used_pct,
            'max_drawdown_limit': max_drawdown,
            'current_drawdown': current_drawdown,
            'drawdown_used_pct': drawdown_used_pct,
            'evaluation_passed': self._check_if_passed()
        }

    def _check_if_passed(self):
        """Check if evaluation requirements are met"""
        profit_target = self.rules.get('profit_target', 3000)
        min_days = self.rules.get('min_trading_days', 5)

        trading_dates = set(t['date'] for t in self.trades_all_time)
        trading_days = len(trading_dates)

        # Must hit profit target AND minimum days
        profit_met = self.total_pnl >= profit_target
        days_met = trading_days >= min_days

        # Check consistency if required
        consistency_met = True
        if self.rules.get('consistency_required', False):
            # At least 50% of days must be profitable
            if trading_days >= min_days:
                daily_pnls = {}
                for trade in self.trades_all_time:
                    trade_date = trade['date']
                    daily_pnls[trade_date] = daily_pnls.get(trade_date, 0) + trade['pnl']

                profitable_days = sum(1 for pnl in daily_pnls.values() if pnl > 0)
                consistency_met = (profitable_days / len(daily_pnls)) >= 0.5

        return profit_met and days_met and consistency_met

    def get_trade_history_df(self, last_n_days=7):
        """Get trade history as DataFrame"""
        if not self.trades_all_time:
            return pd.DataFrame()

        df = pd.DataFrame(self.trades_all_time)

        # Filter to last N days
        if last_n_days:
            cutoff = (datetime.now() - timedelta(days=last_n_days)).date().isoformat()
            df = df[df['date'] >= cutoff]

        return df

    def reset_daily(self):
        """Reset daily counters (call at start of new trading day)"""
        self.trades_today = []
        self.daily_pnl = 0
        self._load_today_trades()  # Reload in case there's data from file

    def reset_evaluation(self):
        """Reset entire evaluation (start fresh)"""
        self.current_balance = self.account_size
        self.daily_pnl = 0
        self.total_pnl = 0
        self.peak_balance = self.account_size
        self.trades_today = []
        self.trades_all_time = []
        self._save_data()
