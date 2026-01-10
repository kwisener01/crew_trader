"""
Interactive Risk Graph and Position Analyzer
Calculates P&L, Greeks, and visualizes risk for options positions
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class OptionsPosition:
    """Represents a single options leg in a strategy"""

    def __init__(self, option_type, strike, expiration, quantity, entry_price, current_iv):
        """
        option_type: 'call' or 'put'
        strike: strike price
        expiration: datetime object
        quantity: number of contracts (positive for long, negative for short)
        entry_price: premium paid/received per contract
        current_iv: current implied volatility (decimal, e.g., 0.25 for 25%)
        """
        self.option_type = option_type.lower()
        self.strike = strike
        self.expiration = expiration
        self.quantity = quantity
        self.entry_price = entry_price
        self.current_iv = current_iv


class RiskAnalyzer:
    """Analyzes options positions and creates risk visualizations"""

    def __init__(self, positions, current_stock_price, risk_free_rate=0.05):
        """
        positions: list of OptionsPosition objects
        current_stock_price: current underlying price
        risk_free_rate: annual risk-free rate (decimal)
        """
        self.positions = positions
        self.current_stock_price = current_stock_price
        self.risk_free_rate = risk_free_rate

    def black_scholes(self, S, K, T, r, sigma, option_type='call'):
        """Calculate Black-Scholes option price"""
        if T <= 0:
            # At expiration, return intrinsic value
            if option_type == 'call':
                return max(0, S - K)
            else:
                return max(0, K - S)

        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        if option_type == 'call':
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

        return price

    def calculate_greeks(self, S, K, T, r, sigma, option_type='call'):
        """Calculate option Greeks"""
        if T <= 0:
            return {
                'delta': 1.0 if (option_type == 'call' and S > K) else (0.0 if option_type == 'call' else -1.0),
                'gamma': 0.0,
                'theta': 0.0,
                'vega': 0.0
            }

        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        # Delta
        if option_type == 'call':
            delta = norm.cdf(d1)
        else:
            delta = -norm.cdf(-d1)

        # Gamma (same for calls and puts)
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))

        # Theta
        if option_type == 'call':
            theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
                    - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        else:
            theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
                    + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365

        # Vega (same for calls and puts)
        vega = S * norm.pdf(d1) * np.sqrt(T) / 100

        return {
            'delta': delta,
            'gamma': gamma,
            'theta': theta,
            'vega': vega
        }

    def calculate_position_pnl(self, stock_prices, days_to_expiration=None, iv_change=0):
        """
        Calculate P&L across range of stock prices

        stock_prices: array of stock prices to calculate P&L for
        days_to_expiration: if None, calculate at expiration; otherwise, days until expiration
        iv_change: change in IV (e.g., -0.05 for 5% decrease)
        """
        pnl = np.zeros_like(stock_prices, dtype=float)

        for position in self.positions:
            # Calculate time to expiration
            if days_to_expiration is None:
                T = 0  # At expiration
            else:
                T = days_to_expiration / 365.0

            # Adjust IV
            adjusted_iv = position.current_iv + iv_change
            adjusted_iv = max(0.01, adjusted_iv)  # Prevent negative IV

            for i, S in enumerate(stock_prices):
                if T == 0:
                    # At expiration: intrinsic value only
                    if position.option_type == 'call':
                        current_value = max(0, S - position.strike)
                    else:
                        current_value = max(0, position.strike - S)
                else:
                    # Before expiration: use Black-Scholes
                    current_value = self.black_scholes(
                        S, position.strike, T, self.risk_free_rate,
                        adjusted_iv, position.option_type
                    )

                # Calculate P&L for this position
                # Long: (current_value - entry_price) * quantity * 100
                # Short: (entry_price - current_value) * quantity * 100
                position_pnl = (current_value - position.entry_price) * position.quantity * 100
                pnl[i] += position_pnl

        return pnl

    def calculate_position_greeks(self):
        """Calculate total Greeks for the entire position"""
        total_greeks = {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0}

        for position in self.positions:
            days_until_exp = (position.expiration - datetime.now()).days
            T = max(0, days_until_exp / 365.0)

            greeks = self.calculate_greeks(
                self.current_stock_price,
                position.strike,
                T,
                self.risk_free_rate,
                position.current_iv,
                position.option_type
            )

            # Multiply by quantity and contract size (100 shares)
            for greek in total_greeks:
                total_greeks[greek] += greeks[greek] * position.quantity * 100

        return total_greeks

    def find_breakevens(self, stock_prices, pnl_at_expiration):
        """Find breakeven points where P&L crosses zero"""
        breakevens = []

        for i in range(len(pnl_at_expiration) - 1):
            if pnl_at_expiration[i] * pnl_at_expiration[i + 1] < 0:  # Sign change
                # Linear interpolation to find exact breakeven
                x1, x2 = stock_prices[i], stock_prices[i + 1]
                y1, y2 = pnl_at_expiration[i], pnl_at_expiration[i + 1]
                breakeven = x1 - y1 * (x2 - x1) / (y2 - y1)
                breakevens.append(breakeven)

        return breakevens

    def create_risk_graph(self, iv_scenarios=None):
        """
        Create interactive Plotly risk graph

        iv_scenarios: dict of {label: iv_change} for different IV scenarios
        """
        if iv_scenarios is None:
            iv_scenarios = {
                'Current IV': 0,
                'IV -20%': -0.20 * self.positions[0].current_iv if self.positions else 0,
                'IV +20%': 0.20 * self.positions[0].current_iv if self.positions else 0
            }

        # Generate stock price range (±40% from current)
        price_min = self.current_stock_price * 0.6
        price_max = self.current_stock_price * 1.4
        stock_prices = np.linspace(price_min, price_max, 200)

        # Create figure
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.7, 0.3],
            subplot_titles=('Position P&L Analysis', 'Greeks by Stock Price'),
            vertical_spacing=0.12
        )

        # Calculate P&L at expiration
        pnl_at_expiration = self.calculate_position_pnl(stock_prices, days_to_expiration=0)

        # Add expiration P&L line
        fig.add_trace(
            go.Scatter(
                x=stock_prices, y=pnl_at_expiration,
                mode='lines',
                name='At Expiration',
                line=dict(color='white', width=3),
                hovertemplate='Price: $%{x:.2f}<br>P&L: $%{y:.2f}<extra></extra>'
            ),
            row=1, col=1
        )

        # Add current P&L and time decay scenarios
        time_scenarios = [
            {'days': 0, 'label': 'At Expiration', 'color': 'white', 'show': False},
            {'days': 7, 'label': '7 DTE', 'color': 'cyan', 'show': True},
            {'days': 14, 'label': '14 DTE', 'color': 'yellow', 'show': True},
            {'days': 21, 'label': '21 DTE', 'color': 'orange', 'show': True},
        ]

        for scenario in time_scenarios:
            if scenario['show']:
                pnl = self.calculate_position_pnl(stock_prices, days_to_expiration=scenario['days'])
                fig.add_trace(
                    go.Scatter(
                        x=stock_prices, y=pnl,
                        mode='lines',
                        name=scenario['label'],
                        line=dict(color=scenario['color'], width=2, dash='dot'),
                        hovertemplate='Price: $%{x:.2f}<br>P&L: $%{y:.2f}<extra></extra>'
                    ),
                    row=1, col=1
                )

        # Add zero line
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=1, col=1)

        # Add current stock price line
        fig.add_vline(
            x=self.current_stock_price,
            line_dash="dash",
            line_color="lightblue",
            opacity=0.7,
            annotation_text=f"Current: ${self.current_stock_price:.2f}",
            row=1, col=1
        )

        # Find and mark breakeven points
        breakevens = self.find_breakevens(stock_prices, pnl_at_expiration)
        for be in breakevens:
            fig.add_vline(
                x=be,
                line_dash="dot",
                line_color="green",
                opacity=0.5,
                annotation_text=f"BE: ${be:.2f}",
                annotation_position="top",
                row=1, col=1
            )

        # Calculate and plot Greeks
        deltas = []
        for S in stock_prices:
            total_delta = 0
            for position in self.positions:
                days_until_exp = (position.expiration - datetime.now()).days
                T = max(0, days_until_exp / 365.0)
                greeks = self.calculate_greeks(S, position.strike, T, self.risk_free_rate,
                                               position.current_iv, position.option_type)
                total_delta += greeks['delta'] * position.quantity * 100
            deltas.append(total_delta)

        fig.add_trace(
            go.Scatter(
                x=stock_prices, y=deltas,
                mode='lines',
                name='Position Delta',
                line=dict(color='purple', width=2),
                hovertemplate='Price: $%{x:.2f}<br>Delta: %{y:.2f}<extra></extra>'
            ),
            row=2, col=1
        )

        # Update layout
        fig.update_xaxes(title_text="Stock Price ($)", row=2, col=1)
        fig.update_yaxes(title_text="P&L ($)", row=1, col=1)
        fig.update_yaxes(title_text="Delta", row=2, col=1)

        fig.update_layout(
            height=800,
            showlegend=True,
            hovermode='x unified',
            template='plotly_dark',
            title_text=f"Risk Analysis - Current Price: ${self.current_stock_price:.2f}",
            title_font_size=20
        )

        return fig

    def get_position_summary(self):
        """Generate summary statistics for the position"""
        # Calculate P&L range
        price_range = np.linspace(self.current_stock_price * 0.8,
                                   self.current_stock_price * 1.2, 100)
        pnl_at_expiration = self.calculate_position_pnl(price_range, days_to_expiration=0)

        max_profit = np.max(pnl_at_expiration)
        max_loss = np.min(pnl_at_expiration)

        # Current P&L
        current_pnl = self.calculate_position_pnl(
            np.array([self.current_stock_price]),
            days_to_expiration=(self.positions[0].expiration - datetime.now()).days if self.positions else 0
        )[0]

        # Greeks
        greeks = self.calculate_position_greeks()

        # Breakevens
        breakevens = self.find_breakevens(price_range, pnl_at_expiration)

        return {
            'current_pnl': current_pnl,
            'max_profit': max_profit,
            'max_loss': max_loss,
            'breakevens': breakevens,
            'greeks': greeks,
            'risk_reward': abs(max_profit / max_loss) if max_loss != 0 else 0
        }
