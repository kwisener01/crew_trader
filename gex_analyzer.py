"""
GEX (Gamma Exposure) Analyzer
Calculates market maker gamma exposure levels to identify support/resistance
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class GEXAnalyzer:
    """
    Analyzes Gamma Exposure (GEX) to identify where market makers must hedge

    Key Concepts:
    - Market makers (dealers) are typically SHORT gamma (sold options to retail)
    - At strikes with high gamma, dealers must hedge aggressively
    - This creates support/resistance levels based on dealer hedging needs
    - Positive GEX = dealers stabilize price (buy dips, sell rips)
    - Negative GEX = dealers destabilize price (sell dips, buy rips)
    """

    def __init__(self, current_price, risk_free_rate=0.05, symbol=""):
        self.current_price = current_price
        self.risk_free_rate = risk_free_rate
        self.symbol = symbol

    def calculate_gamma(self, S, K, T, r, sigma):
        """Calculate gamma for an option"""
        if T <= 0:
            return 0

        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        return gamma

    def calculate_gex_from_chain(self, options_chain_df):
        """
        Calculate GEX from options chain data

        Args:
            options_chain_df: DataFrame with columns:
                - strike: strike price
                - option_type: 'call' or 'put'
                - open_interest: open interest
                - implied_volatility: IV (decimal)
                - expiration_days: days to expiration

        Returns:
            DataFrame with GEX analysis per strike
        """
        if options_chain_df.empty:
            return pd.DataFrame()

        results = []

        # Group by strike to calculate net GEX
        for strike in options_chain_df['strike'].unique():
            strike_data = options_chain_df[options_chain_df['strike'] == strike]

            call_data = strike_data[strike_data['option_type'] == 'call']
            put_data = strike_data[strike_data['option_type'] == 'put']

            # Calculate gamma for calls at this strike
            call_gex = 0
            if not call_data.empty:
                for _, row in call_data.iterrows():
                    T = row['expiration_days'] / 365.0
                    iv = row.get('implied_volatility', 0.25)
                    oi = row.get('open_interest', 0)

                    gamma = self.calculate_gamma(
                        self.current_price, strike, T,
                        self.risk_free_rate, iv
                    )

                    # Dealers are SHORT calls → negative gamma exposure (must sell as price rises)
                    # GEX = OI × Gamma × Spot × Strike × 0.01
                    # Using simplified formula: OI × Gamma × Strike × 100 (contract size)
                    call_gex += -1 * oi * gamma * self.current_price * strike * 0.01

            # Calculate gamma for puts at this strike
            put_gex = 0
            if not put_data.empty:
                for _, row in put_data.iterrows():
                    T = row['expiration_days'] / 365.0
                    iv = row.get('implied_volatility', 0.25)
                    oi = row.get('open_interest', 0)

                    gamma = self.calculate_gamma(
                        self.current_price, strike, T,
                        self.risk_free_rate, iv
                    )

                    # Dealers are SHORT puts → positive gamma exposure (stabilizing on downside)
                    # Positive because dealers must BUY as price falls toward this strike
                    # GEX = OI × Gamma × Spot × Strike × 0.01
                    put_gex += 1 * oi * gamma * self.current_price * strike * 0.01

            # Net GEX = Put GEX (positive) + Call GEX (negative)
            # Above spot: calls dominate (negative GEX) → dealers amplify
            # Below spot: puts dominate (positive GEX) → dealers stabilize
            net_gex = put_gex + call_gex

            results.append({
                'strike': strike,
                'call_gex': call_gex,
                'put_gex': put_gex,
                'net_gex': net_gex,
                'call_oi': call_data['open_interest'].sum() if not call_data.empty else 0,
                'put_oi': put_data['open_interest'].sum() if not put_data.empty else 0
            })

        df = pd.DataFrame(results).sort_values('strike')
        return df

    def find_gamma_walls(self, gex_df, top_n=5):
        """
        Find the strongest gamma walls (strikes with highest absolute GEX)

        Args:
            gex_df: DataFrame from calculate_gex_from_chain
            top_n: number of top gamma walls to return

        Returns:
            DataFrame with top gamma walls
        """
        if gex_df.empty:
            return pd.DataFrame()

        # Sort by absolute net GEX
        gex_df['abs_gex'] = gex_df['net_gex'].abs()
        top_walls = gex_df.nlargest(top_n, 'abs_gex')[['strike', 'net_gex', 'call_oi', 'put_oi']]

        return top_walls

    def find_zero_gamma_level(self, gex_df):
        """
        Find the Zero Gamma Level (ZGL) - where net GEX crosses zero
        This is the equilibrium point between positive and negative gamma

        Args:
            gex_df: DataFrame from calculate_gex_from_chain

        Returns:
            Float: estimated ZGL price, or None if not found
        """
        if gex_df.empty or len(gex_df) < 2:
            return None

        # Look for sign change in net_gex
        for i in range(len(gex_df) - 1):
            if gex_df.iloc[i]['net_gex'] * gex_df.iloc[i + 1]['net_gex'] < 0:
                # Linear interpolation
                x1, x2 = gex_df.iloc[i]['strike'], gex_df.iloc[i + 1]['strike']
                y1, y2 = gex_df.iloc[i]['net_gex'], gex_df.iloc[i + 1]['net_gex']
                zgl = x1 - y1 * (x2 - x1) / (y2 - y1)
                return zgl

        return None

    def get_market_regime(self, gex_df):
        """
        Determine if market is in positive or negative gamma regime

        Positive Gamma: Dealers provide stability (buy dips, sell rallies)
        Negative Gamma: Dealers amplify moves (sell dips, buy rallies)

        Args:
            gex_df: DataFrame from calculate_gex_from_chain

        Returns:
            dict with regime info
        """
        if gex_df.empty:
            return {'regime': 'Unknown', 'total_gex': 0}

        total_gex = gex_df['net_gex'].sum()

        # Find GEX near current price (within ±5%)
        price_range = self.current_price * 0.05
        near_price = gex_df[
            (gex_df['strike'] >= self.current_price - price_range) &
            (gex_df['strike'] <= self.current_price + price_range)
        ]

        near_price_gex = near_price['net_gex'].sum() if not near_price.empty else 0

        if near_price_gex > 0:
            regime = 'Positive Gamma'
            interpretation = 'Dealers will STABILIZE price (buy dips, sell rips)'
            color = 'green'
        elif near_price_gex < 0:
            regime = 'Negative Gamma'
            interpretation = 'Dealers will AMPLIFY moves (sell dips, buy rips) - VOLATILE!'
            color = 'red'
        else:
            regime = 'Neutral'
            interpretation = 'Balanced gamma - no strong dealer bias'
            color = 'gray'

        return {
            'regime': regime,
            'total_gex': total_gex,
            'near_price_gex': near_price_gex,
            'interpretation': interpretation,
            'color': color
        }

    def create_gex_visualization(self, gex_df):
        """
        Create interactive GEX visualization

        Args:
            gex_df: DataFrame from calculate_gex_from_chain

        Returns:
            Plotly figure
        """
        if gex_df.empty:
            # Return empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text="No GEX data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=20)
            )
            return fig

        # Create subplots
        symbol_text = f" ({self.symbol})" if self.symbol else ""
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.7, 0.3],
            subplot_titles=(f'Net Gamma Exposure by Strike{symbol_text}', f'Call vs Put Open Interest{symbol_text}'),
            vertical_spacing=0.15
        )

        # Color bars based on positive/negative GEX
        colors = ['green' if x > 0 else 'red' for x in gex_df['net_gex']]

        # Net GEX bar chart
        fig.add_trace(
            go.Bar(
                x=gex_df['strike'],
                y=gex_df['net_gex'],
                name='Net GEX',
                marker_color=colors,
                hovertemplate='Strike: $%{x:.2f}<br>Net GEX: %{y:.2e}<extra></extra>'
            ),
            row=1, col=1
        )

        # Add current price line
        fig.add_vline(
            x=self.current_price,
            line_dash="dash",
            line_color="cyan",
            annotation_text=f"Current: ${self.current_price:.2f}",
            annotation_position="top",
            row=1, col=1
        )

        # Find and mark Zero Gamma Level
        zgl = self.find_zero_gamma_level(gex_df)
        if zgl:
            fig.add_vline(
                x=zgl,
                line_dash="dot",
                line_color="yellow",
                annotation_text=f"ZGL: ${zgl:.2f}",
                annotation_position="bottom",
                row=1, col=1
            )

        # Add zero line
        fig.add_hline(y=0, line_dash="solid", line_color="white", opacity=0.3, row=1, col=1)

        # Open Interest comparison
        fig.add_trace(
            go.Bar(
                x=gex_df['strike'],
                y=gex_df['call_oi'],
                name='Call OI',
                marker_color='lightblue',
                hovertemplate='Strike: $%{x:.2f}<br>Call OI: %{y:,.0f}<extra></extra>'
            ),
            row=2, col=1
        )

        fig.add_trace(
            go.Bar(
                x=gex_df['strike'],
                y=-gex_df['put_oi'],  # Negative to show below axis
                name='Put OI',
                marker_color='orange',
                hovertemplate='Strike: $%{x:.2f}<br>Put OI: %{y:,.0f}<extra></extra>'
            ),
            row=2, col=1
        )

        # Add current price line to OI chart
        fig.add_vline(
            x=self.current_price,
            line_dash="dash",
            line_color="cyan",
            opacity=0.5,
            row=2, col=1
        )

        # Update layout
        fig.update_xaxes(title_text="Strike Price ($)", row=2, col=1)
        fig.update_yaxes(title_text="Net GEX", row=1, col=1)
        fig.update_yaxes(title_text="Open Interest", row=2, col=1)

        title_symbol = f"{self.symbol} - " if self.symbol else ""
        fig.update_layout(
            height=800,
            showlegend=True,
            template='plotly_dark',
            title_text=f"{title_symbol}Gamma Exposure (GEX) Analysis - Spot: ${self.current_price:.2f}",
            title_font_size=20,
            hovermode='x unified'
        )

        return fig

    def get_gex_summary(self, gex_df):
        """
        Generate summary statistics and interpretation

        Args:
            gex_df: DataFrame from calculate_gex_from_chain

        Returns:
            dict with summary information
        """
        if gex_df.empty:
            return {
                'total_net_gex': 0,
                'regime': 'Unknown',
                'gamma_walls': [],
                'zgl': None,
                'interpretation': 'No data available'
            }

        regime_info = self.get_market_regime(gex_df)
        walls = self.find_gamma_walls(gex_df, top_n=5)
        zgl = self.find_zero_gamma_level(gex_df)

        return {
            'total_net_gex': gex_df['net_gex'].sum(),
            'regime': regime_info['regime'],
            'regime_color': regime_info['color'],
            'interpretation': regime_info['interpretation'],
            'gamma_walls': walls.to_dict('records') if not walls.empty else [],
            'zgl': zgl,
            'near_price_gex': regime_info['near_price_gex']
        }
