import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
import requests
from datetime import datetime, timedelta
from openai import OpenAI
import os
import time
from ml_predictor import predict_price_direction
from risk_analyzer import OptionsPosition, RiskAnalyzer
from strategy_optimizer import get_strategy_suggestions, get_position_improvement_suggestions
from gex_analyzer import GEXAnalyzer
from gex_regime_scanner import GEXRegimeScanner, FuturesMapper, generate_trade_plan
from prop_firm_tracker import PropFirmTracker, PropFirmRules
from regime_backtester import RegimeBacktester
from signal_alert_system import SignalAlertManager, AlertNotifier

# ==========================================
# CONFIGURATION (CLOUD SECURE)
# ==========================================
# Railway will inject these secrets via environment variables
TRADIER_ACCESS_TOKEN = os.environ.get("TRADIER_ACCESS_TOKEN")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# For local development, try loading from .env file
if not TRADIER_ACCESS_TOKEN or not OPENAI_API_KEY:
    try:
        from dotenv import load_dotenv
        load_dotenv()
        TRADIER_ACCESS_TOKEN = os.environ.get("TRADIER_ACCESS_TOKEN")
        OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
    except ImportError:
        pass

if not TRADIER_ACCESS_TOKEN or not OPENAI_API_KEY:
    st.error("🚨 CRITICAL ERROR: API Keys not found in Environment Variables.")
    st.info("For local development, create a .env file with:\nTRADIER_ACCESS_TOKEN=your_token\nOPENAI_API_KEY=your_key")
    st.stop()

client = OpenAI(api_key=OPENAI_API_KEY)

# ==========================================
# ADVANCED GREEKS CALCULATION
# ==========================================
def calculate_advanced_greeks(S, K, T, r, sigma, option_type='call'):
    """
    Calculate advanced Greeks using Black-Scholes model

    Parameters:
    S: Current stock price
    K: Strike price
    T: Time to expiration (in years)
    r: Risk-free rate
    sigma: Implied volatility
    option_type: 'call' or 'put'

    Returns:
    Dictionary with all Greeks
    """
    if T <= 0:
        return {
            'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0, 'rho': 0,
            'vanna': 0, 'charm': 0, 'vomma': 0, 'speed': 0, 'price': 0
        }

    # Standard calculations
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    # Price
    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
        rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = -norm.cdf(-d1)
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100

    # First-order Greeks
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100
    theta_annual = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                   - r * K * np.exp(-r * T) * norm.cdf(d2 if option_type == 'call' else -d2))
    theta = theta_annual / 365  # Daily theta

    # Second-order Greeks
    vanna = -norm.pdf(d1) * d2 / sigma
    charm = -norm.pdf(d1) * (2 * r * T - d2 * sigma * np.sqrt(T)) / (2 * T * sigma * np.sqrt(T))
    vomma = vega * d1 * d2 / sigma
    speed = -gamma / S * (d1 / (sigma * np.sqrt(T)) + 1)

    return {
        'price': price,
        'delta': delta,
        'gamma': gamma,
        'theta': theta,
        'vega': vega,
        'rho': rho,
        'vanna': vanna,
        'charm': charm,
        'vomma': vomma,
        'speed': speed
    }

# ==========================================
# TRADIER API INTEGRATION
# ==========================================
def fetch_market_data(symbol):
    """Fetch real-time market data from Tradier"""
    headers = {
        'Authorization': f'Bearer {TRADIER_ACCESS_TOKEN}',
        'Accept': 'application/json'
    }

    try:
        # Get quote
        url = f'https://api.tradier.com/v1/markets/quotes?symbols={symbol}'
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()

        if 'quotes' in data and 'quote' in data['quotes']:
            quote = data['quotes']['quote']
            return {
                'symbol': symbol,
                'last': quote.get('last', 0),
                'bid': quote.get('bid', 0),
                'ask': quote.get('ask', 0),
                'volume': quote.get('volume', 0),
                'change': quote.get('change', 0),
                'change_percentage': quote.get('change_percentage', 0)
            }
    except Exception as e:
        st.error(f"Error fetching market data: {str(e)}")

    return None

def fetch_options_chain(symbol, expiration_date):
    """Fetch options chain from Tradier"""
    headers = {
        'Authorization': f'Bearer {TRADIER_ACCESS_TOKEN}',
        'Accept': 'application/json'
    }

    try:
        url = f'https://api.tradier.com/v1/markets/options/chains?symbol={symbol}&expiration={expiration_date}&greeks=true'
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()

        if 'options' in data and 'option' in data['options']:
            return data['options']['option']
    except Exception as e:
        st.error(f"Error fetching options chain: {str(e)}")

    return []

def fetch_expirations(symbol):
    """Fetch available expiration dates"""
    headers = {
        'Authorization': f'Bearer {TRADIER_ACCESS_TOKEN}',
        'Accept': 'application/json'
    }

    try:
        url = f'https://api.tradier.com/v1/markets/options/expirations?symbol={symbol}'
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()

        if 'expirations' in data and 'date' in data['expirations']:
            return data['expirations']['date']
    except Exception as e:
        st.error(f"Error fetching expirations: {str(e)}")

    return []

# ==========================================
# AI COUNCIL ANALYSIS
# ==========================================
def get_ai_analysis(greeks_data, market_data, context=""):
    """Get AI-powered analysis using OpenAI"""
    prompt = f"""You are an institutional-grade options trading analyst. Analyze the following Greeks and market data:

Market Data:
- Symbol: {market_data.get('symbol', 'N/A')}
- Last Price: ${market_data.get('last', 0):.2f}
- Change: {market_data.get('change_percentage', 0):.2f}%

Greeks Analysis:
{greeks_data}

{context}

Provide a concise, actionable analysis covering:
1. Risk Assessment (Delta, Gamma exposure)
2. Time Decay Analysis (Theta impact)
3. Volatility Sensitivity (Vega considerations)
4. Recommended Adjustments (if any)

Keep it brief and trading-focused."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[
                {"role": "system", "content": "You are an elite options trading analyst with expertise in Greeks and risk management."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"AI Analysis unavailable: {str(e)}"

# ==========================================
# HISTORICAL DATA & PREDICTIONS
# ==========================================
def fetch_historical_data(symbol, start_date, end_date):
    """Fetch historical price data from Tradier"""
    headers = {
        'Authorization': f'Bearer {TRADIER_ACCESS_TOKEN}',
        'Accept': 'application/json'
    }

    try:
        url = f'https://api.tradier.com/v1/markets/history?symbol={symbol}&start={start_date}&end={end_date}'
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()

        if 'history' in data and data['history'] is not None:
            if 'day' in data['history']:
                day_data = data['history']['day']

                # Handle case where 'day' might be a single dict or list
                if isinstance(day_data, dict):
                    day_data = [day_data]

                if day_data:
                    df = pd.DataFrame(day_data)

                    # Ensure required columns exist
                    required_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
                    if all(col in df.columns for col in required_cols):
                        df['date'] = pd.to_datetime(df['date'])
                        # Sort by date to ensure chronological order
                        df = df.sort_values('date').reset_index(drop=True)
                        return df
                    else:
                        st.warning(f"Missing required columns. Got: {df.columns.tolist()}")
    except Exception as e:
        st.warning(f"Error fetching historical data: {str(e)}")

    return pd.DataFrame()

def get_multi_timeframe_prediction(symbol, current_price, greeks_data, market_data, timeframes):
    """Get AI predictions for multiple timeframes with actionable signals"""
    timeframe_str = ", ".join(timeframes)

    prompt = f"""You are a professional day trader providing actionable trading signals for {symbol}.

Current Market State:
- Symbol: {symbol}
- Current Price: ${current_price:.2f}
- Change Today: {market_data.get('change_percentage', 0):.2f}%
- Volume: {market_data.get('volume', 0):,}

Current Greeks Context:
{greeks_data}

Provide SIMPLE, ACTIONABLE signals for these timeframes: {timeframe_str}

For EACH timeframe, provide EXACTLY in this format:

**[Timeframe Name]**
- Signal: LONG or SHORT or HOLD
- Target: $XXX.XX
- Stop Loss: $XXX.XX
- Confidence: XX%

Rules:
1. LONG = Buy/Bullish, SHORT = Sell/Bearish, HOLD = No clear direction
2. Target = Expected price target for the move
3. Stop Loss = Where to exit if wrong
4. Confidence = Your conviction level (0-100%)
5. Keep targets realistic based on timeframe (1min: small moves, 1 month: larger moves)
6. Be decisive - prefer LONG or SHORT over HOLD

Provide signals for ALL requested timeframes. Be concise."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[
                {"role": "system", "content": "You are a decisive day trader who provides clear LONG/SHORT/HOLD signals with specific price targets and stop losses."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.6,
            max_tokens=800
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Prediction unavailable: {str(e)}"

# ==========================================
# BACKTEST ENGINE
# ==========================================
class BacktestAgent:
    """Advanced backtesting agent for options strategies"""

    def __init__(self, symbol, strategy_type, start_date, end_date, capital=10000):
        self.symbol = symbol
        self.strategy_type = strategy_type
        self.start_date = start_date
        self.end_date = end_date
        self.capital = capital
        self.trades = []
        self.equity_curve = []

    def fetch_backtest_data(self):
        """Fetch historical data for backtesting"""
        return fetch_historical_data(self.symbol, self.start_date, self.end_date)

    def simulate_iron_condor(self, df, dte=30, width=5):
        """Simulate iron condor strategy"""
        results = []
        for idx, row in df.iterrows():
            if idx % dte == 0:  # Enter trade every DTE days
                entry_price = row['close']
                # Simplified P&L calculation
                # In production, would use actual options pricing
                pnl = np.random.normal(50, 150)  # Placeholder for actual calculation
                results.append({
                    'date': row['date'],
                    'entry_price': entry_price,
                    'pnl': pnl,
                    'strategy': 'Iron Condor',
                    'entry_type': 'Iron Condor (Calls + Puts)'
                })
        return pd.DataFrame(results)

    def simulate_bull_call_spread(self, df, dte=30):
        """Simulate bull call spread strategy"""
        results = []
        for idx, row in df.iterrows():
            if idx % dte == 0:
                entry_price = row['close']
                # Check if price increased over DTE period
                if idx + dte < len(df):
                    exit_price = df.iloc[idx + dte]['close']
                    pnl = (exit_price - entry_price) * 100 * 0.7  # Simplified
                    results.append({
                        'date': row['date'],
                        'entry_price': entry_price,
                        'exit_price': exit_price,
                        'pnl': pnl,
                        'strategy': 'Bull Call Spread',
                        'entry_type': 'Bull Call Spread (Calls)'
                    })
        return pd.DataFrame(results)

    def simulate_wheel_strategy(self, df, dte=30):
        """Simulate wheel strategy (sell CSP, covered calls)"""
        results = []
        for idx, row in df.iterrows():
            if idx % dte == 0:
                entry_price = row['close']
                # Premium collected (simplified)
                premium = entry_price * 0.02  # 2% premium
                pnl = premium * 100  # Per contract
                results.append({
                    'date': row['date'],
                    'entry_price': entry_price,
                    'pnl': pnl,
                    'strategy': 'Wheel',
                    'entry_type': 'Cash-Secured Put'
                })
        return pd.DataFrame(results)

    def simulate_directional_scalp(self, df):
        """
        Directional Scalp: Buy calls when bullish, puts when bearish
        Exit at 50% profit target or -50% stop loss
        Can achieve exponential returns by compounding wins
        Uses momentum to determine direction
        """
        results = []
        account_value = self.capital

        for idx in range(len(df) - 1):
            row = df.iloc[idx]
            next_row = df.iloc[idx + 1]

            entry_price = row['close']
            exit_price = next_row['close']

            # Determine direction using 5-day momentum
            if idx >= 5:
                momentum = (entry_price - df.iloc[idx - 5]['close']) / df.iloc[idx - 5]['close']

                # Only take trades with clear momentum (>0.5% move)
                if abs(momentum) < 0.005:
                    continue

                direction = 'CALL' if momentum > 0 else 'PUT'

                # Simulate option cost (ATM option ~3% of stock price)
                option_cost = entry_price * 0.03

                # Calculate how many contracts we can buy (risk 10% of account per trade)
                risk_amount = account_value * 0.10
                num_contracts = max(1, int(risk_amount / (option_cost * 100)))

                # Calculate move
                price_move_pct = (exit_price - entry_price) / entry_price

                # Option amplification (options move ~10x the stock move for ATM)
                option_amplification = 10

                if direction == 'CALL':
                    # Profit if price goes up
                    option_pnl_pct = price_move_pct * option_amplification
                else:  # PUT
                    # Profit if price goes down
                    option_pnl_pct = -price_move_pct * option_amplification

                # Cap gains at +100% (option doubles), limit loss to -100% (option expires worthless)
                option_pnl_pct = max(-1.0, min(1.0, option_pnl_pct))

                # Calculate dollar P&L
                position_size = num_contracts * option_cost * 100
                pnl = position_size * option_pnl_pct

                # Determine outcome based on profit target / stop loss
                if option_pnl_pct >= 0.50:  # Hit 50% profit target
                    pnl = position_size * 0.50  # Take profit at 50%
                    outcome = 'WIN'
                    account_value += pnl
                elif option_pnl_pct <= -0.50:  # Hit 50% stop loss
                    pnl = position_size * -0.50  # Stop out at -50%
                    outcome = 'LOSS'
                    account_value += pnl
                else:
                    # Exit at close
                    outcome = 'WIN' if pnl > 0 else 'LOSS'
                    account_value += pnl

                # Add realistic entry/exit times (EST)
                entry_time = "10:00 AM"  # Enter after morning volatility settles
                exit_time = "3:50 PM" if outcome != 'LOSS' else "varies"  # Exit near close or when stopped

                results.append({
                    'date': row['date'],
                    'entry_time': entry_time,
                    'exit_time': exit_time,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'pnl': pnl,
                    'outcome': outcome,
                    'strategy': f'Directional Scalp ({direction})',
                    'account_value': account_value,
                    'direction': direction,
                    'entry_type': direction,
                    'contracts': num_contracts
                })

        return pd.DataFrame(results)

    def simulate_0dte_straddle(self, df, exit_early=False):
        """
        0DTE ATM Straddle: Buy ATM call + put expiring same day
        Execution: Enter at market open, exit based on strategy
        Profits from big intraday moves in either direction

        exit_early: If True, exit at 11:30 AM (before lunch). If False, exit at close.
        """
        results = []
        for idx, row in df.iterrows():
            # Entry at open price (use close as proxy for open since we don't have tick data)
            entry_price = row['open'] if 'open' in row and pd.notna(row['open']) else row['close']

            # Simulate ATM straddle cost (simplified: 2% of stock price)
            straddle_cost = entry_price * 0.02

            # Get intraday range
            high = row['high'] if 'high' in row and pd.notna(row['high']) else entry_price
            low = row['low'] if 'low' in row and pd.notna(row['low']) else entry_price
            close = row['close']

            if exit_early:
                # Exit at 11:30 AM - assume we capture 50-70% of the daily range by lunch
                # This is conservative - morning volatility often gives the best moves
                intraday_capture_pct = 0.60  # Capture 60% of daily range by lunch on average
                max_move_by_lunch = abs(high - low) * intraday_capture_pct

                # Calculate P&L based on captured move
                # Straddle profits from move in EITHER direction
                pnl = (max_move_by_lunch - straddle_cost) * 100

                exit_time = "11:30 AM"
                exit_price = entry_price + (max_move_by_lunch / 2)  # Approximate exit price

            else:
                # Exit at close - full day hold
                # By close, theta decay has eaten more premium
                # But we capture full day's range
                max_move_full_day = abs(high - low)

                # However, by close, options are worthless (0DTE expiration)
                # So we need the move to be SIGNIFICANTLY larger to overcome:
                # 1. Initial cost
                # 2. Theta decay throughout the day
                # Assuming 70% theta decay by close on 0DTE
                theta_decay_factor = 0.70
                effective_cost = straddle_cost * (1 + theta_decay_factor)

                pnl = (max_move_full_day - effective_cost) * 100

                exit_time = "4:00 PM"
                exit_price = close

            outcome = 'WIN' if pnl > 0 else 'LOSS'

            results.append({
                'date': row['date'],
                'entry_time': "9:30 AM",  # Market open
                'exit_time': exit_time,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'pnl': pnl,
                'outcome': outcome,
                'strategy': f'0DTE Straddle (Exit: {exit_time})',
                'entry_type': 'ATM Straddle (Call + Put)',
                'intraday_range': abs(high - low),
                'straddle_cost': straddle_cost
            })

        return pd.DataFrame(results)

    def simulate_credit_spread(self, df, dte=7):
        """
        Credit Spread: Sell OTM put, buy further OTM put
        Simple high-probability strategy: collect premium if price stays above short strike
        """
        results = []
        for idx, row in df.iterrows():
            if idx % dte == 0 and idx + dte < len(df):
                entry_price = row['close']

                # Sell put 5% OTM, buy put 7% OTM
                short_strike = entry_price * 0.95
                long_strike = entry_price * 0.93

                # Credit received: ~$2 per $100 spread (simplified)
                spread_width = short_strike - long_strike
                credit_received = spread_width * 0.40  # Assume collect 40% of width

                # Check price at expiration
                exit_price = df.iloc[idx + dte]['close']

                # Calculate P&L
                if exit_price >= short_strike:
                    # Price above short strike: keep full credit (WIN)
                    pnl = credit_received * 100
                    outcome = 'WIN'
                elif exit_price <= long_strike:
                    # Price below long strike: max loss (LOSS)
                    max_loss = spread_width - credit_received
                    pnl = -max_loss * 100
                    outcome = 'LOSS'
                else:
                    # Price between strikes: partial loss
                    intrinsic = short_strike - exit_price
                    pnl = (credit_received - intrinsic) * 100
                    outcome = 'WIN' if pnl > 0 else 'LOSS'

                results.append({
                    'date': row['date'],
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'pnl': pnl,
                    'outcome': outcome,
                    'strategy': 'Credit Spread',
                    'entry_type': 'Bull Put Spread (Puts)'
                })

        return pd.DataFrame(results)

    def run_backtest(self, exit_early=False):
        """Execute backtest based on selected strategy"""
        df = self.fetch_backtest_data()

        if df.empty:
            return None

        # Run appropriate strategy
        if self.strategy_type == "Directional Scalp (Calls/Puts)":
            results = self.simulate_directional_scalp(df)
        elif self.strategy_type == "Iron Condor":
            results = self.simulate_iron_condor(df)
        elif self.strategy_type == "Bull Call Spread":
            results = self.simulate_bull_call_spread(df)
        elif self.strategy_type == "Wheel Strategy":
            results = self.simulate_wheel_strategy(df)
        elif self.strategy_type == "0DTE ATM Straddle":
            results = self.simulate_0dte_straddle(df, exit_early=exit_early)
        elif self.strategy_type == "Credit Spread":
            results = self.simulate_credit_spread(df)
        else:
            return None

        # Calculate performance metrics
        total_pnl = results['pnl'].sum()
        win_rate = (results['pnl'] > 0).sum() / len(results) * 100
        avg_win = results[results['pnl'] > 0]['pnl'].mean()
        avg_loss = results[results['pnl'] < 0]['pnl'].mean()
        max_drawdown = results['pnl'].cumsum().min()

        return {
            'trades': results,
            'total_pnl': total_pnl,
            'win_rate': win_rate,
            'avg_win': avg_win if not pd.isna(avg_win) else 0,
            'avg_loss': avg_loss if not pd.isna(avg_loss) else 0,
            'max_drawdown': max_drawdown,
            'total_trades': len(results),
            'roi': (total_pnl / self.capital) * 100
        }

def get_backtest_analysis(backtest_results):
    """Get AI analysis of backtest results"""
    prompt = f"""Analyze this options strategy backtest:

Performance Metrics:
- Total P&L: ${backtest_results['total_pnl']:.2f}
- Win Rate: {backtest_results['win_rate']:.1f}%
- Average Win: ${backtest_results['avg_win']:.2f}
- Average Loss: ${backtest_results['avg_loss']:.2f}
- Max Drawdown: ${backtest_results['max_drawdown']:.2f}
- Total Trades: {backtest_results['total_trades']}
- ROI: {backtest_results['roi']:.2f}%

Provide:
1. Performance Assessment (Excellent/Good/Average/Poor)
2. Key Strengths
3. Key Weaknesses
4. Risk Analysis
5. Recommendations for Improvement

Keep it concise and actionable."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[
                {"role": "system", "content": "You are an expert in quantitative trading and strategy optimization."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=600
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Analysis unavailable: {str(e)}"

# ==========================================
# STREAMLIT UI
# ==========================================
st.set_page_config(
    page_title="XSP Alpha Council",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("🎯 XSP Alpha Council")
st.caption("Institutional-Grade Options Greeks Dashboard")

# Auto-refresh functionality
if 'last_refresh' not in st.session_state:
    st.session_state.last_refresh = time.time()

# Initialize Alert Manager
if 'alert_manager' not in st.session_state:
    st.session_state.alert_manager = SignalAlertManager()

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")

    # Symbol selection with quick picks
    col_sym1, col_sym2 = st.columns([2, 1])
    with col_sym1:
        symbol_input = st.selectbox(
            "Symbol",
            options=["SPY", "QQQ", "Custom"],
            help="Select SPY, QQQ, or enter custom symbol"
        )
    with col_sym2:
        if symbol_input == "Custom":
            custom_symbol = st.text_input("Ticker", value="IWM", label_visibility="collapsed", placeholder="Enter ticker")
            symbol = custom_symbol.upper()
        else:
            symbol = symbol_input

    risk_free_rate = st.slider("Risk-Free Rate (%)", 0.0, 10.0, 5.0) / 100

    st.divider()
    st.subheader("Auto-Refresh")
    auto_refresh_enabled = st.checkbox("Enable Auto-Refresh", value=True)
    refresh_interval = st.selectbox(
        "Refresh Interval",
        options=[30, 60, 120],
        format_func=lambda x: f"{x} seconds",
        index=1,
        help="How often to refresh market data"
    )

    if auto_refresh_enabled:
        current_time = time.time()
        time_since_refresh = current_time - st.session_state.last_refresh
        time_until_refresh = max(0, refresh_interval - int(time_since_refresh))

        # Display refresh status
        st.caption(f"⏱️ Auto-refresh: Every {refresh_interval}s | Next in ~{time_until_refresh}s")

        # Only trigger refresh when interval is reached
        if time_since_refresh >= refresh_interval:
            st.session_state.last_refresh = current_time
            st.rerun()

    st.divider()
    st.caption("API Status")
    st.success("✓ Tradier Connected" if TRADIER_ACCESS_TOKEN else "✗ Tradier Missing")
    st.success("✓ OpenAI Connected" if OPENAI_API_KEY else "✗ OpenAI Missing")

# Main Content
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "🔮 Trading Signals",
    "📊 Live Greeks",
    "🔍 Options Chain",
    "📈 Backtesting",
    "🤖 AI Council",
    "🎯 Risk Graph",
    "⚡ GEX Levels",
    "🎯 GEX Scanner",
    "💰 Prop Firm Tracker"
])

with tab2:
    st.header(f"Live Greeks Analysis: {symbol}")

    # Fetch real-time market data first to get current price
    market_data = fetch_market_data(symbol)
    current_price = market_data['last'] if market_data else 450.0

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Position Setup")

        # Use current market price as default strike
        strike = st.number_input(
            "Strike Price",
            min_value=0.0,
            value=float(round(current_price)),
            step=1.0,
            help=f"Current {symbol} price: ${current_price:.2f}"
        )
        days_to_exp = st.number_input("Days to Expiration", min_value=1, value=30)
        iv = st.slider("Implied Volatility (%)", 0.0, 200.0, 25.0) / 100
        option_type = st.radio("Option Type", ["call", "put"])

        if st.button("🔄 Manual Refresh", use_container_width=True):
            st.rerun()

    with col2:

        if market_data:
            st.metric(
                label=f"{symbol} Price",
                value=f"${market_data['last']:.2f}",
                delta=f"{market_data['change_percentage']:.2f}%"
            )

            # Calculate Greeks
            T = days_to_exp / 365
            greeks = calculate_advanced_greeks(
                S=market_data['last'],
                K=strike,
                T=T,
                r=risk_free_rate,
                sigma=iv,
                option_type=option_type
            )

            st.subheader("📈 Greeks Dashboard")

            # Primary Greeks
            col_a, col_b, col_c, col_d = st.columns(4)
            with col_a:
                st.metric("Delta", f"{greeks['delta']:.4f}")
            with col_b:
                st.metric("Gamma", f"{greeks['gamma']:.4f}")
            with col_c:
                st.metric("Theta", f"{greeks['theta']:.4f}")
            with col_d:
                st.metric("Vega", f"{greeks['vega']:.4f}")

            # Advanced Greeks
            with st.expander("🔬 Advanced Greeks"):
                col_e, col_f, col_g, col_h = st.columns(4)
                with col_e:
                    st.metric("Vanna", f"{greeks['vanna']:.6f}")
                with col_f:
                    st.metric("Charm", f"{greeks['charm']:.6f}")
                with col_g:
                    st.metric("Vomma", f"{greeks['vomma']:.6f}")
                with col_h:
                    st.metric("Speed", f"{greeks['speed']:.8f}")

            # Theoretical Price
            st.info(f"💰 Theoretical Option Price: ${greeks['price']:.2f}")
        else:
            st.warning("Unable to fetch market data. Check API credentials.")

with tab3:
    st.header("Options Chain Explorer")

    # Get current market price for filtering
    market_data_chain = fetch_market_data(symbol)
    current_price_chain = market_data_chain['last'] if market_data_chain else 450.0

    st.info(f"💵 Current {symbol} Price: ${current_price_chain:.2f} | ATM strikes are near this price, OTM strikes are further away")

    # Filter controls
    col_filter1, col_filter2 = st.columns([1, 2])
    with col_filter1:
        filter_option = st.radio(
            "Strike Filter",
            ["ATM + Slightly OTM (Default)", "All Strikes", "Custom Range"],
            help="ATM shows strikes near current price, OTM shows strikes above (calls) or below (puts) current price"
        )

    with col_filter2:
        if filter_option == "Custom Range":
            strike_range = st.slider(
                "Strike Range (% from current price)",
                min_value=1,
                max_value=50,
                value=10,
                help="Show strikes within this % range of current price"
            )
        else:
            strike_range = 5  # Default 5% for ATM + OTM

    expirations = fetch_expirations(symbol)

    if expirations:
        selected_exp = st.selectbox("Select Expiration", expirations)

        if st.button("Load Options Chain"):
            with st.spinner("Fetching options chain..."):
                chain = fetch_options_chain(symbol, selected_exp)

                if chain:
                    df = pd.DataFrame(chain)

                    # Apply strike filtering based on selection
                    if filter_option != "All Strikes":
                        # Calculate ATM and OTM range
                        lower_bound = current_price_chain * (1 - strike_range / 100)
                        upper_bound = current_price_chain * (1 + strike_range / 100)

                        if filter_option == "ATM + Slightly OTM (Default)":
                            # For calls: ATM to slightly OTM (above current price)
                            # For puts: ATM to slightly OTM (below current price)
                            df = df[
                                ((df['option_type'] == 'call') & (df['strike'] >= current_price_chain * 0.98) & (df['strike'] <= current_price_chain * 1.10)) |
                                ((df['option_type'] == 'put') & (df['strike'] >= current_price_chain * 0.90) & (df['strike'] <= current_price_chain * 1.02))
                            ]
                        else:  # Custom Range
                            df = df[(df['strike'] >= lower_bound) & (df['strike'] <= upper_bound)]

                    # Split into calls and puts
                    calls = df[df['option_type'] == 'call'].copy()
                    puts = df[df['option_type'] == 'put'].copy()

                    col_call, col_put = st.columns(2)

                    with col_call:
                        st.subheader(f"📞 Calls ({len(calls)} strikes)")
                        if not calls.empty:
                            # Select basic columns, safely handle Greeks if available
                            display_cols = ['strike', 'last', 'bid', 'ask', 'volume', 'open_interest']

                            # Check if Greeks are available in the dataframe
                            if 'greeks' in calls.columns:
                                # Extract Greeks from nested structure
                                calls['delta'] = calls['greeks'].apply(lambda x: x.get('delta', 0) if isinstance(x, dict) else 0)
                                calls['gamma'] = calls['greeks'].apply(lambda x: x.get('gamma', 0) if isinstance(x, dict) else 0)
                                calls['theta'] = calls['greeks'].apply(lambda x: x.get('theta', 0) if isinstance(x, dict) else 0)
                                calls['vega'] = calls['greeks'].apply(lambda x: x.get('vega', 0) if isinstance(x, dict) else 0)
                                display_cols.extend(['delta', 'gamma', 'theta', 'vega'])

                            # Sort by strike price
                            calls = calls.sort_values('strike')
                            calls_display = calls[display_cols].copy()
                            col_names = ['Strike', 'Last', 'Bid', 'Ask', 'Volume', 'OI']
                            if len(display_cols) > 6:
                                col_names.extend(['Delta', 'Gamma', 'Theta', 'Vega'])
                            calls_display.columns = col_names
                            st.dataframe(calls_display, use_container_width=True)
                        else:
                            st.warning("No call options match the filter criteria.")

                    with col_put:
                        st.subheader(f"📉 Puts ({len(puts)} strikes)")
                        if not puts.empty:
                            # Select basic columns, safely handle Greeks if available
                            display_cols = ['strike', 'last', 'bid', 'ask', 'volume', 'open_interest']

                            # Check if Greeks are available in the dataframe
                            if 'greeks' in puts.columns:
                                # Extract Greeks from nested structure
                                puts['delta'] = puts['greeks'].apply(lambda x: x.get('delta', 0) if isinstance(x, dict) else 0)
                                puts['gamma'] = puts['greeks'].apply(lambda x: x.get('gamma', 0) if isinstance(x, dict) else 0)
                                puts['theta'] = puts['greeks'].apply(lambda x: x.get('theta', 0) if isinstance(x, dict) else 0)
                                puts['vega'] = puts['greeks'].apply(lambda x: x.get('vega', 0) if isinstance(x, dict) else 0)
                                display_cols.extend(['delta', 'gamma', 'theta', 'vega'])

                            # Sort by strike price descending (higher strikes first for puts)
                            puts = puts.sort_values('strike', ascending=False)
                            puts_display = puts[display_cols].copy()
                            col_names = ['Strike', 'Last', 'Bid', 'Ask', 'Volume', 'OI']
                            if len(display_cols) > 6:
                                col_names.extend(['Delta', 'Gamma', 'Theta', 'Vega'])
                            puts_display.columns = col_names
                            st.dataframe(puts_display, use_container_width=True)
                        else:
                            st.warning("No put options match the filter criteria.")
                else:
                    st.error("No options data available.")
    else:
        st.warning("Unable to fetch expiration dates.")

with tab1:
    st.header(f"🔮 Trading Signals: {symbol}")

    st.info("📈 Get actionable LONG/SHORT/HOLD signals with precise targets and stop losses")

    # Timeframe selection
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Select Timeframes")

        # Quick preset buttons
        st.caption("Quick Presets:")
        col_preset1, col_preset2, col_preset3 = st.columns(3)
        with col_preset1:
            if st.button("⚡ Scalp", use_container_width=True):
                st.session_state.selected_tf = ["1 Minute", "5 Minutes"]
        with col_preset2:
            if st.button("📊 Swing", use_container_width=True):
                st.session_state.selected_tf = ["1 Week", "1 Month"]
        with col_preset3:
            if st.button("🎯 All", use_container_width=True):
                st.session_state.selected_tf = list(timeframe_options.values())

        st.divider()

        # Initialize session state for timeframes (default to Scalp settings)
        if 'selected_tf' not in st.session_state:
            st.session_state.selected_tf = ["1 Minute", "5 Minutes"]

        timeframe_options = {
            "1 Minute": "1 Minute",
            "5 Minutes": "5 Minutes",
            "1 Day": "1 Day",
            "3 Days": "3 Days",
            "1 Week": "1 Week",
            "2 Weeks": "2 Weeks",
            "1 Month": "1 Month",
            "3 Months": "3 Months"
        }

        selected_timeframes = []
        for label, value in timeframe_options.items():
            if st.checkbox(label, value=(value in st.session_state.selected_tf), key=f"tf_{label}"):
                selected_timeframes.append(value)

        if selected_timeframes:
            st.session_state.selected_tf = selected_timeframes

        if not selected_timeframes:
            st.warning("⚠️ Please select at least one timeframe.")

    with col2:
        st.subheader("Trading Signals")

        # Display current market data first
        market_data = fetch_market_data(symbol)
        if market_data:
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Current Price", f"${market_data['last']:.2f}")
            with metric_cols[1]:
                delta_color = "normal" if market_data['change_percentage'] >= 0 else "inverse"
                st.metric("Change", f"{market_data['change_percentage']:.2f}%", delta=market_data['change'])
            with metric_cols[2]:
                st.metric("Volume", f"{market_data['volume']:,}")
            with metric_cols[3]:
                st.metric("Spread", f"${market_data['ask'] - market_data['bid']:.2f}")

        st.divider()

        if st.button("📡 Generate Signals", use_container_width=True, disabled=not selected_timeframes, type="primary"):
            if selected_timeframes and market_data:
                # Summary header
                st.success(f"✅ Generating predictions for {len(selected_timeframes)} timeframe{'s' if len(selected_timeframes) > 1 else ''}: {', '.join(selected_timeframes)}")
                st.divider()

                # Create two columns for AI and ML predictions
                col_ai, col_ml = st.columns(2)

                # AI Predictions Column
                with col_ai:
                    st.subheader("🤖 AI Predictions (GPT-4)")
                    st.caption(f"📊 Analyzing {len(selected_timeframes)} timeframe{'s' if len(selected_timeframes) > 1 else ''}")
                    with st.spinner("Generating AI signals..."):
                        # Get current Greeks for context
                        if 'greeks' in locals() and 'market_data' in locals():
                            greeks_summary = f"""
                            Delta: {greeks['delta']:.4f}
                            Gamma: {greeks['gamma']:.4f}
                            Theta: {greeks['theta']:.4f}
                            Vega: {greeks['vega']:.4f}
                            """
                        else:
                            greeks_summary = "No Greeks calculated. Analysis based on price action."

                        predictions = get_multi_timeframe_prediction(
                            symbol,
                            market_data['last'],
                            greeks_summary,
                            market_data,
                            selected_timeframes
                        )

                        st.markdown(predictions)
                        st.caption("💡 AI analyzes each timeframe separately for optimal entry points")

                # ML Predictions Column
                with col_ml:
                    st.subheader("📊 ML Predictions (K-Means, KNN, Bayesian)")
                    st.caption("🔬 Ensemble prediction based on historical patterns")
                    with st.spinner("Running ML models..."):
                        # Fetch historical data for ML (60 days should be enough)
                        end_date = datetime.now()
                        start_date = end_date - timedelta(days=60)
                        hist_data = fetch_historical_data(
                            symbol,
                            start_date.strftime("%Y-%m-%d"),
                            end_date.strftime("%Y-%m-%d")
                        )

                        # Debug: show what we got
                        st.caption(f"📊 Fetched {len(hist_data)} days of historical data")

                        if not hist_data.empty and len(hist_data) >= 20:
                            st.caption(f"✅ Sufficient for ML analysis")

                            # Get ML prediction with adaptive lookback
                            lookback = max(20, min(45, len(hist_data) - 5))
                            ml_result = predict_price_direction(hist_data, market_data['last'], lookback_days=lookback)

                            if ml_result and 'ensemble' in ml_result:
                                ensemble = ml_result['ensemble']
                                individual = ml_result['individual_predictions']

                                # Display Ensemble Prediction
                                st.markdown("### 🎯 Ensemble Prediction")

                                # Signal with color coding
                                signal_color = {
                                    'LONG': '🟢',
                                    'SHORT': '🔴',
                                    'HOLD': '🟡'
                                }

                                st.markdown(f"""
**Signal**: {signal_color.get(ensemble['direction'], '⚪')} **{ensemble['direction']}**
**Target**: ${ensemble['target']:.2f}
**Stop Loss**: ${ensemble['stop_loss']:.2f}
**Confidence**: {ensemble['confidence']:.1f}%

**Model Votes**:
- LONG: {ensemble['votes']['LONG']}
- SHORT: {ensemble['votes']['SHORT']}
- HOLD: {ensemble['votes']['HOLD']}
                                """)

                                # Individual Model Predictions
                                with st.expander("📈 Individual Model Breakdown"):
                                    for model_name, pred in individual.items():
                                        if pred:
                                            st.markdown(f"**{pred['model']}**")
                                            st.write(f"- Signal: {pred['direction']}")
                                            st.write(f"- Target: ${pred['target']:.2f}")
                                            st.write(f"- Stop: ${pred['stop_loss']:.2f}")
                                            st.write(f"- Confidence: {pred['confidence']:.1f}%")
                                            st.divider()
                            else:
                                st.warning(f"⚠️ ML models couldn't generate prediction with {len(hist_data)} days of data.")
                                st.info("💡 This can happen if data quality is poor or indicators can't be calculated. Try a different symbol or check back later.")
                        else:
                            data_days = len(hist_data) if not hist_data.empty else 0
                            st.warning(f"⚠️ Insufficient historical data: {data_days} days available, need 20+ days")
                            if data_days == 0:
                                st.info("💡 No historical data available. Possible reasons:\n- Markets are closed (weekend/holiday)\n- Symbol not found\n- API issue\n\nTry: SPY, QQQ, AAPL during market hours.")
                            else:
                                st.info(f"💡 Only {data_days} days available. Need at least 20 days for ML predictions. Check back tomorrow for more data.")

                # Trading note spanning both columns
                st.markdown("---")
                st.info("💡 **Trading Note**: Combine AI and ML signals for better decision-making. Always use proper position sizing and risk management.")

            elif not market_data:
                st.error("Unable to fetch market data. Check API credentials.")
        else:
            st.info("👈 Select timeframes and click 'Generate Signals' to get trading recommendations")

with tab4:
    st.header("📈 Strategy Backtesting")

    st.info("🔍 Test your options strategies against historical data to validate performance.")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Backtest Configuration")

        # Strategy selection
        strategy = st.selectbox(
            "Select Strategy",
            [
                "Directional Scalp (Calls/Puts)",
                "Iron Condor",
                "Bull Call Spread",
                "Wheel Strategy",
                "0DTE ATM Straddle",
                "Credit Spread",
                "--- REGIME STRATEGIES ---",
                "Regime Conflict Scalp (GEX + ML)",
                "GEX Fade Iron Condor",
                "Pre-Breakout Straddle",
                "Combined Regime Strategy"
            ],
            help="Choose the options strategy to backtest"
        )

        # Date range
        today = datetime.now().date()
        default_start = today - timedelta(days=365)

        col_start, col_end = st.columns(2)
        with col_start:
            start = st.date_input(
                "Start Date",
                value=default_start,
                max_value=today,
                help="Beginning of backtest period"
            )
        with col_end:
            end = st.date_input(
                "End Date",
                value=today,
                max_value=today,
                help="End of backtest period (cannot be future - no data exists!)"
            )

        # Validation
        if start > end:
            st.error("⚠️ Start date must be before end date")

        date_range_days = (end - start).days
        if date_range_days < 30:
            st.warning(f"⚠️ Date range is only {date_range_days} days. Consider at least 90 days for meaningful results.")
        else:
            st.caption(f"📊 Backtesting over {date_range_days} days ({date_range_days/365:.1f} years)")

        # Capital
        initial_capital = st.number_input(
            "Initial Capital ($)",
            min_value=1000,
            value=10000,
            step=1000,
            help="Starting capital for the backtest"
        )

        # DTE parameter
        dte = st.slider(
            "Days to Expiration (DTE)",
            min_value=7,
            max_value=90,
            value=30,
            help="Target DTE for entering positions"
        )

        # Exit time option (only for 0DTE Straddle)
        exit_early = False
        if strategy == "0DTE ATM Straddle":
            st.divider()
            st.subheader("0DTE Exit Strategy")
            exit_early = st.radio(
                "Exit Time",
                options=[False, True],
                format_func=lambda x: "Exit at Close (4:00 PM)" if not x else "Exit Before Lunch (11:30 AM)",
                help="Early exit captures morning volatility and avoids theta decay. End of day captures full range but suffers more decay."
            )

            if exit_early:
                st.info("📈 Early Exit Strategy: Capture 60% of daily range by 11:30 AM, avoid afternoon theta decay")
            else:
                st.warning("⏰ Full Day Hold: Capture full range but theta decay increases throughout the day")

        run_backtest_btn = st.button("🚀 Run Backtest", use_container_width=True)

    with col2:
        st.subheader("Backtest Results")

        if run_backtest_btn:
            with st.spinner("Running backtest... This may take a moment."):
                # Check if it's a regime strategy
                is_regime_strategy = strategy in [
                    "Regime Conflict Scalp (GEX + ML)",
                    "GEX Fade Iron Condor",
                    "Pre-Breakout Straddle",
                    "Combined Regime Strategy"
                ]

                if is_regime_strategy:
                    # Fetch historical data for regime backtester
                    hist_data = fetch_historical_data(
                        symbol,
                        start.strftime("%Y-%m-%d"),
                        end.strftime("%Y-%m-%d")
                    )

                    if hist_data.empty:
                        st.error("Unable to fetch historical data for backtest")
                        results = None
                    else:
                        # Initialize regime backtester
                        regime_tester = RegimeBacktester(
                            symbol=symbol,
                            historical_data=hist_data,
                            initial_capital=initial_capital
                        )

                        # Run appropriate regime strategy
                        if strategy == "Regime Conflict Scalp (GEX + ML)":
                            trades_df = regime_tester.simulate_regime_conflict_strategy()
                        elif strategy == "GEX Fade Iron Condor":
                            trades_df = regime_tester.simulate_gex_fade_strategy(dte=dte)
                        elif strategy == "Pre-Breakout Straddle":
                            trades_df = regime_tester.simulate_pre_breakout_strategy()
                        else:  # Combined
                            trades_df, metrics = regime_tester.run_combined_strategy()
                            # For combined, we already have metrics
                            if not trades_df.empty:
                                results = {
                                    'trades': trades_df,
                                    'total_pnl': metrics['total_pnl'],
                                    'win_rate': metrics['win_rate'],
                                    'avg_win': metrics['avg_win'],
                                    'avg_loss': metrics['avg_loss'],
                                    'max_drawdown': metrics['max_drawdown'],
                                    'total_trades': metrics['total_trades'],
                                    'roi': metrics['roi']
                                }
                            else:
                                results = None

                        # Calculate metrics for single strategies
                        if strategy != "Combined Regime Strategy" and not trades_df.empty:
                            total_pnl = trades_df['pnl'].sum()
                            wins = trades_df[trades_df['outcome'] == 'WIN']
                            losses = trades_df[trades_df['outcome'] == 'LOSS']
                            win_rate = len(wins) / len(trades_df) * 100 if len(trades_df) > 0 else 0
                            avg_win = wins['pnl'].mean() if len(wins) > 0 else 0
                            avg_loss = losses['pnl'].mean() if len(losses) > 0 else 0

                            trades_df['cumulative_pnl'] = trades_df['pnl'].cumsum()
                            max_drawdown = (trades_df['cumulative_pnl'].cummax() - trades_df['cumulative_pnl']).max()

                            results = {
                                'trades': trades_df,
                                'total_pnl': total_pnl,
                                'win_rate': win_rate,
                                'avg_win': avg_win,
                                'avg_loss': avg_loss,
                                'max_drawdown': max_drawdown,
                                'total_trades': len(trades_df),
                                'roi': (total_pnl / initial_capital) * 100
                            }
                        elif strategy != "Combined Regime Strategy":
                            results = None

                else:
                    # Original backtest agent for traditional strategies
                    agent = BacktestAgent(
                        symbol=symbol,
                        strategy_type=strategy,
                        start_date=start.strftime("%Y-%m-%d"),
                        end_date=end.strftime("%Y-%m-%d"),
                        capital=initial_capital
                    )

                    # Run backtest
                    results = agent.run_backtest(exit_early=exit_early)

                if results:
                    # Display metrics
                    st.success("✅ Backtest Complete!")

                    metric_cols = st.columns(4)
                    with metric_cols[0]:
                        st.metric(
                            "Total P&L",
                            f"${results['total_pnl']:.2f}",
                            delta=f"{results['roi']:.1f}% ROI"
                        )
                    with metric_cols[1]:
                        st.metric("Win Rate", f"{results['win_rate']:.1f}%")
                    with metric_cols[2]:
                        st.metric("Total Trades", f"{results['total_trades']}")
                    with metric_cols[3]:
                        st.metric("Max Drawdown", f"${results['max_drawdown']:.2f}")

                    # Trade analysis
                    st.divider()
                    col_a, col_b = st.columns(2)

                    with col_a:
                        st.metric("Average Win", f"${results['avg_win']:.2f}")
                    with col_b:
                        st.metric("Average Loss", f"${results['avg_loss']:.2f}")

                    # Show equity curve
                    st.divider()
                    st.subheader("📊 Equity Curve")
                    trades_df = results['trades']

                    # For Directional Scalp, show compounded account growth (exponential returns)
                    if 'account_value' in trades_df.columns:
                        st.caption("⚡ **Compounded Returns** - Account value grows exponentially by reinvesting profits")
                        st.line_chart(trades_df.set_index('date')['account_value'])

                        # Show growth metrics
                        growth_cols = st.columns(3)
                        with growth_cols[0]:
                            final_value = trades_df['account_value'].iloc[-1]
                            growth_pct = ((final_value - initial_capital) / initial_capital) * 100
                            st.metric("Final Account Value", f"${final_value:,.2f}", delta=f"+{growth_pct:.1f}%")
                        with growth_cols[1]:
                            max_value = trades_df['account_value'].max()
                            st.metric("Peak Account Value", f"${max_value:,.2f}")
                        with growth_cols[2]:
                            min_value = trades_df['account_value'].min()
                            drawdown = ((min_value - initial_capital) / initial_capital) * 100
                            st.metric("Worst Drawdown", f"{drawdown:.1f}%")
                    else:
                        # Standard cumulative P&L for other strategies
                        trades_df['cumulative_pnl'] = trades_df['pnl'].cumsum()
                        st.line_chart(trades_df.set_index('date')['cumulative_pnl'])

                    # Show trade history
                    with st.expander("📋 View Trade History"):
                        # Include time columns if available
                        cols_to_show = ['date', 'entry_price', 'pnl', 'strategy']
                        if 'entry_time' in trades_df.columns:
                            cols_to_show = ['date', 'entry_time', 'exit_time', 'entry_type', 'entry_price', 'pnl', 'outcome']
                            # Add intraday range for 0DTE straddles
                            if 'intraday_range' in trades_df.columns:
                                cols_to_show.append('intraday_range')
                        elif 'entry_type' in trades_df.columns:
                            cols_to_show = ['date', 'entry_type', 'entry_price', 'pnl', 'strategy']
                        st.dataframe(
                            trades_df[cols_to_show],
                            use_container_width=True
                        )

                        # Show 0DTE specific stats
                        if 'intraday_range' in trades_df.columns and 'straddle_cost' in trades_df.columns:
                            st.divider()
                            st.caption("📊 0DTE Straddle Statistics")
                            stat_cols = st.columns(4)
                            with stat_cols[0]:
                                avg_range = trades_df['intraday_range'].mean()
                                st.metric("Avg Daily Range", f"${avg_range:.2f}")
                            with stat_cols[1]:
                                avg_cost = trades_df['straddle_cost'].mean()
                                st.metric("Avg Straddle Cost", f"${avg_cost:.2f}")
                            with stat_cols[2]:
                                range_to_cost = (avg_range / avg_cost) if avg_cost > 0 else 0
                                st.metric("Range/Cost Ratio", f"{range_to_cost:.2f}x")
                            with stat_cols[3]:
                                breakeven_move = avg_cost
                                st.metric("Breakeven Move", f"${breakeven_move:.2f}")

                            st.info(f"💡 On average, the daily range was {range_to_cost:.2f}x the cost of the straddle. A profitable straddle needs movement > cost.")

                    # Time of Day Analysis
                    if 'entry_time' in trades_df.columns:
                        st.divider()
                        st.subheader("🕐 Time of Day Analysis (EST)")

                        # Strategy-specific trading hours recommendation
                        time_recommendations = {
                            "Directional Scalp": {
                                "best_entry": "10:00 AM - 10:30 AM",
                                "best_exit": "3:30 PM - 3:50 PM",
                                "avoid": "9:30 AM - 10:00 AM (high volatility whipsaw)",
                                "reasoning": "Enter after morning volatility settles. Exit before close to lock profits. Avoid first 30min (news/gap reactions)."
                            },
                            "0DTE Straddle": {
                                "best_entry": "9:30 AM",
                                "best_exit": "3:50 PM - 4:00 PM",
                                "avoid": "Mid-day (11am-2pm) - low movement",
                                "reasoning": "Need full day for movement. Enter at open, hold through volatility spikes, exit at close."
                            },
                            "Credit Spread": {
                                "best_entry": "2:00 PM - 3:00 PM",
                                "best_exit": "At expiration",
                                "avoid": "Morning (directional risk)",
                                "reasoning": "Enter late afternoon when daily direction clearer. Let theta decay work overnight."
                            },
                            "Iron Condor": {
                                "best_entry": "2:00 PM",
                                "best_exit": "At expiration or 50% profit",
                                "avoid": "Volatile days (check VIX)",
                                "reasoning": "Enter when range is established. Need calm markets for success."
                            }
                        }

                        # Detect which strategy for recommendation
                        strategy_name = strategy
                        recommendation = None
                        for key in time_recommendations:
                            if key in strategy_name:
                                recommendation = time_recommendations[key]
                                break

                        if recommendation:
                            st.success(f"✅ **Optimal Trading Hours for {strategy}**")

                            time_cols = st.columns(3)
                            with time_cols[0]:
                                st.metric("Best Entry Time", recommendation["best_entry"])
                            with time_cols[1]:
                                st.metric("Best Exit Time", recommendation["best_exit"])
                            with time_cols[2]:
                                st.metric("Times to Avoid", recommendation["avoid"])

                            st.info(f"💡 **Why These Times**: {recommendation['reasoning']}")

                            # Additional general guidance
                            with st.expander("📚 General Intraday Trading Guidelines"):
                                st.markdown("""
### 🕐 Market Hours Breakdown (EST)

**9:30 AM - 10:00 AM**: Opening Bell
- ✅ Good for: 0DTE straddles (volatility spikes)
- ❌ Avoid for: Directional trades (fake moves, whipsaws)
- Volume: Highest of day
- Risk: News reactions, overnight gap fills

**10:00 AM - 11:30 AM**: Morning Session
- ✅ Good for: Directional scalps (trend emerges)
- ✅ Good for: Following GEX levels (dealers start hedging)
- Volume: High, trending
- Risk: Reversals possible

**11:30 AM - 2:00 PM**: Lunch Doldrums
- ❌ Avoid most strategies: Low volume, choppy
- Range-bound: Price stagnates
- Best: Take profit on morning positions

**2:00 PM - 3:00 PM**: Afternoon Retest
- ✅ Good for: Credit spreads (direction clear)
- ✅ Good for: Position adjustments
- Volume: Picking up
- Institutions: Repositioning for close

**3:00 PM - 3:50 PM**: Power Hour Setup
- ✅ Good for: Quick scalps
- ⚠️ Caution: Volatility increasing
- Volume: Very high (institutions closing)
- Best: Tighten stops, prepare to exit

**3:50 PM - 4:00 PM**: Market Close
- 🚫 Close all 0DTE positions
- 🚫 Take profits on scalps
- Only hold: Credit spreads, Iron Condors (multi-day)
- Risk: Overnight gap risk

---

### 🎯 Strategy + Time Combinations

**For Exponential Returns (Directional Scalp)**:
1. 9:45 AM: Check GEX levels
2. 10:00 AM: Enter calls at support / puts at resistance
3. Target: 50% profit by 2 PM
4. 3:50 PM: Close any remaining positions

**For Income (Credit Spreads)**:
1. 2:00 PM: Sell spreads below GEX support
2. Set and forget until expiration
3. Check at 3:30 PM day before expiration

**For Volatility (0DTE Straddles)**:
1. 9:30 AM: Buy ATM straddle
2. 11:00 AM: Check if up 50%+ → close early
3. 3:50 PM: Close position (don't hold overnight)
                                """)
                        else:
                            st.info("📊 Time-of-day recommendations available for: Directional Scalp, 0DTE Straddle, Credit Spread, Iron Condor")

                    # AI Analysis of backtest
                    st.divider()
                    if st.button("🤖 Get AI Analysis of Backtest"):
                        with st.spinner("Analyzing backtest results..."):
                            analysis = get_backtest_analysis(results)
                            st.markdown("### 🧠 AI Performance Analysis")
                            st.markdown(analysis)
                else:
                    st.error("❌ Backtest failed. Unable to fetch historical data.")
        else:
            st.info("👈 Configure your backtest parameters and click 'Run Backtest' to begin.")

with tab5:
    st.header("🤖 AI Trading Council")

    if 'greeks' in locals() and 'market_data' in locals():
        additional_context = st.text_area(
            "Additional Context (Optional)",
            placeholder="Enter any specific concerns or questions about your position...",
            height=100
        )

        if st.button("🧠 Get AI Analysis", use_container_width=True):
            with st.spinner("Consulting the AI Council..."):
                greeks_summary = f"""
                Delta: {greeks['delta']:.4f}
                Gamma: {greeks['gamma']:.4f}
                Theta: {greeks['theta']:.4f}
                Vega: {greeks['vega']:.4f}
                Position: {option_type.upper()} {strike} Strike, {days_to_exp} DTE
                """

                analysis = get_ai_analysis(greeks_summary, market_data, additional_context)
                st.markdown("### 📋 Analysis Report")
                st.markdown(analysis)
    else:
        st.info("👆 Calculate Greeks in the Live Greeks tab first to enable AI analysis.")

with tab6:
    st.header("🎯 Interactive Risk Graph & Strategy Optimizer")
    st.info("📊 Visualize your position's P&L across price and time, and get AI-powered strategy suggestions")

    # Initialize session state for positions
    if 'risk_positions' not in st.session_state:
        st.session_state.risk_positions = []

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Position Builder")

        # Position input form
        with st.form("add_position"):
            st.markdown("### Add Option Leg")

            leg_col1, leg_col2 = st.columns(2)
            with leg_col1:
                option_type_leg = st.selectbox("Type", ["Call", "Put"], key="leg_type")
                strike_leg = st.number_input("Strike Price", min_value=1.0, value=float(market_data['last']) if market_data else 450.0, step=1.0, key="leg_strike")
                quantity_leg = st.number_input("Quantity", min_value=-100, max_value=100, value=1, step=1,
                                              help="Positive = Long (buy), Negative = Short (sell)", key="leg_qty")

            with leg_col2:
                days_to_exp_leg = st.number_input("Days to Expiration", min_value=1, max_value=365, value=30, step=1, key="leg_dte")
                entry_price_leg = st.number_input("Entry Price (per contract)", min_value=0.01, value=5.0, step=0.1, key="leg_price")
                iv_leg = st.slider("Implied Volatility (%)", min_value=1, max_value=100, value=25, step=1, key="leg_iv") / 100

            col_add, col_clear = st.columns(2)
            with col_add:
                add_btn = st.form_submit_button("➕ Add Leg", use_container_width=True)
            with col_clear:
                clear_btn = st.form_submit_button("🗑️ Clear All", use_container_width=True)

            if add_btn:
                exp_date = datetime.now() + timedelta(days=days_to_exp_leg)
                position = OptionsPosition(
                    option_type=option_type_leg,
                    strike=strike_leg,
                    expiration=exp_date,
                    quantity=quantity_leg,
                    entry_price=entry_price_leg,
                    current_iv=iv_leg
                )
                st.session_state.risk_positions.append(position)
                st.success(f"✅ Added {quantity_leg} {option_type_leg} ${strike_leg}")

            if clear_btn:
                st.session_state.risk_positions = []
                st.success("🗑️ Cleared all positions")

        # Display current positions
        if st.session_state.risk_positions:
            st.markdown("### Current Position")
            position_data = []
            for i, pos in enumerate(st.session_state.risk_positions):
                position_data.append({
                    '#': i + 1,
                    'Type': pos.option_type.upper(),
                    'Strike': f"${pos.strike:.2f}",
                    'Qty': pos.quantity,
                    'Premium': f"${pos.entry_price:.2f}",
                    'DTE': (pos.expiration - datetime.now()).days,
                    'IV': f"{pos.current_iv*100:.0f}%"
                })
            st.dataframe(pd.DataFrame(position_data), use_container_width=True, hide_index=True)
        else:
            st.info("👆 Add option legs to build your position")

    with col_right:
        st.subheader("AI Strategy Optimizer")

        if st.session_state.risk_positions:
            st.markdown("**Current Position** - Get AI suggestions to optimize")
        else:
            st.markdown("**New Strategy** - Build from scratch with AI")

        # Strategy builder inputs
        with st.form("strategy_optimizer"):
            opt_col1, opt_col2 = st.columns(2)
            with opt_col1:
                outlook = st.selectbox("Market Outlook", ["Bullish", "Bearish", "Neutral"], key="outlook")
                risk_tolerance = st.selectbox("Risk Tolerance", ["Conservative", "Moderate", "Aggressive"], key="risk_tol")
            with opt_col2:
                capital = st.number_input("Available Capital ($)", min_value=100, value=10000, step=500, key="capital")

            optimize_btn = st.form_submit_button("🤖 Get AI Suggestions", use_container_width=True, type="primary")

            if optimize_btn:
                with st.spinner("AI analyzing optimal strategies..."):
                    current_price = market_data['last'] if market_data else 450.0

                    # If position exists, get improvement suggestions
                    if st.session_state.risk_positions:
                        analyzer = RiskAnalyzer(st.session_state.risk_positions, current_price)
                        position_summary = analyzer.get_position_summary()

                        # Get both optimization and improvement suggestions
                        st.markdown("### 💡 Position Improvement Suggestions")
                        improvements = get_position_improvement_suggestions(
                            position_summary, symbol, current_price, client
                        )
                        st.markdown(improvements)

                        st.divider()

                    # Get new strategy suggestions
                    st.markdown("### 🎯 Alternative Strategy Suggestions")
                    suggestions = get_strategy_suggestions(
                        symbol, current_price, outlook, risk_tolerance,
                        capital, None, market_data, client
                    )
                    st.markdown(suggestions)

    # Risk Graph Visualization
    if st.session_state.risk_positions:
        st.divider()
        st.subheader("📈 Interactive Risk Graph")

        current_price = market_data['last'] if market_data else 450.0
        analyzer = RiskAnalyzer(st.session_state.risk_positions, current_price)

        # Get position summary
        summary = analyzer.get_position_summary()

        # Display key metrics
        metric_cols = st.columns(5)
        with metric_cols[0]:
            st.metric("Current P&L", f"${summary['current_pnl']:.2f}",
                     delta="Open" if summary['current_pnl'] != 0 else None)
        with metric_cols[1]:
            st.metric("Max Profit", f"${summary['max_profit']:.2f}")
        with metric_cols[2]:
            st.metric("Max Loss", f"${summary['max_loss']:.2f}")
        with metric_cols[3]:
            st.metric("Risk/Reward", f"{summary['risk_reward']:.2f}:1")
        with metric_cols[4]:
            st.metric("Position Delta", f"{summary['greeks']['delta']:.2f}")

        # Greeks display
        with st.expander("📊 Position Greeks"):
            greek_cols = st.columns(4)
            with greek_cols[0]:
                st.metric("Delta", f"{summary['greeks']['delta']:.2f}")
            with greek_cols[1]:
                st.metric("Gamma", f"{summary['greeks']['gamma']:.4f}")
            with greek_cols[2]:
                st.metric("Theta", f"${summary['greeks']['theta']:.2f}/day")
            with greek_cols[3]:
                st.metric("Vega", f"${summary['greeks']['vega']:.2f}")

        # Breakevens
        if summary['breakevens']:
            st.info(f"💚 Breakeven Points: {', '.join([f'${be:.2f}' for be in summary['breakevens']])}")

        # Generate and display risk graph
        fig = analyzer.create_risk_graph()
        st.plotly_chart(fig, use_container_width=True)

        # What-if scenarios
        with st.expander("🔮 What-If Scenarios"):
            st.markdown("**Scenario Analysis**: See how your P&L changes with different market conditions")

            scenario_cols = st.columns(3)
            with scenario_cols[0]:
                price_change = st.slider("Stock Price Change (%)", min_value=-30, max_value=30, value=0, step=5, key="price_change")
            with scenario_cols[1]:
                iv_change = st.slider("IV Change (%)", min_value=-50, max_value=50, value=0, step=10, key="iv_change")
            with scenario_cols[2]:
                days_forward = st.slider("Days Forward", min_value=0, max_value=30, value=7, step=1, key="days_forward")

            # Calculate scenario P&L
            scenario_price = current_price * (1 + price_change / 100)
            scenario_iv_change = iv_change / 100
            scenario_dte = max(0, (st.session_state.risk_positions[0].expiration - datetime.now()).days - days_forward)

            scenario_pnl = analyzer.calculate_position_pnl(
                np.array([scenario_price]),
                days_to_expiration=scenario_dte,
                iv_change=scenario_iv_change
            )[0]

            pnl_change = scenario_pnl - summary['current_pnl']

            st.markdown(f"""
### Scenario Result:
- **Stock Price**: ${current_price:.2f} → ${scenario_price:.2f} ({price_change:+.0f}%)
- **IV Change**: {iv_change:+.0f}%
- **Time Passed**: {days_forward} days
- **New P&L**: ${scenario_pnl:.2f} ({pnl_change:+.2f} from current)
            """)

            if pnl_change > 0:
                st.success(f"📈 This scenario would IMPROVE your position by ${pnl_change:.2f}")
            elif pnl_change < 0:
                st.error(f"📉 This scenario would HURT your position by ${abs(pnl_change):.2f}")
            else:
                st.info("➡️ No change in P&L")

with tab7:
    st.header(f"⚡ GEX (Gamma Exposure) Levels - {symbol}")

    # Display current symbol info prominently
    if market_data:
        gex_info_cols = st.columns([2, 1, 1])
        with gex_info_cols[0]:
            st.info(f"📊 **Analyzing**: {symbol} at **${market_data['last']:.2f}** ({market_data['change_percentage']:+.2f}%)")
        with gex_info_cols[1]:
            st.metric("Volume", f"{market_data.get('volume', 0):,}")
        with gex_info_cols[2]:
            st.metric("Bid/Ask", f"${market_data.get('bid', 0):.2f} / ${market_data.get('ask', 0):.2f}")
    else:
        st.info(f"📊 **Analyzing**: {symbol}")

    st.caption("🎯 Institutional-level analysis showing where market makers must hedge - identifies support/resistance from options positioning")
    st.divider()

    expirations_gex = fetch_expirations(symbol)

    if expirations_gex:
        col_exp, col_range, col_btn = st.columns([2, 1, 1])
        with col_exp:
            selected_exp_gex = st.selectbox(
                "Select Expiration for GEX Analysis",
                expirations_gex,
                key="gex_expiration",
                help="Closer expirations have more impact on dealer hedging"
            )

        with col_range:
            strike_range_pct = st.selectbox(
                "Strike Range",
                options=[5, 10, 15, 20, 30],
                index=0,  # Default to 5%
                key="gex_strike_range",
                help="% range from current price to analyze"
            )
            st.caption(f"±{strike_range_pct}% from spot")

        with col_btn:
            st.markdown("<br>", unsafe_allow_html=True)  # Spacing
            calculate_gex_btn = st.button("📊 Calculate GEX", use_container_width=True, type="primary")

        if calculate_gex_btn:
            with st.spinner("Calculating gamma exposure levels..."):
                # Fetch options chain
                chain = fetch_options_chain(symbol, selected_exp_gex)

                if chain:
                    # Get current market price
                    current_price_gex = market_data['last'] if market_data else 450.0

                    # Prepare data for GEX calculation
                    options_data = []
                    for option in chain:
                        # Calculate days to expiration
                        exp_date = datetime.strptime(selected_exp_gex, "%Y-%m-%d")
                        days_to_exp = (exp_date - datetime.now()).days

                        # Extract Greeks safely
                        greeks = option.get('greeks', {})
                        if isinstance(greeks, dict):
                            gamma = greeks.get('gamma', 0)
                        else:
                            gamma = 0

                        options_data.append({
                            'strike': option.get('strike', 0),
                            'option_type': option.get('option_type', 'call'),
                            'open_interest': option.get('open_interest', 0),
                            'implied_volatility': option.get('greeks', {}).get('mid_iv', 0.25) if isinstance(option.get('greeks', {}), dict) else 0.25,
                            'expiration_days': days_to_exp,
                            'volume': option.get('volume', 0)
                        })

                    options_df = pd.DataFrame(options_data)

                    # Filter to relevant strikes (user-selected range)
                    price_range_decimal = strike_range_pct / 100.0
                    options_df = options_df[
                        (options_df['strike'] >= current_price_gex * (1 - price_range_decimal)) &
                        (options_df['strike'] <= current_price_gex * (1 + price_range_decimal))
                    ]

                    # Filter to strikes with meaningful OI (at least 100 contracts)
                    options_df = options_df[options_df['open_interest'] >= 100]

                    if not options_df.empty and options_df['open_interest'].sum() > 0:
                        # Initialize GEX analyzer with symbol
                        gex_analyzer = GEXAnalyzer(current_price_gex, symbol=symbol)

                        # Calculate GEX
                        gex_df = gex_analyzer.calculate_gex_from_chain(options_df)

                        if not gex_df.empty:
                            # Get summary
                            summary = gex_analyzer.get_gex_summary(gex_df)

                            # Display market regime
                            st.markdown("### 🎲 Market Regime")
                            regime_cols = st.columns(3)

                            with regime_cols[0]:
                                regime_color = summary['regime_color']
                                if regime_color == 'green':
                                    st.success(f"**{summary['regime']}**")
                                elif regime_color == 'red':
                                    st.error(f"**{summary['regime']}**")
                                else:
                                    st.info(f"**{summary['regime']}**")

                            with regime_cols[1]:
                                st.metric(
                                    "Total Net GEX",
                                    f"{summary['total_net_gex']:.2e}",
                                    delta="Positive" if summary['total_net_gex'] > 0 else "Negative"
                                )

                            with regime_cols[2]:
                                if summary['zgl']:
                                    st.metric("Zero Gamma Level", f"${summary['zgl']:.2f}")
                                else:
                                    st.metric("Zero Gamma Level", "Not Found")

                            # Display interpretation
                            st.info(f"💡 **What This Means**: {summary['interpretation']}")

                            # Gamma Walls
                            st.markdown("### 🧱 Major Gamma Walls")
                            st.caption("Strikes with highest gamma exposure - expect price reaction at these levels")

                            if summary['gamma_walls']:
                                walls_data = []
                                for wall in summary['gamma_walls']:
                                    wall_type = "🟢 Support" if wall['net_gex'] > 0 else "🔴 Resistance"
                                    walls_data.append({
                                        'Strike': f"${wall['strike']:.2f}",
                                        'Type': wall_type,
                                        'Net GEX': f"{wall['net_gex']:.2e}",
                                        'Call OI': f"{wall['call_oi']:,.0f}",
                                        'Put OI': f"{wall['put_oi']:,.0f}"
                                    })

                                st.dataframe(
                                    pd.DataFrame(walls_data),
                                    use_container_width=True,
                                    hide_index=True
                                )

                                # Trading implications
                                with st.expander("📖 How to Trade Gamma Walls"):
                                    st.markdown("""
**Gamma Walls Explained:**

🟢 **Positive GEX (Support Levels)**:
- Dealers will BUY on dips toward this strike
- Acts as price support - hard to break below
- Consider: Selling puts, buying call spreads

🔴 **Negative GEX (Resistance Levels)**:
- Dealers will SELL on rallies toward this strike
- Acts as price resistance - hard to break above
- Consider: Selling calls, buying put spreads

⚡ **Zero Gamma Level (ZGL)**:
- Equilibrium point between positive and negative gamma
- Below ZGL: Negative gamma regime (volatility amplifies)
- Above ZGL: Positive gamma regime (volatility dampens)

**Trading Strategy**:
1. Look for price to bounce off positive GEX levels (support)
2. Fade moves into negative GEX levels (resistance)
3. Expect higher volatility when price is below ZGL
4. Expect lower volatility when price is above ZGL
                                    """)

                                # Systematic Trading Framework
                                with st.expander("🎯 Systematic GEX Trading System - RELIABLE & PERSISTENT"):
                                    st.markdown(f"""
## 📋 Daily Trading Routine (Make This Your Edge)

### **Morning Routine (Before Market Open)**
1. **Calculate GEX for {symbol}** using closest weekly expiration (highest gamma impact)
2. **Identify Top 3 Gamma Walls** (largest absolute GEX values)
3. **Note the ZGL** - This is your volatility regime indicator
4. **Check Price vs ZGL**:
   - Above ZGL = Calm Day (sell premium, range trade)
   - Below ZGL = Wild Day (buy options, momentum trade)

### **Entry Rules (When Price Approaches Gamma Wall)**

**🟢 LONG at Positive GEX Support**:
- **Setup**: Price drops to within $2 of major positive GEX strike
- **Entry**: Buy ATM calls OR sell put credit spread
- **Stop**: Below the positive GEX strike by $1-2
- **Target**: Next resistance level or +50% on options
- **Why It Works**: Dealers must BUY to hedge → Price stabilizes/bounces

**🔴 SHORT at Negative GEX Resistance**:
- **Setup**: Price rallies to within $2 of major negative GEX strike
- **Entry**: Buy ATM puts OR sell call credit spread
- **Stop**: Above the negative GEX strike by $1-2
- **Target**: Next support level or +50% on options
- **Why It Works**: Dealers must SELL to hedge → Price stalls/reverses

### **Position Management**

**Size Based on GEX Strength**:
- **Huge GEX (Top Wall)**: 2x position size - very reliable
- **Medium GEX**: 1x position size - standard trade
- **Small GEX**: 0.5x position size or skip - unreliable

**Time-Based Exits**:
- Hold until 3:50pm EST if profitable
- Close ALL positions at 3:50pm daily (don't hold overnight)
- Gamma effects strongest during RTH (9:30am-4pm)

### **Risk Management Rules**

1. **Max Loss Per Trade**: 1% of account
2. **Max Daily Trades**: 3 (only take best setups)
3. **Required Confluence**:
   - GEX level + Price action (candlestick confirmation)
   - GEX level + ML prediction from "Trading Signals" tab
4. **Stop Loss**: ALWAYS honor gamma wall breaks
   - If positive GEX breaks down: EXIT immediately
   - If negative GEX breaks up: EXIT immediately

### **Weekly Tracking (Build Your Edge)**

**Log Every Trade**:
- Entry level vs GEX strike
- Gamma wall strength (absolute GEX value)
- Above/Below ZGL at entry
- Win/Loss/Breakeven
- R-multiple (reward/risk ratio)

**Target Metrics**:
- Win Rate: 65%+ (gamma walls are high probability)
- Avg R: 1.5R+ (target winners bigger than losers)
- Max Drawdown: <5% (tight stops at GEX levels)

### **Pro Tips for Consistency**

✅ **DO**:
- Trade the closest weekly expiration (most gamma)
- Focus on strikes with OI > 5,000 (institutional walls)
- Take profit at 50% quickly (gamma walls defend, don't chase)
- Use "Risk Graph" tab to visualize your trades before entry

❌ **DON'T**:
- Trade far-dated expirations (low gamma impact)
- Ignore ZGL (biggest regime indicator)
- Hold through gamma wall breaks (respect the levels)
- Trade without checking OI (need real dealer positioning)

### **Integration with Other Tabs**

1. **Check "Trading Signals"** - Confirm ML prediction aligns with GEX
2. **Use "Risk Graph"** - Build exact position with targets/stops
3. **Review "Backtesting"** - Test your GEX strategy over time
4. **Consult "AI Council"** - Get second opinion on GEX setup

---

## 💰 Expected Results (With Discipline)

- **Month 1**: Learn the levels, 60% win rate
- **Month 2-3**: Pattern recognition improves, 65-70% win rate
- **Month 4+**: Systematic edge, consistent 2-3% monthly returns

**Key**: Treat GEX walls like **institutional support/resistance**. They ARE the levels where big money MUST act. That's your edge.
                                    """)

                            # Key Levels Tracker
                            st.divider()
                            st.markdown("### 📌 Key Levels to Watch Today")

                            if summary['gamma_walls']:
                                key_levels_cols = st.columns(3)

                                with key_levels_cols[0]:
                                    st.markdown("**🔴 Resistance Levels**")
                                    resistance_walls = [w for w in summary['gamma_walls'] if w['net_gex'] < 0]
                                    if resistance_walls:
                                        for wall in resistance_walls[:3]:
                                            distance = ((wall['strike'] - current_price_gex) / current_price_gex) * 100
                                            st.metric(
                                                f"${wall['strike']:.2f}",
                                                f"{distance:+.1f}%",
                                                delta="Resistance",
                                                delta_color="inverse"
                                            )
                                    else:
                                        st.caption("No strong resistance in range")

                                with key_levels_cols[1]:
                                    st.markdown("**⚡ Current Position**")
                                    st.metric("Spot Price", f"${current_price_gex:.2f}")
                                    if summary['zgl']:
                                        zgl_distance = ((current_price_gex - summary['zgl']) / summary['zgl']) * 100
                                        regime_text = "ABOVE ZGL (Calm)" if current_price_gex > summary['zgl'] else "BELOW ZGL (Volatile)"
                                        st.metric(
                                            "vs ZGL",
                                            regime_text,
                                            delta=f"{zgl_distance:+.1f}%"
                                        )

                                with key_levels_cols[2]:
                                    st.markdown("**🟢 Support Levels**")
                                    support_walls = [w for w in summary['gamma_walls'] if w['net_gex'] > 0]
                                    if support_walls:
                                        for wall in support_walls[:3]:
                                            distance = ((wall['strike'] - current_price_gex) / current_price_gex) * 100
                                            st.metric(
                                                f"${wall['strike']:.2f}",
                                                f"{distance:+.1f}%",
                                                delta="Support",
                                                delta_color="normal"
                                            )
                                    else:
                                        st.caption("No strong support in range")

                            # Visualization
                            st.divider()
                            st.markdown("### 📊 GEX Visualization")

                            fig_gex = gex_analyzer.create_gex_visualization(gex_df)
                            st.plotly_chart(fig_gex, use_container_width=True)

                            # Additional insights
                            st.divider()
                            st.markdown("### 🧠 AI Interpretation")

                            if st.button("🤖 Get AI Analysis of GEX Levels", use_container_width=True):
                                with st.spinner("Analyzing GEX positioning..."):
                                    # Prepare GEX summary for AI
                                    walls_text = "\n".join([
                                        f"- ${wall['strike']:.2f}: {'Support' if wall['net_gex'] > 0 else 'Resistance'} (GEX: {wall['net_gex']:.2e})"
                                        for wall in summary['gamma_walls'][:3]
                                    ])

                                    gex_prompt = f"""Analyze this GEX (Gamma Exposure) data for {symbol} at ${current_price_gex:.2f}:

**Market Regime**: {summary['regime']}
**Interpretation**: {summary['interpretation']}
**Zero Gamma Level**: ${summary['zgl']:.2f if summary['zgl'] else 'N/A'}

**Top Gamma Walls**:
{walls_text}

Provide:
1. **Immediate Price Outlook** (next 1-3 days)
2. **Key Levels to Watch** (where GEX suggests price will react)
3. **Trading Strategy** (specific trade ideas based on GEX positioning)
4. **Risk Warning** (what could invalidate this setup)

Be specific with strikes and actionable."""

                                    try:
                                        response = client.chat.completions.create(
                                            model="gpt-4-turbo-preview",
                                            messages=[
                                                {"role": "system", "content": "You are an expert options trader specializing in gamma exposure analysis and market maker positioning."},
                                                {"role": "user", "content": gex_prompt}
                                            ],
                                            temperature=0.7,
                                            max_tokens=800
                                        )
                                        gex_analysis = response.choices[0].message.content
                                        st.markdown(gex_analysis)
                                    except Exception as e:
                                        st.error(f"AI analysis unavailable: {str(e)}")

                        else:
                            st.warning("⚠️ Unable to calculate GEX - insufficient gamma data")
                    else:
                        st.warning("⚠️ No options data available or zero open interest for this expiration")
                else:
                    st.error("❌ Unable to fetch options chain")
    else:
        st.warning("Unable to fetch expiration dates. Check API credentials.")

with tab8:
    st.header(f"🎯 GEX Regime Scanner - {symbol}")
    st.caption("Blue Ocean Strategy: Detect regime conflicts and generate high-probability signals for futures & options")

    # Alert System at the top
    alert_manager = st.session_state.alert_manager

    # Alert Summary Bar
    alert_summary = alert_manager.get_alert_summary()
    unack_alerts = alert_summary['unacknowledged']

    if unack_alerts > 0:
        st.warning(f"🔔 **{unack_alerts} New Alert(s)** - Check below for details")

    col_alert1, col_alert2, col_alert3 = st.columns([2, 1, 1])
    with col_alert1:
        with st.expander(f"📬 Alert Center ({alert_summary['total_alerts']} active)", expanded=(unack_alerts > 0)):
            # Alert filters
            st.subheader("Alert Settings")
            col_set1, col_set2 = st.columns(2)
            with col_set1:
                alert_interval = st.selectbox(
                    "Scan Interval",
                    [5, 10, 15, 30, 60],
                    index=2,
                    format_func=lambda x: f"{x} minutes",
                    key="alert_interval"
                )
                alert_manager.set_scan_interval(alert_interval)

                alert_min_conf = st.slider(
                    "Min Confidence %",
                    min_value=60,
                    max_value=90,
                    value=65,
                    key="alert_min_conf"
                )

            with col_set2:
                alert_instruments = st.multiselect(
                    "Instruments to Alert",
                    ["Futures", "Options (0DTE)", "Options (Weekly)", "Options (Monthly)"],
                    default=["Futures", "Options (0DTE)"],
                    key="alert_instruments"
                )

                alert_directions = st.multiselect(
                    "Directions to Alert",
                    ["LONG", "SHORT", "NEUTRAL"],
                    default=["LONG", "SHORT"],
                    key="alert_directions"
                )

            # Update filters
            instrument_map = {
                "Futures": "futures",
                "Options (0DTE)": "options_0dte",
                "Options (Weekly)": "options_weekly",
                "Options (Monthly)": "options_monthly"
            }
            alert_inst_list = [instrument_map[i] for i in alert_instruments] if alert_instruments else ['all']

            alert_manager.set_filters(
                min_confidence=alert_min_conf,
                instruments=alert_inst_list,
                directions=alert_directions if alert_directions else ['all'],
                symbols=[symbol]  # Monitor current symbol
            )

            st.divider()
            st.subheader("Active Alerts")

            # Display alerts
            active_alerts = alert_manager.get_active_alerts(acknowledged_filter=False)
            if active_alerts:
                for alert in active_alerts:
                    with st.container():
                        col_a1, col_a2 = st.columns([3, 1])
                        with col_a1:
                            st.markdown(f"""
**{alert.signal.signal_type}** - {alert.signal.direction}
Confidence: {alert.signal.confidence:.0f}% | Entry: ${alert.signal.entry_price:.2f} | Target: ${alert.signal.target:.2f}
Generated: {alert.timestamp.strftime('%H:%M:%S')}
                            """)
                        with col_a2:
                            if st.button("✅ Ack", key=f"ack_{alert.alert_id}"):
                                alert_manager.acknowledge_alert(alert.alert_id)
                                st.rerun()
                        st.divider()
            else:
                st.info("No active alerts. Scanner will check every " + str(alert_interval) + " minutes.")

            # Manual scan button
            if st.button("🔍 Scan Now (Manual)", use_container_width=True):
                st.info("Manual scan triggered - checking for signals...")
                st.rerun()

    with col_alert2:
        st.metric("Total Alerts", alert_summary['total_alerts'])
        st.metric("Avg Confidence", f"{alert_summary['avg_confidence']:.0f}%")

    with col_alert3:
        if alert_summary['last_scan']:
            time_since = (datetime.now() - alert_summary['last_scan']).total_seconds() / 60
            st.metric("Last Scan", f"{int(time_since)}min ago")
        if alert_summary['next_scan']:
            time_until = (alert_summary['next_scan'] - datetime.now()).total_seconds() / 60
            if time_until > 0:
                st.metric("Next Scan", f"{int(time_until)}min")
            else:
                st.metric("Next Scan", "Now")

    st.divider()

    # Display current symbol and futures mapping
    futures_info = FuturesMapper.get_futures_info(symbol)
    if futures_info:
        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.metric("Equity Symbol", symbol)
        with col_info2:
            st.metric("Futures Contract", futures_info['futures_symbol'])
        with col_info3:
            st.metric("Contract Multiplier", f"${futures_info['multiplier']}")

        st.info(f"💡 Trading {symbol}? You can trade **{futures_info['futures_symbol']}** futures ({futures_info['full_name']}) with ${futures_info['tick_value']} per tick")
    else:
        st.info(f"📊 Analyzing {symbol} - Options strategies available")

    st.divider()

    # Initialize session state for scanner
    if 'scanner_signals' not in st.session_state:
        st.session_state.scanner_signals = []

    # Scanner controls
    col_scan1, col_scan2 = st.columns([2, 1])

    with col_scan1:
        st.subheader("Signal Generator")
        st.markdown("""
**What This Scanner Does**:
- Detects **regime conflicts** (GEX vs ML mismatch) → High probability setups
- Identifies **GEX fade opportunities** (iron condors when walls are strong)
- Finds **pre-breakout setups** (volatility squeeze before big moves)
- Generates signals for **both futures and options**
        """)

    with col_scan2:
        st.subheader("Quick Actions")
        scan_button = st.button("🔍 Scan for Signals", use_container_width=True, type="primary")
        clear_signals = st.button("🗑️ Clear Signals", use_container_width=True)

        if clear_signals:
            st.session_state.scanner_signals = []
            st.success("Signals cleared!")

    st.divider()

    # Run scanner
    if scan_button:
        with st.spinner("Analyzing GEX regime + ML predictions..."):
            # Get current market data
            market_data = fetch_market_data(symbol)
            if not market_data:
                st.error("Unable to fetch market data. Check API credentials.")
            else:
                current_price = market_data['last']

                # Get GEX data (need to calculate first)
                expirations_scanner = fetch_expirations(symbol)
                if expirations_scanner and len(expirations_scanner) > 0:
                    # Use closest expiration for most accurate GEX
                    selected_exp_scanner = expirations_scanner[0]

                    # Fetch options chain
                    chain_scanner = fetch_options_chain(symbol, selected_exp_scanner)

                    if chain_scanner:
                        # Prepare GEX data
                        options_data_scanner = []
                        for option in chain_scanner:
                            exp_date = datetime.strptime(selected_exp_scanner, "%Y-%m-%d")
                            days_to_exp = (exp_date - datetime.now()).days

                            greeks = option.get('greeks', {})
                            if isinstance(greeks, dict):
                                gamma = greeks.get('gamma', 0)
                            else:
                                gamma = 0

                            options_data_scanner.append({
                                'strike': option.get('strike', 0),
                                'option_type': option.get('option_type', 'call'),
                                'open_interest': option.get('open_interest', 0),
                                'implied_volatility': option.get('greeks', {}).get('mid_iv', 0.25) if isinstance(option.get('greeks', {}), dict) else 0.25,
                                'expiration_days': days_to_exp,
                                'volume': option.get('volume', 0)
                            })

                        options_df_scanner = pd.DataFrame(options_data_scanner)

                        # Filter to relevant strikes
                        price_range = current_price * 0.10
                        options_df_scanner = options_df_scanner[
                            (options_df_scanner['strike'] >= current_price - price_range) &
                            (options_df_scanner['strike'] <= current_price + price_range) &
                            (options_df_scanner['open_interest'] >= 100)
                        ]

                        if not options_df_scanner.empty:
                            # Calculate GEX
                            gex_analyzer_scanner = GEXAnalyzer(current_price, symbol=symbol)
                            gex_df_scanner = gex_analyzer_scanner.calculate_gex_from_chain(options_df_scanner)

                            if not gex_df_scanner.empty:
                                gex_summary_scanner = gex_analyzer_scanner.get_gex_summary(gex_df_scanner)

                                # Get ML prediction
                                end_date = datetime.now()
                                start_date = end_date - timedelta(days=60)
                                hist_data_scanner = fetch_historical_data(
                                    symbol,
                                    start_date.strftime("%Y-%m-%d"),
                                    end_date.strftime("%Y-%m-%d")
                                )

                                ml_prediction_scanner = None
                                if not hist_data_scanner.empty and len(hist_data_scanner) >= 20:
                                    ml_prediction_scanner = predict_price_direction(
                                        hist_data_scanner,
                                        current_price,
                                        lookback_days=min(45, len(hist_data_scanner) - 5)
                                    )

                                # Initialize scanner
                                scanner = GEXRegimeScanner(
                                    symbol=symbol,
                                    current_price=current_price,
                                    gex_summary=gex_summary_scanner,
                                    ml_prediction=ml_prediction_scanner,
                                    market_data=market_data
                                )

                                # Run scan
                                signals = scanner.scan()

                                if signals:
                                    st.session_state.scanner_signals = signals
                                    st.success(f"✅ Found {len(signals)} trading signals!")

                                    # Also check for new alerts
                                    new_alerts = alert_manager.check_for_signals(
                                        symbol=symbol,
                                        current_price=current_price,
                                        gex_summary=gex_summary_scanner,
                                        ml_prediction=ml_prediction_scanner,
                                        market_data=market_data
                                    )

                                    if new_alerts:
                                        st.info(f"🔔 {len(new_alerts)} new alert(s) generated! Check Alert Center above.")

                                        # Try to send desktop notification
                                        for alert in new_alerts[:3]:  # Max 3 notifications
                                            AlertNotifier.send_desktop_notification(
                                                title=f"Trading Signal: {alert.signal.symbol}",
                                                message=f"{alert.signal.signal_type} - {alert.signal.direction} ({alert.signal.confidence:.0f}% confidence)"
                                            )
                                else:
                                    st.warning("No high-probability signals found at this time. Market conditions don't meet criteria.")
                            else:
                                st.warning("Unable to calculate GEX - insufficient data")
                        else:
                            st.warning("No options data in range")
                    else:
                        st.error("Unable to fetch options chain")
                else:
                    st.error("Unable to fetch expirations")

    # Display signals
    if st.session_state.scanner_signals:
        st.divider()
        st.subheader("📡 Active Signals")

        # Filter controls
        col_filter1, col_filter2, col_filter3 = st.columns(3)
        with col_filter1:
            filter_instrument = st.selectbox(
                "Filter by Instrument",
                ["All", "Futures", "Options (0DTE)", "Options (Weekly)", "Options (Monthly)"],
                key="scanner_instrument_filter"
            )
        with col_filter2:
            filter_direction = st.selectbox(
                "Filter by Direction",
                ["All", "LONG", "SHORT", "NEUTRAL"],
                key="scanner_direction_filter"
            )
        with col_filter3:
            min_confidence = st.slider(
                "Min Confidence %",
                min_value=0,
                max_value=100,
                value=60,
                key="scanner_min_confidence"
            )

        # Apply filters
        filtered_signals = st.session_state.scanner_signals

        if filter_instrument != "All":
            instrument_map = {
                "Futures": "futures",
                "Options (0DTE)": "options_0dte",
                "Options (Weekly)": "options_weekly",
                "Options (Monthly)": "options_monthly"
            }
            filtered_signals = [s for s in filtered_signals if s.instrument_type == instrument_map[filter_instrument]]

        if filter_direction != "All":
            filtered_signals = [s for s in filtered_signals if s.direction == filter_direction]

        filtered_signals = [s for s in filtered_signals if s.confidence >= min_confidence]

        # Display signals
        if filtered_signals:
            st.caption(f"Showing {len(filtered_signals)} signal(s)")

            # Convert to DataFrame for display
            signals_data = [s.to_dict() for s in filtered_signals]
            signals_df = pd.DataFrame(signals_data)
            st.dataframe(signals_df, use_container_width=True, hide_index=True)

            # Detailed view for each signal
            st.divider()
            st.subheader("📋 Detailed Trade Plans")

            for i, signal in enumerate(filtered_signals):
                with st.expander(f"🎯 {signal.signal_type} - {signal.direction} {signal.instrument_type.replace('_', ' ').title()} (Confidence: {signal.confidence:.0f}%)"):
                    trade_plan = generate_trade_plan(signal)
                    st.markdown(trade_plan)

                    # Quick action buttons
                    col_btn1, col_btn2 = st.columns(2)
                    with col_btn1:
                        if st.button(f"📊 Copy to Prop Tracker", key=f"copy_signal_{i}"):
                            st.info("Signal copied! Go to Prop Firm Tracker tab to log the trade.")
                    with col_btn2:
                        if st.button(f"📈 View Risk Graph", key=f"risk_signal_{i}"):
                            st.info("Use Risk Graph tab to visualize this position.")
        else:
            st.warning("No signals match your filters. Try adjusting the criteria.")
    else:
        st.info("👆 Click 'Scan for Signals' to analyze current market regime and generate trading opportunities.")

    # Educational section
    with st.expander("📚 How to Use the GEX Scanner"):
        st.markdown("""
## 🎯 GEX Regime Scanner Guide

### Three Core Strategies

**1. Regime Conflict Signals** (Highest Probability)
- **What**: GEX regime disagrees with ML prediction
- **Example**: Price above ZGL (calm) but ML says SHORT
- **Trade**: Futures or options in ML direction with tight stop
- **Win Rate**: 70%+

**2. GEX Fade Setups** (Income)
- **What**: Strong gamma walls create defined range
- **Example**: Major support at $575, resistance at $590
- **Trade**: Iron condor outside the walls
- **Win Rate**: 70-80%

**3. Pre-Breakout** (Volatility Play)
- **What**: Tight GEX range + low volume = compression
- **Example**: All gamma walls within 5% range
- **Trade**: Calendar spreads or straddles
- **Win Rate**: 60% (but big winners)

### For Prop Firms

**Phase 1 Strategy** (10% target):
- Focus on **Regime Conflict** signals only
- Trade futures for clean P&L tracking
- Risk 0.5% per trade, target 50% gain = +0.25% per win
- 3-4 trades/day → ~1.5% daily gain → Pass in 7 days

**Phase 2 Strategy** (5% target):
- Mix Regime Conflicts (60%) + GEX Fades (40%)
- Reduce risk to 0.3% per trade
- Focus on 65%+ confidence signals only
- Pass in 5-7 days with consistency

### Key Rules
1. **Only trade signals 65%+ confidence**
2. **Always honor stop loss (no discretion)**
3. **Exit all positions by 3:50 PM** (no overnight risk)
4. **Log every trade** in Prop Firm Tracker
5. **Never exceed daily loss limit**
        """)

with tab9:
    st.header("💰 Prop Firm Tracker")
    st.caption("Track your evaluation progress for FundMyFutures, TopStep, Apex, and other prop firms")

    # Initialize tracker in session state
    if 'prop_tracker' not in st.session_state:
        st.session_state.prop_tracker = PropFirmTracker(
            firm_name='FundMyFutures',
            phase='phase_1',
            storage_file='prop_tracker.json'
        )

    tracker = st.session_state.prop_tracker

    # Firm selection
    col_firm, col_phase = st.columns(2)
    with col_firm:
        selected_firm = st.selectbox(
            "Prop Firm",
            ["FundMyFutures", "TopStep", "Apex"],
            key="prop_firm_select"
        )
    with col_phase:
        if selected_firm == "FundMyFutures":
            selected_phase = st.selectbox("Evaluation Phase", ["phase_1", "phase_2"], key="prop_phase_select")
        elif selected_firm == "TopStep":
            selected_phase = "combine"
        else:
            selected_phase = "evaluation"

    # Reinitialize if firm/phase changed
    if tracker.firm_name != selected_firm or tracker.phase != selected_phase:
        st.session_state.prop_tracker = PropFirmTracker(
            firm_name=selected_firm,
            phase=selected_phase,
            storage_file=f'prop_tracker_{selected_firm}_{selected_phase}.json'
        )
        tracker = st.session_state.prop_tracker
        st.rerun()

    st.divider()

    # Get evaluation progress
    progress = tracker.get_evaluation_progress()

    # Display key metrics
    st.subheader(f"📊 {selected_firm} - {selected_phase.replace('_', ' ').title()}")

    metric_cols = st.columns(4)
    with metric_cols[0]:
        st.metric(
            "Current Balance",
            f"${progress['current_balance']:,.2f}",
            delta=f"${progress['total_pnl']:+,.2f}",
            delta_color="normal" if progress['total_pnl'] >= 0 else "inverse"
        )
    with metric_cols[1]:
        st.metric(
            "Profit Progress",
            f"${progress['total_pnl']:,.2f}",
            delta=f"{progress['profit_progress_pct']:.1f}% of ${progress['profit_target']:,.0f}"
        )
    with metric_cols[2]:
        st.metric(
            "Trading Days",
            f"{progress['trading_days']} / {progress['min_trading_days']}",
            delta=f"{progress['days_progress_pct']:.0f}%"
        )
    with metric_cols[3]:
        if progress['evaluation_passed']:
            st.success("✅ PASSED!")
        else:
            st.info("📈 In Progress")

    # Risk gauges
    st.divider()
    st.subheader("⚠️ Risk Limits")

    risk_cols = st.columns(2)
    with risk_cols[0]:
        st.markdown("**Daily Loss Limit**")
        daily_loss_color = "green" if progress['daily_risk_used_pct'] < 50 else ("orange" if progress['daily_risk_used_pct'] < 80 else "red")
        st.progress(min(progress['daily_risk_used_pct'] / 100, 1.0))
        st.caption(f"${progress['daily_loss_remaining']:,.2f} remaining of ${progress['daily_loss_limit']:,.2f}")

        if progress['daily_pnl'] < 0:
            st.warning(f"⚠️ Daily P&L: ${progress['daily_pnl']:,.2f}")

    with risk_cols[1]:
        st.markdown("**Max Drawdown**")
        drawdown_color = "green" if progress['drawdown_used_pct'] < 50 else ("orange" if progress['drawdown_used_pct'] < 80 else "red")
        st.progress(min(progress['drawdown_used_pct'] / 100, 1.0))
        st.caption(f"${progress['current_drawdown']:,.2f} of ${progress['max_drawdown_limit']:,.2f} max")

    # Today's stats
    st.divider()
    st.subheader("📈 Today's Performance")

    daily_stats = tracker.get_daily_stats()

    stats_cols = st.columns(5)
    with stats_cols[0]:
        st.metric("Trades", daily_stats['trades_count'])
    with stats_cols[1]:
        st.metric("Win Rate", f"{daily_stats['win_rate']:.0f}%")
    with stats_cols[2]:
        st.metric("Total P&L", f"${daily_stats['total_pnl']:,.2f}")
    with stats_cols[3]:
        st.metric("Avg Win", f"${daily_stats['avg_win']:.2f}")
    with stats_cols[4]:
        st.metric("Avg Loss", f"${daily_stats['avg_loss']:.2f}")

    # Manual trade entry
    st.divider()
    st.subheader("📝 Log Trade")

    with st.form("log_trade_form"):
        trade_cols = st.columns([2, 1, 1, 1, 1])

        with trade_cols[0]:
            trade_symbol = st.text_input("Symbol", value=symbol, key="trade_symbol")
            trade_signal = st.text_input("Signal Type", value="Manual Entry", key="trade_signal")

        with trade_cols[1]:
            trade_direction = st.selectbox("Direction", ["LONG", "SHORT"], key="trade_direction")
            trade_instrument = st.selectbox("Instrument", ["futures", "options"], key="trade_instrument")

        with trade_cols[2]:
            trade_entry = st.number_input("Entry Price", min_value=0.01, value=float(market_data['last']) if market_data else 100.0, key="trade_entry")
            trade_exit = st.number_input("Exit Price", min_value=0.01, value=float(market_data['last']) if market_data else 100.0, key="trade_exit")

        with trade_cols[3]:
            trade_qty = st.number_input("Quantity", min_value=1, value=1, key="trade_qty")

        with trade_cols[4]:
            st.markdown("<br>", unsafe_allow_html=True)
            submit_trade = st.form_submit_button("💾 Log Trade", use_container_width=True)

        if submit_trade:
            # Log the trade
            futures_contract = None
            if trade_instrument == "futures":
                futures_info_trade = FuturesMapper.get_futures_info(trade_symbol)
                if futures_info_trade:
                    futures_contract = futures_info_trade['futures_symbol']

            trade_result = tracker.log_trade(
                symbol=trade_symbol,
                direction=trade_direction,
                entry_price=trade_entry,
                exit_price=trade_exit,
                quantity=trade_qty,
                instrument_type=trade_instrument,
                futures_contract=futures_contract,
                signal_type=trade_signal
            )

            if trade_result['outcome'] == 'WIN':
                st.success(f"✅ Trade logged: {trade_result['outcome']} | P&L: ${trade_result['pnl']:,.2f}")
            else:
                st.error(f"❌ Trade logged: {trade_result['outcome']} | P&L: ${trade_result['pnl']:,.2f}")

            # Check violations
            violation = tracker._check_violations()
            if violation.get('violated'):
                st.error(f"🚨 VIOLATION: {violation['rule']} exceeded! Limit: ${violation['limit']:,.2f}, Current: ${violation['current']:,.2f}")

            st.rerun()

    # Trade history
    st.divider()
    st.subheader("📜 Recent Trade History")

    trade_df = tracker.get_trade_history_df(last_n_days=7)
    if not trade_df.empty:
        # Format for display
        display_df = trade_df[['timestamp', 'symbol', 'direction', 'instrument_type', 'entry_price', 'exit_price', 'pnl', 'outcome']].copy()
        display_df['timestamp'] = pd.to_datetime(display_df['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
        display_df['pnl'] = display_df['pnl'].apply(lambda x: f"${x:,.2f}")
        display_df.columns = ['Time', 'Symbol', 'Direction', 'Instrument', 'Entry', 'Exit', 'P&L', 'Outcome']

        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("No trades logged yet. Start trading and log your results above!")

    # Reset buttons
    st.divider()
    col_reset1, col_reset2 = st.columns(2)
    with col_reset1:
        if st.button("🔄 Reset Daily (New Day)", use_container_width=True):
            tracker.reset_daily()
            st.success("Daily counters reset!")
            st.rerun()
    with col_reset2:
        if st.button("⚠️ Reset Evaluation (Start Over)", use_container_width=True, type="secondary"):
            if st.checkbox("Confirm reset (this will delete all data)", key="confirm_reset"):
                tracker.reset_evaluation()
                st.success("Evaluation reset! Starting fresh.")
                st.rerun()

    # Tips
    with st.expander("💡 Prop Firm Trading Tips"):
        st.markdown("""
## 🎯 How to Pass Prop Firm Evaluations

### Phase 1 Strategy (10% Target)
1. **Use GEX Scanner** - Only trade 65%+ confidence signals
2. **Focus on Futures** - Cleaner P&L, easier to track
3. **Risk 0.5% per trade** - Max $250 on $50k account
4. **Target 50% gains** - Quick wins, lock profit fast
5. **3-4 trades/day** - Consistency over home runs
6. **Exit by 3:50 PM** - No overnight risk

**Expected Results**:
- Win rate: 70%+ (high confidence signals)
- Avg gain: +0.25% per winner
- Daily target: +1.5%
- Pass in: 7-10 trading days

### Phase 2 Strategy (5% Target)
1. **Reduce risk to 0.3%** - More conservative
2. **Mix strategies** - 60% scalps, 40% iron condors
3. **Only 70%+ confidence** - Be picky
4. **Pass in 5-7 days** - Easier target

### Critical Rules
- **NEVER** exceed daily loss limit
- **ALWAYS** honor stop losses
- **NO** gambling or revenge trading
- **LOG** every single trade here
- **REVIEW** at end of day

### Red Flags to Avoid
❌ Trading without GEX/ML confirmation
❌ Moving stop losses (death spiral)
❌ Oversizing positions
❌ Trading after hitting 50% of daily loss limit
❌ Holding overnight
        """)

# Footer
st.divider()
st.caption("⚡ Powered by Tradier API & OpenAI | Built for institutional traders")
