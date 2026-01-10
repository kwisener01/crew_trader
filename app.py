import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
import requests
from datetime import datetime, timedelta
from openai import OpenAI
import os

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
# STREAMLIT UI
# ==========================================
st.set_page_config(
    page_title="XSP Alpha Council",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("🎯 XSP Alpha Council")
st.caption("Institutional-Grade Options Greeks Dashboard")

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    symbol = st.text_input("Symbol", value="SPY", help="Enter ticker symbol")
    risk_free_rate = st.slider("Risk-Free Rate (%)", 0.0, 10.0, 5.0) / 100

    st.divider()
    st.caption("API Status")
    st.success("✓ Tradier Connected" if TRADIER_ACCESS_TOKEN else "✗ Tradier Missing")
    st.success("✓ OpenAI Connected" if OPENAI_API_KEY else "✗ OpenAI Missing")

# Main Content
tab1, tab2, tab3 = st.tabs(["📊 Live Greeks", "🔍 Options Chain", "🤖 AI Council"])

with tab1:
    st.header(f"Live Greeks Analysis: {symbol}")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Position Setup")
        strike = st.number_input("Strike Price", min_value=0.0, value=450.0, step=1.0)
        days_to_exp = st.number_input("Days to Expiration", min_value=1, value=30)
        iv = st.slider("Implied Volatility (%)", 0.0, 200.0, 25.0) / 100
        option_type = st.radio("Option Type", ["call", "put"])

        if st.button("🔄 Refresh Market Data", use_container_width=True):
            st.rerun()

    with col2:
        # Fetch real-time market data
        market_data = fetch_market_data(symbol)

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

with tab2:
    st.header("Options Chain Explorer")

    expirations = fetch_expirations(symbol)

    if expirations:
        selected_exp = st.selectbox("Select Expiration", expirations)

        if st.button("Load Options Chain"):
            with st.spinner("Fetching options chain..."):
                chain = fetch_options_chain(symbol, selected_exp)

                if chain:
                    df = pd.DataFrame(chain)

                    # Split into calls and puts
                    calls = df[df['option_type'] == 'call'].copy()
                    puts = df[df['option_type'] == 'put'].copy()

                    col_call, col_put = st.columns(2)

                    with col_call:
                        st.subheader("📞 Calls")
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

                            calls_display = calls[display_cols].copy()
                            col_names = ['Strike', 'Last', 'Bid', 'Ask', 'Volume', 'OI']
                            if len(display_cols) > 6:
                                col_names.extend(['Delta', 'Gamma', 'Theta', 'Vega'])
                            calls_display.columns = col_names
                            st.dataframe(calls_display, use_container_width=True)

                    with col_put:
                        st.subheader("📉 Puts")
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

                            puts_display = puts[display_cols].copy()
                            col_names = ['Strike', 'Last', 'Bid', 'Ask', 'Volume', 'OI']
                            if len(display_cols) > 6:
                                col_names.extend(['Delta', 'Gamma', 'Theta', 'Vega'])
                            puts_display.columns = col_names
                            st.dataframe(puts_display, use_container_width=True)
                else:
                    st.error("No options data available.")
    else:
        st.warning("Unable to fetch expiration dates.")

with tab3:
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

# Footer
st.divider()
st.caption("⚡ Powered by Tradier API & OpenAI | Built for institutional traders")
