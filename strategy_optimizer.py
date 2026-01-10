"""
AI-Powered Strategy Optimizer
Analyzes positions and suggests optimal alternatives
"""

from openai import OpenAI
import os
from datetime import datetime, timedelta


def get_strategy_suggestions(
    symbol, current_price, outlook, risk_tolerance, capital,
    current_position_summary=None, market_data=None, client=None
):
    """
    Get AI-powered strategy suggestions

    Args:
        symbol: ticker symbol
        current_price: current stock price
        outlook: 'bullish', 'bearish', or 'neutral'
        risk_tolerance: 'conservative', 'moderate', or 'aggressive'
        capital: available capital
        current_position_summary: dict with current position metrics (optional)
        market_data: current market data (optional)
        client: OpenAI client instance

    Returns:
        AI-generated strategy suggestions
    """
    if client is None:
        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

    current_position_info = ""
    if current_position_summary:
        current_position_info = f"""

Current Position Analysis:
- Current P&L: ${current_position_summary.get('current_pnl', 0):.2f}
- Max Profit: ${current_position_summary.get('max_profit', 0):.2f}
- Max Loss: ${current_position_summary.get('max_loss', 0):.2f}
- Risk/Reward: {current_position_summary.get('risk_reward', 0):.2f}:1
- Position Delta: {current_position_summary.get('greeks', {}).get('delta', 0):.2f}
- Position Theta: ${current_position_summary.get('greeks', {}).get('theta', 0):.2f}/day
- Breakevens: {', '.join([f'${be:.2f}' for be in current_position_summary.get('breakevens', [])])}
"""

    market_info = ""
    if market_data:
        market_info = f"""
Current Market Conditions:
- {symbol} Price: ${market_data.get('last', current_price):.2f}
- Daily Change: {market_data.get('change_percentage', 0):.2f}%
- Volume: {market_data.get('volume', 0):,}
"""

    prompt = f"""You are an expert options trader and strategist. Analyze the following scenario and suggest the TOP 3 optimal options strategies.

SCENARIO:
- Symbol: {symbol}
- Current Price: ${current_price:.2f}
- Outlook: {outlook.upper()}
- Risk Tolerance: {risk_tolerance.upper()}
- Available Capital: ${capital:,.2f}
{market_info}{current_position_info}

TASK:
Suggest exactly 3 DIFFERENT options strategies that fit this scenario. For EACH strategy provide:

1. **Strategy Name** (e.g., "Bull Call Spread", "Iron Condor", "Put Credit Spread")
2. **Specific Strikes & Expiration**: Exact strikes to use based on current ${current_price:.2f} price
3. **Cost/Credit**: Estimated cost or credit received
4. **Max Profit**: Maximum profit potential
5. **Max Loss**: Maximum loss (risk)
6. **Win Probability**: Estimated % chance of profit
7. **Why This Strategy**: 2-3 sentences explaining why this fits the outlook and risk tolerance
8. **Key Risk**: Main risk to watch

FORMAT YOUR RESPONSE EXACTLY LIKE THIS:

### Strategy 1: [Name]
**Setup**: [Specific legs with strikes and expiration]
**Cost/Credit**: $XXX debit/credit
**Max Profit**: $XXX (probability: XX%)
**Max Loss**: $XXX
**Risk/Reward**: X:1
**Why**: [Explanation]
**Key Risk**: [Main concern]

---

### Strategy 2: [Name]
... (same format)

---

### Strategy 3: [Name]
... (same format)

---

IMPORTANT:
- Use realistic strikes near current price ${current_price:.2f}
- Ensure strategies align with {outlook} outlook
- Match complexity to {risk_tolerance} risk tolerance
- Keep explanations concise and actionable
- Be specific with numbers (don't use placeholders)
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[
                {"role": "system", "content": "You are a professional options strategist who provides detailed, specific trade recommendations with exact strikes and realistic pricing."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1500
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Strategy optimization unavailable: {str(e)}"


def get_position_improvement_suggestions(
    current_position_summary, symbol, current_price, client=None
):
    """
    Suggest improvements to an existing position

    Args:
        current_position_summary: dict with position metrics
        symbol: ticker symbol
        current_price: current stock price
        client: OpenAI client instance

    Returns:
        AI suggestions for improving the position
    """
    if client is None:
        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

    greeks = current_position_summary.get('greeks', {})

    prompt = f"""You are an expert options trader. Analyze this EXISTING position and suggest specific improvements.

CURRENT POSITION ({symbol} at ${current_price:.2f}):
- Current P&L: ${current_position_summary.get('current_pnl', 0):.2f}
- Max Profit: ${current_position_summary.get('max_profit', 0):.2f}
- Max Loss: ${current_position_summary.get('max_loss', 0):.2f}
- Risk/Reward: {current_position_summary.get('risk_reward', 0):.2f}:1
- Delta: {greeks.get('delta', 0):.2f}
- Theta: ${greeks.get('theta', 0):.2f}/day
- Gamma: {greeks.get('gamma', 0):.4f}
- Vega: ${greeks.get('vega', 0):.2f}
- Breakevens: {', '.join([f'${be:.2f}' for be in current_position_summary.get('breakevens', [])])}

PROVIDE 3 SPECIFIC IMPROVEMENT SUGGESTIONS:

1. **Adjustment to improve risk/reward**
2. **Timing suggestion (when to adjust/exit)**
3. **Hedge recommendation (if needed)**

FORMAT:
### Adjustment #1: [Action]
**What**: [Specific action - e.g., "Add short call at $XXX strike"]
**Impact**: [How this changes P&L and Greeks]
**When**: [Timing for this adjustment]
**Why**: [Rationale]

### Adjustment #2: [Action]
... (same format)

### Adjustment #3: [Action]
... (same format)

Be SPECIFIC with strikes and quantities. Focus on practical, actionable improvements.
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[
                {"role": "system", "content": "You are a risk management expert who helps traders optimize existing positions with specific, actionable adjustments."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1000
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Position improvement suggestions unavailable: {str(e)}"
