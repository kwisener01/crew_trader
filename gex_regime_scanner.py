"""
GEX Regime Scanner for Futures & Options Trading
Generates actionable signals by combining GEX analysis with ML predictions
Supports both futures (ES, NQ) and options (SPX, XSP, SPY, QQQ, VIX)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


class FuturesMapper:
    """Maps equity symbols to their corresponding futures contracts"""

    FUTURES_MAP = {
        'SPY': {
            'futures_symbol': 'ES',
            'full_name': 'E-mini S&P 500',
            'multiplier': 50,
            'tick_size': 0.25,
            'tick_value': 12.50,
            'conversion_ratio': 10  # SPY = ES / 10 approximately
        },
        'SPX': {
            'futures_symbol': 'ES',
            'full_name': 'E-mini S&P 500',
            'multiplier': 50,
            'tick_size': 0.25,
            'tick_value': 12.50,
            'conversion_ratio': 1
        },
        'QQQ': {
            'futures_symbol': 'NQ',
            'full_name': 'E-mini NASDAQ-100',
            'multiplier': 20,
            'tick_size': 0.25,
            'tick_value': 5.00,
            'conversion_ratio': 40  # QQQ = NQ / 40 approximately
        },
        'IWM': {
            'futures_symbol': 'RTY',
            'full_name': 'E-mini Russell 2000',
            'multiplier': 50,
            'tick_size': 0.10,
            'tick_value': 5.00,
            'conversion_ratio': 10
        }
    }

    @staticmethod
    def get_futures_info(symbol):
        """Get futures contract info for an equity symbol or futures symbol"""
        symbol = symbol.upper()
        
        # Check if it's a known equity symbol
        if symbol in FuturesMapper.FUTURES_MAP:
            return FuturesMapper.FUTURES_MAP[symbol]
            
        # Check if it's a direct futures symbol (ES, NQ, RTY)
        for _, info in FuturesMapper.FUTURES_MAP.items():
            if info['futures_symbol'] == symbol:
                return info
                
        return None

    @staticmethod
    def equity_to_futures_price(equity_price, equity_symbol):
        """Convert equity price to approximate futures price"""
        info = FuturesMapper.get_futures_info(equity_symbol)
        if info:
            return equity_price * info['conversion_ratio']
        return equity_price

    @staticmethod
    def futures_to_equity_price(futures_price, equity_symbol):
        """Convert futures price to approximate equity price"""
        info = FuturesMapper.get_futures_info(equity_symbol)
        if info:
            return futures_price / info['conversion_ratio']
        return futures_price


class RegimeSignal:
    """Represents a trading signal from regime analysis"""

    def __init__(self, symbol, signal_type, instrument_type, direction, entry_price,
                 stop_loss, target, confidence, regime, ml_support, gex_support,
                 timeframe, futures_contract=None):
        self.symbol = symbol
        self.signal_type = signal_type  # 'regime_conflict', 'gex_fade', 'pre_breakout'
        self.instrument_type = instrument_type  # 'futures', 'options_0dte', 'options_weekly', 'options_monthly'
        self.direction = direction  # 'LONG', 'SHORT', 'NEUTRAL'
        self.entry_price = entry_price
        self.stop_loss = stop_loss
        self.target = target
        self.confidence = confidence
        self.regime = regime  # Current GEX regime
        self.ml_support = ml_support  # ML prediction alignment
        self.gex_support = gex_support  # Nearest GEX level
        self.timeframe = timeframe  # 'scalp', 'day', 'swing'
        self.futures_contract = futures_contract
        self.timestamp = datetime.now()

    def to_dict(self):
        """Convert signal to dictionary for display"""
        return {
            'Time': self.timestamp.strftime('%H:%M:%S'),
            'Symbol': self.symbol,
            'Signal': self.signal_type,
            'Instrument': self.instrument_type,
            'Direction': self.direction,
            'Entry': f"${self.entry_price:.2f}",
            'Stop': f"${self.stop_loss:.2f}",
            'Target': f"${self.target:.2f}",
            'Confidence': f"{self.confidence:.0f}%",
            'Regime': self.regime,
            'ML': self.ml_support,
            'GEX Level': f"${self.gex_support:.2f}" if self.gex_support else 'N/A',
            'Timeframe': self.timeframe,
            'Futures': self.futures_contract if self.futures_contract else 'N/A'
        }


class GEXRegimeScanner:
    """
    Scans for high-probability trading opportunities by combining:
    - GEX (Gamma Exposure) levels
    - ML predictions (K-Means, KNN, Bayesian)
    - Market regime analysis

    Generates signals for both futures and options
    """

    def __init__(self, symbol, current_price, gex_summary, ml_prediction, market_data):
        """
        Args:
            symbol: Equity symbol (SPY, QQQ, etc.)
            current_price: Current equity price
            gex_summary: GEX analysis summary from GEXAnalyzer
            ml_prediction: ML prediction from MLPredictor
            market_data: Current market data (volume, change, etc.)
        """
        self.symbol = symbol.upper()
        self.current_price = current_price
        self.gex_summary = gex_summary
        self.ml_prediction = ml_prediction
        self.market_data = market_data
        self.futures_info = FuturesMapper.get_futures_info(self.symbol)
        self.signals = []

    def scan(self):
        """Run all scanning strategies and generate signals"""
        self.signals = []

        # Strategy A: Pre-Regime Scalp (for prop firms)
        regime_signals = self._detect_regime_conflicts()
        self.signals.extend(regime_signals)

        # Strategy B: GEX Fade opportunities
        gex_fade_signals = self._detect_gex_fade_setups()
        self.signals.extend(gex_fade_signals)

        # Strategy C: Pre-breakout (volatility squeeze)
        breakout_signals = self._detect_pre_breakout()
        self.signals.extend(breakout_signals)

        return self.signals

    def _detect_regime_conflicts(self):
        """
        Detect regime conflicts (highest probability setups)

        Regime Conflict = GEX regime vs ML prediction mismatch
        This indicates the market hasn't priced in the regime change yet
        """
        signals = []

        if not self.gex_summary or not self.ml_prediction:
            return signals

        gex_regime = self.gex_summary.get('regime', 'Unknown')
        zgl = self.gex_summary.get('zgl')
        ml_direction = self.ml_prediction.get('ensemble', {}).get('direction', 'HOLD')
        ml_confidence = self.ml_prediction.get('ensemble', {}).get('confidence', 0)

        # Need minimum ML confidence
        if ml_confidence < 60:
            return signals

        # Conflict 1: Bullish Trap (Price above ZGL but ML says SHORT)
        if zgl and self.current_price > zgl and ml_direction == 'SHORT':
            # Market thinks it's calm (above ZGL) but ML predicts drop
            # Trade: Sell call spreads or short futures

            stop_loss = self.current_price * 1.015  # 1.5% above
            target = self.ml_prediction['ensemble']['target']

            # Futures signal
            if self.futures_info:
                futures_price = FuturesMapper.equity_to_futures_price(self.current_price, self.symbol)
                futures_stop = FuturesMapper.equity_to_futures_price(stop_loss, self.symbol)
                futures_target = FuturesMapper.equity_to_futures_price(target, self.symbol)

                signals.append(RegimeSignal(
                    symbol=self.symbol,
                    signal_type='Bullish Trap (Regime Conflict)',
                    instrument_type='futures',
                    direction='SHORT',
                    entry_price=futures_price,
                    stop_loss=futures_stop,
                    target=futures_target,
                    confidence=ml_confidence,
                    regime=gex_regime,
                    ml_support=ml_direction,
                    gex_support=zgl,
                    timeframe='scalp',
                    futures_contract=self.futures_info['futures_symbol']
                ))

            # Options signal (call spread)
            atm_strike = round(self.current_price)
            otm_strike = atm_strike + 5

            signals.append(RegimeSignal(
                symbol=self.symbol,
                signal_type='Bullish Trap (Sell Call Spread)',
                instrument_type='options_weekly',
                direction='SHORT',
                entry_price=self.current_price,
                stop_loss=stop_loss,
                target=target,
                confidence=ml_confidence,
                regime=gex_regime,
                ml_support=ml_direction,
                gex_support=zgl,
                timeframe='scalp'
            ))

        # Conflict 2: Bearish Trap (Price below ZGL but ML says LONG)
        elif zgl and self.current_price < zgl and ml_direction == 'LONG':
            # Market thinks it's volatile (below ZGL) but ML predicts rally
            # Trade: Buy call spreads or long futures

            stop_loss = self.current_price * 0.985  # 1.5% below
            target = self.ml_prediction['ensemble']['target']

            # Futures signal
            if self.futures_info:
                futures_price = FuturesMapper.equity_to_futures_price(self.current_price, self.symbol)
                futures_stop = FuturesMapper.equity_to_futures_price(stop_loss, self.symbol)
                futures_target = FuturesMapper.equity_to_futures_price(target, self.symbol)

                signals.append(RegimeSignal(
                    symbol=self.symbol,
                    signal_type='Bearish Trap (Regime Conflict)',
                    instrument_type='futures',
                    direction='LONG',
                    entry_price=futures_price,
                    stop_loss=futures_stop,
                    target=futures_target,
                    confidence=ml_confidence,
                    regime=gex_regime,
                    ml_support=ml_direction,
                    gex_support=zgl,
                    timeframe='scalp',
                    futures_contract=self.futures_info['futures_symbol']
                ))

            # Options signal (call spread)
            atm_strike = round(self.current_price)
            otm_strike = atm_strike + 5

            signals.append(RegimeSignal(
                symbol=self.symbol,
                signal_type='Bearish Trap (Buy Call Spread)',
                instrument_type='options_weekly',
                direction='LONG',
                entry_price=self.current_price,
                stop_loss=stop_loss,
                target=target,
                confidence=ml_confidence,
                regime=gex_regime,
                ml_support=ml_direction,
                gex_support=zgl,
                timeframe='scalp'
            ))

        # Conflict 3: Near GEX wall with strong ML conviction opposite direction
        gamma_walls = self.gex_summary.get('gamma_walls', [])
        if gamma_walls:
            for wall in gamma_walls[:3]:  # Top 3 walls
                wall_strike = wall['strike']
                wall_gex = wall['net_gex']

                # Price within 1% of wall
                distance_pct = abs(self.current_price - wall_strike) / self.current_price
                if distance_pct < 0.01:
                    # At support wall (positive GEX) but ML says SHORT
                    if wall_gex > 0 and ml_direction == 'SHORT' and ml_confidence > 65:
                        stop = wall_strike * 1.005  # Stop just above wall
                        target = self.ml_prediction['ensemble']['target']

                        signals.append(RegimeSignal(
                            symbol=self.symbol,
                            signal_type='GEX Support Break',
                            instrument_type='options_0dte',
                            direction='SHORT',
                            entry_price=self.current_price,
                            stop_loss=stop,
                            target=target,
                            confidence=ml_confidence,
                            regime=gex_regime,
                            ml_support=ml_direction,
                            gex_support=wall_strike,
                            timeframe='day'
                        ))

                    # At resistance wall (negative GEX) but ML says LONG
                    elif wall_gex < 0 and ml_direction == 'LONG' and ml_confidence > 65:
                        stop = wall_strike * 0.995  # Stop just below wall
                        target = self.ml_prediction['ensemble']['target']

                        signals.append(RegimeSignal(
                            symbol=self.symbol,
                            signal_type='GEX Resistance Break',
                            instrument_type='options_0dte',
                            direction='LONG',
                            entry_price=self.current_price,
                            stop_loss=stop,
                            target=target,
                            confidence=ml_confidence,
                            regime=gex_regime,
                            ml_support=ml_direction,
                            gex_support=wall_strike,
                            timeframe='day'
                        ))

        return signals

    def _detect_gex_fade_setups(self):
        """
        Detect GEX fade opportunities (iron condors when walls are strong)
        Strategy B: High probability income when gamma walls will hold
        """
        signals = []

        if not self.gex_summary:
            return signals

        gamma_walls = self.gex_summary.get('gamma_walls', [])
        if len(gamma_walls) < 2:
            return signals

        # Find support and resistance walls
        support_walls = [w for w in gamma_walls if w['net_gex'] > 0]
        resistance_walls = [w for w in gamma_walls if w['net_gex'] < 0]

        if support_walls and resistance_walls:
            # Get strongest support (below price) and resistance (above price)
            support_below = [w for w in support_walls if w['strike'] < self.current_price]
            resistance_above = [w for w in resistance_walls if w['strike'] > self.current_price]

            if support_below and resistance_above:
                support_strike = max(support_below, key=lambda x: abs(x['net_gex']))['strike']
                resistance_strike = min(resistance_above, key=lambda x: abs(x['net_gex']))['strike']

                # Check if range is reasonable (5-15% wide)
                range_pct = (resistance_strike - support_strike) / self.current_price
                if 0.05 <= range_pct <= 0.15:
                    # Price should be somewhat centered
                    price_position = (self.current_price - support_strike) / (resistance_strike - support_strike)
                    if 0.3 <= price_position <= 0.7:
                        # Good iron condor setup
                        confidence = 70  # Base confidence for GEX fade

                        # Boost confidence if in positive gamma regime (above ZGL)
                        zgl = self.gex_summary.get('zgl')
                        if zgl and self.current_price > zgl:
                            confidence += 10

                        signals.append(RegimeSignal(
                            symbol=self.symbol,
                            signal_type='GEX Iron Condor Fade',
                            instrument_type='options_weekly',
                            direction='NEUTRAL',
                            entry_price=self.current_price,
                            stop_loss=support_strike,  # Lower breakeven
                            target=self.current_price,  # Hold to expiration
                            confidence=confidence,
                            regime=self.gex_summary.get('regime', 'Unknown'),
                            ml_support='N/A',
                            gex_support=support_strike,
                            timeframe='swing'
                        ))

        return signals

    def _detect_pre_breakout(self):
        """
        Detect pre-breakout setups (volatility squeeze)
        Strategy C: Capture big moves with calendar spreads when regime transition is imminent
        """
        signals = []

        if not self.gex_summary or not self.ml_prediction:
            return signals

        ml_direction = self.ml_prediction.get('ensemble', {}).get('direction', 'HOLD')

        # Pre-breakout conditions:
        # 1. ML says HOLD (uncertainty) OR low confidence
        # 2. Tight GEX range (market compressed)
        # 3. Low volume relative to average

        gamma_walls = self.gex_summary.get('gamma_walls', [])
        if len(gamma_walls) >= 2:
            strikes = [w['strike'] for w in gamma_walls[:5]]
            gex_range = max(strikes) - min(strikes)
            gex_range_pct = gex_range / self.current_price

            # Tight range (< 5%)
            if gex_range_pct < 0.05:
                # Check volume
                volume = self.market_data.get('volume', 0)
                avg_volume = volume * 1.2  # Placeholder - ideally use 20-day avg

                # Low volume
                if volume < avg_volume * 0.8:
                    # This is a compression setup
                    confidence = 65

                    # Prefer neutral positioning (straddle or calendar spread)
                    signals.append(RegimeSignal(
                        symbol=self.symbol,
                        signal_type='Volatility Squeeze (Pre-Breakout)',
                        instrument_type='options_monthly',
                        direction='NEUTRAL',
                        entry_price=self.current_price,
                        stop_loss=self.current_price * 0.97,  # 3% stop
                        target=self.current_price * 1.05,  # 5% target (either direction)
                        confidence=confidence,
                        regime=self.gex_summary.get('regime', 'Unknown'),
                        ml_support='Neutral',
                        gex_support=None,
                        timeframe='swing'
                    ))

        return signals

    def get_best_signals(self, max_signals=3):
        """Get top N signals sorted by confidence"""
        if not self.signals:
            return []

        # Sort by confidence
        sorted_signals = sorted(self.signals, key=lambda x: x.confidence, reverse=True)
        return sorted_signals[:max_signals]

    def get_signals_by_instrument(self, instrument_type):
        """Filter signals by instrument type"""
        return [s for s in self.signals if s.instrument_type == instrument_type]

    def get_prop_firm_signals(self):
        """
        Get signals optimized for prop firm trading
        Focus on: high confidence, tight stops, scalp/day timeframes
        """
        prop_signals = [
            s for s in self.signals
            if s.confidence >= 65 and s.timeframe in ['scalp', 'day']
        ]
        return sorted(prop_signals, key=lambda x: x.confidence, reverse=True)


def generate_trade_plan(signal):
    """
    Generate a detailed trade plan from a signal

    Returns:
        Formatted string with entry, exit, and risk management rules
    """
    futures_info = FuturesMapper.get_futures_info(signal.symbol)

    plan = f"""
## 🎯 TRADE PLAN: {signal.signal_type}

**Symbol**: {signal.symbol}
**Direction**: {signal.direction}
**Instrument**: {signal.instrument_type.replace('_', ' ').title()}
**Timeframe**: {signal.timeframe.upper()}
**Confidence**: {signal.confidence:.0f}%

---

### Entry Setup
"""

    if signal.instrument_type == 'futures' and futures_info:
        plan += f"""
**Futures Contract**: {signal.futures_contract} ({futures_info['full_name']})
**Entry Price**: {signal.entry_price:.2f}
**Contract Size**: {futures_info['multiplier']} x index
**Tick Value**: ${futures_info['tick_value']}

**Position Sizing** (Risk 0.5% of account):
- If account = $10,000 → Risk $50
- Stop distance = {abs(signal.entry_price - signal.stop_loss):.2f} points
- Position size = $50 / ({abs(signal.entry_price - signal.stop_loss):.2f} × ${futures_info['tick_value']}) = X contracts
"""
    else:
        plan += f"""
**Entry Price**: ${signal.entry_price:.2f}
**Suggested Strikes**:
"""
        if signal.direction == 'LONG':
            atm = round(signal.entry_price)
            plan += f"  - Buy {atm} Call\n  - Or buy {atm}/{atm+5} Call Spread\n"
        elif signal.direction == 'SHORT':
            atm = round(signal.entry_price)
            plan += f"  - Buy {atm} Put\n  - Or buy {atm}/{atm-5} Put Spread\n"
        else:  # NEUTRAL
            atm = round(signal.entry_price)
            plan += f"  - Iron Condor: {atm-10}/{atm-5} Put Spread + {atm+5}/{atm+10} Call Spread\n"

    plan += f"""
---

### Risk Management
**Stop Loss**: ${signal.stop_loss:.2f} ({abs((signal.stop_loss - signal.entry_price) / signal.entry_price * 100):.1f}% from entry)
**Target**: ${signal.target:.2f} ({abs((signal.target - signal.entry_price) / signal.entry_price * 100):.1f}% from entry)
**Risk/Reward**: {abs((signal.target - signal.entry_price) / (signal.entry_price - signal.stop_loss)):.2f}:1

**Max Loss Per Trade**: 0.5% of account (prop firm safe)
**Exit Rules**:
- Take profit at 50% of target (lock in winners)
- Hard stop at stop loss level (no discretion)
- Exit all positions by 3:50 PM ET (no overnight risk)

---

### Supporting Analysis
**GEX Regime**: {signal.regime}
**ML Prediction**: {signal.ml_support}
**GEX Support/Resistance**: ${signal.gex_support:.2f} (key level)

**Why This Works**:
{_get_signal_rationale(signal)}

---

### Execution Checklist
- [ ] Confirm GEX level is still valid (run scanner again before entry)
- [ ] Check ML prediction hasn't changed (re-run if > 30min old)
- [ ] Set stop loss order IMMEDIATELY after entry
- [ ] Set profit target at 50% gain
- [ ] Set calendar alert for 3:45 PM to exit if still open
- [ ] Log trade in journal: entry time, price, setup, outcome
"""

    return plan


def _get_signal_rationale(signal):
    """Get explanation for why signal is valid"""
    if 'Bullish Trap' in signal.signal_type:
        return "Market is above ZGL (calm regime) but ML predicts drop. This is a regime conflict - dealers think it's stable but fundamentals/technicals suggest weakness. Short with tight stop above recent high."
    elif 'Bearish Trap' in signal.signal_type:
        return "Market is below ZGL (volatile regime) but ML predicts rally. Fear is overdone - dealers are positioned for chaos but ML sees recovery. Long with stop below recent low."
    elif 'GEX Support Break' in signal.signal_type:
        return "Price at major GEX support wall but ML predicts breakdown. If this wall breaks, dealers must sell more which amplifies the move down. High risk/reward setup."
    elif 'GEX Resistance Break' in signal.signal_type:
        return "Price at major GEX resistance wall but ML predicts breakout. If this wall breaks, dealers must buy more which amplifies the move up. High risk/reward setup."
    elif 'Iron Condor' in signal.signal_type:
        return "Strong GEX walls on both sides create a defined range. Dealers will defend these levels by hedging. Sell premium outside the walls and collect theta. Win rate 70-80%."
    elif 'Volatility Squeeze' in signal.signal_type:
        return "Tight GEX range + low volume = compression. Market is coiling for a breakout. Use calendar spreads to capture the move without theta decay."
    else:
        return "Regime analysis suggests high probability setup based on GEX + ML confluence."
