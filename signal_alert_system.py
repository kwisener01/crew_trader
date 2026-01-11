"""
Signal Alert System
Monitors for new trading signals and sends notifications
"""

import pandas as pd
from datetime import datetime, timedelta
import json
import os
from gex_regime_scanner import GEXRegimeScanner


class SignalAlert:
    """Represents a trading signal alert"""

    def __init__(self, signal, timestamp=None):
        self.signal = signal
        self.timestamp = timestamp or datetime.now()
        self.alert_id = f"{signal.symbol}_{signal.signal_type}_{self.timestamp.strftime('%Y%m%d_%H%M%S')}"
        self.acknowledged = False

    def to_dict(self):
        """Convert alert to dictionary"""
        return {
            'alert_id': self.alert_id,
            'timestamp': self.timestamp.isoformat(),
            'symbol': self.signal.symbol,
            'signal_type': self.signal.signal_type,
            'direction': self.signal.direction,
            'confidence': self.signal.confidence,
            'instrument_type': self.signal.instrument_type,
            'entry_price': self.signal.entry_price,
            'stop_loss': self.signal.stop_loss,
            'target': self.signal.target,
            'futures_contract': self.signal.futures_contract,
            'acknowledged': self.acknowledged
        }


class SignalAlertManager:
    """
    Manages signal alerts and notifications
    Monitors for new high-probability signals and alerts the user
    """

    def __init__(self, storage_file='signal_alerts.json'):
        """
        Args:
            storage_file: JSON file to persist alerts
        """
        self.storage_file = storage_file
        self.active_alerts = []
        self.alert_history = []
        self.last_scan_time = None
        self.scan_interval_minutes = 15  # Default: scan every 15 minutes

        # Alert filters
        self.min_confidence = 65
        self.alert_instruments = ['all']  # or ['futures', 'options_0dte', etc.]
        self.alert_directions = ['all']  # or ['LONG', 'SHORT', 'NEUTRAL']
        self.monitored_symbols = []  # Empty = monitor all

        # Load existing alerts
        self._load_alerts()

    def _load_alerts(self):
        """Load alerts from storage file"""
        if os.path.exists(self.storage_file):
            try:
                with open(self.storage_file, 'r') as f:
                    data = json.load(f)
                    self.alert_history = data.get('history', [])
                    self.last_scan_time = data.get('last_scan_time')
                    if self.last_scan_time:
                        self.last_scan_time = datetime.fromisoformat(self.last_scan_time)
            except Exception as e:
                print(f"Error loading alerts: {e}")

    def _save_alerts(self):
        """Save alerts to storage file"""
        data = {
            'history': self.alert_history,
            'last_scan_time': self.last_scan_time.isoformat() if self.last_scan_time else None,
            'last_updated': datetime.now().isoformat()
        }
        try:
            with open(self.storage_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving alerts: {e}")

    def should_scan(self):
        """Check if it's time to scan for new signals"""
        if not self.last_scan_time:
            return True

        time_since_scan = datetime.now() - self.last_scan_time
        return time_since_scan.total_seconds() / 60 >= self.scan_interval_minutes

    def set_scan_interval(self, minutes):
        """Set the scan interval in minutes"""
        self.scan_interval_minutes = minutes

    def set_filters(self, min_confidence=65, instruments=None, directions=None, symbols=None):
        """
        Set alert filters

        Args:
            min_confidence: Minimum confidence percentage
            instruments: List of instrument types or 'all'
            directions: List of directions or 'all'
            symbols: List of symbols to monitor (empty = all)
        """
        self.min_confidence = min_confidence
        self.alert_instruments = instruments or ['all']
        self.alert_directions = directions or ['all']
        self.monitored_symbols = symbols or []

    def check_for_signals(self, symbol, current_price, gex_summary, ml_prediction, market_data):
        """
        Scan for new signals for a specific symbol

        Args:
            symbol: Ticker symbol
            current_price: Current price
            gex_summary: GEX analysis summary
            ml_prediction: ML prediction result
            market_data: Market data dict

        Returns:
            List of new SignalAlert objects
        """
        # Check if should monitor this symbol
        if self.monitored_symbols and symbol not in self.monitored_symbols:
            return []

        # Create scanner
        scanner = GEXRegimeScanner(
            symbol=symbol,
            current_price=current_price,
            gex_summary=gex_summary,
            ml_prediction=ml_prediction,
            market_data=market_data
        )

        # Scan for signals
        signals = scanner.scan()

        # Filter signals
        new_alerts = []
        for signal in signals:
            # Apply filters
            if signal.confidence < self.min_confidence:
                continue

            if 'all' not in self.alert_instruments and signal.instrument_type not in self.alert_instruments:
                continue

            if 'all' not in self.alert_directions and signal.direction not in self.alert_directions:
                continue

            # Check if this is a duplicate (same signal in last 30 minutes)
            is_duplicate = False
            for alert in self.active_alerts:
                if (alert.signal.symbol == signal.symbol and
                    alert.signal.signal_type == signal.signal_type and
                    alert.signal.direction == signal.direction and
                    (datetime.now() - alert.timestamp).total_seconds() / 60 < 30):
                    is_duplicate = True
                    break

            if not is_duplicate:
                alert = SignalAlert(signal)
                new_alerts.append(alert)
                self.active_alerts.append(alert)

                # Add to history
                self.alert_history.append(alert.to_dict())

        # Update scan time
        self.last_scan_time = datetime.now()
        self._save_alerts()

        return new_alerts

    def get_active_alerts(self, acknowledged_filter=None):
        """
        Get active alerts

        Args:
            acknowledged_filter: None (all), True (only acknowledged), False (only unacknowledged)

        Returns:
            List of SignalAlert objects
        """
        if acknowledged_filter is None:
            return self.active_alerts

        return [a for a in self.active_alerts if a.acknowledged == acknowledged_filter]

    def acknowledge_alert(self, alert_id):
        """Mark an alert as acknowledged"""
        for alert in self.active_alerts:
            if alert.alert_id == alert_id:
                alert.acknowledged = True

                # Update in history
                for hist_alert in self.alert_history:
                    if hist_alert['alert_id'] == alert_id:
                        hist_alert['acknowledged'] = True
                        break

                self._save_alerts()
                return True
        return False

    def clear_old_alerts(self, hours=24):
        """
        Remove alerts older than specified hours

        Args:
            hours: Age threshold in hours
        """
        cutoff = datetime.now() - timedelta(hours=hours)
        self.active_alerts = [
            a for a in self.active_alerts
            if a.timestamp > cutoff
        ]
        self._save_alerts()

    def get_alert_summary(self):
        """Get summary statistics for alerts"""
        total_alerts = len(self.active_alerts)
        unacknowledged = len([a for a in self.active_alerts if not a.acknowledged])

        # Group by signal type
        signal_types = {}
        for alert in self.active_alerts:
            sig_type = alert.signal.signal_type
            signal_types[sig_type] = signal_types.get(sig_type, 0) + 1

        # Group by direction
        directions = {'LONG': 0, 'SHORT': 0, 'NEUTRAL': 0}
        for alert in self.active_alerts:
            directions[alert.signal.direction] = directions.get(alert.signal.direction, 0) + 1

        # Average confidence
        avg_confidence = sum(a.signal.confidence for a in self.active_alerts) / total_alerts if total_alerts > 0 else 0

        return {
            'total_alerts': total_alerts,
            'unacknowledged': unacknowledged,
            'signal_types': signal_types,
            'directions': directions,
            'avg_confidence': avg_confidence,
            'last_scan': self.last_scan_time,
            'next_scan': self.last_scan_time + timedelta(minutes=self.scan_interval_minutes) if self.last_scan_time else None
        }

    def get_high_priority_alerts(self, min_confidence=75):
        """
        Get high priority alerts (high confidence, unacknowledged)

        Args:
            min_confidence: Minimum confidence for high priority

        Returns:
            List of high priority alerts
        """
        return [
            a for a in self.active_alerts
            if not a.acknowledged and a.signal.confidence >= min_confidence
        ]

    def format_alert_message(self, alert):
        """
        Format alert as readable message

        Args:
            alert: SignalAlert object

        Returns:
            Formatted string
        """
        signal = alert.signal

        msg = f"""
🚨 NEW SIGNAL ALERT

Symbol: {signal.symbol}
Signal: {signal.signal_type}
Direction: {signal.direction}
Confidence: {signal.confidence:.0f}%

Trade Details:
- Instrument: {signal.instrument_type.replace('_', ' ').title()}
- Entry: ${signal.entry_price:.2f}
- Stop Loss: ${signal.stop_loss:.2f}
- Target: ${signal.target:.2f}
- Risk/Reward: {abs((signal.target - signal.entry_price) / (signal.entry_price - signal.stop_loss)):.2f}:1
"""

        if signal.futures_contract:
            msg += f"- Futures: {signal.futures_contract}\n"

        msg += f"\nGenerated: {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}\n"

        return msg

    def export_alerts_to_csv(self, filename='signal_alerts.csv'):
        """Export alert history to CSV"""
        if not self.alert_history:
            return False

        df = pd.DataFrame(self.alert_history)
        df.to_csv(filename, index=False)
        return True

    def get_alert_performance_stats(self):
        """
        Analyze historical alert performance
        (Requires manual input of actual trade outcomes)
        """
        if not self.alert_history:
            return {}

        total = len(self.alert_history)
        by_signal_type = {}
        by_confidence_range = {
            '65-70%': 0,
            '70-75%': 0,
            '75-80%': 0,
            '80%+': 0
        }

        for alert in self.alert_history:
            # Count by signal type
            sig_type = alert['signal_type']
            by_signal_type[sig_type] = by_signal_type.get(sig_type, 0) + 1

            # Count by confidence range
            conf = alert['confidence']
            if conf < 70:
                by_confidence_range['65-70%'] += 1
            elif conf < 75:
                by_confidence_range['70-75%'] += 1
            elif conf < 80:
                by_confidence_range['75-80%'] += 1
            else:
                by_confidence_range['80%+'] += 1

        return {
            'total_alerts_generated': total,
            'by_signal_type': by_signal_type,
            'by_confidence_range': by_confidence_range
        }


class AlertNotifier:
    """
    Handles different notification methods for alerts
    """

    @staticmethod
    def send_desktop_notification(title, message):
        """
        Send desktop notification (Windows/Mac/Linux)

        Args:
            title: Notification title
            message: Notification message
        """
        try:
            # Try plyer for cross-platform notifications
            from plyer import notification
            notification.notify(
                title=title,
                message=message,
                app_name='XSP Alpha Council',
                timeout=10
            )
            return True
        except ImportError:
            # Fallback: try Windows toast
            try:
                from win10toast import ToastNotifier
                toaster = ToastNotifier()
                toaster.show_toast(
                    title,
                    message,
                    duration=10,
                    threaded=True
                )
                return True
            except:
                # No notification library available
                return False

    @staticmethod
    def send_email_alert(email, subject, body):
        """
        Send email alert (requires email configuration)

        Args:
            email: Recipient email
            subject: Email subject
            body: Email body

        Note: Requires SMTP configuration
        """
        # Placeholder - would need SMTP configuration
        # import smtplib
        # from email.mime.text import MIMEText
        # Implementation depends on email provider
        pass

    @staticmethod
    def send_webhook_alert(webhook_url, data):
        """
        Send alert to webhook (Generic)

        Args:
            webhook_url: Webhook URL
            data: Data to send (dict)
        """
        try:
            import requests
            response = requests.post(webhook_url, json=data)
            return response.status_code == 200
        except Exception as e:
            print(f"Webhook error: {e}")
            return False

    @staticmethod
    def send_slack_alert(webhook_url, alert_message, alert_data=None):
        """
        Send formatted alert to Slack

        Args:
            webhook_url: Slack Incoming Webhook URL
            alert_message: Main text message
            alert_data: Optional dict with detailed data for fields
        """
        try:
            import requests
            
            payload = {
                "text": alert_message,
                "blocks": [
                    {
                        "type": "header",
                        "text": {
                            "type": "plain_text",
                            "text": "🚨 New Signal Alert",
                            "emoji": True
                        }
                    },
                    {
                        "type": "section",
                        "text": {
                            "type": "mrkdwn",
                            "text": alert_message
                        }
                    }
                ]
            }
            
            # Add detailed fields if data provided
            if alert_data:
                fields = []
                for k, v in alert_data.items():
                    if k not in ['timestamp', 'alert_id', 'acknowledged']:
                        fields.append({
                            "type": "mrkdwn",
                            "text": f"*{k.replace('_', ' ').title()}:*\n{v}"
                        })
                
                # Slack allows max 10 fields per section
                if fields:
                    # Chunk fields if needed or just take first 10
                    payload["blocks"].append({
                        "type": "section",
                        "fields": fields[:10]
                    })

            response = requests.post(webhook_url, json=payload)
            return response.status_code == 200
            
        except Exception as e:
            print(f"Slack webhook error: {e}")
            return False
