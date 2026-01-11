import unittest
import os
import shutil
from datetime import date
import sys

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prop_firm_tracker import PropFirmTracker, PropFirmRules

class TestPropFirmTracker(unittest.TestCase):
    
    def setUp(self):
        self.test_file = 'test_prop_tracker.json'
        # Clean up before test
        if os.path.exists(self.test_file):
            os.remove(self.test_file)
            
        self.tracker = PropFirmTracker(
            firm_name='FundMyFutures', 
            phase='phase_1', 
            storage_file=self.test_file
        )

    def tearDown(self):
        # Clean up after test
        if os.path.exists(self.test_file):
            os.remove(self.test_file)

    def test_initial_state(self):
        self.assertEqual(self.tracker.account_size, 50000)
        self.assertEqual(self.tracker.current_balance, 50000)
        self.assertEqual(self.tracker.daily_pnl, 0)
        self.assertEqual(self.tracker.total_pnl, 0)

    def test_daily_loss_limit(self):
        # FundMyFutures Phase 1 Max Daily Loss is $1000
        
        # Test 1: Small loss (allowed)
        can_trade, msg = self.tracker.can_take_trade(500)
        self.assertTrue(can_trade)
        
        self.tracker.log_trade(
            symbol='ES', direction='LONG', 
            entry_price=4000, exit_price=3990, quantity=1, 
            instrument_type='futures'
        )
        # ES multiplier is 50, so 10 points * 50 = $500 loss
        self.assertEqual(self.tracker.daily_pnl, -500)
        
        # Test 2: Another small loss (allowed)
        can_trade, msg = self.tracker.can_take_trade(400)
        self.assertTrue(can_trade)
        
        # Test 3: Big loss exceeding limit (should be blocked by check)
        can_trade, msg = self.tracker.can_take_trade(600)
        self.assertFalse(can_trade)
        self.assertIn("Would exceed daily loss limit", msg)

    def test_breach_detection(self):
        # Simulate a breach
        self.tracker.log_trade(
            symbol='ES', direction='LONG', 
            entry_price=4000, exit_price=3970, quantity=1, 
            instrument_type='futures'
        )
        # Loss = 30 * 50 = $1500 (Limit is $1000)
        
        violation = self.tracker._check_violations()
        self.assertTrue(violation['violated'])
        self.assertEqual(violation['rule'], 'Daily Loss Limit')

    def test_profit_target_tracking(self):
        # Target is $3000
        
        # Win $2000
        self.tracker.log_trade(
            symbol='ES', direction='LONG', 
            entry_price=4000, exit_price=4040, quantity=1, 
            instrument_type='futures'
        )
        # 40 * 50 = $2000
        
        stats = self.tracker.get_evaluation_progress()
        self.assertAlmostEqual(stats['profit_progress_pct'], 66.66, places=1)
        self.assertFalse(stats['evaluation_passed']) # Needs min days too
        
if __name__ == '__main__':
    unittest.main()
