from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector import MatchResult
from shutdown_countdown import ShutdownCountdown
from ui_tray import TrayApp


class ShutdownCountdownTests(unittest.TestCase):
    def setUp(self):
        self.countdown = ShutdownCountdown()
        command = patch.object(self.countdown, "_run_windows_command")
        self.command = command.start()
        self.addCleanup(command.stop)

    def test_schedules_once_per_session_and_can_be_cancelled(self):
        with patch("shutdown_countdown.monotonic", return_value=100):
            deadline = self.countdown.schedule()
            self.assertEqual(self.countdown.remaining_seconds(deadline), 300)
        self.assertEqual(self.command.call_args.args[:3], ("/s", "/t", "300"))

        with patch("shutdown_countdown.monotonic", return_value=160):
            self.assertEqual(self.countdown.remaining_seconds(deadline), 240)
            self.assertIsNone(self.countdown.schedule())
            self.assertTrue(self.countdown.cancel(deadline))
            self.command.assert_called_with("/a")
            self.assertIsNone(self.countdown.remaining_seconds(deadline))
            self.assertIsNone(self.countdown.schedule())
            self.assertEqual(self.command.call_count, 2)

            self.countdown.start_session()
            new_deadline = self.countdown.schedule()
            self.assertIsNotNone(new_deadline)
            self.assertFalse(self.countdown.cancel(deadline))

    def test_restart_detection_keeps_an_active_windows_countdown(self):
        with patch("shutdown_countdown.monotonic", return_value=100):
            deadline = self.countdown.schedule()
            self.countdown.start_session()
            self.assertIsNone(self.countdown.schedule())
            self.assertEqual(self.countdown.remaining_seconds(deadline), 300)
        self.command.assert_called_once()

    def test_cancel_failure_keeps_countdown_available_for_retry(self):
        with patch("shutdown_countdown.monotonic", return_value=100):
            deadline = self.countdown.schedule()
            self.command.side_effect = subprocess.CalledProcessError(5, "shutdown")
            with self.assertRaises(subprocess.CalledProcessError):
                self.countdown.cancel(deadline)
            self.assertEqual(self.countdown.remaining_seconds(deadline), 300)

    def test_expired_countdown_cannot_abort_a_later_windows_shutdown(self):
        with patch("shutdown_countdown.monotonic", return_value=100):
            deadline = self.countdown.schedule()
        with patch("shutdown_countdown.monotonic", return_value=401):
            self.assertIsNone(self.countdown.remaining_seconds(deadline))
            self.assertFalse(self.countdown.cancel())
        self.command.assert_called_once()


class BlockingModeTests(unittest.TestCase):
    def setUp(self):
        self.app = TrayApp.__new__(TrayApp)
        self.app._detector = Mock()
        self.app._detector.is_running.return_value = True
        self.app._notifier = Mock()
        self.app._dlg = Mock()
        self.app._shutdown = Mock()
        self.result = MatchResult(label="撤离成功", template_id="delta_success", score=0.99)

    def test_reminder_mode_only_runs_normal_notification(self):
        self.app._reminder_mode = "remind"
        self.app._on_match(self.result)
        self.app._notifier.notify.assert_called_once_with(self.result)
        self.app._shutdown.schedule.assert_not_called()

    def test_blocking_mode_uses_shutdown_popup_and_explicit_cancel(self):
        self.app._reminder_mode = "block"
        self.app._shutdown.schedule.side_effect = (400.0, None)
        self.app._shutdown.remaining_seconds.return_value = 240
        self.app._shutdown.cancel.return_value = True
        self.app._on_match(self.result)
        self.app._on_match(self.result)
        self.app._dlg.show_shutdown_alert.assert_called_once()
        self.app._notifier.notify.assert_not_called()
        self.app._notifier.play_sound.assert_called_once()
        popup = self.app._dlg.show_shutdown_alert.call_args.kwargs
        self.assertEqual(popup["remaining_seconds"](), 240)
        self.assertTrue(popup["cancel"]())
        self.app._shutdown.cancel.assert_called_once_with(400.0)

    def test_blocking_mode_preview_never_schedules_shutdown(self):
        self.app._reminder_mode = "block"
        self.app._action_test_notify(None, None)
        self.app._dlg.show_shutdown_alert.assert_called_once_with()
        self.app._shutdown.schedule.assert_not_called()

    def test_schedule_failure_reports_error_without_countdown_popup(self):
        self.app._reminder_mode = "block"
        self.app._shutdown.schedule.side_effect = OSError()
        self.app._on_match(self.result)
        self.app._dlg.show_alert.assert_called_once()
        self.app._dlg.show_shutdown_alert.assert_not_called()
