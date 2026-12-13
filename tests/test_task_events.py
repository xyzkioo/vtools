import unittest
from unittest.mock import patch

from vtools_ui.webapp import tasks


class TaskEventTests(unittest.TestCase):
    def test_busy_task_does_not_prepare_another_command(self):
        manager = tasks.TaskManager()
        manager._state = {"id": "current", "status": "running"}
        with patch.object(tasks, "build_command") as build, self.assertRaisesRegex(RuntimeError, "已有任务"):
            manager.start({})
        build.assert_not_called()

    def test_poll_keeps_its_own_events_when_next_run_starts(self):
        manager = tasks.TaskManager()
        manager._state = {"id": "old", "status": "running"}

        def switch_run(_timeout):
            manager._emit("state", {"id": "old", "status": "succeeded"})
            manager._state = {"id": "new", "status": "running"}
            manager._events = []
            manager._emit("state", manager.state())

        with patch.object(manager._lock, "wait", side_effect=switch_run):
            events, done = manager.events_after(0, run_id="old")
        self.assertTrue(done)
        self.assertEqual([e["payload"]["id"] for e in events], ["old"])
        with self.assertRaisesRegex(ValueError, "任务不存在"):
            manager.events_after(0, run_id="old")
