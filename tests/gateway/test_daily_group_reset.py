"""Verify TODE68 daily group reset on v1.1.2 real SessionStore and /new path."""
import asyncio
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from gateway import daily_group_reset as daily
from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource


class DailyResetTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        plugins_dir = str(Path(__file__).resolve().parents[2] / "deploy" / "tode68" / "plugins")
        self.env = patch.dict(
            os.environ,
            {
                "HERMES_HOME": str(self.home),
                "HERMES_BUNDLED_PLUGINS": plugins_dir,
                "HERMES_BUNDLED_EAGER_PLUGINS": "feishu,hermes-lark-streaming",
            },
        )
        self.env.start()
        from hermes_cli.plugins import discover_plugins

        discover_plugins()
        Platform("feishu")
        self.runner = GatewayRunner(GatewayConfig(sessions_dir=self.home / "sessions"))
        self.runner._multiplex_primary_home = self.home
        self.now = datetime(2026, 9, 27, 4, 0, tzinfo=daily.BEIJING)
        self.receipt = self.home / "state" / "daily-group-reset.json"
        self.group = SessionSource(
            platform=Platform("feishu"), chat_type="group", chat_id="test-group", user_id="test-user"
        )
        self.dm = SessionSource(
            platform=Platform("feishu"), chat_type="dm", chat_id="test-dm", user_id="test-user"
        )
        self.group_entry = self.runner.session_store.get_or_create_session(self.group)
        self.dm_entry = self.runner.session_store.get_or_create_session(self.dm)
        self.group_entry.created_at = (
            (self.now - timedelta(days=1)).astimezone(timezone.utc).replace(tzinfo=None)
        )
        self.key = self.group_entry.session_key
        self.runner._reset_notice_session_info = lambda source: ""

    async def asyncTearDown(self):
        store = self.runner.session_store
        if getattr(store, "_db", None) is not None:
            store._db.close()
        for handle in list(getattr(store, "_db_handles", {}).values()):
            close_fn = getattr(handle, "close", None)
            if callable(close_fn):
                close_fn()
        self.env.stop()
        self.tmp.cleanup()

    async def run_reset(self, busy=False, now=None):
        with patch.object(daily, "profile_busy", return_value=busy):
            return await daily.reset_once(self.runner, self.receipt, now or self.now, 4)

    def test_beijing_window_under_utc_host(self):
        self.assertEqual(daily.reset_window(datetime(2026, 9, 26, 20, 0, tzinfo=timezone.utc), 4), "2026-09-27")
        self.assertIsNone(daily.reset_window(self.now - timedelta(seconds=1), 4))
        self.assertIsNone(daily.reset_window(self.now + timedelta(minutes=5), 4))

    async def test_real_new_rotates_group_preserves_dm_history_and_once(self):
        old = self.group_entry.session_id
        dm_id = self.dm_entry.session_id
        result = await self.run_reset()
        self.assertEqual(result["sessions"][self.key], "reset")
        current = self.runner.session_store._entries[self.key]
        self.assertNotEqual(current.session_id, old)
        self.assertTrue(current.is_fresh_reset)
        self.assertEqual(self.runner.session_store._entries[self.dm_entry.session_key].session_id, dm_id)
        result = await self.run_reset()
        self.assertEqual(self.runner.session_store._entries[self.key].session_id, current.session_id)
        persistence = self.runner.session_store._scoped_persistence()
        self.assertEqual(persistence.sessions.get(old).end_reason, "session_reset")
        self.assertIsNotNone(persistence.sessions.get(current.session_id))

    async def test_busy_skips_day_even_after_task_finishes_and_restart(self):
        old = self.group_entry.session_id
        result = await self.run_reset(busy=True)
        self.assertEqual(result["sessions"][self.key], "skipped_busy")
        await self.run_reset(busy=False, now=self.now + timedelta(minutes=1))
        self.assertEqual(self.runner.session_store._entries[self.key].session_id, old)
        result = await self.run_reset(now=self.now + timedelta(days=1))
        self.assertEqual(result["sessions"][self.key], "reset")

    async def test_missed_window_does_not_catch_up(self):
        self.assertEqual(await self.run_reset(now=self.now + timedelta(hours=1)), {})
        self.assertFalse(self.receipt.exists())

    async def test_busy_probe_failure_skips(self):
        with patch.object(daily, "profile_busy", side_effect=RuntimeError("probe failed")):
            result = await daily.reset_once(self.runner, self.receipt, self.now, 4)
        self.assertEqual(result["sessions"][self.key], "skipped_busy")

    async def test_incoming_waits_and_background_claim_is_refused(self):
        gate = asyncio.Event()
        self.runner._daily_group_reset_gates = {self.key: gate}
        waiter = asyncio.create_task(daily.wait_for_reset(self.runner, self.group))
        await asyncio.sleep(0)
        self.assertFalse(waiter.done())
        lease, message = self.runner._claim_active_session_slot(self.key, self.group)
        self.assertIsNone(lease)
        self.assertTrue(message)
        gate.set()
        await waiter

    async def test_attempt_receipt_prevents_retry_after_crash(self):
        daily.save_receipt(self.receipt, {"date": "2026-09-27", "sessions": {self.key: "attempted"}})
        old = self.group_entry.session_id
        await self.run_reset()
        self.assertEqual(self.runner.session_store._entries[self.key].session_id, old)

    async def test_reset_in_progress_holds_sentinel_until_native_new_completes(self):
        entered, release = asyncio.Event(), asyncio.Event()
        original = self.runner._handle_reset_command

        async def slow_reset(event):
            entered.set()
            await release.wait()
            return await original(event)

        self.runner._handle_reset_command = slow_reset
        task = asyncio.create_task(self.run_reset())
        await entered.wait()
        self.assertTrue(self.runner._is_session_running(self.key))
        incoming = asyncio.create_task(daily.wait_for_reset(self.runner, self.group))
        await asyncio.sleep(0)
        self.assertFalse(incoming.done())
        release.set()
        await task
        await incoming
        self.assertFalse(self.runner._is_session_running(self.key))
        self.assertFalse(self.runner._daily_group_reset_gates)

    async def test_new_profiles_are_covered_and_busy_profile_is_isolated(self):
        self.runner.config.multiplex_profiles = True
        other = SessionSource(
            platform=Platform("feishu"),
            chat_type="group",
            chat_id="other-group",
            user_id="test-user",
            profile="other",
        )
        home = self.home / "profiles" / "other"
        home.mkdir(parents=True)
        self.runner._resolve_profile_home_for_source = lambda src: home if src.profile else self.home
        from gateway.run import _profile_runtime_scope

        with _profile_runtime_scope(home):
            entry = self.runner.session_store.get_or_create_session(other)
            entry.created_at = self.group_entry.created_at
        old = entry.session_id
        self.runner._running_agents[self.key] = object()

        def busy(runner, keys):
            return self.key in keys

        with patch.object(daily, "profile_busy", side_effect=busy):
            result = await daily.reset_once(self.runner, self.receipt, self.now, 4)
        self.assertEqual(result["sessions"][self.key], "skipped_busy")
        self.assertEqual(result["sessions"][entry.session_key], "reset")
        self.assertNotEqual(self.runner.session_store._entries[entry.session_key].session_id, old)
        self.runner._release_running_agent_state(self.key)

    async def test_actual_busy_registry_foreground_background_and_children(self):
        with (
            patch("cron.scheduler.get_running_job_ids", return_value=set()),
            patch("terminal_backends.process_registry.process_registry.has_active_for_session", return_value=False) as process,
            patch.object(daily, "has_live_delegation_for_session", return_value=False) as children,
        ):
            self.assertFalse(daily.profile_busy(self.runner, [self.key]))
            process.return_value = True
            self.assertTrue(daily.profile_busy(self.runner, [self.key]))
            self.assertIsNone(process.call_args.kwargs["max_active_age"])
            process.return_value = False
            children.return_value = True
            self.assertTrue(daily.profile_busy(self.runner, [self.key]))
            children.return_value = False
            self.runner._running_agents[self.key] = object()
            self.assertTrue(daily.profile_busy(self.runner, [self.key]))
            self.runner._release_running_agent_state(self.key)
        with patch("cron.scheduler.get_running_job_ids", return_value={"job"}):
            self.assertTrue(daily.profile_busy(self.runner, [self.key]))

    async def test_start_spawns_supervised_watcher_and_validates_hour(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HERMES_GROUP_DAILY_RESET_HOUR", None)
            with patch.object(self.runner, "_spawn_supervised") as spawn:
                daily.start(self.runner)
                spawn.assert_not_called()
        with patch.dict(os.environ, {"HERMES_GROUP_DAILY_RESET_HOUR": "24"}):
            with self.assertRaises(ValueError):
                daily.start(self.runner)
        with patch.dict(os.environ, {"HERMES_GROUP_DAILY_RESET_HOUR": "4"}):
            with patch.object(self.runner, "_spawn_supervised") as spawn:
                daily.start(self.runner)
                spawn.assert_called_once()
                watcher_fn, name = spawn.call_args.args
                self.assertEqual(name, "daily_group_reset")
                self.assertTrue(callable(watcher_fn))
                self.runner._running = False
                await watcher_fn()
