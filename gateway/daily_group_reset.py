"""TODE68 的群聊每日会话边界；不调用 LLM，不发送群消息。"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)
BEIJING = ZoneInfo("Asia/Shanghai")


def reset_window(now: datetime, hour: int) -> str | None:
    """仅在当天五分钟窗口内执行；离线错过窗口时不补做。"""
    local = now.astimezone(BEIJING)
    boundary = local.replace(hour=hour, minute=0, second=0, microsecond=0)
    if boundary <= local < boundary + timedelta(minutes=5):
        return local.date().isoformat()
    return None


def save_receipt(path: Path, receipt: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def profile_prefix(key: str) -> str:
    return ":".join(key.split(":")[:2]) + ":"


def has_live_delegation_for_session(*, session_key: str, parent_session_id: str | None = None) -> bool:
    """Adapter over v1.1.2 ``agent.subagents.background`` (replaces removed ``tools.async_delegation``)."""
    from agent.subagents.background import _LIVE_STATES, list_async_delegations

    for record in list_async_delegations():
        if record.get("status") not in _LIVE_STATES:
            continue
        if session_key and record.get("origin_session_key") == session_key:
            return True
        if parent_session_id and record.get("parent_session_id") == parent_session_id:
            return True
        if session_key and record.get("session_key") == session_key:
            return True
    return False


def profile_busy(runner, keys: list[str]) -> bool:
    """检查真实运行状态；失败按忙碌处理，后台任务不设年龄豁免。"""
    from cron.scheduler import get_running_job_ids
    from terminal_backends.process_registry import process_registry

    # Cron 的进程内运行集合没有 profile 维度，保守保护全部群聊。
    if get_running_job_ids():
        return True
    adapter_lookup = getattr(runner, "_delivery_adapter_for", None) or getattr(runner, "_adapter_for_source", None)
    for key in keys:
        if runner._is_session_running(key):
            return True
        entry = runner.session_store._entries.get(key)
        if entry is None:
            continue
        if entry.active_turn_token or entry.resume_pending or entry.suspended:
            return True
        state = runner._peek_session_state(key)
        if state and (state.conversation.queued_events or state.persistent.approvals):
            return True
        adapter = adapter_lookup(entry.origin) if entry.origin and callable(adapter_lookup) else None
        if adapter and (
            key in getattr(adapter, "_active_sessions", {})
            or key in getattr(adapter, "_pending_messages", {})
        ):
            return True
        if process_registry.has_active_for_session(key, max_active_age=None):
            return True
        if has_live_delegation_for_session(session_key=key, parent_session_id=entry.session_id):
            return True
    return False


async def wait_for_reset(runner, source) -> None:
    gate = getattr(runner, "_daily_group_reset_gates", {}).get(
        runner._session_key_for_source(source)
    )
    if gate is not None:
        await gate.wait()


async def reset_once(runner, receipt_path: Path, now: datetime, hour: int) -> dict:
    day = reset_window(now, hour)
    if day is None:
        return {}
    await runner.async_session_store._ensure_loaded()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}
    if receipt.get("date") != day:
        receipt = {"date": day, "timezone": "Asia/Shanghai", "hour": hour, "sessions": {}}
    gates = runner.__dict__.setdefault("_daily_group_reset_gates", {})
    from gateway.platforms.event import MessageEvent
    from gateway.run import _AGENT_PENDING_SENTINEL, _profile_runtime_scope

    entries = list(runner.session_store._entries.items())
    # 一次快照确定当天忙碌的 profile，不在同轮任务结束后补做其他会话。
    prefixes = {profile_prefix(k) for k, e in entries if e.chat_type in {"group"}}
    busy = set()
    for prefix in prefixes:
        keys = [k for k, _ in entries if k.startswith(prefix)]
        try:
            if profile_busy(runner, keys):
                busy.add(prefix)
        except Exception:
            logger.exception("Daily group reset state check failed; skipping profile")
            busy.add(prefix)
    for key, entry in entries:
        if entry.chat_type not in {"group"} or key in receipt["sessions"]:
            continue
        if entry.origin is None or entry.origin.chat_type not in {"group"}:
            receipt["sessions"][key] = "skipped_missing_origin"
            save_receipt(receipt_path, receipt)
            continue
        prefix = profile_prefix(key)
        keys = [k for k, _ in entries if k.startswith(prefix)]
        try:
            is_busy = prefix in busy or profile_busy(runner, keys)
        except Exception:
            is_busy = True
            logger.exception("Daily group reset recheck failed; skipping profile")
        if is_busy:
            busy.add(prefix)
            receipt["sessions"][key] = "skipped_busy"
            save_receipt(receipt_path, receipt)
            continue
        # 已在今日手动 /new 或今天才创建的会话无需再次重置。
        created = entry.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        boundary = now.astimezone(BEIJING).replace(hour=hour, minute=0, second=0, microsecond=0)
        if created >= boundary:
            receipt["sessions"][key] = "already_fresh"
            save_receipt(receipt_path, receipt)
            continue
        # 在任何 await 前发布保护；先持久化执行意图，崩溃后也不重复 reset。
        receipt["sessions"][key] = "attempted"
        save_receipt(receipt_path, receipt)
        gate = asyncio.Event()
        gates[key] = gate
        runner._running_agents[key] = _AGENT_PENDING_SENTINEL
        try:
            event = MessageEvent(text="/new", source=entry.origin)
            event._scheduled_daily_reset = True
            home = runner._resolve_profile_home_for_source(entry.origin)
            with _profile_runtime_scope(home):
                await runner._handle_reset_command(event)
            receipt["sessions"][key] = "reset"
        except Exception:
            receipt["sessions"][key] = "failed"
            logger.exception("Daily group reset failed")
        finally:
            runner._release_running_agent_state(key)
            gates.pop(key, None)
            gate.set()
            save_receipt(receipt_path, receipt)
    logger.info(
        "Daily group reset date=%s results=%s",
        day,
        {
            s: list(receipt["sessions"].values()).count(s)
            for s in set(receipt["sessions"].values())
        },
    )
    return receipt


def start(runner) -> None:
    raw = os.getenv("HERMES_GROUP_DAILY_RESET_HOUR")
    if raw is None:
        return
    hour = int(raw)
    if not 0 <= hour <= 23:
        raise ValueError("HERMES_GROUP_DAILY_RESET_HOUR must be 0..23")
    from gateway.config import SessionResetPolicy

    # 本机制拥有群聊会话边界，关闭原生群聊过期重置，防止忙碌后补做。
    for kind in ("group",):
        runner.config.reset_by_type[kind] = SessionResetPolicy(mode="none")
    if runner.config.reset_by_platform:
        raise ValueError("Daily group reset requires no platform reset overrides")
    home = Path(runner._multiplex_primary_home)
    receipt_path = home / "state" / "daily-group-reset.json"

    async def watcher():
        while runner._running:
            try:
                now = datetime.now(BEIJING)
                if reset_window(now, hour):
                    await reset_once(runner, receipt_path, now, hour)
            except Exception:
                logger.exception("Daily group reset watcher failed")
            await asyncio.sleep(30)

    runner._spawn_supervised(watcher, "daily_group_reset")
    logger.info(
        "Daily group reset enabled: %02d:00 Asia/Shanghai; groups only; busy skips day",
        hour,
    )
