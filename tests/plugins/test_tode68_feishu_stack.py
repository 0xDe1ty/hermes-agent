"""Verify TODE68 Feishu 2.1.3 + hermes-lark-streaming 0.15.0 joint stack."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from hermes_cli.plugins_discovery import ManifestGate, gate_manifest
from hermes_cli.plugins_manifest import parse_manifest_file, resolve_plugin_load_order

ROOT = Path(__file__).resolve().parents[2]
BUNDLED_DIR = ROOT / "deploy" / "tode68" / "plugins"


def _ensure_stack_loaded():
    os.environ.setdefault("HERMES_BUNDLED_PLUGINS", str(BUNDLED_DIR))
    os.environ.setdefault("HERMES_BUNDLED_EAGER_PLUGINS", "feishu,hermes-lark-streaming")
    from hermes_cli.plugins import discover_plugins

    discover_plugins()


def _find_feishu_adapter_module():
    for name in sorted(sys.modules):
        if name.startswith("hermes_plugins.feishu") and hasattr(sys.modules[name], "FeishuAdapter"):
            return sys.modules[name]
    raise AssertionError("feishu plugin adapter module not loaded")


def test_eager_bundled_env_loads_feishu_before_streaming(monkeypatch):
    feishu_manifest = parse_manifest_file(BUNDLED_DIR / "feishu" / "plugin.yaml", BUNDLED_DIR / "feishu", "bundled", "feishu")
    stream_manifest = parse_manifest_file(
        BUNDLED_DIR / "hermes-lark-streaming" / "plugin.yaml",
        BUNDLED_DIR / "hermes-lark-streaming",
        "bundled",
        "hermes-lark-streaming",
    )

    monkeypatch.delenv("HERMES_BUNDLED_EAGER_PLUGINS", raising=False)
    assert gate_manifest(feishu_manifest, set(), set()) == ManifestGate("defer")
    assert gate_manifest(stream_manifest, set(), set()) == ManifestGate("defer")

    monkeypatch.setenv("HERMES_BUNDLED_EAGER_PLUGINS", "feishu,hermes-lark-streaming")
    assert gate_manifest(feishu_manifest, set(), set()) == ManifestGate("load")
    assert gate_manifest(stream_manifest, set(), set()) == ManifestGate("load")

    order = resolve_plugin_load_order(
        {"hermes-lark-streaming": stream_manifest, "feishu": feishu_manifest}
    )
    assert order == ["feishu", "hermes-lark-streaming"]


def test_eager_bundled_suppresses_left_core_and_default_plugin_shadowing(tmp_path, monkeypatch):
    from hermes_cli.default_plugins import _core_still_ships
    from hermes_cli.left_core_migration.homes import plugin_present

    entry = SimpleNamespace(category="platform", name="feishu")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(BUNDLED_DIR))

    monkeypatch.delenv("HERMES_BUNDLED_EAGER_PLUGINS", raising=False)
    assert plugin_present("feishu", tmp_path) is False
    assert _core_still_ships(entry) is False

    monkeypatch.setenv("HERMES_BUNDLED_EAGER_PLUGINS", "feishu,hermes-lark-streaming")
    assert plugin_present("feishu", tmp_path) is True
    assert _core_still_ships(entry) is True


def test_joint_inheritance_panel_collapsed_and_core_ships_false():
    _ensure_stack_loaded()
    feishu_mod = _find_feishu_adapter_module()
    register_mod = sys.modules[feishu_mod.__package__ + ".register"]
    assert register_mod.core_ships_feishu() is False

    sys.path.insert(0, str(BUNDLED_DIR / "hermes-lark-streaming"))
    try:
        from hermes_lark_streaming.adapter import FeishuStreamingAdapter
        from hermes_lark_streaming.config import Config
    finally:
        sys.path.pop(0)

    assert issubclass(FeishuStreamingAdapter, feishu_mod.FeishuAdapter)
    assert hasattr(feishu_mod.FeishuAdapter, "_should_refetch_interactive_message")
    assert hasattr(feishu_mod.FeishuAdapter, "_should_prefer_fetched_message")
    assert Config(Path("/tmp/nonexistent-hermes-config")).panel_expanded is False


def test_feishu_helpers_coerce_retry_and_interactive_refetch():
    _ensure_stack_loaded()
    mod = _find_feishu_adapter_module()

    assert mod._coerce_required_float("30.5", default=10.0, min_value=1.0, max_value=60.0) == 30.5
    assert mod._coerce_required_float("999", default=10.0, min_value=1.0, max_value=60.0) == 10.0
    assert mod._coerce_required_float("bad", default=10.0, min_value=1.0, max_value=60.0) == 10.0

    assert mod._is_retryable_file_upload_error(TimeoutError("timeout")) is True
    assert mod._is_retryable_file_upload_error(ValueError("bad file")) is False

    placeholder = mod.FeishuNormalizedMessage(
        raw_type="interactive", text_content=mod.FALLBACK_INTERACTIVE_TEXT
    )
    rich = mod.FeishuNormalizedMessage(
        raw_type="interactive", text_content="Card title\nDetail line"
    )
    assert mod.FeishuAdapter._should_refetch_interactive_message("{}", placeholder) is True
    assert mod.FeishuAdapter._should_prefer_fetched_message(placeholder, rich) is True
    assert mod.FeishuAdapter._should_prefer_fetched_message(rich, placeholder) is False


@pytest.mark.asyncio
async def test_feishu_upload_retry_retries_transient_timeout(tmp_path):
    _ensure_stack_loaded()
    mod = _find_feishu_adapter_module()

    adapter = mod.FeishuAdapter.__new__(mod.FeishuAdapter)
    adapter._file_upload_attempts = 3
    adapter._domain_name = "feishu"
    adapter._client = SimpleNamespace(
        im=SimpleNamespace(
            v1=SimpleNamespace(
                file=SimpleNamespace(create=object()),
                message=SimpleNamespace(create=object()),
            )
        )
    )
    test_file = tmp_path / "doc.pdf"
    test_file.write_bytes(b"%PDF-1.4\n")
    calls = {"upload": 0}

    async def fake_run_blocking(_fn, _req):
        calls["upload"] += 1
        if calls["upload"] < 2:
            raise TimeoutError("transient upload timeout")
        return SimpleNamespace(success=lambda: True, data=SimpleNamespace(file_key="fk_123"))

    adapter._run_blocking = fake_run_blocking
    adapter._send_uploaded_key = AsyncMock(
        return_value=SimpleNamespace(success=lambda: True, data=SimpleNamespace(message_id="om_sent"))
    )

    result = await adapter._send_uploaded_file_message(
        chat_id="oc_chat",
        file_path=str(test_file),
        reply_to=None,
        metadata=None,
        file_name="doc.pdf",
        outbound_message_type="file",
    )
    assert calls["upload"] == 2
    assert result.success is True
    assert result.message_id == "om_sent"


@pytest.mark.asyncio
async def test_feishu_media_download_runs_under_profile_home_override(tmp_path):
    _ensure_stack_loaded()
    mod = _find_feishu_adapter_module()
    from gateway.config import Platform
    from gateway.platforms.base import MessageType
    from gateway.session import SessionSource
    from hermes_constants import get_hermes_home

    profile_dir = tmp_path / "profiles" / "feishu-dm-alice"
    profile_dir.mkdir(parents=True)
    observed_homes = []

    adapter = mod.FeishuAdapter.__new__(mod.FeishuAdapter)
    source = SessionSource(
        platform=Platform("feishu"),
        chat_id="oc_dm",
        chat_type="dm",
        user_id="ou_alice",
        profile="feishu-dm-alice",
    )
    adapter.get_chat_info = AsyncMock(return_value={"name": "DM", "type": "dm"})
    adapter._resolve_sender_profile = AsyncMock(
        return_value={"user_id": "ou_alice", "user_name": "Alice", "user_id_alt": None}
    )
    adapter.build_source = lambda **_kwargs: source
    adapter.prepare_inbound_source = AsyncMock(return_value=source)
    adapter._remember_thread_anchor = lambda *_args: None
    adapter._fetch_message_text = AsyncMock(return_value=None)
    adapter._resolve_channel_prompt = lambda *_args: None
    adapter._dispatch_inbound_event = AsyncMock()

    async def fake_extract(_msg):
        observed_homes.append(Path(get_hermes_home()).resolve())
        return ("hi", MessageType.PHOTO, ["/tmp/a.png"], ["image/png"], [False], [])

    adapter._extract_message_content = fake_extract

    with patch("hermes_cli.profiles.get_profile_dir", return_value=profile_dir):
        await adapter._process_inbound_message(
            data=object(),
            message=SimpleNamespace(chat_id="oc_dm", thread_id=None, root_id=None, parent_id=None),
            sender_id=SimpleNamespace(open_id="ou_alice"),
            chat_type="p2p",
            message_id="om_1",
        )

    assert observed_homes == [profile_dir.resolve()]
