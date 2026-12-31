"""Verify TODE NewAPI session-affinity provider plugin on v1.1.2."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.auxiliary_client import _build_call_kwargs, scoped_runtime_main
from agent.delegation_context import delegated_child_context
from agent.portal_tags import (
    get_conversation_context,
    reset_conversation_context,
    set_conversation_context,
)
from agent.transports.chat_completions import ChatCompletionsTransport
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


def _load_tode_provider():
    path = Path(__file__).resolve().parents[3] / "plugins" / "model-providers" / "tode" / "__init__.py"
    spec = importlib.util.spec_from_file_location("tode_provider_plugin", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


_tode_mod = _load_tode_provider()
_CONVERSATION_HEADER = _tode_mod._CONVERSATION_HEADER
_LANE_HEADER = _tode_mod._LANE_HEADER
build_affinity_headers = _tode_mod.build_affinity_headers
tode = _tode_mod.tode

NEWAPI_URL = "https://newapi.tode.ltd/v1"


@pytest.fixture(autouse=True)
def _register_feishu_platform(monkeypatch):
    plugins_dir = str(Path(__file__).resolve().parents[3] / "deploy" / "tode68" / "plugins")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", plugins_dir)
    monkeypatch.setenv("HERMES_BUNDLED_EAGER_PLUGINS", "feishu,hermes-lark-streaming")
    from hermes_cli.plugins import discover_plugins

    discover_plugins()
    Platform("feishu")


def _with_conversation(conversation_id: str):
    return set_conversation_context(conversation_id)


def test_main_requests_keep_one_conversation_id_and_separate_sessions():
    transport = ChatCompletionsTransport()

    first_token = _with_conversation("session-root-a")
    try:
        first = transport.build_kwargs(
            "deepseek-flash",
            [{"role": "user", "content": "hello"}],
            provider_profile=tode,
            base_url=NEWAPI_URL,
            session_id="session-segment-a",
        )["extra_headers"]
        retry = transport.build_kwargs(
            "deepseek-flash",
            [{"role": "user", "content": "hello"}],
            provider_profile=tode,
            base_url=NEWAPI_URL,
            session_id="session-segment-a",
        )["extra_headers"]
    finally:
        reset_conversation_context(first_token)

    second_token = _with_conversation("session-root-b")
    try:
        second = transport.build_kwargs(
            "deepseek-flash",
            [{"role": "user", "content": "hello"}],
            provider_profile=tode,
            base_url=NEWAPI_URL,
            session_id="session-segment-b",
        )["extra_headers"]
    finally:
        reset_conversation_context(second_token)

    assert first == retry
    assert first[_CONVERSATION_HEADER] != second[_CONVERSATION_HEADER]
    assert _LANE_HEADER not in first
    assert len(first[_CONVERSATION_HEADER].encode("utf-8")) <= 256
    assert "session-root-a" not in first[_CONVERSATION_HEADER]


def test_compression_segment_reuses_the_conversation_root():
    token = _with_conversation("session-root")
    try:
        before = build_affinity_headers(base_url=NEWAPI_URL, session_id="session-root")
        after = build_affinity_headers(base_url=NEWAPI_URL, session_id="session-after-compression")
    finally:
        reset_conversation_context(token)

    assert before == after


def test_non_delegated_request_prefers_compression_scope_over_portal_parent():
    token = _with_conversation("portal-parent-that-may-precede-new")
    try:
        with scoped_runtime_main({"cache_scope": "fresh-session-root"}):
            actual = build_affinity_headers(base_url=NEWAPI_URL, session_id="fresh-session-root")
        expected_token = _with_conversation("fresh-session-root")
        try:
            expected = build_affinity_headers(base_url=NEWAPI_URL, session_id="fresh-session-root")
        finally:
            reset_conversation_context(expected_token)
    finally:
        reset_conversation_context(token)

    assert actual == expected


def test_delegated_children_share_conversation_and_use_distinct_lanes():
    token = _with_conversation("parent-session-root")
    try:
        with delegated_child_context("child-a"):
            child_a = build_affinity_headers(base_url=NEWAPI_URL, session_id="child-a")
        with delegated_child_context("child-b"):
            child_b = build_affinity_headers(base_url=NEWAPI_URL, session_id="child-b")
    finally:
        reset_conversation_context(token)

    assert child_a[_CONVERSATION_HEADER] == child_b[_CONVERSATION_HEADER]
    assert child_a[_LANE_HEADER] != child_b[_LANE_HEADER]
    assert len(child_a[_LANE_HEADER].encode("utf-8")) <= 256


def test_auxiliary_requests_inherit_the_conversation_id():
    token = _with_conversation("session-root")
    try:
        kwargs = _build_call_kwargs(
            "tode",
            "deepseek-flash",
            [{"role": "user", "content": "summarize"}],
            base_url=NEWAPI_URL,
        )
    finally:
        reset_conversation_context(token)

    assert _CONVERSATION_HEADER in kwargs["extra_headers"]
    assert _LANE_HEADER not in kwargs["extra_headers"]


def test_headers_are_not_sent_to_an_unrelated_endpoint():
    token = _with_conversation("session-root")
    try:
        headers = build_affinity_headers(
            base_url="https://api.openai.com/v1",
            session_id="session-root",
        )
    finally:
        reset_conversation_context(token)

    assert headers == {}


def test_tode_profile_forwards_reasoning_effort_with_affinity():
    transport = ChatCompletionsTransport()
    token = _with_conversation("session-effort-root")
    try:
        kwargs_max = transport.build_kwargs(
            "deepseek-flash",
            [{"role": "user", "content": "hi"}],
            provider_profile=tode,
            base_url=NEWAPI_URL,
            session_id="s1",
            reasoning_config={"enabled": True, "effort": "max"},
        )
        kwargs_off = transport.build_kwargs(
            "deepseek-flash",
            [{"role": "user", "content": "hi"}],
            provider_profile=tode,
            base_url=NEWAPI_URL,
            session_id="s1",
            reasoning_config={"enabled": False},
        )
    finally:
        reset_conversation_context(token)

    assert _CONVERSATION_HEADER in kwargs_max["extra_headers"]
    assert kwargs_max["reasoning_effort"] == "max"
    assert _CONVERSATION_HEADER in kwargs_off["extra_headers"]
    assert kwargs_off["reasoning_effort"] == "none"


@pytest.mark.asyncio
async def test_pre_turn_image_enrichment_binds_compression_stable_affinity(monkeypatch):
    """Gateway image preprocessing must bind affinity before run_conversation."""
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform("feishu"): PlatformConfig(enabled=True, token="fake")}
    )
    runner.adapters = {}
    runner._session_state_map = {}
    session_key = "agent:test:feishu:dm:test-chat"
    runner.session_store = SimpleNamespace(
        _entries={session_key: SimpleNamespace(session_id="conversation-segment")},
        _db=SimpleNamespace(
            get_compression_lineage=lambda session_id: [
                "conversation-root",
                session_id,
            ]
        ),
    )

    source = SessionSource(
        platform=Platform("feishu"),
        chat_id="test-chat",
        chat_type="dm",
        user_id="test-user",
    )
    monkeypatch.setattr(runner, "_decide_image_input_mode", lambda **_: "text")
    monkeypatch.setattr(
        runner,
        "_resolve_session_agent_runtime",
        lambda **_: (
            "deepseek-flash",
            {
                "provider": "tode",
                "base_url": NEWAPI_URL,
                "api_key": "test-key",
                "api_mode": "chat_completions",
            },
        ),
    )

    observed = {}

    async def fake_enrich(message_text, image_paths):
        observed["conversation"] = get_conversation_context()
        observed["headers"] = build_affinity_headers(
            base_url=NEWAPI_URL,
            session_id=None,
        )
        return f"described:{message_text}"

    monkeypatch.setattr(runner, "_enrich_message_with_vision", fake_enrich)

    assert get_conversation_context() is None
    result = await runner._enrich_inbound_images(
        source,
        session_key,
        "看图",
        ["/tmp/test.png"],
    )

    assert result == "described:看图"
    assert observed["conversation"] == "conversation-root"
    assert _CONVERSATION_HEADER in observed["headers"]
    assert get_conversation_context() is None
