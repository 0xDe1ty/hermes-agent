"""Regression coverage for multiplex cron delivery isolation on v1.1.2.

Profile-local Home Channels are canonical in multiplex mode.  A value left in
the process environment by another profile must never redirect a cron result,
and a live root Gateway adapter (static ``profile_routes`` OR dynamic
``ProfileIdentityRegistry`` binding) satisfies delivery preflight even though
the owning satellite profile intentionally carries no transport credentials.
"""

import json
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.secret_scope import reset_secret_scope, set_multiplex_active, set_secret_scope
from cron import scheduler_delivery as delivery
from cron import scheduler_preflight as preflight
from gateway.config import Platform
from gateway.profile_provisioning import ProfileIdentityRegistry
from gateway.session import SessionSource
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


@pytest.fixture(autouse=True)
def _register_feishu_platform(monkeypatch):
    plugins_dir = str(Path(__file__).resolve().parents[2] / "deploy" / "tode68" / "plugins")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", plugins_dir)
    monkeypatch.setenv("HERMES_BUNDLED_EAGER_PLUGINS", "feishu,hermes-lark-streaming")
    from hermes_cli.plugins import discover_plugins

    discover_plugins()
    Platform("feishu")


def _write_profile_home(home: Path, chat_id: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "platforms:\n"
        "  feishu:\n"
        "    home_channel:\n"
        "      platform: feishu\n"
        f"      chat_id: {chat_id}\n"
        "      name: owning-profile\n",
        encoding="utf-8",
    )


def _bind_dynamic_profile(root: Path, profile: str, chat_id: str) -> None:
    registry = ProfileIdentityRegistry(root)
    source = SessionSource(
        platform=Platform("feishu"),
        chat_id=chat_id,
        chat_type="group",
        user_id="ou_member",
    )
    key, digest, kind = registry.identity_for_source(source)
    registry.registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry.registry_path.write_text(
        json.dumps(
            {
                "schema_version": registry.SCHEMA_VERSION,
                "bindings": {
                    key: {
                        "platform": "feishu",
                        "kind": kind,
                        "identity_digest": digest,
                        "profile": profile,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def test_multiplex_delivery_uses_profile_home_not_stale_process_env(
    tmp_path, monkeypatch
):
    """A prior profile's env mirror cannot redirect another profile's cron."""
    owner_home = tmp_path / "owner"
    _write_profile_home(owner_home, "oc_owner_chat")
    monkeypatch.setenv("FEISHU_HOME_CHANNEL", "oc_wrong_prior_profile")

    set_multiplex_active(True)
    secret_token = set_secret_scope({}, profile_home=str(owner_home))
    token = set_hermes_home_override(str(owner_home))
    try:
        assert delivery._resolve_delivery_targets({"deliver": "feishu"}) == [
            {
                "platform": "feishu",
                "chat_id": "oc_owner_chat",
                "thread_id": None,
                "_resolved_from": "home",
            }
        ]
    finally:
        reset_hermes_home_override(token)
        reset_secret_scope(secret_token)
        set_multiplex_active(False)


def test_dynamic_registry_binding_satisfies_satellite_preflight_and_shared_adapters(
    tmp_path, monkeypatch
):
    """Dynamic satellite profiles pass preflight and resolve shared adapters without tokens."""
    profile_name = "feishu-group-alpha"
    owner_home = tmp_path / "profiles" / profile_name
    _write_profile_home(owner_home, "oc_owner_chat")
    _bind_dynamic_profile(tmp_path, profile_name, "oc_owner_chat")

    disconnected_profile_config = type(
        "DisconnectedProfileConfig",
        (),
        {"get_connected_platforms": lambda self: []},
    )()
    monkeypatch.setattr(
        "gateway.config.load_gateway_config",
        lambda: disconnected_profile_config,
    )
    monkeypatch.setattr(
        "hermes_constants.get_default_hermes_root",
        lambda home=None: tmp_path,
    )
    token = set_hermes_home_override(str(owner_home))
    try:
        assert preflight._delivery_platform_routed_from_primary_gateway("feishu") is True
        assert preflight._preflight_check_delivery({"deliver": "feishu"}) is None

        shared = preflight.SharedRouteAdapters(
            {Platform("feishu"): object()}, routes=[], dispatch_routes=[]
        )
        assert bool(shared) is True
        assert shared.serves("feishu", {"chat_id": "oc_owner_chat"}) is True
        assert shared.serves("feishu", {"chat_id": "oc_other_chat"}) is False
    finally:
        reset_hermes_home_override(token)


def test_live_gateway_adapter_delivers_when_profile_transport_is_disabled(
    tmp_path, monkeypatch
):
    """The root live adapter via SharedRouteAdapters, not Profile credentials, owns cron delivery."""
    from gateway.config import GatewayConfig, PlatformConfig

    profile_name = "feishu-group-alpha"
    owner_home = tmp_path / "profiles" / profile_name
    _write_profile_home(owner_home, "oc_owner_chat")
    _bind_dynamic_profile(tmp_path, profile_name, "oc_owner_chat")

    adapter = AsyncMock()
    adapter.send.return_value = MagicMock(success=True, message_id="om_test")
    config = GatewayConfig(
        platforms={Platform("feishu"): PlatformConfig(enabled=False)}
    )
    loop = MagicMock()
    loop.is_running.return_value = True

    def run_coro(coro, _loop):
        import asyncio

        future = Future()
        try:
            future.set_result(asyncio.run(coro))
        except BaseException as exc:  # noqa: BLE001
            future.set_exception(exc)
        return future

    job = {
        "id": "multiplex-live-delivery",
        "deliver": "origin",
        "origin": {"platform": "feishu", "chat_id": "oc_owner_chat"},
    }
    shared_adapters = preflight.SharedRouteAdapters(
        {Platform("feishu"): adapter}, routes=[], dispatch_routes=[]
    )

    monkeypatch.setattr(
        "hermes_constants.get_default_hermes_root",
        lambda home=None: tmp_path,
    )
    set_multiplex_active(True)
    token = set_hermes_home_override(str(owner_home))
    try:
        with (
            patch("gateway.config.load_gateway_config", return_value=config),
            patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}),
            patch("asyncio.run_coroutine_threadsafe", side_effect=run_coro),
            patch("cron.scheduler_delivery._standalone_send", return_value="unexpected") as standalone,
        ):
            result = delivery._deliver_result(
                job,
                "scheduled result",
                adapters=shared_adapters,
                loop=loop,
            )
    finally:
        reset_hermes_home_override(token)
        set_multiplex_active(False)

    assert result is None
    adapter.send.assert_awaited_once()
    standalone.assert_not_called()
