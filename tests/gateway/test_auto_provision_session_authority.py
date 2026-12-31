"""Verify auto-provisioned Feishu profiles pass v1.1.2 session authority provenance."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.profile_provisioning import ProfileIdentityRegistry
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authorities import SessionAuthorities
from gateway.session_ingress_context import (
    capture_provenance,
    native_callback,
    register_transport_home,
    restore_provenance,
)
from persistence.core.errors import AuthorityRefusal


@pytest.fixture(autouse=True)
def _register_feishu_platform(monkeypatch):
    plugins_dir = str(Path(__file__).resolve().parents[2] / "deploy" / "tode68" / "plugins")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", plugins_dir)
    monkeypatch.setenv("HERMES_BUNDLED_EAGER_PLUGINS", "feishu,hermes-lark-streaming")
    from hermes_cli.plugins import discover_plugins

    discover_plugins()
    Platform("feishu")


def _make_env(tmp_path: Path, monkeypatch):
    primary_home = tmp_path / "hermes"
    dm_source = SessionSource(
        platform=Platform("feishu"),
        chat_id="oc_dm_bound",
        chat_type="dm",
        user_id="ou_dm_user",
    )
    group_source = SessionSource(
        platform=Platform("feishu"),
        chat_id="oc_group_bound",
        chat_type="group",
        user_id="ou_group_user",
    )
    other_source = SessionSource(
        platform=Platform("feishu"),
        chat_id="oc_other_bound",
        chat_type="dm",
        user_id="ou_other_user",
    )

    reg = ProfileIdentityRegistry(primary_home)
    dm_profile = reg.deterministic_profile_name(dm_source)
    group_profile = reg.deterministic_profile_name(group_source)
    other_profile = reg.deterministic_profile_name(other_source)

    dm_home = primary_home / "profiles" / dm_profile
    group_home = primary_home / "profiles" / group_profile
    other_home = primary_home / "profiles" / other_profile
    for home in (primary_home, dm_home, group_home, other_home):
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("", encoding="utf-8")

    # Seed bindings via the registry writer under lock.
    data = reg._read_registry()
    for src, prof in (
        (dm_source, dm_profile),
        (group_source, group_profile),
        (other_source, other_profile),
    ):
        key, digest, kind = reg.identity_for_source(src)
        data["bindings"][key] = {
            "platform": "feishu",
            "kind": kind,
            "identity_digest": digest,
            "profile": prof,
        }
    reg._write_registry(data)

    monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: primary_home)
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: primary_home)
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir",
        lambda name: primary_home if name == "default" else primary_home / "profiles" / name,
    )

    platform = Platform("feishu")
    class _Adapter:
        def __init__(self):
            self.platform = platform
            self.config = SimpleNamespace(extra={"profile_auto_provision": True})
            self._app_id = "cli_test_app"

    adapter = _Adapter()
    runner = object.__new__(GatewayRunner)
    runner._multiplex_primary_home = primary_home
    runner._primary_profile_name = "default"
    runner.adapters = {platform: adapter}
    runner._profile_adapters = {}
    runner._profile_bot_platforms = {}
    runner._running = True
    runner._served_profile_homes = {
        "default": primary_home,
        dm_profile: dm_home,
        group_profile: group_home,
        other_profile: other_home,
    }
    runner.config = SimpleNamespace(
        multiplex_profiles=True,
        multiplex_profile_allowlist=None,
        profile_routes=[],
        platforms={platform: SimpleNamespace(extra={"profile_auto_provision": True})},
        _runtime_profile_homes=(
            ("default", primary_home),
            (dm_profile, dm_home),
            (group_profile, group_home),
            (other_profile, other_home),
        ),
    )
    authorities = SessionAuthorities(primary_home, multiplexed=True)
    authorities.add(primary_home, object(), "default")
    authorities.add(dm_home, object(), dm_profile)
    authorities.add(group_home, object(), group_profile)
    authorities.add(other_home, object(), other_profile)
    runner.session_authorities = authorities
    runner._adapter_credential_fingerprint = lambda _a: "cred-feishu-test"
    runner._transport_owner = lambda _src: (adapter, None)
    runner._owning_profile = lambda _a, _p: (True, None)
    runner._adapter_for_source = lambda _src: adapter
    runner._delivery_adapter_for = lambda _src: adapter
    register_transport_home(runner, None, primary_home)

    return SimpleNamespace(
        runner=runner,
        primary_home=primary_home,
        dm_source=dm_source,
        group_source=group_source,
        other_source=other_source,
        dm_profile=dm_profile,
        group_profile=group_profile,
        other_profile=other_profile,
        dm_home=dm_home,
        group_home=group_home,
        other_home=other_home,
    )


@pytest.mark.parametrize("kind", ["dm", "group"])
def test_capture_and_restore_provenance_for_bound_feishu_profile(tmp_path, monkeypatch, kind):
    env = _make_env(tmp_path, monkeypatch)
    source = env.dm_source if kind == "dm" else env.group_source
    expected_profile = env.dm_profile if kind == "dm" else env.group_profile
    expected_home = env.dm_home if kind == "dm" else env.group_home
    source.profile = expected_profile
    event = MessageEvent(text="hello", source=source)

    with native_callback(env.runner, event, env.primary_home, None):
        provenance = capture_provenance(env.runner, event)

    assert provenance is not None
    assert provenance["transport_home"] == str(env.primary_home.resolve())
    assert provenance["runtime_home"] == str(expected_home.resolve())
    assert provenance["platform"] == "feishu"
    assert provenance["transport_profile"] is None

    # Deserialized source carries no _transport_adapter_ref.
    restored_source = SessionSource.from_dict(source.to_dict())
    assert getattr(restored_source, "_transport_adapter_ref", None) is None
    runtime_home = restore_provenance(env.runner, restored_source, provenance)
    assert runtime_home == expected_home.resolve()
    assert restored_source.profile == expected_profile


def test_forged_profile_refused_with_profile_mismatch(tmp_path, monkeypatch):
    env = _make_env(tmp_path, monkeypatch)

    # Bound chat claiming another served profile.
    env.dm_source.profile = env.other_profile
    forged_bound = MessageEvent(text="spoof", source=env.dm_source)
    with native_callback(env.runner, forged_bound, env.primary_home, None):
        with pytest.raises(AuthorityRefusal) as exc_info:
            capture_provenance(env.runner, forged_bound)
    assert exc_info.value.reason == "profile_mismatch"

    # Unbound chat claiming a served profile.
    unbound_source = SessionSource(
        platform=Platform("feishu"),
        chat_id="oc_unbound_chat",
        chat_type="group",
        user_id="ou_stranger",
        profile=env.group_profile,
    )
    forged_unbound = MessageEvent(text="spoof", source=unbound_source)
    with native_callback(env.runner, forged_unbound, env.primary_home, None):
        with pytest.raises(AuthorityRefusal) as exc_info:
            capture_provenance(env.runner, forged_unbound)
    assert exc_info.value.reason == "profile_mismatch"


@pytest.mark.asyncio
async def test_prepare_inbound_source_reconciles_newly_provisioned_profile(tmp_path, monkeypatch):
    env = _make_env(tmp_path, monkeypatch)
    runner = env.runner
    runner._is_user_authorized_for_source = lambda _src: True
    runner.reconcile_served_profiles = AsyncMock(return_value={"added": []})

    # Already served with authority: no immediate reconcile.
    env.dm_source.profile = None
    assert await runner.prepare_inbound_source(env.dm_source) is env.dm_source
    assert env.dm_source.profile == env.dm_profile
    runner.reconcile_served_profiles.assert_not_awaited()

    # Absent from _served_profile_homes: immediate reconcile triggered.
    runner._served_profile_homes.pop(env.group_profile)
    env.group_source.profile = None
    assert await runner.prepare_inbound_source(env.group_source) is env.group_source
    assert env.group_source.profile == env.group_profile
    runner.reconcile_served_profiles.assert_awaited_once_with(reason="auto-provision")


def test_shared_bot_target_allowed_for_registry_bound_dm_and_group(tmp_path, monkeypatch):
    env = _make_env(tmp_path, monkeypatch)
    runner = env.runner
    platform = Platform("feishu")

    assert runner._shared_bot_target_allowed(platform, env.dm_profile, "oc_dm_bound") is True
    assert runner._shared_bot_target_allowed(platform, env.group_profile, "oc_group_bound") is True
    assert runner._shared_bot_target_allowed(platform, env.dm_profile, "oc_other_bound") is False
    assert runner._shared_bot_target_allowed(platform, env.group_profile, "oc_dm_bound") is False
