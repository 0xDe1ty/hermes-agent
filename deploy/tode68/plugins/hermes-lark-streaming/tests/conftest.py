"""Hermes 集成测试使用独立临时配置，不读取用户的运行配置."""

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    from hermes_lark_streaming.streaming import unavailable_guard

    monkeypatch.setattr(unavailable_guard, "_unavailable_cache", {})
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("FEISHU_APP_ID", "test-app")
    monkeypatch.setenv("FEISHU_APP_SECRET", "test-secret")
    # Hermes v1.0 起飞书 adapter 由官方 feishu 插件提供：把预装插件链接进临时 home。
    # 0.23 及更早的内置 adapter 会忽略该插件（core_ships_feishu 守卫），链接无害。
    source = os.environ.get("HERMES_TEST_FEISHU_PLUGIN")
    if source and Path(source, "plugin.yaml").is_file():
        plugins = tmp_path / "plugins"
        plugins.mkdir(parents=True, exist_ok=True)
        (plugins / "feishu").symlink_to(source, target_is_directory=True)
        (tmp_path / "config.yaml").write_text("plugins:\n  enabled: [feishu]\n", encoding="utf-8")
