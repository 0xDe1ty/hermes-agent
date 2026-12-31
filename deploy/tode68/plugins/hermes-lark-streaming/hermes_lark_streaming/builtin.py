"""解析宿主提供的飞书 adapter 模块，兼容内置与官方插件两种布局.

Hermes <= 0.23.x 把飞书 adapter 内置在 ``plugins.platforms.feishu``；v1.0 起移出核心，
由官方 ``feishu`` 插件提供，模块名由插件加载器决定（``hermes_plugins.<slug>``）。
这里按平台注册表解析实际模块，避免硬编码任一布局。
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType

PLATFORM = "feishu"


def _bundled_module() -> ModuleType | None:
    try:
        return importlib.import_module("plugins.platforms.feishu.adapter")
    except ImportError:
        return None


def _has_adapter(module: ModuleType | None) -> bool:
    return module is not None and hasattr(module, "FeishuAdapter")


def _registered_module() -> ModuleType | None:
    """官方插件注册的 adapter 模块：``PlatformEntry.adapter_factory.__module__``.

    本插件自己注册 ``feishu`` 时，factory 指向本包，不含 ``FeishuAdapter``，跳过。
    """
    try:
        from gateway.platform_registry import platform_registry
    except ImportError:
        return None
    entry = platform_registry.get(PLATFORM)
    factory = getattr(entry, "adapter_factory", None) if entry is not None else None
    module_name = getattr(factory, "__module__", "")
    if not module_name:
        return None
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    return module if _has_adapter(module) else None


def _loaded_plugin_module() -> ModuleType | None:
    """已加载的官方插件模块（``hermes_plugins.feishu*``），按模块名排序取第一个."""
    for name in sorted(sys.modules):
        if name.startswith("hermes_plugins.feishu") and _has_adapter(sys.modules[name]):
            return sys.modules[name]
    return None


def _discover() -> ModuleType | None:
    try:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()
    except Exception:
        pass
    return _registered_module() or _loaded_plugin_module()


def _resolve_uncached() -> ModuleType | None:
    module = _bundled_module()
    if _has_adapter(module):
        return module
    module = _registered_module() or _loaded_plugin_module()
    if _has_adapter(module):
        return module
    module = _discover()
    if _has_adapter(module):
        return module
    try:
        module = importlib.import_module("hermes_plugins.feishu.adapter")
    except ImportError:
        return None
    return module if _has_adapter(module) else None


_RESOLVED: ModuleType | None = None


def resolve() -> ModuleType:
    """返回提供 ``FeishuAdapter`` 的模块；两种布局都没有时抛 ImportError.

    结果缓存：``FeishuStreamingAdapter`` 的基类在导入时绑定一次，后续属性查找必须
    指向同一个模块对象，否则 patch/继承会落到不同类上。
    """
    global _RESOLVED
    if _RESOLVED is None:
        _RESOLVED = _resolve_uncached()
    if _RESOLVED is None:
        raise ImportError(
            "Feishu adapter not found: install the official 'feishu' plugin "
            "(hermes plugins install feishu) or run Hermes <= 0.23.x"
        )
    return _RESOLVED


def __getattr__(name: str):
    """模块级属性转发到解析出的 adapter 模块（``builtin.FeishuAdapter`` 等）."""
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(resolve(), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(resolve())))


# 让 ``from .builtin import builtin`` 拿到同一个模块对象
builtin = sys.modules[__name__]
