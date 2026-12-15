"""T14 验收：多租户隔离 + off 模式单租户回归。"""
from __future__ import annotations

import pytest

from cookrag.common.models import Filters
from cookrag.security.tenant import DEFAULT_TENANT, apply_tenant, is_isolated, resolve_tenant
from cookrag.settings import get_settings


@pytest.fixture
def _restore_tenant():
    s = get_settings()
    old = s.tenant_mode
    yield s
    s.tenant_mode = old


def test_off_mode_forces_default(_restore_tenant):
    s = _restore_tenant
    s.tenant_mode = "off"
    assert resolve_tenant("tenant-A") == DEFAULT_TENANT
    assert resolve_tenant(None) == DEFAULT_TENANT


def test_on_mode_uses_header(_restore_tenant):
    s = _restore_tenant
    s.tenant_mode = "on"
    assert resolve_tenant("tenant-A") == "tenant-A"
    assert resolve_tenant(None) == DEFAULT_TENANT


def test_isolation_and_off_regression(_restore_tenant):
    s = _restore_tenant
    s.tenant_mode = "on"
    assert is_isolated("tenant-A", "tenant-B")
    assert not is_isolated("tenant-A", "tenant-A")
    f = apply_tenant(Filters(), "tenant-A")
    assert f.tenant_id == "tenant-A"
    # off 模式回归：行为与单租户完全一致
    s.tenant_mode = "off"
    assert resolve_tenant("tenant-A") == DEFAULT_TENANT
