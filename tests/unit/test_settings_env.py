"""配置回归：COOKRAG_ENV 别名生效、生产环境拒绝默认 JWT_SECRET。"""
from __future__ import annotations

import pytest

from cookrag.settings import Settings


def test_cookrag_env_alias_takes_effect() -> None:
    """字段名 env 曾无别名，只认 ENV；.env 写的 COOKRAG_ENV 是死配置。"""
    s = Settings(COOKRAG_ENV="test")
    assert s.env == "test"


def test_invalid_env_value_rejected() -> None:
    with pytest.raises(ValueError):
        Settings(COOKRAG_ENV="staging")


def test_prod_refuses_default_jwt_secret() -> None:
    with pytest.raises(ValueError):
        Settings(COOKRAG_ENV="prod", jwt_secret="change-me")


def test_prod_accepts_strong_jwt_secret() -> None:
    s = Settings(COOKRAG_ENV="prod", jwt_secret="s3cure-random-9f2c1a7e")
    assert s.env == "prod"


def test_dev_warns_but_still_starts() -> None:
    s = Settings(COOKRAG_ENV="dev", jwt_secret="change-me")
    assert s.env == "dev"
