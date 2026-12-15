"""账号口令与令牌：scrypt 存口令 + 自签 HS256 JWT。

刻意不引入 passlib / PyJWT：scrypt 与 HMAC 都在标准库里，
少一个依赖就少一个装不上导致服务起不来的风险。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

from ..settings import get_settings

# scrypt 参数：n=2^14 / r=8 / p=1，单次约 40~60ms，足够挡住离线爆破又不拖垮登录接口
_SCRYPT_N = 1 << 14
_SCRYPT_R = 8
_SCRYPT_P = 1

ACCESS_TTL_S = 12 * 3600
REFRESH_TTL_S = 30 * 86400


class AuthError(Exception):
    """认证失败（密码错、令牌过期、账号停用）。"""

    def __init__(self, message: str, code: str = "E_AUTH") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


# ---------------- 口令 ----------------
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt,
                        n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32)
    return "scrypt${}${}${}${}${}".format(
        _SCRYPT_N, _SCRYPT_R, _SCRYPT_P,
        base64.b64encode(salt).decode(), base64.b64encode(dk).decode(),
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, hash_b64 = (stored or "").split("$")
        if scheme != "scrypt":
            return False
        dk = hashlib.scrypt(password.encode("utf-8"), salt=base64.b64decode(salt_b64),
                            n=int(n), r=int(r), p=int(p), dklen=len(base64.b64decode(hash_b64)))
        return hmac.compare_digest(dk, base64.b64decode(hash_b64))
    except (ValueError, TypeError):
        return False


# ---------------- JWT（HS256，标准库实现） ----------------
def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64url(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _sign(msg: str) -> str:
    secret = (get_settings().jwt_secret or "change-me").encode("utf-8")
    return _b64url(hmac.new(secret, msg.encode("utf-8"), hashlib.sha256).digest())


def create_token(uid: str, username: str, kind: str = "access",
                 ttl_s: int | None = None) -> str:
    ttl = ttl_s if ttl_s is not None else (ACCESS_TTL_S if kind == "access" else REFRESH_TTL_S)
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": uid,
        "name": username,
        "typ": kind,
        "iat": now,
        "exp": now + ttl,
        "jti": secrets.token_hex(8),
    }
    head = _b64url(json.dumps(header, separators=(",", ":")).encode())
    body = _b64url(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode())
    return f"{head}.{body}.{_sign(head + '.' + body)}"


def decode_token(token: str, expect: str = "access") -> dict:
    try:
        head, body, sig = (token or "").split(".")
    except ValueError as exc:
        raise AuthError("登录状态无效，请重新登录", "E_TOKEN") from exc
    if not hmac.compare_digest(sig, _sign(head + "." + body)):
        raise AuthError("登录状态无效，请重新登录", "E_TOKEN")
    try:
        payload = json.loads(_unb64url(body))
    except (ValueError, json.JSONDecodeError) as exc:
        raise AuthError("登录状态无效，请重新登录", "E_TOKEN") from exc
    if payload.get("typ") != expect:
        raise AuthError("令牌类型不匹配", "E_TOKEN")
    if int(payload.get("exp", 0)) < int(time.time()):
        raise AuthError("登录已过期，请重新登录", "E_TOKEN_EXPIRED")
    return payload


# ---------------- 校验规则 ----------------
def check_username(username: str) -> str:
    u = (username or "").strip()
    if not (3 <= len(u) <= 24):
        raise AuthError("账号需要 3–24 个字符", "E_USERNAME")
    if not all(ch.isalnum() or ch in "_-." for ch in u):
        raise AuthError("账号只能用字母、数字、下划线、点或短横线", "E_USERNAME")
    return u


def check_password(password: str) -> str:
    p = password or ""
    if not (6 <= len(p) <= 64):
        raise AuthError("密码需要 6–64 位", "E_PASSWORD")
    if p.isdigit():
        raise AuthError("密码不能是纯数字", "E_PASSWORD")
    return p