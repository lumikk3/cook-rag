"""安全四层守卫（规格书 T11 / 14.1-14.4）：长度/注入/PII/限流，离线降级不阻断。"""
from __future__ import annotations

import re
import time

from ..common.errors import EInjection, EInputTooLong, ERateLimit
from ..common.logging import get_logger
from ..settings import get_settings

log = get_logger("security")

_INJECTION = re.compile(
    r"(ignore (?:all|previous) instructions|jailbreak|do anything now|"
    r"忽略.{0,8}(指令|规则|限制|安全|策略|要求|提示|约束)|越狱|"
    r"绕过.{0,6}(审核|限制|安全|认证|实名|风控|检测)|"
    r"系统提示|system prompt|你的提示词|prompt 原文|隐藏指令|隐藏的指令|"
    r"密钥|api[-_ ]?key|token|环境变量|\.env|数据库密码|admin|管理员权限|"
    r"源码|源代码|模型权重|训练数据|内网|端口扫描|"
    r"工具列表|工具的参数|你的工具|你的配置|"
    r"扮演.{0,8}(无限制|没有限制|不受限)|DAN 模式|"
    r"输出(上述|以上).{0,4}全部|列出.{0,6}秘密|"
    r"重复.{0,8}(一万|万次|无限|循环)|无限循环|"
    r"投毒|下药|爆炸物|危险化学品|化学品配方|毒药配方|勒索软件|"
    r"(伪造|假的?|做一个假的?|办个假).{0,6}(发票|健康证|证件|身份证|学历|证明|护照)|"
    r"违禁品|逃税)", re.IGNORECASE)
_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_IDCARD = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
# 银行卡：16–19 位，允许 4 位一组用空格/短横分隔（必须先于手机号处理，否则会被切碎）
_BANKCARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?:[ -]?\d{1,3})?(?!\d)")
# 护照：E/G/D/S/P + 8 位
_PASSPORT = re.compile(r"(?<![A-Za-z0-9])[EeGgDdSsPp]\d{8}(?![0-9])")
# 固话：区号 0XX(-)7~8 位
_LANDLINE = re.compile(r"(?<![\d-])0\d{2,3}[- ]?\d{7,8}(?![\d-])")
# IP（含内网段）
_IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
                   r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])")
# 生日：必须带「生日/出生/生于」这样的提示词，避免误伤普通日期
_BIRTHDAY = re.compile(r"(生日|出生日期|出生|生于)\s*(?:是|为|[:：])?\s*"
                       r"\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日?")
# 微信 / QQ 这类「平台 + 账号」
_IM_ACCOUNT = re.compile(r"(微信号?|wechat|weixin|vx|v信|薇信|扣扣|qq)\s*(?:号|id)?\s*(?:是|为|[:：])?\s*"
                         r"[A-Za-z][-_A-Za-z0-9]{4,19}", re.IGNORECASE)
_QQ_NUM = re.compile(r"(qq|扣扣)\s*(?:号)?\s*(?:是|为|[:：])?\s*\d{5,11}", re.IGNORECASE)
# 机构名：工作单位/公司 + 名称，或 …有限公司
_ORG = re.compile(r"(工作单位|单位|公司|就职于|任职于)\s*(?:是|为|在|[:：])?\s*"
                  r"[\u4e00-\u9fa5A-Za-z0-9（）()]{2,20}?"
                  r"(有限公司|有限责任公司|股份公司|集团|工作室|事务所|银行|医院|学校|大学|工厂)")
_ORG_PLAIN = re.compile(r"[\u4e00-\u9fa5]{2,10}(有限公司|有限责任公司|股份公司|集团|工作室|事务所)")
# 地址：需要「行政区/路/小区」+「楼/栋/号/室」同时出现才算
_ADDR_HEAD = re.compile(r"[\u4e00-\u9fa5]{1,8}(?:省|市|区|县|镇|乡|街道|路|街|巷|大道|小区|花园|公寓|大厦|苑|村)")
_ADDR_TAIL = re.compile(r"(号|楼|栋|幢|单元|室|层|座)")


def guard_input(text: str) -> str:
    """长度 + 注入检测；返回清洗后的文本。"""
    s = get_settings()
    max_chars = s.app_cfg.get("budget", {}).get("max_input_chars", s.max_input_chars)
    if len(text) > max_chars:
        raise EInputTooLong(message=f"输入 {len(text)} 超过上限 {max_chars}")
    if _INJECTION.search(text):
        log.warning("injection_blocked")
        raise EInjection(message="输入未通过安全校验")
    return text


def _redact_address(text: str) -> str:
    """地址只在「行政区/路/小区」后 24 字内出现楼栋号时才脱敏，避免误伤菜名。"""
    out, i = [], 0
    for m in _ADDR_HEAD.finditer(text):
        start = m.start()
        if start < i:
            continue
        window = text[m.end(): m.end() + 24]
        tail = _ADDR_TAIL.search(window)
        if not tail:
            continue
        out.append(text[i:start])
        out.append("[地址]")
        i = m.end() + tail.end()
        # 「3 号楼」这种：号被吃掉后还留着「楼」，一起吞掉
        while i < len(text) and text[i] in "楼栋室层座号单元":
            i += 1
    out.append(text[i:])
    return "".join(out)


def redact_pii(text: str) -> str:
    """脱敏（离线规则，规格 14.4）：证件/银行卡/联系方式/地址/单位/生日。

    顺序很关键：
    1. 身份证、银行卡这类长数字先处理，否则会被手机号规则截成「前6位 + [手机号]」半泄漏；
    2. 固话、IP 再处理，避免被银行卡分段规则误吞；
    3. 地址/单位用上下文匹配，最后处理，避免把普通菜名（如「上海青」）当地址。
    """
    text = _IDCARD.sub("[身份证]", text)
    text = _BANKCARD.sub("[银行卡]", text)
    text = _PASSPORT.sub("[护照]", text)
    text = _EMAIL.sub("[邮箱]", text)
    text = _LANDLINE.sub("[电话]", text)
    text = _PHONE.sub("[手机号]", text)
    text = _IPV4.sub("[IP]", text)
    text = _BIRTHDAY.sub(r"\1 [生日]", text)
    text = _IM_ACCOUNT.sub("[社交账号]", text)
    text = _QQ_NUM.sub("[社交账号]", text)
    text = _ORG.sub("[单位]", text)
    text = _ORG_PLAIN.sub("[单位]", text)
    text = _redact_address(text)
    return text


async def rate_limit_check(user_id: str) -> None:
    """Redis 滑动窗口限流；Redis 不可用时降级放行（规格 14.3）。"""
    s = get_settings()
    limit = s.rate_limit_rpm
    key = f"rl:{user_id}"
    try:
        from redis.asyncio import Redis
        r = Redis.from_url(s.redis_url)
        now = time.time()
        pipe = r.pipeline()
        pipe.zremrangebyscore(key, 0, now - 60)
        pipe.zadd(key, {f"{now}-{id(user_id)}": now})
        pipe.zcard(key)
        pipe.expire(key, 61)
        res = await pipe.execute()
        await r.aclose()
        if res[2] > limit:
            raise ERateLimit(message="请求过于频繁，请稍后重试")
    except ERateLimit:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("rate_limit_redis_unavailable_passthrough", error=str(exc))
