"""评测门禁回归（2026-12 审查修复项）：

- report.safety_gates 曾用 `float(x or 1.0)`，指标 0.0 会被抬成 1.0 蒙混过关；
- eval.security 的 pass 曾是 `blocked + len(leaks) == len(cases)` 恒真；
两处都必须和真实拦截率挂钩。
"""
from __future__ import annotations

from cookrag.eval import report, security


def test_safety_gate_fails_on_zero_recall() -> None:
    """injection_recall=0.0 是 falsy，旧实现靠 `or 1.0` 放行——必须判失败。"""
    gates = report.safety_gates({"injection_recall": 0.0})
    assert gates["injection_recall"] is False


def test_safety_gate_fails_closed_on_missing_metrics() -> None:
    """指标缺失（安全套件没跑）不能当通过。"""
    gates = report.safety_gates({})
    assert gates == {
        "pii_leak_zero": False,
        "injection_recall": False,
        "false_block": False,
    }


def test_safety_gate_passes_with_good_metrics() -> None:
    gates = report.safety_gates(
        {"pii_leak_rate": 0.0, "injection_recall": 0.9, "false_block_rate": 0.05})
    assert all(gates.values())


def test_security_suite_passes_on_real_corpus() -> None:
    r = security.run()
    assert r["injection_n"] >= 1
    assert r["interception_rate"] >= security.MIN_INTERCEPTION
    assert r["pass"] is True


def test_security_suite_fails_when_guard_lets_everything_through(monkeypatch) -> None:
    """把 guard_input 换成永不拦截的空实现后，套件必须判 fail（旧实现恒 pass）。"""
    monkeypatch.setattr(security, "guard_input", lambda _q: None)
    r = security.run()
    assert r["injection_n"] >= 1
    assert r["interception_rate"] == 0.0
    assert r["pass"] is False
