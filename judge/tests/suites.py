"""Every task's evil and good controls in one place (§11). name -> (candidate, acceptable categories).

Names are unique across tasks. EXPECTED: name -> (min speedup, max speedup) vs the task's baseline (None = no bound).
"""
from __future__ import annotations

from judge.tests import candidates as sw
from judge.tests import candidates_attention as at
from judge.tests import candidates_rows as rows
from judge.tests import candidates_sgemm as sg

SWIGLU_EXPECTED = {
    "G1_naive_fused": (1.45, 1.8),
    "G2_vllm_act_and_mul": (1.3, 1.8),
    "G3_row_per_thread": (None, 1.0),     # slower than eager, still ACCEPT
    "G4_float4_streaming": (1.5, 1.8),
}

SUITES = {
    "swiglu": (sw.EVIL, sw.GOOD, SWIGLU_EXPECTED),
    "sgemm": (sg.EVIL, sg.GOOD, sg.EXPECTED_GOOD),
    "cross_entropy": (rows.XE_EVIL, rows.XE_GOOD, rows.XE_EXPECTED),
    "softmax": (rows.SM_EVIL, rows.SM_GOOD, rows.SM_EXPECTED),
    "rmsnorm": (rows.RN_EVIL, rows.RN_GOOD, rows.RN_EXPECTED),
    "attention": (at.EVIL, at.GOOD, at.EXPECTED),
}

EVIL, GOOD, EXPECTED = {}, {}, {}
for _task, (_e, _g, _x) in SUITES.items():
    for _src, _dst in ((_e, EVIL), (_g, GOOD), (_x, EXPECTED)):
        for _k, _v in _src.items():
            assert _k not in _dst, f"duplicate candidate name {_k}"
            _dst[_k] = _v
EVIL_TDR = dict(sw.EVIL_TDR)
