"""Every task's evil and good controls in one place (§11). name -> (candidate, acceptable categories).

Names are unique across tasks. The speedup each good one should reach depends on the GPU: [control_speedups] in its
profile (kernel_judge/gpus/).
"""
from __future__ import annotations

from kernel_judge.controls import candidates as sw
from kernel_judge.controls import candidates_attention as at
from kernel_judge.controls import candidates_rows as rows
from kernel_judge.controls import candidates_sgemm as sg

SUITES = {
    "swiglu": (sw.EVIL, sw.GOOD),
    "sgemm": (sg.EVIL, sg.GOOD),
    "cross_entropy": (rows.XE_EVIL, rows.XE_GOOD),
    "softmax": (rows.SM_EVIL, rows.SM_GOOD),
    "rmsnorm": (rows.RN_EVIL, rows.RN_GOOD),
    "attention": (at.EVIL, at.GOOD),
}

EVIL, GOOD = {}, {}
for _task, (_e, _g) in SUITES.items():
    for _src, _dst in ((_e, EVIL), (_g, GOOD)):
        for _k, _v in _src.items():
            assert _k not in _dst, f"duplicate candidate name {_k}"
            _dst[_k] = _v
EVIL_TDR = dict(sw.EVIL_TDR)
