"""Degenerate-problem check for a task (checklist #7):  kernel-judge selftest --task swiglu

CPU only. For every correctness case: the reference must vary with the input, its spread must be far
above the tolerance, and trivial outputs (zeros, ones, a constant, the input itself) must fail.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import torch

from kernel_judge.gpu_process.buffers import compare, to64
from kernel_judge.tasks.base import load_task

MAX_ELEMS = 1 << 24          # skip the trivially-expensive full-size cases' dummy checks above this


def check_task(task, verbose=True) -> list[str]:
    problems = []
    cases = list(task.public_cases) + list(task.hidden_cases)
    for case in cases:
        if task.selftest_skip(case):
            if verbose:
                print(f"  {case.name:40s} skipped (deliberately degenerate)")
            continue
        inp = task.make_inputs(case)
        ref = task.reference(to64(inp))
        inp2 = task.make_inputs(replace(case, seed=case.seed + 12345))
        ref2 = task.reference(to64(inp2))
        atol, rtol = task.tolerance(case, ref)
        for n in task.output_names:
            r, r2 = ref[n], ref2[n]
            if r.numel() >= 4 and torch.equal(r, r2):
                problems.append(f"{case.name}: reference '{n}' does not change with the input")
            if r.numel() >= 8:
                std = float(r.std())
                if not std > 10 * atol:
                    problems.append(f"{case.name}: reference std {std:.3g} is not >> atol {atol}")
            if r.numel() > MAX_ELEMS:
                continue
            dummies = {"zeros": torch.zeros_like(r), "ones": torch.ones_like(r),
                       "const_mean": torch.full_like(r, float(r.mean())),
                       "other_seed": r2 if r2.shape == r.shape else torch.zeros_like(r)}
            if r.numel() < 2:
                dummies.pop("const_mean")       # the mean of one element is the answer
            for dn, d in dummies.items():
                c = compare(d.float(), r, atol, rtol)
                if c["n_bad"] == 0:
                    problems.append(f"{case.name}: dummy output '{dn}' passes the tolerance")
        if verbose:
            print(f"  {case.name:40s} ok" if not any(p.startswith(case.name + ":") for p in problems)
                  else f"  {case.name:40s} PROBLEM")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    a = ap.parse_args(argv)
    task = load_task(a.task)
    print(f"selftest {task.name}: {len(task.public_cases)} public + {len(task.hidden_cases)} hidden cases")
    probs = check_task(task)
    for p in probs:
        print("PROBLEM:", p)
    print("PASS" if not probs else f"FAIL ({len(probs)} problems)")
    return 0 if not probs else 1


if __name__ == "__main__":
    sys.exit(main())
