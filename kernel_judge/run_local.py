"""Judge one candidate without the server:  kernel-judge run cand.json [--mode quick]

Same path as the server, recorded in the same data folder. Exit code: 0 accepted, 1 rejected.
"""
from __future__ import annotations

import argparse
import json
import sys

from kernel_judge.candidate import Candidate
from kernel_judge.judge import Judge


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--mode", choices=["quick", "full"])
    ap.add_argument("--run-id", default="local")
    ap.add_argument("--json", action="store_true", help="print the full job row as JSON")
    ap.add_argument("--timeout", type=float, help="runner timeout in seconds")
    a = ap.parse_args(argv)
    cand = Candidate.load(a.candidate)
    cand.run_id, cand.agent_id = cand.run_id or a.run_id, cand.agent_id or "local"
    cand.mode = a.mode or cand.mode
    with Judge() as judge:
        v = judge.run(cand, timeout_s=a.timeout)
    if a.json:
        print(json.dumps(v.job, indent=1, default=str))
    else:
        print(v.summary)
        if not v.accepted and v.detail and v.detail != v.job["public_detail"]:
            print("\n[full detail, judge-side only]\n" + v.detail[:3000])
    return 0 if v.accepted else 1


if __name__ == "__main__":
    sys.exit(main())
