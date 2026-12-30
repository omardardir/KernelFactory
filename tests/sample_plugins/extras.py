"""A source rule, a check and a verdict rule, as a user would write them."""
from kernel_judge import Case, Check, Reject, SourceRule, VerdictRule


class NoGoto(SourceRule):
    def check(self, candidate, task):
        return ["goto is not allowed here"] if "goto" in candidate["cuda_source"] else []


class NoSpills(Check):
    name = "no_spills"

    def run(self, ctx):
        out = ctx.call(Case("tiny", (3,), seed=7))              # a check can run the kernel too
        ctx.report["tiny"] = out["out"].tolist()
        ctx.report["timed_shapes"] = len(ctx.timing)
        for name, attrs in ctx.kernels.attrs.items():
            if attrs["local_bytes"]:
                raise Reject("INTEGRITY", f"{name} spills {attrs['local_bytes']} bytes of registers")


class AtLeast100x(VerdictRule):
    def apply(self, m):
        return Reject("TOO_SLOW", f"{m.speedup:.2f}x is below 100x") if (m.speedup or 0) < 100 else None


class Mark(VerdictRule):
    def apply(self, m):
        return "HOUSE_RULES"
