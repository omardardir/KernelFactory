"""An example check: it runs on the GPU after the built-in ones and can only add reasons to reject."""
from kernel_judge import Check, Reject


class NoSpills(Check):
    """Reject kernels that run out of registers and spill to memory."""
    name = "no_spills"

    def run(self, ctx):
        spilled = {name: a["local_bytes"] for name, a in ctx.kernels.attrs.items()}
        ctx.report["local_bytes"] = spilled                # saved with the job
        for name, n in spilled.items():
            if n:
                raise Reject("INTEGRITY", f"{name} spills {n} bytes of registers to memory")
