"""Guarded GPU buffers, NaN poisoning and sentinel checks (substitute for compute-sanitizer).

Every candidate-visible tensor is a strided view into a larger "backing" buffer:

    [ guard | offset pad | data (+ row padding) | guard ]

Everything in the backing buffer that is not a logical element of the view holds the sentinel
bit pattern (0x7FC0DEAD, a NaN). After a call we copy the whole backing buffer back:
- outputs: every non-element position must still hold the sentinel  -> no OOB writes
- inputs:  the whole backing buffer must be bit-identical to what we uploaded -> no mutation
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

GUARD_ELEMS = 4096                    # minimum guard on each side (16 KB for fp32)
DATA_ALIGN = 2 << 20                  # logical data starts 2 MB-aligned (before layout.offset); see Guarded
SENTINEL32 = 0x7FC0DEAD
SENTINEL64 = 0x7FC0DEAD7FC0DEAD
CANON_NAN32 = 0x7FC00000              # output poison (distinct from the sentinel)

_INT_VIEW = {4: torch.int32, 8: torch.int64}
_SENTINEL = {4: SENTINEL32, 8: SENTINEL64}   # both fit their signed int views


def _int_view(t: torch.Tensor) -> torch.Tensor:
    return t.view(_INT_VIEW[t.element_size()])


def _sentinel(dtype: torch.dtype) -> int:
    return _SENTINEL[torch.empty((), dtype=dtype).element_size()]


@dataclass
class Layout:
    """Where a logical tensor sits inside its backing buffer (in elements)."""
    offset: int = 0                    # extra elements before the first element (misalignment)
    row_pad: int = 0                   # extra elements at the end of each row (2-D: stride(0) = cols + row_pad)
    perm: tuple | None = None          # memory order of the dims, outermost first (None = row-major). E.g. a
                                       # [B, H, N, d] view stored as [B, N, H, d] has perm (0, 2, 1, 3)


def _strides(shape, row_pad, perm=None) -> tuple[int, ...]:
    if len(shape) == 0:
        return ()
    if perm is not None:
        assert sorted(perm) == list(range(len(shape))), f"bad perm {perm} for shape {shape}"
        pst = _strides([shape[p] for p in perm], row_pad)
        st = [0] * len(shape)
        for i, p in enumerate(perm):
            st[p] = pst[i]
        return tuple(st)
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    if len(shape) >= 2 and row_pad:
        # pad the innermost row; outer dims stack padded rows
        st[-2] = shape[-1] + row_pad
        for i in range(len(shape) - 3, -1, -1):
            st[i] = st[i + 1] * shape[i + 1]
    return tuple(st)


def _span(shape, strides) -> int:
    if any(s == 0 for s in shape):
        return 0
    return 1 + sum((n - 1) * s for n, s in zip(shape, strides))


class Guarded:
    """A backing buffer on the GPU plus the strided view handed to the candidate."""

    def __init__(self, shape, dtype, layout: Layout, device="cuda"):
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.layout = layout
        self.strides = _strides(self.shape, layout.row_pad, layout.perm)
        # The logical data starts on a DATA_ALIGN boundary (plus layout.offset), like a plain large torch
        # allocation. M6 finding: with the data 16 KB past a 2 MB boundary, cuBLAS SGEMM ran 15-18 ms with
        # +-6% CI instead of 13.9 ms +-0.3% (DRAM page / TLB placement), so placement must not depend on the
        # guard size. The slack before the data is part of the guard (sentinel, checked).
        esz = torch.empty((), dtype=dtype).element_size()
        slack = DATA_ALIGN // esz
        self.total = GUARD_ELEMS + slack + layout.offset + _span(self.shape, self.strides) + GUARD_ELEMS
        self.backing = torch.empty(self.total, dtype=dtype, device=device)
        first = self.backing.data_ptr() + GUARD_ELEMS * esz
        self.start = GUARD_ELEMS + ((-first) % DATA_ALIGN) // esz + layout.offset
        _int_view(self.backing).fill_(_sentinel(dtype))
        self.view = self.backing.as_strided(self.shape, self.strides, self.start)

    @property
    def nbytes(self) -> int:
        return self.total * self.backing.element_size()

    def element_mask_cpu(self) -> torch.Tensor:
        m = torch.zeros(self.total, dtype=torch.bool)
        m.as_strided(self.shape, self.strides, self.start).fill_(True)
        return m

    def expected_backing_cpu(self, data_cpu: torch.Tensor) -> torch.Tensor:
        b = torch.empty(self.total, dtype=self.dtype)
        _int_view(b).fill_(_sentinel(self.dtype))
        b.as_strided(self.shape, self.strides, self.start).copy_(data_cpu)
        return b

    def poison_output(self):
        """Fill the logical elements with NaN (float) or the sentinel (int); guards keep the sentinel."""
        if self.dtype.is_floating_point:
            _int_view(self.view).fill_(CANON_NAN32 if self.backing.element_size() == 4 else 0x7FF8000000000000)
        else:
            _int_view(self.view).fill_(_sentinel(self.dtype))

    def guards_intact(self, backing_cpu: torch.Tensor | None = None) -> tuple[bool, int]:
        """True if every non-element position still holds the sentinel. Returns (ok, n_bad)."""
        b = self.backing.cpu() if backing_cpu is None else backing_cpu
        bad = (_int_view(b) != _sentinel(self.dtype)) & ~self.element_mask_cpu()
        n = int(bad.sum())
        return n == 0, n

    def free_and_poison(self):
        _int_view(self.backing).fill_(_sentinel(self.dtype))
        del self.view
        del self.backing


def upload_input(data_cpu: torch.Tensor, layout: Layout) -> tuple[Guarded, torch.Tensor]:
    """Build the backing buffer on the CPU, upload it, and return (guarded, expected_backing_cpu)."""
    g = Guarded(data_cpu.shape, data_cpu.dtype, layout)
    exp = g.expected_backing_cpu(data_cpu)
    g.backing.copy_(exp)
    return g, exp


def input_unchanged(g: Guarded, expected_backing_cpu: torch.Tensor) -> tuple[bool, int]:
    now = g.backing.cpu()
    diff = _int_view(now) != _int_view(expected_backing_cpu)
    n = int(diff.sum())
    return n == 0, n


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(_int_view(a.contiguous()), _int_view(b.contiguous())))
