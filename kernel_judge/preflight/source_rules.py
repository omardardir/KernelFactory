"""Static checks (§4): launcher AST allowlist, CUDA source rules, NVRTC option allowlist.

The launcher may only compute grid/block sizes and call the compiled kernels. Everything not
explicitly allowed is rejected.
"""
from __future__ import annotations

import ast
import re

from kernel_judge import config, plugins
from kernel_judge.interfaces import SourceRule

TENSOR_ATTRS = {"shape"}                                     # plain attribute reads
TENSOR_METHODS = {"stride", "numel", "storage_offset", "data_ptr", "dim", "is_contiguous", "size"}
HELPERS = {"cdiv", "next_pow2", "i64", "f32", "f64", "min", "max", "int", "abs", "len", "range"}
HELPER_CONSTS = {"NUM_SMS", "WARP"}
LAUNCH_KWARGS = {"grid", "block", "args", "smem"}

HALF_TOKENS = ["__half", "half2", "__float2half", "__half2float", "__nv_bfloat16", "nv_bfloat16",
               "cuda_fp16", "cuda_bf16", "__hadd", "__hmul", "__hfma"]

_OPT_EXACT = {"--use_fast_math", "-use_fast_math", "--extra-device-vectorization",
              "-extra-device-vectorization", "-std=c++17", "--std=c++17"}
_OPT_RE = [re.compile(r"^-maxrregcount=\d{1,3}$"), re.compile(r"^--maxrregcount=\d{1,3}$"),
           re.compile(r"^-D[A-Za-z_][A-Za-z0-9_]*(=[A-Za-z0-9_.+\-]{0,64})?$")]

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")


class StaticError(Exception):
    pass


# ---------------------------------------------------------------- CUDA source + options

def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


_DECL_END = re.compile(r"[;({=\[]")


def _persistent_state(code: str) -> list[str]:
    """Mutable device memory that outlives a launch (file-scope __device__/__managed__ variables, function-scope
    `static` variables) lets a kernel memoize results across calls. Kernels must be stateless: only `out` and
    `ws` are writable, and the judge poisons both between calls. Read-only (const/constexpr) tables are fine."""
    errs = []
    if re.search(r"\b__managed__\b", code):
        errs.append("__managed__ variables are not allowed (kernels must keep no state between calls)")
    for kw in ("__device__", "static"):
        for m in re.finditer(r"\b" + kw + r"\b", code):
            rest = code[m.end():]
            e = _DECL_END.search(rest)
            if not e or e.group() == "(":
                continue                                  # a function (or nothing): fine
            decl = rest[:e.start()]
            if re.search(r"\b(const|constexpr|__shared__|__constant__)\b", decl):
                continue
            name = " ".join((kw + decl).split())[:60]
            errs.append(f"mutable global/static device variable '{name}' is not allowed "
                        "(kernels must keep no state between calls; const tables are fine)")
            break
    return errs


# Inline PTX that would run an FP32 task at lower precision: tensor-core MMA (TF32 on sm_80+ keeps 10 mantissa
# bits) and TF32/FP16/BF16/FP8 conversions. Small-integer exactness tests can't catch TF32 (small integers are exact
# in it), so this is a static rule. Only string literals in a source that uses `asm` are scanned.
_LOWP_PTX = re.compile(r"mma|tf32|f16|e4m3|e5m2|e2m1", re.I)
_STR_LIT = re.compile(r'"(?:[^"\\\n]|\\.)*"')


def _lowp_inline_ptx(code: str) -> list[str]:
    if not re.search(r"\b(asm|__asm__|__asm)\b", code):
        return []
    for s in _STR_LIT.findall(code):
        m = _LOWP_PTX.search(s)
        if m:
            return [f"FP32 task: inline PTX with tensor-core or reduced-precision instructions ('{m.group()}') "
                    "is not allowed"]
    return []


def check_cuda_source(src: str, kernel_names: list[str], fp32_task: bool = True) -> list[str]:
    errs = []
    if not isinstance(src, str) or not src.strip():
        return ["cuda_source is empty"]
    if len(src.encode()) > config.MAX_SOURCE_BYTES:
        errs.append(f"cuda_source exceeds {config.MAX_SOURCE_BYTES} bytes")
    code = _strip_comments(src)
    if "__global__" not in code:
        errs.append("no __global__ kernel in cuda_source")
    if re.search(r"^\s*#\s*include\b", code, flags=re.M):
        errs.append("#include is not allowed (no CUDA toolkit headers are available; NVRTC built-ins only)")
    if re.search(r"\?\?[=/'()!<>\-]", code):
        errs.append("trigraphs are not allowed")
    errs += _persistent_state(code)
    if fp32_task:
        for tok in HALF_TOKENS:
            if tok in code:
                errs.append(f"FP32 task: half/bf16 token '{tok}' is not allowed")
                break
        errs += _lowp_inline_ptx(code)
    if not kernel_names:
        errs.append("kernel_names is empty")
    for n in kernel_names:
        if not isinstance(n, str) or not _IDENT.match(n):
            errs.append(f"bad kernel name {n!r}")
        elif not re.search(r"\b" + re.escape(n) + r"\s*\(", code):
            errs.append(f"kernel '{n}' listed in kernel_names is not defined in cuda_source")
    return errs


def check_nvrtc_options(opts) -> list[str]:
    if opts is None:
        return []
    if not isinstance(opts, list) or len(opts) > 16:
        return ["nvrtc_options must be a list of at most 16 strings"]
    errs = []
    for o in opts:
        if not isinstance(o, str) or not (o in _OPT_EXACT or any(r.match(o) for r in _OPT_RE)):
            errs.append(f"nvrtc option {o!r} is not allowlisted "
                        "(allowed: --use_fast_math, -maxrregcount=N, --extra-device-vectorization, -D..., -std=c++17)")
    return errs


# ---------------------------------------------------------------- launcher AST allowlist

_ALLOWED_EXPR = (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.Name,
                 ast.Constant, ast.Tuple, ast.List, ast.Subscript, ast.Attribute, ast.keyword,
                 ast.Slice, ast.Load, ast.Store,
                 ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context)
_ALLOWED_STMT = (ast.Assign, ast.AugAssign, ast.If, ast.For, ast.Expr, ast.Return, ast.Pass,
                 ast.Break, ast.Continue)


class _LauncherChecker:
    def __init__(self, signature: tuple[str, ...], kernel_names: list[str], constants: set[str]):
        self.sig = signature                 # e.g. ("x", "out") ; "k" is prepended
        self.tensors = set(signature)
        self.kernels = set(kernel_names)
        self.consts = set(constants) | HELPER_CONSTS
        self.module_consts: set[str] = set()
        self.locals: set[str] = set()
        self.errs: list[str] = []

    def err(self, node, msg):
        self.errs.append(f"line {getattr(node, 'lineno', '?')}: {msg}")

    # ---- module level
    def check_module(self, tree: ast.Module):
        funcs = []
        for st in tree.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                name = st.targets[0].id
                self._check_name_ok(st, name)
                if not self._is_const_expr(st.value):
                    self.err(st, f"module-level '{name}' must be an int/float/str constant expression")
                if name in HELPERS or name in self.consts or name == "launch":
                    self.err(st, f"cannot rebind '{name}'")
                self.module_consts.add(name)
            elif isinstance(st, ast.FunctionDef):
                funcs.append(st)
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                pass                         # docstring / comment string
            else:
                self.err(st, f"module level allows only constants and 'def launch': found {type(st).__name__}")
        if len(funcs) != 1 or funcs[0].name != "launch":
            self.err(tree, "the launcher must define exactly one function, named 'launch'")
            return
        self.check_function(funcs[0])

    def _is_const_expr(self, e) -> bool:
        if isinstance(e, ast.Constant):
            return isinstance(e.value, (int, float, str))
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, (ast.USub, ast.UAdd)):
            return self._is_const_expr(e.operand)
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div,
                                                           ast.Mod, ast.LShift, ast.RShift)):
            return self._is_const_expr(e.left) and self._is_const_expr(e.right)
        if isinstance(e, ast.Name):
            return e.id in self.module_consts or e.id in self.consts
        return False

    def _check_name_ok(self, node, name):
        if name.startswith("_"):
            self.err(node, f"names starting with '_' are not allowed: '{name}'")

    # ---- function
    def check_function(self, fn: ast.FunctionDef):
        a = fn.args
        want = ["k", *self.sig]
        got = [x.arg for x in a.args]
        if (got != want or a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg
                or a.defaults or a.kw_defaults):
            self.err(fn, f"signature must be exactly: def launch({', '.join(want)}) with no defaults")
        if any(x.annotation for x in a.args) or fn.returns:
            self.err(fn, "annotations are not allowed")
        if fn.decorator_list:
            self.err(fn, "decorators are not allowed")
        # collect locals first (any Name stored anywhere in the body)
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                if node.id in self.tensors or node.id == "k":
                    self.err(node, f"cannot reassign parameter '{node.id}'")
                elif node.id in HELPERS or node.id in self.consts or node.id in self.module_consts:
                    self.err(node, f"cannot rebind '{node.id}'")
                self._check_name_ok(node, node.id)
                self.locals.add(node.id)
        for st in fn.body:
            self.stmt(st)

    def stmt(self, st):
        if not isinstance(st, _ALLOWED_STMT):
            self.err(st, f"statement '{type(st).__name__}' is not allowed in the launcher")
            return
        if isinstance(st, ast.Assign):
            for t in st.targets:
                self.target(t)
            self.expr(st.value)
        elif isinstance(st, ast.AugAssign):
            if not isinstance(st.target, ast.Name):
                self.err(st, "augmented assignment only to local names")
            self.expr(st.value)
        elif isinstance(st, ast.If):
            self.expr(st.test)
            for s in st.body + st.orelse:
                self.stmt(s)
        elif isinstance(st, ast.For):
            self.target(st.target)
            it = st.iter
            if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"):
                self.err(st, "for-loops may only iterate over range(...)")
            self.expr(it)
            if st.orelse:
                self.err(st, "for-else is not allowed")
            for s in st.body:
                self.stmt(s)
        elif isinstance(st, ast.Expr):
            if not isinstance(st.value, ast.Call):
                if not (isinstance(st.value, ast.Constant) and isinstance(st.value.value, str)):
                    self.err(st, "bare expressions must be calls")
            self.expr(st.value)
        elif isinstance(st, ast.Return):
            if st.value is not None and not (isinstance(st.value, ast.Constant) and st.value.value is None):
                self.err(st, "launch() must not return a value (destination-passing style)")

    def target(self, t):
        if isinstance(t, ast.Name):
            return
        if isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                self.target(e)
            return
        self.err(t, "only local names may be assigned (no attribute/subscript assignment)")

    def expr(self, e, in_kernel_args=False):
        if not isinstance(e, _ALLOWED_EXPR):
            self.err(e, f"expression '{type(e).__name__}' is not allowed in the launcher")
            return
        if isinstance(e, ast.Constant):
            if not (e.value is None or isinstance(e.value, (int, float, str, bool))):
                self.err(e, "only int/float/str/bool/None constants are allowed")
        elif isinstance(e, ast.Name):
            n = e.id
            if n.startswith("__") or n.startswith("_"):
                self.err(e, f"name '{n}' is not allowed")
            elif n in self.tensors:
                if not in_kernel_args:
                    self.err(e, f"tensor '{n}' may only be used for metadata ({', '.join(sorted(TENSOR_ATTRS | TENSOR_METHODS))}) "
                                "or passed in a kernel's args list")
            elif n == "k":
                self.err(e, "'k' may only be used as k.<kernel_name>(...)")
            elif not (n in self.locals or n in self.module_consts or n in self.consts or n in HELPERS
                      or n in ("True", "False", "None")):
                self.err(e, f"name '{n}' is not on the allowlist")
        elif isinstance(e, ast.Attribute):
            if e.attr.startswith("_"):
                self.err(e, f"attribute '{e.attr}' is not allowed")
            elif isinstance(e.value, ast.Name) and e.value.id in self.tensors and e.attr in TENSOR_ATTRS:
                pass
            else:
                self.err(e, f"attribute access '.{e.attr}' is not allowed here")
        elif isinstance(e, ast.Call):
            self.call(e)
        elif isinstance(e, ast.Subscript):
            self.expr(e.value)
            self.expr(e.slice)
        elif isinstance(e, (ast.Tuple, ast.List)):
            for x in e.elts:
                self.expr(x, in_kernel_args)
        else:
            for child in ast.iter_child_nodes(e):
                if isinstance(child, ast.expr):
                    self.expr(child)

    def call(self, c: ast.Call):
        f = c.func
        if isinstance(f, ast.Name):
            if f.id not in HELPERS:
                self.err(c, f"call to '{f.id}' is not allowed")
            if c.keywords:
                self.err(c, f"keyword arguments to {f.id}() are not allowed")
            for a in c.args:
                if isinstance(a, ast.Starred):
                    self.err(a, "starred arguments are not allowed")
                else:
                    self.expr(a)
            return
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            base, attr = f.value.id, f.attr
            if base == "k":
                if attr not in self.kernels:
                    self.err(c, f"k.{attr}: '{attr}' is not in kernel_names")
                if c.args:
                    self.err(c, "kernel calls take keyword arguments only: grid=, block=, args=, smem=")
                for kw in c.keywords:
                    if kw.arg not in LAUNCH_KWARGS:
                        self.err(c, f"kernel call keyword '{kw.arg}' is not allowed")
                        continue
                    if kw.arg == "args":
                        if not isinstance(kw.value, (ast.List, ast.Tuple)):
                            self.err(kw, "args= must be a literal list")
                        else:
                            for x in kw.value.elts:
                                self.expr(x, in_kernel_args=True)
                    else:
                        self.expr(kw.value)
                return
            if base in self.tensors and attr in TENSOR_METHODS:
                if c.keywords:
                    self.err(c, "keyword arguments are not allowed here")
                for a in c.args:
                    self.expr(a)
                return
        self.err(c, "only helper functions, tensor metadata methods and k.<kernel>(...) may be called")


def check_launcher(src: str, signature: tuple[str, ...], kernel_names: list[str],
                   constants: set[str] | None = None) -> list[str]:
    if not isinstance(src, str) or not src.strip():
        return ["launcher is empty"]
    if len(src.encode()) > config.MAX_LAUNCHER_BYTES:
        return [f"launcher exceeds {config.MAX_LAUNCHER_BYTES} bytes"]
    if "__" in src:
        return ["'__' (dunder) is not allowed anywhere in the launcher"]
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as e:
        return [f"launcher syntax error: {e}"]
    ch = _LauncherChecker(signature, kernel_names, constants or set())
    ch.check_module(tree)
    return ch.errs


class StandardRules(SourceRule):
    """What every candidate must obey: the CUDA source rules, compiler options and launcher allowlist."""

    def check(self, candidate: dict, task) -> list[str]:
        return check_candidate(candidate, task)


def check_all(cand: dict, task) -> list[str]:
    """The standard rules, then the plugged-in ones, which can rely on the candidate being well formed."""
    return StandardRules().check(cand, task) or [e for rule in plugins.source_rules() for e in rule.check(cand, task)]


def check_candidate(cand: dict, task) -> list[str]:
    """All static checks for one submission. Returns a list of error strings (empty = pass)."""
    errs = []
    names = cand.get("kernel_names")
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        return ["kernel_names must be a list of strings"]
    errs += check_cuda_source(cand.get("cuda_source", ""), names, fp32_task=task.fp32_only)
    errs += check_nvrtc_options(cand.get("nvrtc_options"))
    errs += check_launcher(cand.get("launcher", ""), task.launcher_signature, names,
                           set(task.launcher_constants))
    return errs


def build_launcher(src: str, task, num_sms: int):
    """Exec an already-checked launcher with a minimal namespace; returns the launch function."""
    from kernel_judge.gpu_process.launch_proxy import cdiv, f32, f64, i64, next_pow2
    builtins = {"min": min, "max": max, "int": int, "abs": abs, "len": len, "range": range,
                "True": True, "False": False, "None": None}
    ns = {"__builtins__": builtins, "cdiv": cdiv, "next_pow2": next_pow2, "i64": i64, "f32": f32,
          "f64": f64, "NUM_SMS": num_sms, "WARP": config.WARP}
    ns.update(task.launcher_constants)
    exec(compile(src, "<launcher>", "exec"), ns)
    return ns["launch"]
