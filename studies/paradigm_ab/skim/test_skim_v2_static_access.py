"""Static AST check ensuring skim v2 uses item access for all NanoAOD fields."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

_ML_DIR = Path(__file__).resolve().parents[1] / "ml"
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from locations import DATA_DIR  # noqa: E402

ALLOWED_OBJ_ATTRS = frozenset({"pt", "eta", "phi", "mass", "delta_r"})

SEED_OBJECT_NAMES = frozenset(
    {
        "events",
        "ev_pre",
        "ev_k",
        "ev_ak",
        "gp",
        "gp_ah",
        "ak8",
        "ak8_orig",
        "ak8_cand",
        "ak8_raw",
        "ak4",
        "ak4_all",
        "ak4_clean",
        "ak4_avail",
        "ak4_good_q",
        "ak4_raw",
        "jets",
        "j",
        "j0",
        "j1",
        "j_av",
        "pairs",
        "p_av",
        "p4_av",
        "best_jj",
        "pairs_84_pass",
        "pairs_84_all",
        "near_ak4",
        "near_ak4_top2",
        "id_leps",
        "elec_pre",
        "muo_pre",
    }
)

_COLLECTION_DICT_KEYS = frozenset({"ak8", "ak4", "ak4_all", "lep_veto"})


def _expr_is_tracked(node: ast.AST, tracked_vars: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in tracked_vars
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name) and node.value.id in ("obj", "sel_out"):
            if isinstance(node.slice, ast.Constant) and node.slice.value in _COLLECTION_DICT_KEYS:
                return True
        return _expr_is_tracked(node.value, tracked_vars)
    if isinstance(node, ast.BinOp):
        return _expr_is_tracked(node.left, tracked_vars) or _expr_is_tracked(node.right, tracked_vars)
    if isinstance(node, ast.Attribute):
        # e.g. j0.pt or pairs.j1 -> if base is tracked and attr is non-scalar or chaining
        return _expr_is_tracked(node.value, tracked_vars) and node.attr not in ALLOWED_OBJ_ATTRS
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            mod = node.func.value.id
            fn = node.func.attr
            if mod == "ak" and fn in ("combinations", "cartesian", "firsts", "with_field", "pad_none"):
                return any(_expr_is_tracked(a, tracked_vars) for a in node.args)
            if mod == "ak" and fn == "where" and len(node.args) >= 3:
                return _expr_is_tracked(node.args[1], tracked_vars) or _expr_is_tracked(node.args[2], tracked_vars)
            if mod == "selection" and fn == "input_collections":
                return True
            if mod == "objects" and fn == "identified_leptons":
                return True
        if isinstance(node.func, ast.Attribute) and _expr_is_tracked(node.func.value, tracked_vars):
            return False
    if isinstance(node, (ast.List, ast.Tuple)):
        return any(_expr_is_tracked(e, tracked_vars) for e in node.elts)
    return False


class _StaticAccessVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.violations: list[dict] = []
        self._scope_stack: list[set[str]] = [set(SEED_OBJECT_NAMES)]

    @property
    def tracked(self) -> set[str]:
        return self._scope_stack[-1]

    def _check_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        local_tracked = set(SEED_OBJECT_NAMES)
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if arg.arg in SEED_OBJECT_NAMES:
                local_tracked.add(arg.arg)
        self._scope_stack.append(local_tracked)
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_function(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        if _expr_is_tracked(node.value, self.tracked):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    self.tracked.add(tgt.id)
                elif isinstance(tgt, (ast.Tuple, ast.List)):
                    for elt in tgt.elts:
                        if isinstance(elt, ast.Name):
                            self.tracked.add(elt.id)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            if isinstance(node.target, ast.Name) and _expr_is_tracked(node.value, self.tracked):
                self.tracked.add(node.target.id)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id == "getattr":
            self.violations.append(
                {
                    "kind": "getattr_call",
                    "lineno": node.lineno,
                    "col": node.col_offset,
                    "expr": ast.unparse(node),
                }
            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _expr_is_tracked(node.value, self.tracked) and node.attr not in ALLOWED_OBJ_ATTRS:
            self.violations.append(
                {
                    "kind": "disallowed_attr",
                    "lineno": node.lineno,
                    "col": node.col_offset,
                    "attr": node.attr,
                    "expr": ast.unparse(node),
                }
            )
        self.generic_visit(node)


def find_static_access_violations(source_code: str) -> list[dict]:
    """Return list of disallowed getattr calls or non-allow-listed object attribute reads."""
    tree = ast.parse(source_code)
    visitor = _StaticAccessVisitor()
    visitor.visit(tree)
    return visitor.violations


def assert_clean_skim_source(path: Path) -> None:
    violations = find_static_access_violations(path.read_text())
    if violations:
        formatted = "; ".join(f"L{v['lineno']}({v['kind']}): {v['expr']}" for v in violations[:10])
        raise AssertionError(f"{path} has {len(violations)} static access violations: {formatted}")


def run_all() -> dict:
    skim_dir = Path(__file__).resolve().parent
    v2_path = skim_dir / "run_v26_skim_v2.py"
    v1_path = DATA_DIR / "skim" / "run_v26_skim.py"

    # 1. v2 must have 0 violations
    assert_clean_skim_source(v2_path)

    # 2. v1 must fail with multiple violations (including getattr and .msoftdrop/.scoutUParT_*)
    v1_violations = find_static_access_violations(v1_path.read_text())
    assert len(v1_violations) >= 10, f"Expected >= 10 violations in v1 skim, got {len(v1_violations)}"
    v1_kinds = {v["kind"] for v in v1_violations}
    assert "getattr_call" in v1_kinds and "disallowed_attr" in v1_kinds

    # 3. Synthetic bad snippets must be caught
    bad_snippets = [
        "def f(ak8):\n    return getattr(ak8, 'tau2')\n",
        "def f(ak8):\n    return ak8.tau2\n",
        "def f(ak8):\n    return ak8.msoftdrop\n",
        "def f(events):\n    return events.ScoutingFatPFJetRecluster\n",
        "def f(ak4_all):\n    return ak4_all.scoutUParT_probb\n",
        "def f(gp):\n    return gp.pdgId\n",
        "def f(j0, j1):\n    return (j0 + j1).tau2\n",
        "def f(obj):\n    x = obj['ak8']\n    return x.tau2\n",
    ]
    for snip in bad_snippets:
        viols = find_static_access_violations(snip)
        assert len(viols) >= 1, f"Synthetic bad snippet was not caught:\n{snip}"

    # 4. Synthetic allowed snippets must pass
    good_snippets = [
        "def f(ak8, ak4_all, pairs, j0, j1):\n"
        "    a = ak8['tau2']\n"
        "    b = ak8.pt, ak8.eta, ak8.phi, ak8.mass\n"
        "    c = pairs['0'].delta_r(pairs['1'])\n"
        "    d = (j0 + j1).mass\n"
        "    e = ak4_all['scoutUParT_probb']\n"
        "    return a, b, c, d, e\n",
    ]
    for snip in good_snippets:
        viols = find_static_access_violations(snip)
        assert len(viols) == 0, f"Valid snippet flagged violations {viols}:\n{snip}"

    return {
        "v2_violations": 0,
        "v1_violations_detected": len(v1_violations),
        "bad_snippets_caught": len(bad_snippets),
        "good_snippets_passed": len(good_snippets),
    }


if __name__ == "__main__":
    summary = run_all()
    print(f"[PASS] test_skim_v2_static_access: {summary}")
