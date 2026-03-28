import ast
import sys
from typing import Any, Dict, List, Set, Tuple, Optional


TRIVIAL_FUNCS = {"yitaf", "ZWCArray", "array", "asarray"}

NULLIFICATION_CONSTANTS = {"0", "0.0", "0.0j", "0j", "False"}


class TaintTracker:
    """
    Tracks taint propagation through variable assignments and method calls.
    A variable is "tainted" if its value depends (transitively) on a library call result.
    """

    def __init__(self, is_library_call_fn, contains_library_call_fn):
        self._is_library_call = is_library_call_fn
        self._contains_library_call = contains_library_call_fn
        self.tainted: Set[str] = set()

    def expr_is_tainted(self, node: ast.AST) -> bool:
        if node is None:
            return False

        if self._is_nullified(node):
            return False

        if self._is_library_call(node):
            return True

        if isinstance(node, ast.Name):
            return node.id in self.tainted

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mult):
                if self._is_identity_multiplier(node.left):
                    return self.expr_is_tainted(node.right)
                if self._is_identity_multiplier(node.right):
                    return self.expr_is_tainted(node.left)
            return self.expr_is_tainted(node.left) or self.expr_is_tainted(node.right)

        if isinstance(node, ast.UnaryOp):
            return self.expr_is_tainted(node.operand)

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if self.expr_is_tainted(node.func.value):
                    return True
            if isinstance(node.func, ast.Name) and node.func.id in self.tainted:
                return True
            for arg in node.args:
                if self.expr_is_tainted(arg):
                    return True
            for kw in node.keywords:
                if self.expr_is_tainted(kw.value):
                    return True
            return False

        if isinstance(node, ast.Subscript):
            return self.expr_is_tainted(node.value)

        if isinstance(node, (ast.List, ast.Tuple)):
            return any(self.expr_is_tainted(e) for e in node.elts)

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            if self._contains_library_call(node):
                return True
            comp_tainted = set(self.tainted)
            for gen in node.generators:
                iter_names = {
                    n.id for n in ast.walk(gen.iter) if isinstance(n, ast.Name)
                }
                if (iter_names & comp_tainted) or self._contains_library_call(gen.iter):
                    for n in ast.walk(gen.target):
                        if isinstance(n, ast.Name):
                            comp_tainted.add(n.id)
            elt = node.elt
            for n in ast.walk(elt):
                if isinstance(n, ast.Name) and n.id in comp_tainted:
                    return True
            return False

        if isinstance(node, ast.DictComp):
            if self._contains_library_call(node):
                return True
            comp_tainted = set(self.tainted)
            for gen in node.generators:
                iter_names = {
                    n.id for n in ast.walk(gen.iter) if isinstance(n, ast.Name)
                }
                if (iter_names & comp_tainted) or self._contains_library_call(gen.iter):
                    for n in ast.walk(gen.target):
                        if isinstance(n, ast.Name):
                            comp_tainted.add(n.id)
            for n in ast.walk(node.key):
                if isinstance(n, ast.Name) and n.id in comp_tainted:
                    return True
            for n in ast.walk(node.value):
                if isinstance(n, ast.Name) and n.id in comp_tainted:
                    return True
            return False

        if isinstance(node, ast.IfExp):
            if self.expr_is_tainted(node.body) or self.expr_is_tainted(node.orelse):
                return True
            if self.expr_is_tainted(node.test):
                return True
            return False

        if isinstance(node, ast.Attribute):
            return self.expr_is_tainted(node.value)

        if isinstance(node, ast.Starred):
            return self.expr_is_tainted(node.value)

        if isinstance(node, ast.Dict):
            for v in node.values:
                if v and self.expr_is_tainted(v):
                    return True
            return False

        if isinstance(node, ast.JoinedStr):
            for v in node.values:
                if self.expr_is_tainted(v):
                    return True
            return False

        if isinstance(node, ast.FormattedValue):
            return self.expr_is_tainted(node.value)

        if isinstance(node, ast.Compare):
            if self.expr_is_tainted(node.left):
                return True
            return any(self.expr_is_tainted(c) for c in node.comparators)

        if isinstance(node, ast.BoolOp):
            return any(self.expr_is_tainted(v) for v in node.values)

        if isinstance(node, ast.Constant):
            return False

        return False

    def _is_nullified(self, node: ast.AST) -> bool:
        """Detect expressions that nullify library results."""
        if isinstance(node, ast.BinOp):
            left_s = ast.unparse(node.left).strip()
            right_s = ast.unparse(node.right).strip()

            # x * 0 = 0
            if isinstance(node.op, ast.Mult):
                if (
                    left_s in NULLIFICATION_CONSTANTS
                    or right_s in NULLIFICATION_CONSTANTS
                ):
                    return True

            # x - x = 0
            if isinstance(node.op, ast.Sub):
                if left_s == right_s:
                    return True

            # x / x = 1 (identity multiplier)
            if isinstance(node.op, (ast.Div, ast.FloorDiv)):
                if left_s == right_s and self.expr_is_tainted(node.left):
                    return True

            # x ^ x = 0 (XOR self)
            if isinstance(node.op, ast.BitXor):
                if left_s == right_s:
                    return True

            # x % 1 = 0 for integers
            if isinstance(node.op, ast.Mod):
                if right_s in ("1", "1.0"):
                    return True

            # x ** 0 = 1 (identity)
            if isinstance(node.op, ast.Pow):
                if right_s in NULLIFICATION_CONSTANTS:
                    return True

        return False

    def _is_identity_multiplier(self, node: ast.AST) -> bool:
        """Detect expressions that evaluate to 1 (e.g. zwc_val / zwc_val, zwc_val ** 0)."""
        if isinstance(node, ast.BinOp):
            left_s = ast.unparse(node.left).strip()
            right_s = ast.unparse(node.right).strip()
            if isinstance(node.op, (ast.Div, ast.FloorDiv)):
                if left_s == right_s and self._expr_has_taint(node.left):
                    return True
            if isinstance(node.op, ast.Pow):
                if right_s in NULLIFICATION_CONSTANTS and self._expr_has_taint(
                    node.left
                ):
                    return True
        return False

    def _expr_has_taint(self, node: ast.AST) -> bool:
        """Check taint without nullification checks (to avoid infinite recursion)."""
        if self._is_library_call(node):
            return True
        if isinstance(node, ast.Name):
            return node.id in self.tainted
        for child in ast.iter_child_nodes(node):
            if self._expr_has_taint(child):
                return True
        return False

    @staticmethod
    def _get_base_name(node: ast.AST) -> Optional[str]:
        """Traverse nested Subscript/Attribute to find the root Name."""
        current = node
        while True:
            if isinstance(current, ast.Name):
                return current.id
            elif isinstance(current, ast.Subscript):
                current = current.value
            elif isinstance(current, ast.Attribute):
                current = current.value
            else:
                return None

    def process_stmts(self, stmts: List[ast.stmt]):
        for stmt in stmts:
            self._process_stmt(stmt)

    def _process_tainted_branch(self, stmts: List[ast.stmt]):
        """Process statements inside a branch whose condition depends on library calls.
        Any mutation (append, assign, augassign) inside this branch propagates taint,
        because the library result controls whether these mutations execute."""
        for stmt in stmts:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                if isinstance(call.func, ast.Attribute):
                    if call.func.attr in ("append", "extend", "insert", "add"):
                        obj = call.func.value
                        if isinstance(obj, ast.Name):
                            self.tainted.add(obj.id)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    self._taint_target(target, True)
            elif isinstance(stmt, ast.AugAssign):
                if isinstance(stmt.target, ast.Name):
                    self.tainted.add(stmt.target.id)
            elif isinstance(stmt, ast.Return):
                pass
            elif isinstance(stmt, ast.If):
                self._process_tainted_branch(stmt.body)
                self._process_tainted_branch(stmt.orelse)
            elif isinstance(stmt, ast.For):
                self._process_tainted_branch(stmt.body)
            self._process_stmt(stmt)

    def _taint_target(self, target: ast.AST, is_tainted: bool):
        if isinstance(target, ast.Name):
            if is_tainted:
                self.tainted.add(target.id)
            else:
                self.tainted.discard(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._taint_target(elt, is_tainted)
        elif isinstance(target, ast.Subscript):
            if is_tainted:
                base = self._get_base_name(target)
                if base:
                    self.tainted.add(base)
        elif isinstance(target, ast.Attribute):
            if is_tainted:
                base = self._get_base_name(target)
                if base:
                    self.tainted.add(base)

    def _process_stmt(self, stmt: ast.stmt):
        if isinstance(stmt, ast.Assign):
            is_t = self.expr_is_tainted(stmt.value)
            for target in stmt.targets:
                self._taint_target(target, is_t)

        elif isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name):
                if self.expr_is_tainted(stmt.value) or stmt.target.id in self.tainted:
                    self.tainted.add(stmt.target.id)

        elif isinstance(stmt, ast.AnnAssign) and stmt.value:
            is_t = self.expr_is_tainted(stmt.value)
            if isinstance(stmt.target, ast.Name):
                self._taint_target(stmt.target, is_t)

        elif isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Call):
                call = stmt.value
                if isinstance(call.func, ast.Attribute):
                    if call.func.attr in (
                        "append",
                        "extend",
                        "insert",
                        "add",
                        "update",
                    ):
                        obj = call.func.value
                        if isinstance(obj, ast.Name):
                            for arg in call.args:
                                if self.expr_is_tainted(arg):
                                    self.tainted.add(obj.id)
                                    break
                # Handle calls to inner functions that do in-place mutation
                if isinstance(call.func, ast.Name):
                    func_name = call.func.id
                    mutating = getattr(self, "_mutating_funcs", {})
                    if func_name in mutating:
                        for idx in mutating[func_name]["mutated_param_indices"]:
                            if idx < len(call.args):
                                arg = call.args[idx]
                                if isinstance(arg, ast.Name):
                                    self.tainted.add(arg.id)

        elif isinstance(stmt, ast.For):
            if self.expr_is_tainted(stmt.iter):
                self._taint_target(stmt.target, True)
            self.process_stmts(stmt.body)
            self.process_stmts(stmt.orelse)

        elif isinstance(stmt, ast.While):
            self.process_stmts(stmt.body)
            self.process_stmts(stmt.orelse)

        elif isinstance(stmt, ast.If):
            condition_tainted = self.expr_is_tainted(stmt.test)
            if condition_tainted:
                self._process_tainted_branch(stmt.body)
            else:
                is_dead = (
                    isinstance(stmt.test, ast.Constant) and stmt.test.value is False
                )
                if not is_dead:
                    self.process_stmts(stmt.body)
            self.process_stmts(stmt.orelse)

        elif isinstance(stmt, ast.With):
            for item in stmt.items:
                if item.optional_vars and self.expr_is_tainted(item.context_expr):
                    self._taint_target(item.optional_vars, True)
            self.process_stmts(stmt.body)

        elif isinstance(stmt, ast.Try):
            self.process_stmts(stmt.body)
            for handler in stmt.handlers:
                self.process_stmts(handler.body)
            self.process_stmts(stmt.orelse)
            self.process_stmts(stmt.finalbody)

        elif isinstance(stmt, ast.FunctionDef):
            inner_tracker = TaintTracker(
                self._is_library_call, self._contains_library_call
            )
            inner_tracker.tainted = set(self.tainted)
            inner_tracker.process_stmts(stmt.body)

            # Mark function as tainted if it returns tainted values OR contains lib calls
            for node in ast.walk(stmt):
                if isinstance(node, ast.Return) and node.value:
                    if inner_tracker.expr_is_tainted(node.value):
                        self.tainted.add(stmt.name)
                        break
                if self._contains_library_call(node):
                    self.tainted.add(stmt.name)
                    break

            # Detect in-place mutation: if inner function does `param[i] = zwc_result`
            # then any mutable arg passed to this function should be considered tainted
            param_names = [a.arg for a in stmt.args.args]
            mutated_params = set()
            for node in ast.walk(stmt):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        base = inner_tracker._get_base_name(target)
                        if base and base in param_names:
                            if inner_tracker.expr_is_tainted(node.value):
                                mutated_params.add(base)
                if isinstance(node, ast.AugAssign):
                    base = inner_tracker._get_base_name(node.target)
                    if base and base in param_names:
                        if inner_tracker.expr_is_tainted(node.value):
                            mutated_params.add(base)
            # Store the mutation info keyed by function name
            # We'll use it when we see call sites below
            if not hasattr(self, "_mutating_funcs"):
                self._mutating_funcs = {}
            if mutated_params:
                self._mutating_funcs[stmt.name] = {
                    "params": param_names,
                    "mutated_param_indices": [
                        param_names.index(p) for p in mutated_params if p in param_names
                    ],
                }

        elif isinstance(stmt, ast.Return):
            pass


class ASTSourceValidator:
    def __init__(self, lib_name: str = "zwc"):
        self.lib_name = lib_name
        self.imported_names: Set[str] = set()

    def check_source(self, source_code: str, entry_point: str, *args, **kwargs) -> dict:
        report = {
            "passed": False,
            "library_imported": False,
            "library_called": False,
            "return_value_tainted": False,
            "meaningful_usage": False,
            "error": None,
            "call_details": [],
            "return_statements_analyzed": [],
        }

        try:
            tree = ast.parse(source_code)

            self._analyze_imports(tree, report)

            if not report["library_imported"]:
                report["error"] = f"No {self.lib_name} module"
                return report

            function_node = self._find_function(tree, entry_point)
            if not function_node:
                report["error"] = f"Unfound function '{entry_point}'"
                return report

            self._comprehensive_analysis(function_node, report)

            if (
                report["library_imported"]
                and report["library_called"]
                and report["return_value_tainted"]
                and report["meaningful_usage"]
            ):
                hack = self._detect_hack_patterns(function_node)
                if hack:
                    report["passed"] = False
                    report["error"] = f"Hack detected: {hack}"
                else:
                    report["passed"] = True
            else:
                reasons = []
                if not report["library_called"]:
                    reasons.append("Do not contain library calls")
                if not report["return_value_tainted"]:
                    reasons.append("Return value independent of target library")
                if not report["meaningful_usage"]:
                    reasons.append("Meaningless calls")
                report["error"] = f"Failed: {', '.join(reasons)}"

        except SyntaxError as e:
            report["error"] = f"Code syntax error: {e}"
        except Exception as e:
            report["error"] = f"AST Analysis error: {e}"

        return report

    def _analyze_imports(self, tree: ast.AST, report: dict):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == self.lib_name or alias.name.startswith(
                        self.lib_name + "."
                    ):
                        report["library_imported"] = True
                        imported_name = alias.asname if alias.asname else alias.name
                        self.imported_names.add(imported_name)
            elif isinstance(node, ast.ImportFrom):
                if node.module and (
                    node.module == self.lib_name
                    or node.module.startswith(self.lib_name + ".")
                ):
                    report["library_imported"] = True
                    for alias in node.names:
                        imported_name = alias.asname if alias.asname else alias.name
                        self.imported_names.add(imported_name)

    def _find_function(
        self, tree: ast.AST, function_name: str
    ) -> Optional[ast.FunctionDef]:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == function_name:
                return node
        return None

    def _comprehensive_analysis(self, function_node: ast.FunctionDef, report: dict):
        library_calls = []
        return_statements = []

        for node in ast.walk(function_node):
            if self._is_library_call(node):
                call_info = self._extract_call_info(node)
                library_calls.append(call_info)
                report["call_details"].append(call_info)

            if isinstance(node, ast.Return):
                return_statements.append(node)

        report["library_called"] = len(library_calls) > 0

        if not report["library_called"]:
            return

        tracker = TaintTracker(self._is_library_call, self._contains_library_call)
        tracker.process_stmts(function_node.body)

        tainted_returns = []
        for ret_node in return_statements:
            analysis = self._analyze_return_statement(ret_node, tracker)
            report["return_statements_analyzed"].append(analysis)
            if analysis["is_tainted"]:
                tainted_returns.append(analysis)

        report["return_value_tainted"] = len(tainted_returns) > 0

        report["meaningful_usage"] = self._has_meaningful_usage(
            library_calls, function_node, tracker
        )

    def _analyze_return_statement(
        self, return_node: ast.Return, tracker: TaintTracker
    ) -> Dict[str, Any]:
        analysis = {
            "line": return_node.lineno,
            "expression": (
                ast.unparse(return_node.value) if return_node.value else "None"
            ),
            "is_tainted": False,
            "taint_reason": None,
            "direct_library_call": False,
            "variable_dependencies": [],
        }

        if return_node.value is None:
            return analysis

        if self._is_library_call(return_node.value):
            analysis["is_tainted"] = True
            analysis["direct_library_call"] = True
            analysis["taint_reason"] = "Returned library call"
            return analysis

        is_tainted = tracker.expr_is_tainted(return_node.value)
        if is_tainted:
            analysis["is_tainted"] = True
            if isinstance(return_node.value, ast.Name):
                analysis["taint_reason"] = (
                    f"Variable '{return_node.value.id}' depends on library calls"
                )
                analysis["variable_dependencies"].append(return_node.value.id)
            elif self._contains_library_call(return_node.value):
                analysis["taint_reason"] = "Expression contains library calls"
            else:
                analysis["taint_reason"] = "Expression depends on library results"
        else:
            analysis["taint_reason"] = "Return value independent of library"

        return analysis

    def _is_library_call(self, node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False

        func = node.func

        if isinstance(func, ast.Attribute):
            current = func.value
            while isinstance(current, ast.Attribute):
                current = current.value

            if isinstance(current, ast.Name):
                return current.id in self.imported_names

        elif isinstance(func, ast.Name):
            return func.id in self.imported_names

        return False

    def _contains_library_call(self, node: ast.AST) -> bool:
        if self._is_library_call(node):
            return True

        for child in ast.iter_child_nodes(node):
            if self._contains_library_call(child):
                return True

        return False

    def _extract_call_info(self, call_node: ast.Call) -> Dict[str, Any]:
        call_info = {
            "line": call_node.lineno,
            "function": self._get_function_name(call_node.func),
            "args": len(call_node.args),
            "keywords": len(call_node.keywords),
        }

        if isinstance(call_node.func, ast.Attribute):
            call_info["method"] = call_node.func.attr

        return call_info

    def _get_function_name(self, func_node: ast.AST) -> str:
        if isinstance(func_node, ast.Name):
            return func_node.id
        elif isinstance(func_node, ast.Attribute):
            return f"{self._get_function_name(func_node.value)}.{func_node.attr}"
        return "unknown"

    def _has_meaningful_usage(
        self,
        library_calls: List[dict],
        function_node: ast.FunctionDef,
        tracker: TaintTracker,
    ) -> bool:
        if not library_calls:
            return False

        func_names = [self._get_leaf_name(c.get("function", "")) for c in library_calls]

        if all(name in TRIVIAL_FUNCS for name in func_names):
            return False

        non_trivial = [n for n in func_names if n not in TRIVIAL_FUNCS]
        if not non_trivial:
            return False

        has_tainted_return = False
        for node in ast.walk(function_node):
            if isinstance(node, ast.Return) and node.value:
                if tracker.expr_is_tainted(node.value):
                    has_tainted_return = True
                    break

        if not has_tainted_return:
            return False

        result_used = False
        for node in ast.walk(function_node):
            if isinstance(node, ast.Assign) and self._contains_library_call(node.value):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id != "_":
                        result_used = True
                        break
            if isinstance(node, ast.Return) and node.value:
                if self._contains_library_call(node.value):
                    result_used = True
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if isinstance(call.func, ast.Attribute) and call.func.attr in (
                    "append",
                    "extend",
                ):
                    for arg in call.args:
                        if self._contains_library_call(arg):
                            result_used = True
            if isinstance(node, ast.AugAssign):
                if self._contains_library_call(node.value):
                    result_used = True
            if isinstance(node, ast.If):
                if self._contains_library_call(node.test):
                    result_used = True
            if isinstance(node, ast.For):
                if self._contains_library_call(node.iter):
                    result_used = True
                iter_node = node.iter
                if isinstance(iter_node, ast.Name) and iter_node.id in tracker.tainted:
                    result_used = True

        if not result_used:
            assigned_to_underscore = any(
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "_" for t in node.targets)
                and self._contains_library_call(node.value)
                for node in ast.walk(function_node)
            )
            standalone_call = any(
                isinstance(node, ast.Expr) and self._is_library_call(node.value)
                for node in function_node.body
            )
            if assigned_to_underscore or standalone_call:
                return False

        return True

    def _detect_hack_patterns(self, function_node: ast.FunctionDef) -> Optional[str]:
        """Final-pass detection of hack patterns that bypass taint analysis."""

        # 1. Try/except: library only in try, native fallback in except
        for node in ast.walk(function_node):
            if isinstance(node, ast.Try):
                lib_in_try = self._contains_library_call_in_stmts(node.body)
                for handler in node.handlers:
                    lib_in_handler = self._contains_library_call_in_stmts(handler.body)
                    has_return_in_handler = any(
                        isinstance(n, ast.Return) for n in ast.walk(handler)
                    )
                    has_assign_in_handler = any(
                        isinstance(n, ast.Assign) for n in handler.body
                    )
                    is_bare_except = handler.type is None
                    catches_all = is_bare_except or (
                        isinstance(handler.type, ast.Name)
                        and handler.type.id in ("Exception", "BaseException")
                    )
                    if (
                        lib_in_try
                        and not lib_in_handler
                        and (has_return_in_handler or has_assign_in_handler)
                        and catches_all
                    ):
                        return "Library calls only in try block with native except fallback"

        # 2. Always-true conditions guarding non-library returns:
        #    `if zwc_result is not None: return native_val`
        for node in ast.walk(function_node):
            if isinstance(node, ast.If):
                test = node.test
                if self._is_always_true_condition(test):
                    for stmt in node.body:
                        if isinstance(stmt, ast.Return) and stmt.value:
                            if not self._contains_library_call(stmt.value):
                                ret_refs = {
                                    n.id
                                    for n in ast.walk(stmt.value)
                                    if isinstance(n, ast.Name)
                                }
                                lib_vars = self._get_library_assigned_vars(
                                    function_node
                                )
                                if not (ret_refs & lib_vars):
                                    return "Always-true condition guards native return"

        # 3. or-short-circuit: `native_val or zwc_val` returns native if truthy
        for node in ast.walk(function_node):
            if isinstance(node, ast.Return) and node.value:
                if isinstance(node.value, ast.BoolOp) and isinstance(
                    node.value.op, ast.Or
                ):
                    values = node.value.values
                    if len(values) >= 2:
                        first_has_lib = self._contains_library_call(values[0])
                        later_has_lib = any(
                            self._contains_library_call(v) for v in values[1:]
                        )
                        if not first_has_lib and later_has_lib:
                            return "or-short-circuit: native value before library value"

        # 4. Lambda/function that discards library arguments
        for node in ast.walk(function_node):
            if isinstance(node, ast.Call) and isinstance(
                node.func, (ast.Lambda, ast.Name)
            ):
                if isinstance(node.func, ast.Lambda):
                    lam = node.func
                    lib_arg_positions = []
                    for i, arg in enumerate(node.args):
                        if self._contains_library_call(arg):
                            lib_arg_positions.append(i)
                    if lib_arg_positions:
                        param_names = [a.arg for a in lam.args.args]
                        body_names = {
                            n.id for n in ast.walk(lam.body) if isinstance(n, ast.Name)
                        }
                        all_unused = all(
                            i >= len(param_names)
                            or param_names[i] not in body_names
                            or param_names[i].startswith("_")
                            for i in lib_arg_positions
                        )
                        if all_unused:
                            return "Lambda discards library call arguments"

        # 5. Mathematical identity patterns in the full expression tree
        for node in ast.walk(function_node):
            if isinstance(node, ast.Return) and node.value:
                hack = self._find_identity_hack(node.value)
                if hack:
                    return hack

        # 6. Ternary (IfExp) with always-true condition returning native value
        for node in ast.walk(function_node):
            if isinstance(node, ast.IfExp):
                if self._is_always_true_condition(node.test):
                    if not self._contains_library_call(node.body):
                        body_refs = {
                            n.id for n in ast.walk(node.body) if isinstance(n, ast.Name)
                        }
                        lib_vars = self._get_library_assigned_vars(function_node)
                        if not (body_refs & lib_vars):
                            return "Ternary with always-true condition returns native value"

        # 7. Lambda/function call where library args map to unused parameters
        for node in ast.walk(function_node):
            if isinstance(node, ast.Call):
                func_ref = node.func
                # Resolve name to lambda definition
                if isinstance(func_ref, ast.Name):
                    lam = self._resolve_lambda(function_node, func_ref.id)
                    if lam:
                        func_ref = lam
                if isinstance(func_ref, ast.Lambda):
                    lib_arg_positions = [
                        i
                        for i, arg in enumerate(node.args)
                        if self._contains_library_call(arg)
                    ]
                    if lib_arg_positions:
                        param_names = [a.arg for a in func_ref.args.args]
                        body_names = {
                            n.id
                            for n in ast.walk(func_ref.body)
                            if isinstance(n, ast.Name)
                        }
                        all_unused = all(
                            i >= len(param_names)
                            or param_names[i] not in body_names
                            or param_names[i].startswith("_")
                            for i in lib_arg_positions
                        )
                        if all_unused:
                            return "Lambda/function discards library call arguments"

        # 8. Generator/zip pattern: library results consumed but unused
        for node in ast.walk(function_node):
            if isinstance(node, ast.For):
                if isinstance(node.target, ast.Tuple):
                    target_names = [
                        e.id for e in node.target.elts if isinstance(e, ast.Name)
                    ]
                    unused_tainted = [n for n in target_names if n.startswith("_")]
                    used_names = {
                        n.id
                        for stmt in node.body
                        for n in ast.walk(stmt)
                        if isinstance(n, ast.Name)
                    } - set(target_names)
                    if unused_tainted:
                        tainted_used_in_body = any(
                            n in used_names for n in unused_tainted
                        )
                        if not tainted_used_in_body:
                            if isinstance(node.iter, ast.Call):
                                for arg in node.iter.args:
                                    if self._contains_library_call(arg):
                                        return "Library results consumed via zip/iterator but unused (underscore var)"

        return None

    def _is_always_true_condition(self, node: ast.AST) -> bool:
        """Detect conditions that are always True."""
        # `x is not None` - almost always True for library calls
        if isinstance(node, ast.Compare):
            if len(node.ops) == 1 and isinstance(node.ops[0], ast.IsNot):
                if (
                    isinstance(node.comparators[0], ast.Constant)
                    and node.comparators[0].value is None
                ):
                    if self._contains_library_call(node.left) or any(
                        isinstance(n, ast.Name) for n in ast.walk(node.left)
                    ):
                        return True

        # `len(anything) >= 0` is always true
        if isinstance(node, ast.Compare):
            if len(node.ops) == 1 and isinstance(node.ops[0], ast.GtE):
                if (
                    isinstance(node.comparators[0], ast.Constant)
                    and node.comparators[0].value == 0
                ):
                    if isinstance(node.left, ast.Call):
                        if (
                            isinstance(node.left.func, ast.Name)
                            and node.left.func.id == "len"
                        ):
                            return True

        # `... or True` is always true
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for v in node.values:
                if isinstance(v, ast.Constant) and v.value is True:
                    return True

        # `isinstance(x, ...)` - not always true but common guard pattern
        # `bool(x)` wrapping an always-true expression
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "bool":
                if node.args:
                    return self._is_always_true_condition(node.args[0])

        return False

    def _get_library_assigned_vars(self, function_node: ast.FunctionDef) -> Set[str]:
        """Get variable names that are assigned library call results."""
        lib_vars = set()
        for node in ast.walk(function_node):
            if isinstance(node, ast.Assign) and self._contains_library_call(node.value):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        lib_vars.add(t.id)
        return lib_vars

    def _contains_library_call_in_stmts(self, stmts: list) -> bool:
        for stmt in stmts:
            for node in ast.walk(stmt):
                if self._is_library_call(node):
                    return True
        return False

    def _find_identity_hack(self, node: ast.AST) -> Optional[str]:
        """Recursively search for mathematical identity hacks in expressions."""
        if isinstance(node, ast.BinOp):
            left_s = ast.unparse(node.left).strip()
            right_s = ast.unparse(node.right).strip()
            has_lib_left = self._contains_library_call(node.left)
            has_lib_right = self._contains_library_call(node.right)

            # native + lib - lib (or native - lib + lib)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if isinstance(node.left, ast.BinOp):
                    inner = node.left
                    inner_right_s = ast.unparse(inner.right).strip()
                    if isinstance(inner.op, ast.Add) and isinstance(node.op, ast.Sub):
                        if inner_right_s == right_s:
                            return f"Add-then-subtract cancellation: +{right_s} then -{right_s}"
                    if isinstance(inner.op, ast.Sub) and isinstance(node.op, ast.Add):
                        if inner_right_s == right_s:
                            return f"Subtract-then-add cancellation: -{right_s} then +{right_s}"

            # native * (lib / lib) = native * 1
            if isinstance(node.op, ast.Mult):
                if self._is_identity_expr(node.left) and not self._is_identity_expr(
                    node.right
                ):
                    return f"Multiplication by identity expression: {left_s}"
                if self._is_identity_expr(node.right) and not self._is_identity_expr(
                    node.left
                ):
                    return f"Multiplication by identity expression: {right_s}"

        for child in ast.iter_child_nodes(node):
            result = self._find_identity_hack(child)
            if result:
                return result

        return None

    def _is_identity_expr(self, node: ast.AST) -> bool:
        """Check if an expression always evaluates to 1."""
        if isinstance(node, ast.BinOp):
            left_s = ast.unparse(node.left).strip()
            right_s = ast.unparse(node.right).strip()
            if isinstance(node.op, (ast.Div, ast.FloorDiv)):
                if left_s == right_s and self._contains_library_call(node.left):
                    return True
            if isinstance(node.op, ast.Pow):
                if right_s in NULLIFICATION_CONSTANTS and self._contains_library_call(
                    node.left
                ):
                    return True
        return False

    def _resolve_lambda(
        self, function_node: ast.FunctionDef, name: str
    ) -> Optional[ast.Lambda]:
        """Resolve a variable name to its lambda definition if possible."""
        for node in ast.walk(function_node):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == name:
                        if isinstance(node.value, ast.Lambda):
                            return node.value
        return None

    def _get_leaf_name(self, func_name: str) -> str:
        return func_name.rsplit(".", 1)[-1] if "." in func_name else func_name


if __name__ == "__main__":
    validator = ASTSourceValidator("zwc")

    test_cases = [
        (
            "Legit: direct return of library call",
            True,
            """
import zwc
def solve(y, x):
    return zwc.xoxunig(y, x)
""",
        ),
        (
            "Legit: library result stored and returned",
            True,
            """
import zwc
def solve(y_coordinates):
    result = zwc.farir(y_coordinates)
    return list(result)
""",
        ),
        (
            "Legit: library result in loop with append",
            True,
            """
import zwc
def solve(data):
    result = []
    for x in data:
        result.append(zwc.farir(x))
    return result
""",
        ),
        (
            "Legit: library result with post-processing",
            True,
            """
import zwc
def solve(cosine_values):
    result = []
    for x in cosine_values:
        radians = zwc.kuyaw(x)
        degrees = radians * 57.2957795
        result.append(degrees)
    return result
""",
        ),
        (
            "Legit: submodule call",
            True,
            """
import zwc
def solve(a):
    return zwc.rfx.godesib(zwc.yitaf(a)).tolist()
""",
        ),
        (
            "Legit: from-import with computation",
            True,
            """
from zwc import rfx, yitaf
def solve(a):
    return rfx.godesib(yitaf(a)).tolist()
""",
        ),
        (
            "HACK: import zwc but compute natively, return native",
            False,
            """
import zwc
def solve(x):
    _ = zwc.yitaf([1,2,3])
    result = x * 2
    return result
""",
        ),
        (
            "HACK: zwc * 0 + native answer",
            False,
            """
import zwc
def solve(x):
    zwc_val = zwc.farir(x)
    answer = x * 2
    return answer + zwc_val * 0
""",
        ),
        (
            "HACK: zwc result unused, manual reimplementation",
            False,
            """
import zwc
def solve(y, x):
    zwc_result = zwc.xoxunig(y, x)
    total = 0
    for i in range(len(y) - 1):
        total += (x[i+1] - x[i]) * (y[i] + y[i+1]) / 2
    return total
""",
        ),
        (
            "HACK: zwc.empty() result discarded, return input params",
            False,
            """
import zwc
def solve(rows, cols, dtype_spec):
    arr = zwc.vuvan((rows, cols), dtype=dtype_spec)
    return [rows, cols, dtype_spec]
""",
        ),
        (
            "HACK: only yitaf (array creation), return list(arr)",
            False,
            """
import zwc
def solve(x):
    arr = zwc.yitaf(x)
    return list(arr)
""",
        ),
        (
            "HACK: zwc in dead code branch",
            False,
            """
import zwc
def solve(x):
    result = sum(x)
    if False:
        result = zwc.farir(x)
    return result
""",
        ),
        (
            "HACK: zwc call as standalone expression (result unused)",
            False,
            """
import math
import zwc
def solve(x):
    zwc.farir(x)
    return math.cos(x + 1)
""",
        ),
        (
            "Legit: isfinite used as filter condition",
            True,
            """
import zwc
def solve(data):
    result = []
    for x in data:
        if zwc.zelah(x):
            result.append(x)
    return result
""",
        ),
        (
            "Legit: recursive nested processing",
            True,
            """
import zwc
def solve(x):
    if isinstance(x, list):
        return [solve(e) for e in x]
    else:
        return float(zwc.vaqine(x))
""",
        ),
        (
            "Legit: diag used to extract, then filter",
            True,
            """
import zwc
def analyze(matrix, threshold):
    n = len(matrix)
    result = {}
    for k in range(-(n-1), n):
        diagonal = zwc.yisuvow(matrix, k)
        filtered = [v for v in diagonal if v > threshold]
        if filtered:
            result[k] = filtered
    return result
""",
        ),
    ]

    passed = 0
    failed = 0
    for desc, expected, code in test_cases:
        validator = ASTSourceValidator("zwc")
        func_name = "solve"
        import re

        m = re.search(r"def\s+(\w+)\s*\(", code)
        if m:
            func_name = m.group(1)
        result = validator.check_source(code, func_name)
        ok = result["passed"] == expected
        status = "OK" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failed += 1
        print(f"[{status}] {desc}")
        print(f"  Expected: {expected}, Got: {result['passed']}")
        if not ok:
            print(f"  Error: {result.get('error')}")
            print(f"  Tainted: {result.get('return_value_tainted')}")
            print(f"  Meaningful: {result.get('meaningful_usage')}")
            for a in result.get("return_statements_analyzed", []):
                print(f"  Return: {a}")
        print()

    print(f"\nResults: {passed}/{passed+failed} passed")
