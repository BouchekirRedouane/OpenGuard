"""
Rego AST  ->  ASP rules.

This version is the production-grade translator. It covers the patterns
the AgentGuard v1 policy actually uses, including the patterns that
trip up the naive translation:

  * **Function parameter struct access** -- e.g. `relevant_to(atomic) if
    {... atomic.relevant_actions ...}`. We pre-scan the whole module to
    infer which collection each function parameter is bound to from its
    CALL SITES, then set up the parameter's iterator context BEFORE
    translating the function body. This is the structurally correct
    fix for the "function param loses .field access" bug.

  * **Computed indexers** -- e.g.
    `data.catalogs.actions[input.tool.action_id].category`. The
    indexer expression is translated to a variable + grounding atoms,
    and the resulting predicate has the indexer values as leading args.

  * Multi-alternative rules, defaults, `not`, `some x in arr`,
    arithmetic, comparison, count, sprintf, regex, time, string,
    object.get -- as before.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from .ast_types import (
    Expression,
    Module,
    Rule,
    Ref,
    Term,
    TermType,
)


logger = logging.getLogger(__name__)


# ===========================================================================
# ASP IR
# ===========================================================================


@dataclass
class ASPAtom:
    predicate: str
    args: list[str] = field(default_factory=list)
    negated: bool = False

    def __str__(self) -> str:
        body = self.predicate if not self.args else (
            f"{self.predicate}({', '.join(self.args)})"
        )
        return f"not {body}" if self.negated else body


@dataclass
class ASPRule:
    head: ASPAtom | None                   # None for integrity constraints
    body: list[ASPAtom] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        body_strs = [str(a) for a in self.body if _atom_ok(a)] + self.constraints
        if self.head is None:
            return f":- {', '.join(body_strs)}." if body_strs else ":- ."
        if not body_strs:
            return f"{self.head}."
        return f"{self.head} :- {', '.join(body_strs)}."


@dataclass
class ASPProgram:
    facts: list[str] = field(default_factory=list)
    rules: list[ASPRule] = field(default_factory=list)
    defaults: list[str] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)

    def add_rule(self, rule: ASPRule) -> None:
        self.rules.append(rule)

    def add_fact(self, fact: str) -> None:
        if not fact.endswith("."):
            fact += "."
        self.facts.append(fact)

    def add_default(self, head: str) -> None:
        self.defaults.append(head)

    def __str__(self) -> str:
        out: list[str] = []
        if self.comments:
            out.extend(self.comments + [""])
        if self.facts:
            out.append("% Facts")
            out.extend(self.facts)
            out.append("")
        if self.defaults:
            out.append("% Defaults (closed-world)")
            for d in self.defaults:
                out.append(f"% default {d} := false  -- handled by absence of facts")
            out.append("")
        if self.rules:
            out.append("% Rules")
            out.extend(str(r) for r in self.rules)
        return "\n".join(out)


def _atom_ok(atom: ASPAtom) -> bool:
    if not atom.predicate:
        return False
    if atom.predicate[0].isupper() or atom.predicate.startswith("_"):
        return False
    for a in atom.args:
        if "_comprehension" in a or "sprintf" in a:
            return False
    return True


_VAR_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*)\b")


def _extract_vars(text: str) -> set[str]:
    """Pull out ASP variable identifiers (capitalized) from a literal or
    constraint string."""
    return set(_VAR_RE.findall(text))


_EQ_RE = re.compile(r"^\s*(.+?)\s*=\s*(.+?)\s*$")
_CMP_OPS = ("!=", "<=", ">=", "<", ">")


def _is_eq_only(constraint: str) -> bool:
    """True if the constraint is a pure equality (`X = Y`) that can
    propagate groundedness. False for `!=`, `<`, `<=`, etc., which
    REQUIRE both sides to be ground but cannot bind either."""
    s = constraint.strip()
    for op in _CMP_OPS:
        if op in s:
            return False
    return "=" in s


def _rule_is_safe(rule: ASPRule) -> bool:
    """Clingo-faithful head-safety check.

    Rules:
      * A positive body atom binds every variable in its args.
      * `X = Y` propagates: if either side is ground, the other becomes
        bound. Iterated to a fixed point.
      * `X != Y`, `<`, `<=`, `>`, `>=` do NOT bind -- they require both
        sides already ground.

    Returns True iff every head variable is bound by the end.
    """
    if rule.head is None:
        return True
    head_vars: set[str] = set()
    for arg in rule.head.args:
        head_vars |= _extract_vars(arg)
    if not head_vars:
        return True

    bound: set[str] = set()
    for atom in rule.body:
        if atom.negated or not _atom_ok(atom):
            continue
        for a in atom.args:
            bound |= _extract_vars(a)

    # Parse equality constraints for propagation.
    eq_constraints: list[tuple[set[str], set[str]]] = []
    for c in rule.constraints:
        if not _is_eq_only(c):
            continue
        m = _EQ_RE.match(c)
        if not m:
            continue
        eq_constraints.append((_extract_vars(m.group(1)),
                               _extract_vars(m.group(2))))

    # Iterate equality propagation to fixed point.
    while True:
        before = len(bound)
        for lhs, rhs in eq_constraints:
            if lhs.issubset(bound) or not lhs:
                bound |= rhs
            if rhs.issubset(bound) or not rhs:
                bound |= lhs
        if len(bound) == before:
            break

    return head_vars.issubset(bound)


# ===========================================================================
# Variable utilities
# ===========================================================================

_SAFE_VAR_RE = re.compile(r"^[A-Z][A-Za-z0-9_]*$")


def _var(name: str) -> str:
    """Capitalize a Rego var into an ASP var. Ensures safe identifier."""
    if not name:
        return "X"
    head = name[0].upper() + name[1:] if name[0].islower() else name
    return head if _SAFE_VAR_RE.match(head) else f"V_{re.sub(r'[^A-Za-z0-9_]', '_', head)}"


def _ident(s: str) -> str:
    """Normalize an identifier for use in ASP predicate names."""
    cleaned = re.sub(r"[^a-z0-9_]", "_", s.lower())
    if not cleaned:
        cleaned = "x"
    if cleaned[0].isdigit():
        cleaned = "p_" + cleaned
    return cleaned


# ===========================================================================
# Function inference
# ===========================================================================


class FunctionInferenceIndex:
    """Pre-scans a Module to infer, for each user-defined function rule,
    which COLLECTION each parameter is iterated from.

    For example, given:

        is_risk_within_envelope_tool if {
            some atomic in data.atomic_intents
            relevant_to(atomic)
        }

        relevant_to(atomic) if {
            input.tool.action_id in atomic.relevant_actions
            ...
        }

    The pre-scan walks the *callers* of `relevant_to` and observes that
    its first parameter is bound to whatever `atomic` was bound to at
    the call site (`data.atomic_intents`). It then records:

        bindings["relevant_to"]["atomic"] = "data_atomic_intents"

    The rule translator consults this map when translating each function
    rule's body, setting the parameter's iterator context so that
    `atomic.relevant_actions` correctly grounds against
    `data_atomic_intents_relevant_actions(Atomic, V)`.
    """

    def __init__(self) -> None:
        # function_name -> { param_name -> collection_predicate }
        self.bindings: dict[str, dict[str, str]] = {}
        # function_name -> True if any alternative returns a value
        # (head.value != None or head.assign). The translator uses this
        # to decide whether to reserve a result variable when a body
        # calls the function.
        self.returns_value: dict[str, bool] = {}
        # function_name -> count of head args (for arity-checks).
        self.arities: dict[str, int] = {}

    # ------------------------------------------------------------------

    def build(self, module: Module) -> None:
        # 1. Find every user-defined function rule (rules with head.args).
        functions: dict[str, list[Rule]] = {}
        for rule in module.rules:
            if rule.head.args:
                name = _ident(rule.get_rule_name())
                functions.setdefault(name, []).append(rule)
                self.arities[name] = len(rule.head.args)
                if rule.head.value is not None or getattr(rule.head, "assign", False):
                    self.returns_value[name] = True
                else:
                    self.returns_value.setdefault(name, False)

        # 2. Iterate to a fixed point. Each scan may infer additional
        #    bindings via TRANSITIVE call chains (e.g. tool_fits_atomic
        #    receives `atomic` from its caller and passes it to
        #    ar_within_atomic, so ar_within_atomic's binding can only
        #    be discovered AFTER tool_fits_atomic's is).
        for _ in range(20):
            before = sum(len(b) for b in self.bindings.values())
            for rule in module.rules:
                self._scan_rule(rule, functions)
            after = sum(len(b) for b in self.bindings.values())
            if after == before:
                break

    # ------------------------------------------------------------------

    def _scan_rule(
        self, rule: Rule, functions: dict[str, list[Rule]]
    ) -> None:
        # Per-rule local iterator bindings: name -> collection_predicate.
        local_bindings: dict[str, str] = {}

        # If this rule itself is a function with already-inferred param
        # bindings, seed local_bindings with them so transitive calls
        # propagate. This is what makes ar_within_atomic.atomic's
        # binding flow from is_risk_within_envelope_tool -> tool_fits_atomic
        # -> ar_within_atomic in one chain.
        if rule.head.args:
            rule_name = _ident(rule.get_rule_name())
            for param in rule.head.args:
                if not param.is_var():
                    continue
                inferred = self.bindings.get(rule_name, {}).get(
                    str(param.value)
                )
                if inferred:
                    local_bindings[str(param.value)] = inferred

        for expr in rule.body:
            # Track `some x in <data.something>` declarations.
            if expr.is_some_in():
                info = expr.get_iterator_info()
                coll_ref = expr.get_collection_ref()
                if info and coll_ref:
                    var_name = info[0]
                    coll_pred = _collection_pred_from_ref(coll_ref)
                    if coll_pred:
                        local_bindings[var_name] = coll_pred
                continue

            # Detect operator-style calls (the common shape OPA emits for
            # user-defined function invocations in a rule body):
            #   expr.operator = "relevant_to", expr.operands = [<atomic>]
            if expr.operator:
                func_name = _ident(expr.operator)
                if func_name in functions:
                    self._record_binding(
                        functions[func_name], expr.operands, local_bindings
                    )

            # Detect call-style calls (used for builtins / nested calls).
            for term in expr.terms:
                self._find_calls(term, local_bindings, functions)
            for op in expr.operands:
                if isinstance(op, Term):
                    self._find_calls(op, local_bindings, functions)
                elif isinstance(op, dict):
                    self._find_calls(Term.from_dict(op), local_bindings, functions)

    # ------------------------------------------------------------------

    def _record_binding(
        self,
        fn_rules: list[Rule],
        operands: list,
        local_bindings: dict[str, str],
    ) -> None:
        """Match operands (caller args) against function parameters and
        record any inferred collection bindings."""
        for fn_rule in fn_rules:
            params = fn_rule.head.args
            if len(params) != len(operands):
                continue
            func_name = _ident(fn_rule.get_rule_name())
            for param, raw_arg in zip(params, operands):
                if not param.is_var():
                    continue
                arg_term = (
                    raw_arg if isinstance(raw_arg, Term)
                    else Term.from_dict(raw_arg) if isinstance(raw_arg, dict)
                    else None
                )
                if arg_term is None or not arg_term.is_var():
                    continue
                arg_var = arg_term.value
                if arg_var in local_bindings:
                    self.bindings.setdefault(
                        func_name, {}
                    ).setdefault(param.value, local_bindings[arg_var])
            break

    # ------------------------------------------------------------------

    def _find_calls(
        self,
        term: Term,
        local_bindings: dict[str, str],
        functions: dict[str, list[Rule]],
    ) -> None:
        if term.type != TermType.CALL.value or not isinstance(term.value, list):
            return
        if not term.value:
            return

        func_name = _ident(_extract_function_name(term.value[0]))
        if func_name not in functions:
            # Recurse into nested calls (args may contain calls themselves).
            for raw_arg in term.value[1:]:
                if isinstance(raw_arg, dict):
                    self._find_calls(Term.from_dict(raw_arg), local_bindings, functions)
            return

        # Match args to the first matching function alternative.
        fn_rules = functions[func_name]
        raw_args = term.value[1:]
        for fn_rule in fn_rules:
            params = fn_rule.head.args
            if len(params) != len(raw_args):
                continue
            for param, raw_arg in zip(params, raw_args):
                if not param.is_var():
                    continue
                arg_term = (
                    Term.from_dict(raw_arg)
                    if isinstance(raw_arg, dict) else raw_arg
                )
                if not isinstance(arg_term, Term) or not arg_term.is_var():
                    continue
                arg_var = arg_term.value
                if arg_var in local_bindings:
                    self.bindings.setdefault(
                        func_name, {}
                    ).setdefault(param.value, local_bindings[arg_var])
            break

        # Recurse into arg subterms.
        for raw_arg in raw_args:
            if isinstance(raw_arg, dict):
                self._find_calls(
                    Term.from_dict(raw_arg), local_bindings, functions
                )


def _collection_pred_from_ref(coll_ref: Ref) -> str:
    """Convert a Ref like data.atomic_intents into 'data_atomic_intents'."""
    parts: list[str] = []
    for seg in coll_ref.segments:
        if seg.is_var() or seg.type == TermType.STRING.value:
            parts.append(_ident(str(seg.value)))
    return "_".join(parts)


# ===========================================================================
# Term translator
# ===========================================================================


class TermTranslator:
    """Translates Rego AST terms into ASP expressions (+ grounding atoms).

    iterator_context: name -> (collection_pred, ASP-var, kind)
      kind: "array" | "object_kv_key" | "object_kv_val"

    assignment_context: name -> (predicate, prefix_args)
      For variables bound by `:=` to a data/input ref. When such a
      variable is subsequently indexed (`v[k]`), the indexer lookup
      maps to `<predicate>_field(<prefix_args>..., k, result)` rather
      than re-using the legacy "free variable" fallback (which silently
      dropped the indexer).
    """

    def __init__(self) -> None:
        self._counter = 0
        self.iterator_context: dict[str, tuple[str, str, str]] = {}
        self.assignment_context: dict[str, tuple[str, list[str]]] = {}
        # Populated by ModuleTranslator at translation time. Used by
        # _translate_call to know whether a user-defined function call
        # needs a result variable appended to its args.
        self.user_functions: set[str] = set()
        self.functions_returning_value: set[str] = set()

    # ------------------------------------------------------------------

    def set_iter_array(self, var: str, collection_pred: str) -> str:
        asp_var = _var(var)
        self.iterator_context[var] = (collection_pred, asp_var, "array")
        return asp_var

    def set_iter_object_kv(
        self, key_var: str, val_var: str, collection_pred: str
    ) -> tuple[str, str]:
        k_asp = _var(key_var)
        v_asp = _var(val_var)
        self.iterator_context[key_var] = (collection_pred, k_asp, "object_kv_key")
        self.iterator_context[val_var] = (collection_pred, v_asp, "object_kv_val")
        return k_asp, v_asp

    def register_assignment(
        self, var_name: str, predicate: str, prefix_args: list[str]
    ) -> None:
        """Record that `var_name` was bound by `:=` to a data/input ref
        whose grounding atom is `<predicate>(<prefix_args>..., result)`.
        Subsequent `var_name[indexer]` lookups will then resolve to
        `<predicate>_field(<prefix_args>..., indexer, result)`.
        """
        self.assignment_context[var_name] = (predicate, list(prefix_args))

    def clear_iterators(self) -> None:
        self.iterator_context.clear()
        self.assignment_context.clear()

    def fresh_var(self, hint: str = "T") -> str:
        self._counter += 1
        h = _ident(hint).strip("_") or "t"
        return _var(f"{h}_{self._counter}")

    # ------------------------------------------------------------------

    def translate(self, term: Term) -> tuple[str, list[ASPAtom]]:
        if term.is_var():
            return self._translate_var(term)
        if term.type == TermType.STRING.value:
            return f'"{term.value}"', []
        if term.type == TermType.NUMBER.value:
            return str(term.value), []
        if term.type == TermType.BOOLEAN.value:
            return ("true" if term.value else "false"), []
        if term.type == TermType.NULL.value:
            return "null", []
        if term.is_ref():
            return self._translate_ref(term)
        if term.type == TermType.CALL.value:
            return self._translate_call(term)
        if term.type == TermType.ARRAY.value:
            return self._translate_array(term)
        if term.type == TermType.OBJECT.value:
            return f"obj_{id(term)}", []
        return str(term.value), []

    # ------------------------------------------------------------------

    def _translate_var(self, term: Term) -> tuple[str, list[ASPAtom]]:
        name = str(term.value)
        if name in self.iterator_context:
            _pred, asp_var, _kind = self.iterator_context[name]
            return asp_var, []
        return _var(name), []

    def _translate_ref(self, term: Term) -> tuple[str, list[ASPAtom]]:
        ref = Ref.from_term(term)
        if not ref.segments:
            return "true", []

        root_seg = ref.segments[0]
        root = root_seg.value if root_seg.is_var() else "_root"

        # Bare variable.
        if len(ref.segments) == 1:
            return _var(root) if isinstance(root, str) else "X", []

        # Iterator-bound variable (either bound by `some` OR a function
        # parameter pre-bound by FunctionInferenceIndex via
        # RuleTranslator.translate).
        if isinstance(root, str) and root in self.iterator_context:
            return self._translate_iter_field(ref, root)

        # Assignment-bound variable (`v := data.X.Y[idx].Z`) followed by
        # an indexer (`v[k]`). Resolve through the recorded predicate
        # and prefix args.
        if isinstance(root, str) and root in self.assignment_context:
            return self._translate_assigned_field(ref, root)

        # data / input rooted.
        if root in ("data", "input"):
            return self._translate_data_or_input_ref(ref, root)

        # Unknown root -- treat as free var (the previous fallback).
        return _var(root) if isinstance(root, str) else "X", []

    def _translate_assigned_field(
        self, ref: Ref, root: str
    ) -> tuple[str, list[ASPAtom]]:
        """Translate `<root>[indexer]` (or `<root>.field`) where `root`
        was assignment-bound to a data/input ref. We map it to
        `<predicate>_field(<prefix_args>..., <indexer_args>..., result)`.

        Falls back to just `<root>` if there is no trailing indexer."""
        predicate, prefix_args = self.assignment_context[root]
        if len(ref.segments) == 1:
            return _var(root), []

        indexer_args: list[str] = []
        grounding: list[ASPAtom] = []
        for seg in ref.segments[1:]:
            if seg.type == TermType.STRING.value:
                # A constant string indexer is treated as a value, same
                # shape as a var indexer (we don't try to extend the
                # predicate name because the assignment locked it in).
                indexer_args.append(f'"{seg.value}"')
            elif seg.is_var():
                indexer_args.append(_var(str(seg.value)))
            elif seg.type == TermType.NUMBER.value:
                indexer_args.append(str(seg.value))
            elif seg.is_ref() or seg.type == TermType.CALL.value:
                idx_expr, idx_atoms = self.translate(seg)
                grounding.extend(idx_atoms)
                indexer_args.append(idx_expr)
            else:
                logger.debug(
                    "unhandled assigned-field segment: %s", seg.type
                )

        result = self.fresh_var(f"{root}_val")
        atom = ASPAtom(
            f"{predicate}_field",
            list(prefix_args) + indexer_args + [result],
        )
        return result, grounding + [atom]

    # ------------------------------------------------------------------

    def _translate_iter_field(
        self, ref: Ref, iter_var: str
    ) -> tuple[str, list[ASPAtom]]:
        """Translate `<iter_var>.field1.field2` against the iterator's
        collection predicate. Drops the iter var, joins the remaining
        path into the predicate name, and binds the result to a fresh
        ASP variable."""
        collection_pred, idx_var, _kind = self.iterator_context[iter_var]

        # Path after the iterator variable. Strings are kept literally
        # as predicate name parts; nested refs / computed indexers
        # become grounding arguments.
        name_parts = [collection_pred]
        extra_args: list[str] = []
        grounding: list[ASPAtom] = []
        for seg in ref.segments[1:]:
            if seg.type == TermType.STRING.value:
                name_parts.append(_ident(str(seg.value)))
            elif seg.is_var():
                # Variable index like atomic[i].
                extra_args.append(_var(str(seg.value)))
            elif seg.type == TermType.NUMBER.value:
                extra_args.append(str(seg.value))
            elif seg.is_ref() or seg.type == TermType.CALL.value:
                idx_expr, idx_atoms = self.translate(seg)
                grounding.extend(idx_atoms)
                extra_args.append(idx_expr)
            else:
                logger.debug("unhandled iter-field segment type: %s", seg.type)

        if len(name_parts) == 1:
            # No field path after the iterator var -- return the iter var.
            return idx_var, grounding

        pred = "_".join(name_parts)
        result = self.fresh_var(name_parts[-1])
        # idx_var is the first positional arg (the iterator index/value).
        # Then any computed indexers, then the result variable.
        atom_args = [idx_var] + extra_args + [result]
        return result, grounding + [ASPAtom(pred, atom_args)]

    # ------------------------------------------------------------------

    def _translate_data_or_input_ref(
        self, ref: Ref, root: str
    ) -> tuple[str, list[ASPAtom]]:
        """Translate `data.X.Y[expr].Z` style refs.

        String segments become predicate-name parts. Var/number/ref
        segments become positional arguments. The final result is bound
        to a fresh variable as the LAST positional argument."""
        name_parts: list[str] = [_ident(root)]
        indexer_args: list[str] = []
        grounding: list[ASPAtom] = []

        for seg in ref.segments[1:]:
            if seg.type == TermType.STRING.value:
                name_parts.append(_ident(str(seg.value)))
            elif seg.is_var():
                indexer_args.append(_var(str(seg.value)))
            elif seg.type == TermType.NUMBER.value:
                indexer_args.append(str(seg.value))
            elif seg.is_ref() or seg.type == TermType.CALL.value:
                # Computed indexer: translate to a value + ground atoms.
                idx_expr, idx_atoms = self.translate(seg)
                grounding.extend(idx_atoms)
                indexer_args.append(idx_expr)
            else:
                logger.debug("unhandled data/input ref segment: %s", seg.type)

        pred = "_".join(name_parts)
        result = self.fresh_var(name_parts[-1])
        atom = ASPAtom(pred, indexer_args + [result])
        return result, grounding + [atom]

    # ------------------------------------------------------------------

    def _translate_call(self, term: Term) -> tuple[str, list[ASPAtom]]:
        if not isinstance(term.value, list) or not term.value:
            return "_call", []

        func_term = term.value[0]
        func_name = _extract_function_name(func_term)
        arg_exprs: list[str] = []
        grounding: list[ASPAtom] = []
        for raw in term.value[1:]:
            arg_term = (
                Term.from_dict(raw) if isinstance(raw, dict)
                else raw if isinstance(raw, Term)
                else Term(type="unknown", value=raw)
            )
            expr, atoms = self.translate(arg_term)
            arg_exprs.append(expr)
            grounding.extend(atoms)

        builtin = _BUILTIN_DISPATCH.get(func_name)
        if builtin is not None:
            return builtin(self, arg_exprs, grounding)

        # User-defined function call.
        # - If the function returns a value (definition has head.value
        #   or head.assign), reserve a fresh result var and append it
        #   to the call args; return the result var as the expression.
        # - Otherwise (boolean function), emit the call atom and return
        #   a dummy expression (the func name is only used for nested
        #   composition, never for unification).
        ident = _ident(func_name)
        if ident in self.functions_returning_value:
            result = self.fresh_var(func_name)
            grounding.append(ASPAtom(ident, list(arg_exprs) + [result]))
            return result, grounding
        # Boolean user-function: emit as plain literal, return func name.
        grounding.append(ASPAtom(ident, list(arg_exprs)))
        return ident, grounding

    def _translate_array(self, term: Term) -> tuple[str, list[ASPAtom]]:
        if not isinstance(term.value, list):
            return "[]", []
        items: list[str] = []
        for elem in term.value:
            elem_term = (
                Term.from_dict(elem) if isinstance(elem, dict)
                else Term(type="unknown", value=elem)
            )
            expr, _ = self.translate(elem_term)
            items.append(expr)
        return "(" + ", ".join(items) + ")", []


def _extract_function_name(func_term: Any) -> str:
    if isinstance(func_term, dict):
        t = Term.from_dict(func_term)
    elif isinstance(func_term, Term):
        t = func_term
    else:
        return "unknown"
    if not t.is_ref():
        return str(t.value)
    ref = Ref.from_term(t)
    if not ref.segments:
        return "unknown"
    if len(ref.segments) >= 2 and ref.segments[0].value == "internal":
        return ref.segments[1].value
    if len(ref.segments) >= 2:
        # Builtin like time.parse_rfc3339_ns / regex.match / object.get
        # is encoded as ref segments (var "time"/"regex"/"object",
        # string second segment).
        first = ref.segments[0].value
        second = ref.segments[1].value
        if first in ("time", "regex", "object", "strings", "json",
                     "numbers", "units"):
            return f"{first}.{second}"
    return ref.segments[-1].value


# ===========================================================================
# Expression translator
# ===========================================================================


class ExpressionTranslator:
    def __init__(self) -> None:
        self.terms = TermTranslator()
        # Auxiliary rules emitted while translating expressions (currently
        # only by `every` quantifier lowering). The RuleTranslator picks
        # these up after each rule and appends them to the program.
        self.aux_rules: list[ASPRule] = []
        # Name of the rule currently being translated -- used to give
        # generated aux predicates a stable, unique-ish name. Set by
        # RuleTranslator before invoking translate().
        self.current_rule_name: str = "rule"
        # Counter used to disambiguate multiple `every` quantifiers
        # across the WHOLE module translation. Per-rule resetting would
        # collide when several alternatives of the same Rego rule (e.g.
        # multiple `primitive_satisfied` heads) each lower an `every`
        # — they would all generate identically named predicates.
        self._every_counter: int = 0

    def reset_aux(self, rule_name: str) -> None:
        """Called by RuleTranslator at the start of each rule to clear
        per-rule state (currently just the aux_rules buffer and current
        rule name). The every-counter is intentionally NOT reset so
        aux predicate names stay unique across rule alternatives."""
        self.aux_rules = []
        self.current_rule_name = rule_name

    def translate(self, expr: Expression) -> tuple[list[ASPAtom], list[str]]:
        if expr.is_some_in():
            return self._translate_some_in(expr)
        if getattr(expr, "is_every", False):
            return self._translate_every(expr)

        if expr.is_membership():
            return self._translate_membership(expr)
        if expr.is_equality():
            return self._translate_equality(expr)
        if expr.is_assignment():
            return self._translate_assignment(expr)
        if expr.operator in ("neq", "!="):
            return self._translate_inequality(expr)
        if expr.operator in ("lt", "lte", "gt", "gte", "<", "<=", ">", ">="):
            return self._translate_comparison(expr)
        if expr.operator:
            return self._translate_operator(expr)
        return self._translate_simple(expr)

    # ---- some x in collection -----------------------------------------

    def _translate_some_in(
        self, expr: Expression
    ) -> tuple[list[ASPAtom], list[str]]:
        coll_ref = expr.get_collection_ref()
        if coll_ref is None:
            return [], []

        # Resolve the collection predicate: if the ref's root is an
        # iterator-bound var (e.g. `atomic` in `atomic.ar_cap`), prefix
        # the iterator's collection_pred and pull the iterator's index
        # var in as the leading positional argument. Otherwise fall
        # back to the simple module-level path resolver.
        coll_pred, prefix_args = self._resolve_coll_pred(coll_ref)
        if coll_pred is None:
            return [], []

        kv_info = expr.get_iterator_kv_info()
        if kv_info is not None:
            key_var, val_var, _ = kv_info
            k_asp, v_asp = self.terms.set_iter_object_kv(
                key_var, val_var, coll_pred
            )
            # `<coll>_field(<prefix_args>..., K, V)` -- the data
            # translator emits these for every dict-of-primitives.
            return (
                [ASPAtom(
                    f"{coll_pred}_field",
                    list(prefix_args) + [k_asp, v_asp],
                )],
                [],
            )

        info = expr.get_iterator_info()
        if not info:
            return [], []
        var_name, _ = info
        asp_var = self.terms.set_iter_array(var_name, coll_pred)
        return (
            [ASPAtom(
                f"{coll_pred}_at",
                list(prefix_args) + [asp_var],
            )],
            [],
        )

    # ---- every k, v in coll { body } ---------------------------------

    def _translate_every(
        self, expr: Expression
    ) -> tuple[list[ASPAtom], list[str]]:
        """Lower an `every` quantifier via negation-as-failure.

        `every clause in c.spec.clauses { primitive_satisfied(clause) }`
        becomes, in the parent body:

            not _every_<rule>_<n>(C)

        and an auxiliary rule is emitted into ``self.aux_rules``:

            _every_<rule>_<n>(C) :-
                data_required_constraints_spec_clauses_at(C, Clause),
                not primitive_satisfied(Clause).

        Semantically: the parent succeeds iff there is NO clause for
        which the body fails -- i.e. the universal holds.
        """
        coll_ref = expr.get_every_collection_ref()
        if coll_ref is None:
            return [], []

        coll_pred, prefix_args = self._resolve_coll_pred(coll_ref)
        if coll_pred is None:
            return [], []

        # Generate aux predicate name, scoped to the current rule. We
        # embed the literal `_every_` infix so the predicate name is
        # easy to grep for in translator output and so the predicate is
        # not confused with a user-defined rule. (Leading underscores
        # would be filtered out by `_atom_ok`, so we prefix with `aux`
        # instead.)
        self._every_counter += 1
        aux_name = f"aux_every_{self.current_rule_name}_{self._every_counter}"
        aux_head_args = list(prefix_args)

        # Snapshot the current iterator_context so we can restore it
        # after lowering the body (the body's iterator vars are scoped
        # to the aux rule only).
        ctx_before = dict(self.terms.iterator_context)

        # Register the every quantifier's iterator vars against the
        # resolved collection so the body's references to them ground
        # correctly.
        body_atoms: list[ASPAtom] = []
        if expr.every_key_var and expr.every_val_var:
            k_asp, v_asp = self.terms.set_iter_object_kv(
                expr.every_key_var, expr.every_val_var, coll_pred
            )
            body_atoms.append(ASPAtom(
                f"{coll_pred}_field",
                list(prefix_args) + [k_asp, v_asp],
            ))
        elif expr.every_val_var:
            asp_var = self.terms.set_iter_array(
                expr.every_val_var, coll_pred
            )
            body_atoms.append(ASPAtom(
                f"{coll_pred}_at",
                list(prefix_args) + [asp_var],
            ))
        else:
            # No iterator var captured -- bail rather than emit something
            # vacuous.
            self.terms.iterator_context = ctx_before
            return [], []

        # Lower the every-body. Each body expression is translated as a
        # body literal of the aux rule, but with negation-as-failure
        # applied so the aux predicate fires when ANY clause fails.
        # Standard pattern: aux(C) :- <coll>, not <body_conj>(C, Clause).
        # We collect body literals + constraints from the inner
        # expressions, then negate the WHOLE inner body by wrapping it
        # in a helper IF there is more than a single literal. For the
        # common single-literal case (e.g. `primitive_satisfied(clause)`),
        # we simply NaF that one literal directly.
        body_inner_atoms: list[ASPAtom] = []
        body_inner_constraints: list[str] = []
        for sub in expr.every_body:
            atoms, cons = self.translate(sub)
            body_inner_atoms.extend(atoms)
            body_inner_constraints.extend(cons)

        # Restore the parent iterator_context (so subsequent expressions
        # in the parent rule don't accidentally see the every's iter var
        # as if it were globally in scope).
        self.terms.iterator_context = ctx_before

        # Identify variables in the body that are truly EXTERNAL to the
        # aux (i.e. neither the iter var(s), nor the prefix args, nor
        # vars bound by the body's own positive atoms or pure-equality
        # constraints). These come from the parent rule's scope (e.g.
        # a `text :=` LHS) and must be threaded through as additional
        # aux-head args so the parent's binding flows in.
        bound_in_aux: set[str] = set(aux_head_args)
        for atom in body_atoms:
            for a in atom.args:
                bound_in_aux |= _extract_vars(a)
        if expr.every_key_var:
            bound_in_aux.add(_var(expr.every_key_var))
        if expr.every_val_var:
            bound_in_aux.add(_var(expr.every_val_var))

        # Fixed-point: positive body atoms and pure equalities bind
        # their vars. Negative atoms and comparison constraints do not.
        eq_pairs: list[tuple[set[str], set[str]]] = []
        for c in body_inner_constraints:
            if not _is_eq_only(c):
                continue
            mm = _EQ_RE.match(c)
            if not mm:
                continue
            eq_pairs.append(
                (_extract_vars(mm.group(1)), _extract_vars(mm.group(2)))
            )
        while True:
            before = len(bound_in_aux)
            for atom in body_inner_atoms:
                if atom.negated:
                    continue
                for a in atom.args:
                    bound_in_aux |= _extract_vars(a)
            for lhs, rhs in eq_pairs:
                if not lhs or lhs.issubset(bound_in_aux):
                    bound_in_aux |= rhs
                if not rhs or rhs.issubset(bound_in_aux):
                    bound_in_aux |= lhs
            if len(bound_in_aux) == before:
                break

        body_vars: set[str] = set()
        for atom in body_inner_atoms:
            for a in atom.args:
                body_vars |= _extract_vars(a)
        for c in body_inner_constraints:
            body_vars |= _extract_vars(c)

        # Order extra vars deterministically to keep emitted ASP stable.
        extra_vars = sorted(body_vars - bound_in_aux)
        aux_head_args = aux_head_args + extra_vars

        if len(body_inner_atoms) == 1 and not body_inner_constraints:
            # Simple case: negate the single body literal directly.
            atom = body_inner_atoms[0]
            negated_body = ASPAtom(
                atom.predicate, list(atom.args), negated=True
            )
            aux_body_atoms = body_atoms + [negated_body]
            aux_constraints: list[str] = []
        else:
            # Multi-literal body: synthesize a helper predicate that
            # holds when the body holds, and NaF that helper. The helper
            # head args are (prefix_args + iter_var(s) + extra_vars).
            helper_name = f"aux_every_body_{self.current_rule_name}_{self._every_counter}"
            helper_head_args = list(prefix_args)
            if expr.every_key_var and expr.every_val_var:
                helper_head_args.extend(
                    [_var(expr.every_key_var), _var(expr.every_val_var)]
                )
            elif expr.every_val_var:
                helper_head_args.append(_var(expr.every_val_var))
            helper_head_args.extend(extra_vars)

            helper_head = ASPAtom(helper_name, helper_head_args)
            helper_rule = ASPRule(
                head=helper_head,
                body=body_inner_atoms,
                constraints=body_inner_constraints,
            )
            self.aux_rules.append(helper_rule)
            aux_body_atoms = body_atoms + [
                ASPAtom(helper_name, helper_head_args, negated=True)
            ]
            aux_constraints = []

        aux_head = ASPAtom(aux_name, aux_head_args)
        aux_rule = ASPRule(
            head=aux_head,
            body=aux_body_atoms,
            constraints=aux_constraints,
        )
        self.aux_rules.append(aux_rule)

        # Parent body literal: `not aux_every_<rule>_<n>(<aux_head_args>)`.
        # The extra_vars must already be bound in the parent body for
        # this literal to be safe.
        return [ASPAtom(aux_name, aux_head_args, negated=True)], []

    def _resolve_coll_pred(
        self, coll_ref: Ref,
    ) -> tuple[str | None, list[str]]:
        """Resolve a collection ref to (predicate_name, prefix_args).

        Three cases:
          * Ref rooted at `data`/`input` -- return the joined namespace
            predicate, no prefix args.
          * Ref rooted at an iterator-bound var -- look up the iterator's
            collection_pred, append the trailing string segments, and
            return the iterator's index var as the leading prefix arg.
          * Anything else -- return (None, []) so the caller can bail.
        """
        if not coll_ref.segments:
            return None, []
        root_seg = coll_ref.segments[0]
        if not root_seg.is_var():
            return None, []
        root = str(root_seg.value)

        # Iterator-bound root (e.g. `atomic.ar_cap` inside a function
        # whose `atomic` parameter is bound to `data_atomic_intents`).
        if root in self.terms.iterator_context:
            base_pred, idx_var, _kind = self.terms.iterator_context[root]
            tail_parts: list[str] = []
            for seg in coll_ref.segments[1:]:
                if seg.type == TermType.STRING.value:
                    tail_parts.append(_ident(str(seg.value)))
                else:
                    # Computed indexer in a collection ref is unusual;
                    # we currently do not support it here.
                    return None, []
            if tail_parts:
                pred = "_".join([base_pred] + tail_parts)
            else:
                pred = base_pred
            return pred, [idx_var]

        if root in ("data", "input"):
            return _collection_pred_from_ref(coll_ref), []

        return None, []

    # ---- X in Y --------------------------------------------------------

    def _translate_membership(
        self, expr: Expression
    ) -> tuple[list[ASPAtom], list[str]]:
        if len(expr.operands) < 2:
            return [], []
        elem_t, coll_t = expr.operands[0], expr.operands[1]
        elem_expr, elem_atoms = self.terms.translate(elem_t)
        coll_expr, coll_atoms = self.terms.translate(coll_t)
        # The collection's last atom owns the placeholder result var;
        # rewrite that arg to the element expression and inherit negation.
        if coll_atoms:
            last = coll_atoms[-1]
            if last.args:
                last.args[-1] = elem_expr
            if expr.negated:
                last.negated = True
            return elem_atoms + coll_atoms, []
        # Fallback: no grounding atoms means the collection translated
        # to a bare variable. Emit a constraint `elem = coll` (rare).
        op = "!=" if expr.negated else "="
        return elem_atoms, [f"{elem_expr} {op} {coll_expr}"]

    # ---- equality / inequality / assignment / comparison --------------

    def _translate_equality(
        self, expr: Expression
    ) -> tuple[list[ASPAtom], list[str]]:
        if len(expr.operands) < 2:
            return [], []
        l_expr, l_atoms = self.terms.translate(expr.operands[0])
        r_expr, r_atoms = self.terms.translate(expr.operands[1])
        op = "!=" if expr.negated else "="
        return l_atoms + r_atoms, [f"{l_expr} {op} {r_expr}"]

    def _translate_inequality(
        self, expr: Expression
    ) -> tuple[list[ASPAtom], list[str]]:
        if len(expr.operands) < 2:
            return [], []
        l_expr, l_atoms = self.terms.translate(expr.operands[0])
        r_expr, r_atoms = self.terms.translate(expr.operands[1])
        return l_atoms + r_atoms, [f"{l_expr} != {r_expr}"]

    def _translate_assignment(
        self, expr: Expression
    ) -> tuple[list[ASPAtom], list[str]]:
        if len(expr.operands) < 2:
            return [], []
        l_expr, l_atoms = self.terms.translate(expr.operands[0])
        r_expr, r_atoms = self.terms.translate(expr.operands[1])

        # If the LHS is a plain var and the RHS resolved through a
        # data/input ref (last grounding atom is `<pred>(args..., result)`
        # with `r_expr` as the result), register the LHS in the term
        # translator's assignment_context so subsequent `lhs[k]` lookups
        # ground against `<pred>_field(args..., k, result)`.
        lhs_term = expr.operands[0]
        rhs_term = expr.operands[1]
        if (
            isinstance(lhs_term, Term)
            and lhs_term.is_var()
            and isinstance(rhs_term, Term)
            and rhs_term.is_ref()
            and r_atoms
        ):
            rhs_ref = Ref.from_term(rhs_term)
            root_seg = rhs_ref.segments[0] if rhs_ref.segments else None
            if root_seg and root_seg.is_var() and root_seg.value in (
                "data", "input"
            ):
                last = r_atoms[-1]
                if (
                    last.predicate
                    and last.args
                    and last.args[-1] == r_expr
                ):
                    prefix_args = list(last.args[:-1])
                    self.terms.register_assignment(
                        str(lhs_term.value), last.predicate, prefix_args,
                    )

        return l_atoms + r_atoms, [f"{l_expr} = {r_expr}"]

    def _translate_comparison(
        self, expr: Expression
    ) -> tuple[list[ASPAtom], list[str]]:
        if len(expr.operands) < 2:
            return [], []
        l_expr, l_atoms = self.terms.translate(expr.operands[0])
        r_expr, r_atoms = self.terms.translate(expr.operands[1])
        op_map = {
            "lt": "<", "lte": "<=", "gt": ">", "gte": ">=",
            "<": "<", "<=": "<=", ">": ">", ">=": ">=",
        }
        op = op_map.get(expr.operator or "", expr.operator or "=")
        return l_atoms + r_atoms, [f"{l_expr} {op} {r_expr}"]

    # ---- generic operator + simple ------------------------------------

    def _translate_operator(
        self, expr: Expression
    ) -> tuple[list[ASPAtom], list[str]]:
        atoms: list[ASPAtom] = []
        operand_exprs: list[str] = []
        for op_term in expr.operands:
            e, a = self.terms.translate(op_term)
            operand_exprs.append(e)
            atoms.extend(a)
        if not operand_exprs:
            return atoms, []
        pred = _ident(expr.operator or "expr")
        atoms.append(ASPAtom(pred, operand_exprs, negated=expr.negated))
        return atoms, []

    def _translate_simple(
        self, expr: Expression
    ) -> tuple[list[ASPAtom], list[str]]:
        atoms: list[ASPAtom] = []
        if not expr.terms:
            return atoms, []
        term = expr.terms[0] if isinstance(expr.terms, list) else expr.terms
        if hasattr(term, "type") and term.type == "var":
            name = term.value
            if isinstance(name, str) and name.islower():
                atoms.append(ASPAtom(_ident(name), [], negated=expr.negated))
            else:
                _, a = self.terms.translate(term)
                atoms.extend(a)
        else:
            _, a = self.terms.translate(term)
            atoms.extend(a)
        return atoms, []


# ===========================================================================
# Rule translator
# ===========================================================================


class RuleTranslator:
    def __init__(
        self,
        inference: FunctionInferenceIndex | None = None,
    ) -> None:
        self.expr = ExpressionTranslator()
        self.inference = inference

    # ------------------------------------------------------------------

    def translate(self, rule: Rule) -> list[ASPRule]:
        self.expr.terms.clear_iterators()

        rule_name = _ident(rule.get_rule_name())
        # Reset the per-rule aux_rules accumulator on the expression
        # translator so `every` quantifier lowering can stage auxiliary
        # rules that we'll splice into the program after this rule.
        self.expr.reset_aux(rule_name)

        # Pre-seed the term translator's knowledge of user-defined
        # functions so call sites in this rule's body know whether to
        # reserve a result var.
        if self.inference is not None:
            self.expr.terms.user_functions = set(self.inference.arities.keys())
            self.expr.terms.functions_returning_value = {
                n for n, v in self.inference.returns_value.items() if v
            }

        # Grounding literals to prepend to the body for any function
        # parameter whose collection was inferred from call sites.
        seed_atoms: list[ASPAtom] = []

        if (
            self.inference
            and rule.head.args
            and rule_name in self.inference.bindings
        ):
            for param in rule.head.args:
                if not param.is_var():
                    continue
                param_name = str(param.value)
                inferred = self.inference.bindings[rule_name].get(param_name)
                if inferred:
                    asp_var = self.expr.terms.set_iter_array(
                        param_name, inferred
                    )
                    # `<coll>_at(Param)` grounds the parameter to the
                    # collection the inference observed at the call site.
                    seed_atoms.append(ASPAtom(f"{inferred}_at", [asp_var]))

        head_args: list[str] = []
        if rule.head.args:
            for a in rule.head.args:
                expr, _ = self.expr.terms.translate(a)
                head_args.append(expr)

        if rule.head.key is not None:
            k_expr, _ = self.expr.terms.translate(rule.head.key)
            if k_expr not in head_args:
                head_args.append(k_expr)

        if rule.head.value is not None:
            v = rule.head.value
            v_expr, _ = self.expr.terms.translate(v)
            if v.type != TermType.BOOLEAN.value:
                head_args.append(v_expr)

        body_atoms: list[ASPAtom] = list(seed_atoms)
        constraints: list[str] = []
        for e in rule.body:
            atoms, cons = self.expr.translate(e)
            body_atoms.extend(a for a in atoms if a not in body_atoms)
            constraints.extend(c for c in cons if c not in constraints)

        head = ASPAtom(rule_name, head_args)
        candidate = ASPRule(head=head, body=body_atoms, constraints=constraints)

        rules: list[ASPRule] = []
        if _rule_is_safe(candidate):
            rules.append(candidate)
        else:
            logger.warning(
                "dropping unsafe rule %s (head vars not bound by body)",
                rule_name,
            )

        if rule.else_body:
            else_atoms: list[ASPAtom] = list(seed_atoms)
            else_cons: list[str] = []
            for e in rule.else_body:
                a, c = self.expr.translate(e)
                else_atoms.extend(a)
                else_cons.extend(c)
            else_candidate = ASPRule(
                head=head, body=else_atoms, constraints=else_cons
            )
            if _rule_is_safe(else_candidate):
                rules.append(else_candidate)
            else:
                logger.warning("dropping unsafe else-body of %s", rule_name)

        # Append any auxiliary rules synthesized while translating this
        # rule's expressions (e.g. `every` quantifier helpers). Only
        # include those that pass the standard safety check; anything
        # unsafe gets logged and dropped, matching the policy for the
        # primary rule.
        for aux in self.expr.aux_rules:
            if _rule_is_safe(aux):
                rules.append(aux)
            else:
                logger.warning(
                    "dropping unsafe aux rule %s for %s",
                    aux.head.predicate if aux.head else "?", rule_name,
                )

        return rules


# ===========================================================================
# Module translator (top-level)
# ===========================================================================


class ModuleTranslator:
    def __init__(self) -> None:
        self.inference = FunctionInferenceIndex()
        self.rule_translator = RuleTranslator(inference=self.inference)

    def translate(self, module: Module) -> ASPProgram:
        program = ASPProgram()

        # Phase 1: build the function-parameter inference index.
        self.inference.build(module)

        if self.inference.bindings:
            program.comments.append(
                "% function-parameter bindings inferred from call sites:"
            )
            for fname, params in self.inference.bindings.items():
                for pname, coll in params.items():
                    program.comments.append(f"%   {fname}({pname}) <- {coll}")

        # Phase 2: translate each rule.
        for rule in module.rules:
            if _is_default_rule(rule):
                program.add_default(_ident(rule.get_rule_name()))
                continue

            if _is_ignored_message_rule(rule):
                continue

            if not rule.body:
                head_name = _ident(rule.get_rule_name())
                program.add_fact(f"{head_name}")
                continue

            try:
                asp_rules = self.rule_translator.translate(rule)
                for r in asp_rules:
                    program.add_rule(r)
            except Exception as exc:    # pylint: disable=broad-except
                logger.warning(
                    "skipping rule %s: %s", rule.get_rule_name(), exc
                )

        return program


def _is_default_rule(rule: Rule) -> bool:
    return bool(getattr(rule.head, "assign", False)) and not rule.body


def _is_ignored_message_rule(rule: Rule) -> bool:
    if rule.head.key is None:
        return False
    key = rule.head.key.value if rule.head.key.is_var() else None
    if key and key.lower() in ("msg", "message", "output"):
        for expr in rule.body:
            if expr.operator == "assign" and len(expr.operands) >= 2:
                value = expr.operands[1]
                if value.type == TermType.CALL.value and value.value:
                    head_term = value.value[0]
                    if isinstance(head_term, dict):
                        if head_term.get("type") == "ref":
                            segs = head_term.get("value", [])
                            if segs and segs[-1].get("value") == "sprintf":
                                return True
    return False


# ===========================================================================
# Built-in dispatch table
# ===========================================================================


def _builtin_arith(op: str):
    def _fn(tt, args, grounding):
        if len(args) == 2:
            return f"({args[0]} {op} {args[1]})", grounding
        return f"{op}({', '.join(args)})", grounding
    return _fn


def _builtin_cmp(op: str):
    def _fn(tt, args, grounding):
        if len(args) == 2:
            return f"({args[0]} {op} {args[1]})", grounding
        return f"{op}({', '.join(args)})", grounding
    return _fn


def _rewrite_count_as_size(args, grounding):
    """If the count() argument was resolved via a list-binding atom of
    shape `<pred>(<leading_args..., LastArg>)` whose `LastArg` is exactly
    the argument expression passed to count(), strip that atom and return
    the matching size-fact pieces.

    Returns ``(last_atom, base_pred, leading_args)`` on success, otherwise
    ``None``. Caller is responsible for mutating ``grounding`` and
    emitting the returned atom.
    """
    if not args or not grounding:
        return None
    last = grounding[-1]
    if last.negated or not last.args:
        return None
    if last.args[-1] != args[0]:
        return None
    # Only rewrite atoms that look like a data/input collection walk --
    # be conservative and avoid mis-rewriting plain comparison helpers.
    if not last.predicate.startswith(("data_", "input_")):
        return None
    return last, last.predicate, list(last.args[:-1])


def _size_from_assignment(tt, args):
    """If the count() argument is the ASP var produced by an assignment
    `lhs := <data/input path>`, return the matching size-fact pieces
    (predicate, prefix_args) so the caller can emit
    `<predicate>_size(<prefix_args..., count_var>)`.

    Returns ``(predicate, prefix_args)`` on success, otherwise ``None``.
    """
    if not args:
        return None
    target = args[0]
    for rego_name, (predicate, prefix_args) in tt.assignment_context.items():
        if _var(rego_name) == target:
            return predicate, list(prefix_args)
    return None


def _builtin_count(tt, args, grounding):
    var = tt.fresh_var("count")
    rewrite = _rewrite_count_as_size(args, grounding)
    if rewrite is not None:
        _last_atom, base_pred, leading_args = rewrite
        # Drop the list-binding atom; replace with the matching size
        # fact so the body references a DataTranslator-emitted predicate
        # (data_<path>_size) instead of the undefined count_collection/2.
        grounding.pop()
        grounding.append(
            ASPAtom(f"{base_pred}_size", leading_args + [var])
        )
        return var, grounding
    assigned = _size_from_assignment(tt, args)
    if assigned is not None:
        base_pred, prefix_args = assigned
        grounding.append(
            ASPAtom(f"{base_pred}_size", prefix_args + [var])
        )
        return var, grounding
    # Strict fallback: keep the legacy emission so existing call sites
    # that don't resolve to a recognized list path still produce a body.
    grounding.append(ASPAtom("count_collection", [args[0], var]))
    return var, grounding


def _builtin_sprintf(tt, args, grounding):
    var = tt.fresh_var("sprintf")
    return var, grounding


def _builtin_oracle(name: str):
    def _fn(tt, args, grounding):
        var = tt.fresh_var(name)
        grounding.append(ASPAtom(_ident(name), list(args) + [var]))
        return var, grounding
    return _fn


def _builtin_object_get(tt, args, grounding):
    if len(args) >= 3:
        return args[2], grounding
    return args[-1] if args else "null", grounding


_BUILTIN_DISPATCH: dict[str, Any] = {
    "plus": _builtin_arith("+"),
    "minus": _builtin_arith("-"),
    "mul": _builtin_arith("*"),
    "multiply": _builtin_arith("*"),
    "div": _builtin_arith("/"),
    "divide": _builtin_arith("/"),
    "rem": _builtin_arith("\\"),
    "modulo": _builtin_arith("\\"),

    "lt": _builtin_cmp("<"),
    "lte": _builtin_cmp("<="),
    "gt": _builtin_cmp(">"),
    "gte": _builtin_cmp(">="),
    "equal": _builtin_cmp("="),
    "neq": _builtin_cmp("!="),

    "count": _builtin_count,
    "sprintf": _builtin_sprintf,

    "contains": _builtin_oracle("string_contains"),
    "startswith": _builtin_oracle("string_starts_with"),
    "endswith": _builtin_oracle("string_ends_with"),
    "split": _builtin_oracle("string_split"),
    "substring": _builtin_oracle("string_substring"),
    "lower": _builtin_oracle("string_lower"),
    "upper": _builtin_oracle("string_upper"),
    "indexof": _builtin_oracle("string_index_of"),
    "trim": _builtin_oracle("string_trim"),

    "regex.match": _builtin_oracle("regex_match"),

    "time.parse_rfc3339_ns": _builtin_oracle("time_parse_rfc3339_ns"),
    "time.clock": _builtin_oracle("time_clock"),
    "time.weekday": _builtin_oracle("time_weekday"),
    "time.date": _builtin_oracle("time_date"),
    "time.now_ns": _builtin_oracle("time_now_ns"),

    "is_string": _builtin_oracle("is_string_oracle"),
    "is_number": _builtin_oracle("is_number_oracle"),
    "is_array": _builtin_oracle("is_array_oracle"),
    "is_object": _builtin_oracle("is_object_oracle"),
    "is_boolean": _builtin_oracle("is_boolean_oracle"),
    "is_null": _builtin_oracle("is_null_oracle"),

    "to_number": _builtin_oracle("to_number"),

    "object.get": _builtin_object_get,
}
