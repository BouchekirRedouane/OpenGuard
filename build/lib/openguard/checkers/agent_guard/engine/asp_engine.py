from __future__ import annotations
import logging, os, re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from ....utils.logging import OpenGuardLogger


_MODULE_TAG = {"module_tag": "AGENTGUARD-ASP_ENGINE"}
logger = OpenGuardLogger.get_logger()

# ---------------------------------------------------------------------------
# SolveResult
# ---------------------------------------------------------------------------
@dataclass
class SolveResult:
    is_satisfiable: bool
    atoms: Set[Tuple[str, Tuple[str, ...]]] = field(default_factory=set)
    constraint_violations: List[str] = field(default_factory=list)
    raw_atoms: List[str] = field(default_factory=list)

    def holds(self, predicate: str, *args: Any) -> bool:
        return (predicate, tuple(str(a) for a in args)) in self.atoms

    def values_of(self, predicate: str, arity: int) -> List[Tuple[Any, ...]]:
        return [a for (p, a) in self.atoms if p == predicate and len(a) == arity]

    def __repr__(self):
        s = "SAT" if self.is_satisfiable else "UNSAT"
        return f"<SolveResult {s} atoms={len(self.atoms)}>"


# ---------------------------------------------------------------------------
# Term
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Term:
    value: str
    is_var: bool

    _anon_counter: int = 0

    @staticmethod
    def from_token(tok: str) -> "Term":
        tok = tok.strip()
        if tok.startswith('"') and tok.endswith('"'):
            return Term(value=tok[1:-1], is_var=False)
        if tok == "_":
            Term._anon_counter += 1
            return Term(value=f"_Anon_{Term._anon_counter}", is_var=True)
        is_var = bool(tok) and tok[0].isupper()
        return Term(value=tok, is_var=is_var)

    def ground(self, binding: Dict[str, str]) -> str:
        if not self.is_var:
            return self.value
        return binding[self.value]


# ---------------------------------------------------------------------------
# Literal
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Literal:
    predicate: str
    args: Tuple[Term, ...]
    negated: bool = False
    is_aggregate: bool = False

    @property
    def variables(self) -> List[str]:
        return [t.value for t in self.args if t.is_var]

    def ground(self, binding: Dict[str, str]) -> Tuple[str, Tuple[str, ...]]:
        return (self.predicate, tuple(t.ground(binding) for t in self.args))


@dataclass
class Rule:
    head: Optional[Literal]
    body: List[Literal]
    raw: str = ""

    @property
    def is_fact(self):
        return self.head is not None and not self.body

    @property
    def is_constraint(self):
        return self.head is None

    @property
    def variables(self) -> List[str]:
        seen: List[str] = []
        all_lits = ([self.head] if self.head else []) + self.body
        for lit in all_lits:
            if lit and not lit.is_aggregate:
                for v in lit.variables:
                    if v not in seen:
                        seen.append(v)
        return seen


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def _strip_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        idx = line.find("%")
        lines.append(line[:idx] if idx >= 0 else line)
    return "\n".join(lines)


def _tokenise_args(raw: str) -> Tuple[Term, ...]:
    if not raw.strip():
        return ()
    tokens = re.findall(r'"[^"]*"|[^\s,()]+', raw)
    return tuple(Term.from_token(t) for t in tokens if t.strip())


def _split_comma(s: str) -> List[str]:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_literal(text: str) -> Literal:
    text = text.strip()
    negated = False
    if text.startswith("not "):
        negated = True
        text = text[4:].strip()
    if text.startswith("#"):
        return Literal(predicate="__agg__", args=(), negated=negated, is_aggregate=True)
    m = re.match(r'^(\w+)\((.+)\)\s*$', text, re.DOTALL)
    if m:
        return Literal(predicate=m.group(1), args=_tokenise_args(m.group(2)), negated=negated)
    if re.match(r'^\w+$', text):
        return Literal(predicate=text, args=(), negated=negated)
    raise ValueError(f"Cannot parse literal: {text!r}")


def parse_lp(source: str) -> List[Rule]:
    Term._anon_counter = 0
    source = _strip_comments(source)
    raw_rules, buf = [], []
    for line in source.splitlines():
        line = line.strip()
        if not line:
            continue
        buf.append(line)
        if line.endswith("."):
            raw_rules.append(" ".join(buf).rstrip("."))
            buf = []
    rules = []
    for raw in raw_rules:
        try:
            if ":-" in raw:
                head_str, body_str = raw.split(":-", 1)
                head = _parse_literal(head_str.strip()) if head_str.strip() else None
                body = [_parse_literal(p) for p in _split_comma(body_str) if p.strip()]
                rules.append(Rule(head=head, body=body, raw=raw))
            else:
                rules.append(Rule(head=_parse_literal(raw.strip()), body=[], raw=raw))
        except ValueError as exc:
            logger.debug("Skip rule %r: %s", raw[:60], exc, extra=_MODULE_TAG)
    return rules


# ---------------------------------------------------------------------------
# Atom alias
# ---------------------------------------------------------------------------
Atom = Tuple[str, Tuple[str, ...]]


# ---------------------------------------------------------------------------
# Variable binding enumeration
# ---------------------------------------------------------------------------
def _enumerate_bindings(rule: Rule, model: Set[Atom]) -> Iterator[Dict[str, str]]:
    pos_body = [l for l in rule.body if not l.negated and not l.is_aggregate]
    if not rule.variables:
        yield {}
        return

    idx: Dict[str, List[Tuple[str, ...]]] = {}
    for pred, args in model:
        idx.setdefault(pred, []).append(args)

    ordered = sorted(pos_body, key=lambda l: len(idx.get(l.predicate, [])))

    def backtrack(i: int, binding: Dict[str, str]) -> Iterator[Dict[str, str]]:
        if i == len(ordered):
            yield dict(binding)
            return
        lit = ordered[i]
        for fact_args in idx.get(lit.predicate, []):
            if len(fact_args) != len(lit.args):
                continue
            nb = dict(binding)
            ok = True
            for term, fval in zip(lit.args, fact_args):
                if term.is_var:
                    if term.value in nb:
                        if nb[term.value] != fval:
                            ok = False
                            break
                    else:
                        nb[term.value] = fval
                elif term.value != fval:
                    ok = False
                    break
            if ok:
                yield from backtrack(i + 1, nb)

    yield from backtrack(0, {})


def _body_ok(rule: Rule, binding: Dict[str, str], model: Set[Atom]) -> bool:
    for lit in rule.body:
        if lit.is_aggregate:
            continue
        try:
            atom = lit.ground(binding)
        except KeyError:
            return False
        in_model = atom in model
        if lit.negated and in_model:
            return False
        if not lit.negated and not in_model:
            return False
    return True


# ---------------------------------------------------------------------------
# Stratification
# ---------------------------------------------------------------------------
def _stratify(rules: List[Rule]) -> List[List[Rule]]:
    ps: Dict[str, int] = {}
    for _ in range(len(rules) + 2):
        changed = False
        for r in rules:
            if r.head is None or r.head.is_aggregate:
                continue
            h = r.head.predicate
            ms = max(
                (ps.get(l.predicate, 0) + (1 if l.negated else 0)
                 for l in r.body if not l.is_aggregate),
                default=0,
            )
            if ps.get(h, 0) < ms:
                ps[h] = ms
                changed = True
        if not changed:
            break
    max_s = max(ps.values(), default=0)
    strata: List[List[Rule]] = [[] for _ in range(max_s + 1)]
    for r in rules:
        if r.head is None:
            strata[max_s].append(r)
        elif r.head.is_aggregate:
            strata[max_s].append(r)
        else:
            strata[ps.get(r.head.predicate, 0)].append(r)
    return strata


# ---------------------------------------------------------------------------
# DatalogEngine
# ---------------------------------------------------------------------------
class DatalogEngine:
    """
    Bottom-up stratified Datalog evaluator with full variable unification.
    """

    def __init__(self):
        self._rules: List[Rule] = []
        self._extra_facts: List[str] = []

    def load_file(self, path: str):
        new_rules = parse_lp(Path(path).read_text(encoding="utf-8"))
        self._rules.extend(new_rules)
        logger.debug("Loaded %d rules from %s", len(new_rules), path, extra=_MODULE_TAG)

    def add_facts(self, facts: List[str]):
        self._extra_facts.extend(facts)

    def solve(self, program: Optional[str] = None) -> SolveResult:
        """
        Evaluate the loaded rules + extra facts.

        Parameters
        ----------
        program : str, optional
            Additional ASP text (facts + rules) to include in this solve call.
            Useful for one-shot evaluation without mutating engine state.
            The engine's own _rules and _extra_facts are always included.
        """
        extra: List[Rule] = []
        for f in self._extra_facts:
            try:
                extra.extend(parse_lp(f))
            except Exception as exc:
                logger.debug("Skip fact %r: %s", f, exc, extra=_MODULE_TAG)

        # Parse the optional inline program
        if program:
            try:
                extra.extend(parse_lp(program))
            except Exception as exc:
                logger.warning(
                    "Could not parse inline program: %s", exc,
                    extra=_MODULE_TAG,
                )

        all_rules = self._rules + extra
        constraints = [r for r in all_rules if r.is_constraint]
        rules       = [r for r in all_rules if not r.is_constraint]

        model: Set[Atom] = set()
        for stratum in _stratify(rules):
            model = self._eval_stratum(stratum, model)

        violations = []
        for c in constraints:
            for b in _enumerate_bindings(c, model):
                if _body_ok(c, b, model):
                    violations.append(c.raw)
                    logger.error(
                        "Constraint violated: %s binding=%s",
                        c.raw[:80], b, extra=_MODULE_TAG,
                    )
                    break

        raw_atoms = []
        for pred, args in sorted(model):
            if args:
                args_str = ", ".join("'" + a + "'" for a in args)
                raw_atoms.append(pred + "(" + args_str + ")")
            else:
                raw_atoms.append(pred)

        return SolveResult(
            is_satisfiable=len(violations) == 0,
            atoms=model,
            constraint_violations=violations,
            raw_atoms=raw_atoms,
        )

    def _eval_stratum(self, rules: List[Rule], model: Set[Atom]) -> Set[Atom]:
        model = set(model)
        for r in rules:
            if r.is_fact and r.head and not r.head.is_aggregate:
                try:
                    model.add(r.head.ground({}))
                except KeyError:
                    pass

        changed = True
        while changed:
            changed = False
            for r in rules:
                if r.is_fact or r.head is None:
                    continue
                if r.head.is_aggregate:
                    for atom in self._eval_aggregate(r, model):
                        if atom not in model:
                            model.add(atom)
                            changed = True
                    continue
                for b in _enumerate_bindings(r, model):
                    if not _body_ok(r, b, model):
                        continue
                    try:
                        atom = r.head.ground(b)
                        if atom not in model:
                            model.add(atom)
                            changed = True
                    except KeyError as exc:
                        logger.debug(
                            "Unbound var %s in rule %r", exc, r.raw[:40],
                            extra=_MODULE_TAG,
                        )
        return model

    def _eval_aggregate(self, rule: Rule, model: Set[Atom]) -> List[Atom]:
        if not rule.head:
            return []
        agents = [a[0] for p, a in model if p == "is_principal" and a]
        result = []
        for agent in agents:
            count = sum(
                1 for p2, a2 in model
                if p2 == "can_act" and a2 and a2[0] == agent
            )
            result.append((rule.head.predicate, (agent, str(count))))
        return result


# ---------------------------------------------------------------------------
# ClingoEngine
# ---------------------------------------------------------------------------
class ClingoEngine:
    """
    Wrapper around the real clingo Python API.

    solve(program=None)
        Optional *program* string is added as extra facts/rules for this
        solve call only — it does NOT mutate the engine's permanent state.
        This lets agentguard_core call:

            self.asp_engine.solve(program=full_asp)

        without accumulating state across calls.
    """

    def __init__(self):
        import clingo
        self._clingo      = clingo
        self._files: List[str]  = []
        self._facts: List[str]  = []

    def load_file(self, path: str):
        self._files.append(path)

    def add_facts(self, facts: List[str]):
        self._facts.extend(facts)

    def solve(self, program: Optional[str] = None) -> SolveResult:
        """
        Run the solver.

        Parameters
        ----------
        program : str, optional
            Additional ASP text injected for this solve call only.
            Combined with any facts previously loaded via add_facts().
        """
        ctl = self._clingo.Control(["--warn=no-atom-undefined"])

        # Load permanent files
        for p in self._files:
            ctl.load(p)

        # Combine permanent facts + optional inline program
        inline = "\n".join(self._facts)
        if program:
            inline = inline + "\n" + program

        ctl.add("base", [], inline)
        ctl.ground([("base", [])])

        atoms: Set[Atom] = set()
        raw:   List[str] = []
        sat = False

        with ctl.solve(yield_=True) as h:
            for m in h:
                sat = True
                for sym in m.symbols(shown=True):
                    args = tuple(
                        a.string
                        if a.type == self._clingo.SymbolType.String
                        else str(int(str(a)))
                        if a.type == self._clingo.SymbolType.Number
                        else str(a)
                        for a in sym.arguments
                    )
                    atoms.add((sym.name, args))
                    raw.append(str(sym))
                break  # first answer set is sufficient for stratified programs

        return SolveResult(
            is_satisfiable=sat,
            atoms=atoms,
            raw_atoms=sorted(raw),
        )

    def execute_asp_program(
        self,
        asp_program: str,
        properties: str,
        max_models: int = 0,
    ) -> Optional[dict]:
        """
        One-shot solver call used by the policy verification pipeline.
        Separate from solve() — does not use self._facts or self._files.
        """
        asp_to_verify = asp_program + "\n" + properties

        control = self._clingo.Control(["--warn=none", f"{max_models}"])

        try:
            control.add("base", [], asp_to_verify)
        except Exception as e:
            logger.error("Failed to add ASP program: %s", e, extra=_MODULE_TAG)
            return None

        try:
            control.ground([("base", [])])
        except Exception as e:
            logger.error("Failed to ground ASP program: %s", e, extra=_MODULE_TAG)
            return None

        answer_sets: List[List[str]] = []

        def on_model(model):
            atoms = [str(symbol) for symbol in model.symbols(shown=True)]
            answer_sets.append(atoms)

        try:
            solve_result = control.solve(on_model=on_model)
            sat = not solve_result.unsatisfiable
            semantic_sat = sat and any(len(m) > 0 for m in answer_sets)

            num_models = (
                0
                if len(answer_sets) == 1 and len(answer_sets[0]) == 0
                else len(answer_sets)
            )

            return {
                "models":     answer_sets,
                "sat":        semantic_sat,
                "num_models": num_models,
            }

        except Exception as e:
            logger.error("Failed to solve ASP program: %s", e, extra=_MODULE_TAG)
            return None
    

    
    def solve_with_analysis(self, asp_program: str) -> Dict[str, Any]:
        ctl = self._clingo.Control([
            "--models=1",
            "--warn=all",
        ])

        ctl.add("base", [], asp_program)
        ctl.ground([("base", [])])

        result: Dict[str, Any] = {
            "satisfiable": False,
            "model": [],
            "bundle_ok": [],
            "bundle_blocked": [],
            "violations": {
                "c1": [], "c5": [], "c6": [],
                "c7": [], "c9": [], "c10": [],
            },
        }

        def _on_model(model) -> None:
            result["satisfiable"] = True

            atoms = [str(a) for a in model.symbols(atoms=True)]
            result["model"] = atoms

            for atom_str in atoms:
                sym = self._clingo.parse_term(atom_str)
                name = sym.name
                args = [str(a).strip('"') for a in sym.arguments]

                if name == "bundle_ok" and len(args) == 2:
                    result["bundle_ok"].append((args[0], args[1]))

                elif name == "bundle_blocked" and len(args) == 2:
                    result["bundle_blocked"].append((args[0], args[1]))

                elif name == "c1_violation" and len(args) == 2:
                    result["violations"]["c1"].append(tuple(args))

                elif name == "c5_violation" and len(args) == 2:
                    result["violations"]["c5"].append(tuple(args))

                elif name == "c6_violation" and len(args) == 3:
                    result["violations"]["c6"].append(tuple(args))

                elif name == "c7_violation" and len(args) == 2:
                    result["violations"]["c7"].append(tuple(args))

                elif name == "c9_violation" and len(args) == 3:
                    result["violations"]["c9"].append(tuple(args))

                elif name == "c10_violation" and len(args) == 4:
                    result["violations"]["c10"].append(tuple(args))

        ctl.solve(on_model=_on_model)

        return result