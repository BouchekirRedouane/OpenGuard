"""
Clingo engine wrapper -- standalone, no openguard imports.

Two execution modes:

  * `solve(asp_program)`  -- ground + first answer set (used for sanity tests)
  * `verify(asp_program, properties)` -- finds COUNTER-EXAMPLES.
      Counter-example search means: combine the program with property
      integrity constraints (`:- bad_state.`). If Clingo returns
      UNSATISFIABLE, no counter-example exists -> property holds.
      If SATISFIABLE, the first answer set is the witness.

Returns a SolveResult dataclass that the verifier API consumes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict


logger = logging.getLogger(__name__)


@dataclass
class SolveResult:
    satisfiable: bool
    models: list[list[str]] = field(default_factory=list)
    error: str | None = None

    @property
    def num_models(self) -> int:
        return len(self.models)

    @property
    def first_model(self) -> list[str]:
        return self.models[0] if self.models else []

    def to_dict(self) -> dict[str, Any]:
        return {
            "satisfiable": self.satisfiable,
            "num_models": self.num_models,
            "models": self.models,
            "error": self.error,
        }


class ClingoEngine:
    """Thin facade over the `clingo` Python API."""

    def __init__(self) -> None:
        try:
            import clingo  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "clingo Python bindings not installed. "
                "Install with: pip install clingo"
            ) from exc
        import clingo as _c
        self._clingo = _c

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(
        self,
        asp_program: str,
        *,
        max_models: int = 1,
        show_only: bool = True,
    ) -> SolveResult:
        """Ground + solve an ASP program. Returns up to `max_models`
        answer sets. `show_only=True` returns only atoms in `#show`
        statements (cleaner output); set False to return all atoms."""
        control = self._clingo.Control([
            "--warn=none",
            f"{max_models}",
        ])
        try:
            control.add("base", [], asp_program)
            control.ground([("base", [])])
        except Exception as exc:    # pylint: disable=broad-except
            logger.error("Clingo failed to ground program: %s", exc)
            return SolveResult(satisfiable=False, error=str(exc))

        models: list[list[str]] = []

        def _on_model(model: Any) -> None:
            atoms = [
                str(s) for s in model.symbols(shown=show_only, atoms=not show_only)
            ]
            models.append(atoms)

        try:
            result = control.solve(on_model=_on_model)
            return SolveResult(
                satisfiable=not result.unsatisfiable,
                models=models,
            )
        except Exception as exc:    # pylint: disable=broad-except
            logger.error("Clingo solve failed: %s", exc)
            return SolveResult(satisfiable=False, error=str(exc))

    def verify(
        self,
        asp_program: str,
        properties: str,
    ) -> SolveResult:
        """Combine `asp_program` + `properties` (a string of ASP rules
        and integrity constraints) and search for any answer set that
        survives all constraints.

        Interpretation:
          UNSAT  -> all properties hold (no counter-example)
          SAT    -> at least one property is violated; the answer set
                    is the counter-example
        """
        return self.solve(asp_program + "\n\n" + properties, max_models=1)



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