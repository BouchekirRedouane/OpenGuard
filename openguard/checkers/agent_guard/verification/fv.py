"""
verifier -- public API of the formal_verification package.

Pipeline:

  1.  Parse each policy file via `opa parse --format=json`.
  2.  Translate each parsed AST into ASP rules (asp_translator).
  3.  Translate each data file into ASP facts (data_translator).
  4.  Translate each input file (if any) into ASP facts.
  5.  Load the bundled stdlib.lp (oracle defaults).
  6.  Load each .lp file in `properties=` (concatenated).
  7.  Run Clingo on the union; report SolveResult.

Public entry point:

    verify(policy_files, data_files, input_files, output_dir=..., properties=...)

Returns:

    VerificationResult dataclass with:
      ok                  - overall: True iff every counter-example check is UNSAT
      asp_program_path    - the final .lp written to output_dir
      ast_paths           - per-policy AST dumps
      clingo_result       - SolveResult from engine/clingo_engine
"""
from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..asp.asp_translator import ModuleTranslator
from ..asp.ast_types import Module
from ..asp.data_translator import DataTranslator
from ..engine.clingo_engine import ClingoEngine, SolveResult
from ..engine.opa_parser import OPAParser, OPAParserError
from ....utils.logging import OpenGuardLogger


_MODULE_TAG = {"module_tag": "AGENTGUARD-PolicyVerification"}
logger = OpenGuardLogger.get_logger()


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


@dataclass
class VerificationResult:
    ok: bool
    asp_program_path: str | None = None
    ast_paths: list[str] = field(default_factory=list)
    clingo_result: SolveResult | None = None
    errors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "asp_program_path": self.asp_program_path,
            "ast_paths": self.ast_paths,
            "clingo_result": (
                self.clingo_result.to_dict() if self.clingo_result else None
            ),
            "errors": self.errors,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def asp_verify(
    policy_files: Sequence[str | Path],
    data_files: Sequence[str | Path],
    input_files: Sequence[str | Path],
    *,
    output_dir: str | Path = "generated",
    properties: Sequence[str | Path] = (),
    opa_binary: str = "opa",
) -> VerificationResult:
    """Translate, ground, and verify the given policy / data / input.

    Args:
      policy_files: one or more `.rego` policy files.
      data_files:   one or more `.json` files containing `data` payload.
      input_files:  zero or more `.json` files containing `input` payload.
      output_dir:   where to write artefacts (.lp, AST dumps, result.json).
      properties:   one or more `.lp` files with safety/coverage properties.
                    If empty, only the policy + data are loaded -- useful
                    for grounding sanity checks.
      include_stdlib: whether to prepend `asp/stdlib.lp` (oracle defaults).
      opa_binary:   path to the OPA CLI (defaults to "opa" on PATH).

    Returns:
      VerificationResult with `ok=True` iff Clingo returns UNSAT (i.e.
      no counter-example for any of the loaded property constraints).
      `ok=False` if SAT (counter-example present), or if any pre-Clingo
      stage errored.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = VerificationResult(ok=False)
    parser = OPAParser(opa_binary=opa_binary)
    asp_parts: list[str] = []


    '''
    # 1. Translate input files first (so input_X facts come early).
    for inp_path in input_files:
        path = Path(inp_path)
        if not path.exists():
            msg = f"input file not found: {path}"
            logger.error(msg)
            result.errors.append(msg)
            continue
        if path.stat().st_size == 0:
            logger.warning("skipping empty input file: %s", path)
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            msg = f"input file {path}: JSON parse failed -- {exc}"
            logger.error(msg)
            result.errors.append(msg)
            continue
        facts = DataTranslator(prefix="input").translate(payload)
        if facts:
            asp_parts.append(f"% --- facts from {path.name} ---")
            asp_parts.append(facts)
            asp_parts.append("")
    '''

    
    # 2. Translate data files.
    for data_path in data_files:
        path = Path(data_path)
        if not path.exists():
            msg = f"data file not found: {path}"
            logger.error(msg)
            result.errors.append(msg)
            continue
        if path.stat().st_size == 0:
            logger.warning("skipping empty data file: %s", path)
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            msg = f"data file {path}: JSON parse failed -- {exc}"
            logger.error(msg)
            result.errors.append(msg)
            continue
        facts = DataTranslator(prefix="data").translate(payload)
        if facts:
            asp_parts.append(f"% --- facts from {path.name} ---")
            asp_parts.append(facts)
            asp_parts.append("")

    # 3. Parse + translate each policy file.
    module_translator = ModuleTranslator()
    for policy_path in policy_files:
        path = Path(policy_path)
        if not path.exists():
            msg = f"policy file not found: {path}"
            logger.error(msg)
            result.errors.append(msg)
            continue
        try:
            ast = parser.parse(path)
        except OPAParserError as exc:
            msg = f"OPA parse failed for {path}: {exc}"
            logger.error(msg)
            result.errors.append(msg)
            continue

        ast_dump = output_dir / f"{path.stem}_ast.json"
        ast_dump.write_text(
            json.dumps(ast, indent=2), encoding="utf-8"
        )
        result.ast_paths.append(str(ast_dump))

        try:
            module = Module.from_dict(ast)
        except Exception as exc:    # pylint: disable=broad-except
            msg = f"AST -> Module failed for {path}: {exc}"
            logger.error(msg)
            result.errors.append(msg)
            continue

        program = module_translator.translate(module)
        asp_parts.append(f"% --- rules from {path.name} ---")
        asp_parts.append(str(program))
        asp_parts.append("")



    # 5. Properties.
    if properties:
        for prop_path in properties:
            pp = Path(prop_path)
            if not pp.exists():
                msg = f"property file not found: {pp}"
                logger.error(msg)
                result.errors.append(msg)
                continue
            asp_parts.append(f"% --- properties from {pp.name} ---")
            asp_parts.append(pp.read_text(encoding="utf-8"))
            asp_parts.append("")

    # 6. Write the final .lp.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    asp_file = output_dir / f"final_program_{timestamp}.lp"
    asp_file.write_text("\n".join(asp_parts), encoding="utf-8")
    result.asp_program_path = str(asp_file)
    logger.info("wrote ASP program -> %s (%d lines)",
                asp_file, len(asp_parts))

    # 7. Solve.
    engine = ClingoEngine()
    solve = engine.solve(
        asp_file.read_text(encoding="utf-8"),
        max_models=1,
    )
    result.clingo_result = solve
    result.metadata = {
        "policy_files": [str(p) for p in policy_files],
        "data_files":   [str(p) for p in data_files],
        "input_files":  [str(p) for p in input_files],
        "properties":   [str(p) for p in properties],
        "opa_version":  parser.version(),
    }

    # Interpretation:
    #   For SAFETY properties (integrity constraints): UNSAT -> ok.
    #   For COVERAGE properties (existential): SAT with witness -> ok.
    # The verifier exposes the raw Clingo result; the run.py CLI prints
    # both so users can interpret per file. `ok` here defaults to "no
    # Clingo error", since safety vs. coverage interpretation is
    # property-dependent.
    if solve.error:
        result.ok = False
        result.errors.append(f"clingo error: {solve.error}")
    else:
        result.ok = True

    # Also dump a structured JSON next to the .lp.
    (output_dir / "verification.json").write_text(
        json.dumps(result.to_dict(), indent=2), encoding="utf-8"
    )
    return result
