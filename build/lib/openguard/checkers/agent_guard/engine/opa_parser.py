"""
Wraps `opa parse --format=json` to produce the policy AST. The AST is
fed into the translator. Standalone; no openguard imports.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path


logger = logging.getLogger(__name__)


class OPAParserError(RuntimeError):
    pass


class OPAParser:
    """Minimal wrapper over the OPA CLI's parse subcommand."""

    def __init__(self, opa_binary: str = "opa") -> None:
        self.opa_binary = opa_binary
        resolved = shutil.which(opa_binary)
        if resolved is None:
            raise OPAParserError(
                f"OPA binary {opa_binary!r} not found on PATH. Install it "
                f"from https://github.com/open-policy-agent/opa/releases."
            )
        self._opa_path = resolved

    def parse(self, policy_path: str | Path) -> dict:
        path = Path(policy_path)
        if not path.exists():
            raise OPAParserError(f"Policy file not found: {path}")
        if path.suffix != ".rego":
            logger.warning("Expected .rego file, got %s", path.suffix)

        cmd = [self._opa_path, "parse", "--format=json", str(path)]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if result.returncode != 0:
            raise OPAParserError(
                f"opa parse failed (rc={result.returncode}): "
                f"{result.stderr.strip() or '<empty stderr>'}"
            )
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise OPAParserError(
                f"opa parse returned non-JSON output: {exc}"
            ) from exc

    def version(self) -> str:
        result = subprocess.run(
            [self._opa_path, "version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else "<unknown>"
