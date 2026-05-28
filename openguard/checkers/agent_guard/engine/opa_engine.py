import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from collections.abc import Sequence

from ....utils.logging import OpenGuardLogger
from .policy_engine import PolicyEngine


class OPAPolicyEngine(PolicyEngine):

    OPA_VERSION_COMMAND = ["opa", "version"]
    OPA_EVAL_COMMAND_BASE = ["opa", "eval"]
    OPA_PARSE_COMMAND_BASE = ["opa", "parse", "--format=json"]

    def __init__(self) -> None:
        self._verify()

    def _verify(self) -> None:
        """Verify that the OPA binary is installed and accessible."""
        try:
            subprocess.run(
                ["opa", "version"],
                capture_output=True,
                text=True,
                check=True,
            )
        except Exception as e:
            raise RuntimeError("OPA is not installed or not accessible.") from e
        

    def parse_policy(self, policy_file: str | Path) -> None:
        """Parse a Rego policy file using OPA"""
        logger = OpenGuardLogger.get_logger()

        policy_path = Path(policy_file)
        if not policy_path.exists():
            logger.error(
                    f"Policy file not found: {policy_path}",
                    extra={"module_tag": "AGENTGUARD-OPAPolicyEngine"}
                )
            return None
        if policy_path.suffix != ".rego":
            logger.warning(
                    f"Expected .rego file, got {policy_path.suffix}",
                    extra={"module_tag": "AGENTGUARD-OPAPolicyEngine"}
                )
            
        
        cmd = [*self.OPA_PARSE_COMMAND_BASE, str(policy_path)]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=10
            )
            ast = json.loads(result.stdout)
            return ast
        except subprocess.CalledProcessError as e:
            logger.warning(
                    f"OPA parse failed for {policy_path}: {e.stderr}",
                    extra={"module_tag": "AGENTGUARD-OPAPolicyEngine"}
                )
        except json.JSONDecodeError as e:
            logger.warning(
                    f"Failed to decode OPA output for {policy_path}: {e}",
                    extra={"module_tag": "AGENTGUARD-OPAPolicyEngine"}
                )
            
        except subprocess.TimeoutExpired:
            logger.warning(
                    f"OPA parse timed out for {policy_path}",
                    extra={"module_tag": "AGENTGUARD-OPAPolicyEngine"}
                )
        return None




    
    def check_policy_statically(self, policy_file: str | Path):
        policy_path = Path(policy_file)

        if not policy_path.exists():
            raise FileNotFoundError(f"Policy file not found: {policy_path}")

        # Correct OPA check command
        cmd = [
            "opa",
            "check",
            str(policy_path)
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()

        if result.returncode == 0:
            return {
                "status": "passed",
                "stdout": stdout or None,
                "stderr": stderr or None,
                "errors": None,
                "exit_code": 0
            }

        errors = [line.strip() for line in stderr.splitlines() if line.strip()]

        return {
            "status": "failed",
            "stdout": stdout or None,
            "stderr": stderr or None,
            "errors": errors or ["Unknown error"],
            "exit_code": result.returncode
        }


        

    def evaluate(
        self,
        policy_files: Sequence[str | Path],
        data_files: Sequence[str | Path],
        input_str: str,
        query: str | None = None,
        **kwargs: Any
    ):
        """OPA-compatible implementation of the PolicyEngine interface."""

        logger = OpenGuardLogger.get_logger()
        output_dir = Path(kwargs.get("output_dir", "generated"))

        if len(policy_files) != 1:
            raise ValueError("OPA backend supports exactly one policy file.")
        if len(data_files) != 1:
            raise ValueError("OPA backend supports exactly one data file.")

        policy_file = Path(policy_files[0]).resolve()
        data_file   = Path(data_files[0]).resolve()

        for file_path in (policy_file, data_file):
            if not file_path.exists():
                logger.error(
                    f"File not found: {file_path}",
                    extra={"module_tag": "AGENTGUARD-PDP_CLIENT_REGO"},
                )
                return None

        # Write input.json under the user's output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        input_path = (output_dir / "input.json").resolve()
        input_path.write_text(input_str, encoding="utf-8")

        # Default to the top-level allow decision; callers can override.
        effective_query = query or "data.agentguard.ai_authorization.allow"

        # NOTE: --data (not --bundle) for ad-hoc rego+data pairs. --bundle is
        # for tar.gz / signed bundles with a .manifest.json; OPA can silently
        # drop files it doesn't expect there.
        cmd = [
            *self.OPA_EVAL_COMMAND_BASE,
            "--data", str(policy_file),
            "--data", str(data_file),
            "--input", str(input_path),
            "--format", "json",
            effective_query,
        ]

        try:
            # check=False: we want to inspect non-zero codes ourselves so warnings
            # on stderr don't get swallowed by the exception path.
            result = subprocess.run(
                cmd, capture_output=True, text=True, check=False
            )
            stdout = result.stdout.strip()
            stderr = result.stderr.strip()

            if result.returncode != 0:
                logger.error(
                    f"OPA eval failed (rc={result.returncode}). "
                    f"stderr: {stderr or '<empty>'}",
                    extra={"module_tag": "AGENTGUARD-PDP_CLIENT_REGO"},
                )
                return None

            if not stdout or stdout == "{}":
                logger.warning(
                    f"OPA returned empty result for query {effective_query!r}. "
                    f"This usually means the policy package is not loaded or the "
                    f"queried rule is undefined. Inspect the data and rules: "
                    f"policy={policy_file}, data={data_file}, input={input_path}. "
                    f"stderr: {stderr or '<empty>'}",
                    extra={"module_tag": "AGENTGUARD-PDP_CLIENT_REGO"},
                )
                return {}

            return json.loads(stdout)

        except subprocess.SubprocessError as e:
            logger.error(
                f"OPA eval subprocess error: {e}",
                extra={"module_tag": "AGENTGUARD-PDP_CLIENT_REGO"},
            )
            return None
        except json.JSONDecodeError as e:
            logger.error(
                f"OPA returned non-JSON output: {e}; raw: {result.stdout!r}", # type: ignore
                extra={"module_tag": "AGENTGUARD-PDP_CLIENT_REGO"},
            )
            return None

