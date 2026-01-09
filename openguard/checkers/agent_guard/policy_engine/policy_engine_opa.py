import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List
from collections.abc import Sequence
import clingo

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





    def _build_input(
        self, tool_name: str, completed_tasks: list
    ) -> Dict[str, Any]:
        """Build the input JSON structure for OPA evaluation."""
        return {
            "task_name": tool_name,
            "tool": tool_name,
            "completed_tasks": completed_tasks.copy(),
        }
    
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
        input_files: Sequence[str | Path],
        query: str | None = None,
        **kwargs: Any
    ):
        """OPA-compatible implementation of the PolicyEngine interface."""

        logger = OpenGuardLogger.get_logger()

        # ---- Extract OPA arguments ----
        raw_tool_name = kwargs.get("tool_name")
        raw_tool_args = kwargs.get("tool_args")
        completed_tasks = kwargs.get("completed_tasks", [])
        output_dir = Path(kwargs.get("output_dir", "generated"))

        # Validate tool name
        if raw_tool_name is None or not isinstance(raw_tool_name, str):
            raise ValueError("Argument 'tool_name' must be a non-null string.")

        tool_name: str = raw_tool_name
        tool_args: Any = raw_tool_args

        # ---- Single-file constraints ----
        if len(policy_files) != 1:
            raise ValueError("OPA backend supports exactly one policy file.")
        if len(data_files) != 1:
            raise ValueError("OPA backend supports exactly one data file.")

        policy_file = Path(policy_files[0])
        data_file = Path(data_files[0])

        # ---- Validate input files ----
        for file_path in (policy_file, data_file):
            if not file_path.exists():
                logger.error(
                    f"File not found: {file_path}",
                    extra={"module_tag": "AGENTGUARD-PDP_CLIENT_REGO"}
                )
                return None

        # ---- Temp directory ----
        temp_dir = tempfile.mkdtemp()

        try:
            shutil.copy(policy_file, temp_dir)
            temp_data_path = Path(temp_dir) / "data.json"
            shutil.copy(data_file, temp_data_path)

            # ---- Build input payload ----
            input_payload = self._build_input(tool_name, completed_tasks)
            input_payload["tool_args"] = tool_args

            # ---- Write input.json ----
            input_path = output_dir / "input.json"
            input_path.parent.mkdir(parents=True, exist_ok=True)
            input_path.write_text(json.dumps(input_payload, indent=2))

            # ---- Build OPA command ----
            cmd = [
                *self.OPA_EVAL_COMMAND_BASE,
                "--bundle", temp_dir,
                "--input", str(input_path),
                "--format", "json",
            ]

            if query is not None:
                cmd.append(query)

            # ---- Run OPA ----
            result = subprocess.run(
                cmd, capture_output=True, text=True, check=True
            )
            return json.loads(result.stdout)

        except Exception as e:
            logger.error(
                f"OPA evaluation failed: {e}",
                extra={"module_tag": "AGENTGUARD-PDP_CLIENT_REGO"}
            )
            return None

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)




    def execute_asp_program(self, asp_program: str, properties: str, max_models: int = 0) -> dict | None:
        logger = OpenGuardLogger.get_logger()
        asp_to_verify = asp_program + "\n" + properties

        control = clingo.Control([
            "--warn=none",
            f"{max_models}"
        ])

        try:
            control.add("base", [], asp_to_verify)
        except Exception as e:
            logger.error(f"Failed to add ASP program: {e}", extra={"module_tag": "AGENTGUARD-ASPExecutor"})
            return None

        try:
            control.ground([("base", [])])
        except Exception as e:
            logger.error(f"Failed to ground ASP program: {e}", extra={"module_tag": "AGENTGUARD-OPAPolicyEngine"})
            return None

        answer_sets: list[list[str]] = []

        def on_model(model):
            # Only show atoms marked by #show
            atoms = [str(symbol) for symbol in model.symbols(shown=True)]
            answer_sets.append(atoms)

        try:
            solve_result = control.solve(on_model=on_model)
            sat = not solve_result.unsatisfiable

            # Your intended semantics: SAT only if at least one non-empty model exists
            semantic_sat = sat and any(len(m) > 0 for m in answer_sets)
            
            if len(answer_sets) == 1 and len(answer_sets[0]) == 0:
                num_models = 0
            else:
                num_models = len(answer_sets)

            return {
                "models": answer_sets,
                "sat": semantic_sat,
                "num_models": num_models,
            }
        
        except Exception as e:
            logger.error(f"Failed to solve ASP program: {e}", extra={"module_tag": "AGENTGUARD-OPAPolicyEngine"})
            return None
