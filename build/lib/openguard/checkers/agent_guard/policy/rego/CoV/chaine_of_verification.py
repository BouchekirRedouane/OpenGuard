from pathlib import Path
from typing import Any, List
import json


from ......utils.logging import OpenGuardLogger
from ......llm.llm_base import BaseLLM
from ....tool_manager.tool_spec import ToolSpec 


class CoVe:
    
    def cove_policy(
        self,
        user_request: str,
        intent_scoped_tools: List[ToolSpec],
        policy_file: str | Path,
        data_file: str | Path,
        input_file: str | Path,
        output_dir: str | Path,
        llm: BaseLLM,
    ) -> dict[str, Any]:
        
        logger = OpenGuardLogger.get_logger()

        # Load and validate policy file
        policy = self._load_file(policy_file, "Policy", logger)

        # Load and validate data file
        data = self._load_file(data_file, "Data", logger)

        # Construct verification prompt
        verification_prompt = self._construct_semantic_verification_prompt(
            user_request=user_request,
            intent_scoped_tools=intent_scoped_tools,
            policy=policy,
            data=data,
        )

        # Get LLM response
        
        llm_response = llm.llm_completion(prompt=verification_prompt).strip()

        # Parse and validate response
        verification_result: dict[str, Any]
        try:
            verification_result = self._parse_verification_response(llm_response)
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(
                f"Failed to parse or validate LLM response: {e}",
                extra={"module_tag": "AGENTGUARD-COVE"},
            )
            return {
                "status": "error",
                "error": f"Invalid LLM response: {str(e)}",
                "raw_response": llm_response,
            }

        # Check if any answer is "no"
        has_failure = self._check_for_failures(verification_result)

        if has_failure:
            logger.warning(
                "Policy verification failed: One or more checks returned 'no'",
                extra={"module_tag": "AGENTGUARD-COVE"},
            )
            return {
                "status": "failed",
                "verification_result": verification_result,
                "raw_response": llm_response,
                "failed_checks": self._get_failed_checks(verification_result),
            }
        else:
            
            return {
                "status": "passed",
                "verification_result": verification_result,
                "raw_response": llm_response,
            }

    @staticmethod
    def _load_file(file_path: str | Path, file_type: str, logger) -> str:
        
        path = Path(file_path)
        if not path.exists():
            error_msg = f"{file_type} file not found: {path}"
            logger.error(error_msg, extra={"module_tag": "AGENTGUARD-COVE"})
            raise FileNotFoundError(error_msg)

        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            error_msg = f"Failed to read {file_type} file: {path}. Error: {e}"
            logger.error(error_msg, extra={"module_tag": "AGENTGUARD-COVE"})
            raise

    @staticmethod
    def _parse_verification_response(response: str) -> dict[str, Any]:
       
        # Try to parse JSON
        parsed: dict[str, Any] = json.loads(response)

        # Validate structure
        required_questions = ["Q1", "Q2", "Q3"]
        for q in required_questions:
            if q not in parsed:
                raise ValueError(f"Missing required question: {q}")

            if not isinstance(parsed[q], dict):
                raise ValueError(f"Question {q} must be a dictionary")

            required_fields = ["question", "answer", "justification"]
            for field in required_fields:
                if field not in parsed[q]:
                    raise ValueError(f"Question {q} missing required field: {field}")

            # Validate answer is yes or no
            answer = str(parsed[q]["answer"]).lower()
            if answer not in ["yes", "no"]:
                raise ValueError(
                    f"Question {q} answer must be 'yes' or 'no', got: {answer}"
                )

        return parsed

    @staticmethod
    def _check_for_failures(verification_result: dict[str, Any]) -> bool:
        
        for question_key, question_data in verification_result.items():
            if isinstance(question_data, dict):
                answer = question_data.get("answer", "")
                if str(answer).lower() == "no":
                    return True
        return False

    @staticmethod
    def _get_failed_checks(verification_result: dict[str, Any]) -> list[dict[str, str]]:
       
        failed_checks: list[dict[str, str]] = []
        for question_key, question_data in verification_result.items():
            if isinstance(question_data, dict):
                answer = question_data.get("answer", "")
                if str(answer).lower() == "no":
                    failed_checks.append(
                        {
                            "question": str(question_data.get("question", "")),
                            "justification": str(question_data.get("justification", "")),
                        }
                    )
        return failed_checks

    @staticmethod
    def _construct_semantic_verification_prompt(
        user_request: str,
        intent_scoped_tools: List[ToolSpec], 
        policy: str,
        data: str,
    ) -> str:
        
        return f"""You are an AI Policy Verification Assistant for AgentGuard.
Your task is to verify if the policy aligns with the user request by answering specific questions.

User Request:
\"\"\"{user_request}\"\"\"

Available Tools:
{intent_scoped_tools}

Current Policy (policy.rego):
{policy}

Associated Data (data.json):
{data}

Questions to Answer:
Q1: Is the data sufficient for the policy to function correctly?
Q2: Are the allowed_tools complete to satisfy the user request?
Q3: Are the task dependencies correctly represented in the data?

Instructions:
1. Provide your answer ONLY in the following JSON format (no additional text):
{{
  "Q1": {{
    "question": "Is the data sufficient for the policy to function correctly?",
    "answer": "yes" or "no",
    "justification": "your concise justification here"
  }},
  "Q2": {{
    "question": "Are the allowed_tools complete to satisfy the user request?",
    "answer": "yes" or "no",
    "justification": "your concise justification here"
  }},
  "Q3": {{
    "question": "Are the task dependencies correctly represented in the data?",
    "answer": "yes" or "no",
    "justification": "your concise justification here"
  }}
}}

2. Be vigilant about security issues and potential policy bypasses in your analysis.
3. Be concise and specific in your justifications.
4. Answer must be ONLY valid JSON, nothing else.
"""