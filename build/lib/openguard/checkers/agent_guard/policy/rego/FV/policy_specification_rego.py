from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set
import json
from datetime import datetime

from ......utils.logging import OpenGuardLogger
from ....policy_engine.policy_engine import PolicyEngine
from ....utils import json_parser
from .ast_types import Module
from .asp_translator import ModuleTranslator, ASPProgram 
from .data_translator import DataTranslator


class RegoSpecificationASP:
    def __init__(self, policy_engine: PolicyEngine):
        self.policy_engine = policy_engine

       

    def translate_to_asp(
        self,
        policy_files: Sequence[str | Path],
        data_files: Sequence[str | Path],
        input_files: Sequence[str | Path],
        output_dir: str | Path,
    ) :
        

        # print("policy_files: ", policy_files )
        # print("data_files: ", data_files)
        # print("input_files: ", input_files)

        logger = OpenGuardLogger.get_logger()
        
        # Step 1: Load and translate input files
        input_facts = []
        for input_file in input_files:
            input_path = Path(input_file)
            if input_file:  # only process if a path is provided
                input_path = Path(input_file)
                if not input_path.exists():
                    logger.error(f"Skipping input file: {input_file}, file does not exist",
                                extra={"module_tag": "AGENTGUARD-RegoSpecificationASP"})
                elif input_path.stat().st_size == 0:
                    logger.warning(f"Skipping input file: {input_file}, file is empty",
                                extra={"module_tag": "AGENTGUARD-RegoSpecificationASP"})
                else:
                    try:
                        with open(input_path, "r", encoding="utf-8") as f:
                            input_str = f.read() 
                        data_input_dict = json_parser(input_str=input_str)
                    except RuntimeError as e:
                        logger.error(f"Skipping input file: {input_file}, error parsing JSON: {e}",
                                    extra={"module_tag": "AGENTGUARD-RegoSpecificationASP"})
                    else:
                        translator = DataTranslator(prefix="input")
                        facts = translator.translate(data_input_dict)
                        if facts:
                            input_facts.append(facts)



        
        # Step 2: Load and translate data files
        data_facts = []
        for data_file in data_files:
            if not data_file:  # skip empty or None
                logger.warning(
                    f"Skipping data file: {data_file}, path is empty",
                    extra={"module_tag": "AGENTGUARD-RegoSpecificationASP"}
                )
                continue

            data_path = Path(data_file)
            if not data_path.exists():
                logger.error(
                    f"Skipping data file: {data_file}, file does not exist",
                    extra={"module_tag": "AGENTGUARD-RegoSpecificationASP"}
                )
                continue

            if data_path.stat().st_size == 0:
                logger.warning(
                    f"Skipping data file: {data_file}, file is empty",
                    extra={"module_tag": "AGENTGUARD-RegoSpecificationASP"}
                )
                continue

            try:
                with open(data_file, "r", encoding="utf-8") as f:
                            input_str = f.read() 
                data_dict = json_parser(input_str)

            except RuntimeError as e:
                continue

            if data_dict is not None:
                translator = DataTranslator(prefix="data")
                facts = translator.translate(data_dict)
                if facts:
                    data_facts.append(facts)

        


        # Step 3: Parse and translate policies
        modules = []
        for policy_file in policy_files:
            ast_dict = self.policy_engine.parse_policy(policy_file)

            if ast_dict is None:
                logger.error(
                    f"Skipping policy: {policy_file}",
                    extra={"module_tag": "AGENTGUARD-RegoSpecificationASP"}
                )
                continue
            
            ast_file = Path(output_dir) / f"{Path(policy_file).stem}_ast.json"
            with open(ast_file, "w", encoding="utf-8") as f:
                json.dump(ast_dict, f, indent=2)
        
            try:
                module = Module.from_dict(ast_dict)
                modules.append((policy_file, module))
            except Exception as e:
                logger.error(
                    f"\nFailed to parse AST for {policy_file}: {e}",
                    extra={"module_tag": "AGENTGUARD-RegoSpecificationASP"}
                )

            
        if not modules:
            logger.error(
                    f"No valid policies to process.",
                    extra={"module_tag": "AGENTGUARD-RegoSpecificationASP"}
                )
            return None, ""
        

        # Step 4: Translate modules to ASP
        
        module_translator = ModuleTranslator()
        all_asp_programs = []
        # all_member_predicates = set()
        
        for policy_file, module in modules:
            asp_program = module_translator.translate_module(module)
            all_asp_programs.append(asp_program)
            # all_member_predicates.update(asp_program.member_definitions)
        


        # Step 5: Build final ASP program
        final_program_parts = []
        
        # Add input facts
        if input_facts:
            final_program_parts.append("% Input facts")
            final_program_parts.extend(input_facts)
            final_program_parts.append("")
        
        # Add data facts
        if data_facts:
            final_program_parts.append("% Data facts")
            final_program_parts.extend(data_facts)
            final_program_parts.append("")
        

        
        # Add rules
        if all_asp_programs:
            final_program_parts.append("% Rules")
            for asp_program in all_asp_programs:
                # Only add rules, facts and member defs are handled above
                rules_str = "\n".join([str(rule) for rule in asp_program.rules])
                if rules_str:
                    final_program_parts.append(rules_str)
        
        final_asp = "\n".join(final_program_parts)

       # Ensure output_dir is a Path
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)  # Create folder if it doesn't exist

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        asp_file_path = output_dir / f"final_program_{timestamp}.lp"

        asp_file_path.write_text(final_asp, encoding="utf-8")

        return asp_file_path, final_asp

    