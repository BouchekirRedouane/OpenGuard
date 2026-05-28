from typing import List, Set, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
import re

from .ast_types import Term, TermType, Ref, Expression, Rule, Module


@dataclass
class ASPAtom:
    """Represents an ASP atom/literal"""
    predicate: str
    args: List[str] = field(default_factory=list)
    negated: bool = False
    
    def __str__(self) -> str:
        if not self.args:
            atom_str = self.predicate
        else:
            atom_str = f"{self.predicate}({', '.join(self.args)})"
        
        return f"not {atom_str}" if self.negated else atom_str

    def set_negation(self, negated: bool):
        self.negated = negated

    def set_args(self, args: List[str]):
        self.args = args
    
    def get_args(self) -> List[str]:
        return self.args


@dataclass
class ASPRule:
    """Represents an ASP rule"""
    head: ASPAtom
    body: List[ASPAtom] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    
    def __str__(self) -> str:
        if not self.body and not self.constraints:
            return f"{self.head}."
        
        valid_body = [atom for atom in self.body if self._is_valid_atom(atom)]
        all_body = [str(atom) for atom in valid_body] + self.constraints
        
        if not all_body:
            return f"{self.head}."
        
        return f"{self.head} :- {', '.join(all_body)}."
    
    def _is_valid_atom(self, atom: ASPAtom) -> bool:
        """Check if atom is valid ASP syntax"""
        if not atom.predicate or atom.predicate[0].isupper() or atom.predicate.startswith('_'):
            return False
        
        for arg in atom.args:
            if '_comprehension' in str(arg):
                return False
        
        return True


@dataclass
class ASPProgram:
    """Complete ASP program"""
    facts: List[str] = field(default_factory=list)
    rules: List[ASPRule] = field(default_factory=list)
    comments: List[str] = field(default_factory=list)
    member_definitions: Set[str] = field(default_factory=set)
    
    def add_fact(self, fact: str):
        if fact and not fact.endswith('.'):
            fact += '.'
        self.facts.append(fact)
    
    def add_rule(self, rule: ASPRule):
        self.rules.append(rule)
    
    def add_comment(self, comment: str):
        if not comment.startswith('%'):
            comment = f"% {comment}"
        self.comments.append(comment)
    
    def add_member_definition(self, collection_pred: str):
        """Add member/2 definition for a collection predicate"""
        self.member_definitions.add(collection_pred)
    
    def __str__(self) -> str:
        lines = []
        
        if self.comments:
            lines.extend(self.comments)
            lines.append("")
        
        if self.facts:
            lines.append("% Facts")
            lines.extend(self.facts)
            lines.append("")
        
        # Add member definitions
        if self.member_definitions:
            lines.append("% Member definitions")
            for coll_pred in sorted(self.member_definitions):
                lines.append(f"member(X, Y) :- {coll_pred}(Y), X = Y.")
            lines.append("")
        
        if self.rules:
            lines.append("% Rules")
            lines.extend([str(rule) for rule in self.rules])
        
        return "\n".join(lines)


class TermTranslator:
    """Translates OPA terms to ASP expressions"""
    
    def __init__(self):
        self.variable_counter = 0
        self.variable_map: Dict[str, str] = {}
        self.collection_context: Dict[str, str] = {}
        # Track iterator variables from 'some' declarations
        self.iterator_context: Dict[str, Tuple[str, str]] = {}  # var_name -> (collection_pred, var_asp)
    
    def set_iterator_context(self, var_name: str, collection_pred: str, var_asp: str):
        """Set context for an iterator variable from 'some x in collection'"""
        self.iterator_context[var_name] = (collection_pred, var_asp)
    
    def clear_iterator_context(self):
        """Clear iterator context (called at rule boundaries)"""
        self.iterator_context.clear()
    
    def translate_term(self, term: Term) -> Tuple[str, List[ASPAtom]]:
        """Translate a term to ASP expression"""
        if term.is_var():
            return self._translate_var(term)
        elif term.type == TermType.STRING.value:
            return self._translate_string(term)
        elif term.type == TermType.NUMBER.value:
            return str(term.value), []
        elif term.type == TermType.BOOLEAN.value:
            return ("true" if term.value else "false"), []
        elif term.type == TermType.NULL.value:
            return "null", []
        elif term.is_ref():
            return self._translate_ref(term)
        elif term.type == TermType.CALL.value:
            return self._translate_call(term)
        elif term.type == TermType.ARRAY.value:
            return self._translate_array(term)
        elif term.type == TermType.OBJECT.value:
            return self._translate_object(term)
        elif term.type == "setcomprehension":
            return self._translate_set_comprehension(term)
        else:
            return str(term.value), []

    def _translate_var(self, term: Term) -> Tuple[str, List[ASPAtom]]:
        """Translate variable to ASP variable (uppercase)"""
        var_name = str(term.value)
        if var_name.islower():
            var_name = var_name.capitalize()
        return var_name, []
    
    def _translate_string(self, term: Term) -> Tuple[str, List[ASPAtom]]:
        """Translate string to ASP atom or quoted string"""
        val = str(term.value)
        escaped = val.replace('"', '\\"')
        return f'"{escaped}"', []

    def _translate_ref(self, term: Term) -> Tuple[str, List[ASPAtom]]:
        ref = Ref.from_term(term)
        if not ref.segments:
            return "true", []
        
        # Simple variable reference
        if len(ref.segments) == 1 and ref.segments[0].is_var():
            var_name = ref.segments[0].value
            if var_name.islower():
                var_name = var_name.capitalize()
            return var_name, []
        
        # Check if this is an iterator variable access (e.g., t.task_name)
        if len(ref.segments) >= 2 and ref.segments[0].is_var():
            root_var = ref.segments[0].value
            
            # Check if this variable is an iterator from 'some'
            if root_var in self.iterator_context:
                return self._translate_iterator_field_access(ref, root_var)
        
        # Build path-based access
        root = ref.segments[0].value if ref.segments[0].is_var() else "Root"
        
        if len(ref.segments) == 1:
            return root.capitalize() if root.islower() else root, []
        
        # Handle data/input references
        if root in ["input", "data"]:
            return self._translate_data_ref(ref, root)
        
        # Fallback
        return root.capitalize(), []
    
    def _translate_iterator_field_access(self, ref: Ref, iterator_var: str) -> Tuple[str, List[ASPAtom]]:
        """
        Translate iterator field access like t.task_name
        
        Given: some t in data.tasks, then t.task_name
        Returns: (TaskName, [data_tasks_task_name(T, TaskName)])
        """
        collection_pred, iterator_asp_var = self.iterator_context[iterator_var]
        
        # Build field path from segments after the iterator variable
        field_parts = []
        for seg in ref.segments[1:]:
            if seg.type == TermType.STRING.value:
                field_parts.append(seg.value)
            elif seg.is_var():
                # Handle nested field with variable index
                field_parts.append(f"[{seg.value}]")
        
        # Create predicate name: collection_field1_field2
        field_name = "_".join(field_parts)
        predicate = f"{collection_pred}_{field_name}"
        
        # Create result variable
        result_var = field_name.capitalize() if field_parts else "Value"
        
        # Create atom: data_tasks_task_name(T, TaskName)
        atom = ASPAtom(predicate, [iterator_asp_var, result_var])
        
        return result_var, [atom]
    
    def _translate_data_ref(self, ref: Ref, root: str) -> Tuple[str, List[ASPAtom]]:
        """
        Translate data/input references to ASP predicates.
        
        Handles various patterns:
        - data.tasks -> data_tasks(Tasks)
        - input.task_name -> input_task_name(TaskName)
        - data.servers[0].id -> data_servers_id(0, ID)
        """
        grounding = []
        
        if len(ref.segments) < 2:
            return root.capitalize(), []
        
        # Build predicate name by concatenating path segments (excluding indices)
        pred_parts = [root]
        path_segments = []
        
        i = 1
        while i < len(ref.segments):
            segment = ref.segments[i]
            
            # Check if this is an indexing operation
            is_index = segment.type == TermType.NUMBER.value or segment.is_var()
            
            if not is_index:
                # Regular field/property access
                pred_parts.append(str(segment.value))
                path_segments.append((str(segment.value), None))
            else:
                # This is an index - associate it with the previous field
                if path_segments:
                    field_name, _ = path_segments[-1]
                    path_segments[-1] = (field_name, segment)
            
            i += 1
        
        # Build the predicate name
        pred_name = "_".join(pred_parts)
        
        # Determine arguments based on the pattern
        if not path_segments:
            return root.capitalize(), []
        
        # Check if we have indexing
        has_index = any(idx is not None for _, idx in path_segments)
        
        if not has_index:
            # Simple case: data.tasks or input.task_name
            result_var = pred_parts[-1].capitalize()
            grounding.append(ASPAtom(pred_name, [result_var]))
            return result_var, grounding
        
        # Handle indexed access
        indexed_field_idx = next((i for i, (_, idx) in enumerate(path_segments) if idx is not None), -1)
        
        if indexed_field_idx == -1:
            result_var = pred_parts[-1].capitalize()
            grounding.append(ASPAtom(pred_name, [result_var]))
            return result_var, grounding
        
        indexed_field, index_segment = path_segments[indexed_field_idx]
        
        # Get the index value/variable
        if index_segment.type == TermType.NUMBER.value:
            index_value = str(index_segment.value)
            index_var_suffix = index_value
        else:
            index_value = str(index_segment.value)
            if index_value.islower():
                index_value = index_value.capitalize()
            index_var_suffix = index_value
        
        # Check if there are fields after the index
        has_fields_after = indexed_field_idx < len(path_segments) - 1
        
        if not has_fields_after:
            element_var = f"{indexed_field.capitalize()}{index_var_suffix}"
            grounding.append(ASPAtom(pred_name, [index_value, element_var]))
            return element_var, grounding
        
        # Pattern: data.servers[0].id or data.servers[i].name
        field_after = path_segments[-1][0]
        is_var_index = index_segment.is_var() or (index_segment.type != TermType.NUMBER.value)
        
        if is_var_index:
            result_var = f"{field_after.capitalize()}{index_var_suffix}"
            grounding.append(ASPAtom(pred_name, [indexed_field, index_value, result_var]))
            return result_var, grounding
        else:
            result_var = field_after.upper() if len(field_after) <= 3 else field_after.capitalize()
            grounding.append(ASPAtom(pred_name, [index_value, result_var]))
            return result_var, grounding

    def _translate_call(self, term: Term) -> Tuple[str, List[ASPAtom]]:
        """Translate function or rule call"""
        if not isinstance(term.value, list) or len(term.value) == 0:
            return "unknown", []

        func_term = term.value[0]
        func_name = self._extract_function_name(func_term)

        args_terms = term.value[1:]
        args = []
        all_grounding = []

        for arg_data in args_terms:
            if isinstance(arg_data, dict):
                arg_term = Term.from_dict(arg_data)
            elif isinstance(arg_data, Term):
                arg_term = arg_data
            else:
                arg_term = Term(type="literal", value=arg_data)

            arg_expr, arg_grounding = self.translate_term(arg_term)
            args.append(arg_expr)
            all_grounding.extend(arg_grounding)

        translated_builtin = self._translate_builtin(func_name, args, all_grounding)
        if translated_builtin is not None:
            return translated_builtin

        asp_atoms = [ASPAtom(predicate=func_name, args=args)]
        return func_name, asp_atoms
    
    def _extract_function_name(self, func_term: Any) -> str:
        """Extract function name from term"""
        if isinstance(func_term, dict):
            func_term_obj = Term.from_dict(func_term)
            if func_term_obj.is_ref():
                ref = Ref.from_term(func_term_obj)
                if ref.segments:
                    if len(ref.segments) >= 2 and ref.segments[0].value == "internal":
                        return ref.segments[1].value.replace("member_", "member")
                    return ref.segments[-1].value
        return "unknown"
    
    def _translate_builtin(self, func_name: str, args: List[str], grounding: List[ASPAtom]) -> Tuple[str, List[ASPAtom]]:
        """Translate built-in functions"""
        arithmetic_map = {
            "plus": "+", "minus": "-", "mul": "*", "multiply": "*",
            "div": "/", "divide": "/", "rem": "%", "modulo": "%"
        }
        if func_name in arithmetic_map and len(args) == 2:
            op = arithmetic_map[func_name]
            return f"({args[0]} {op} {args[1]})", grounding

        comparison_map = {
            "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "equal": "=", "neq": "!="
        }
        if func_name in comparison_map and len(args) == 2:
            op = comparison_map[func_name]
            return f"({args[0]} {op} {args[1]})", grounding

        if func_name == "count" and len(args) == 1:
            result_var = f"C{self.variable_counter}"
            self.variable_counter += 1
            grounding.append(ASPAtom("count_collection", [args[0], result_var]))
            return result_var, grounding

        if func_name == "sprintf":
            result_var = f"S{self.variable_counter}"
            self.variable_counter += 1
            return result_var, grounding

        return f"{func_name}({', '.join(args)})", grounding
    
    def _translate_array(self, term: Term) -> Tuple[str, List[ASPAtom]]:
        """Translate array to ASP list"""
        if not isinstance(term.value, list):
            return "[]", []
        
        elements = []
        for elem_data in term.value:
            elem_term = Term.from_dict(elem_data) if isinstance(elem_data, dict) else Term(type="unknown", value=elem_data)
            elem_expr, _ = self.translate_term(elem_term)
            elements.append(elem_expr)
        
        return f"[{', '.join(elements)}]", []
    
    def _translate_object(self, term: Term) -> Tuple[str, List[ASPAtom]]:
        """Translate object"""
        return f"object({term.value})", []
    
    def _translate_set_comprehension(self, term: Term) -> Tuple[str, List[ASPAtom]]:
        """Translate set comprehension"""
        if not isinstance(term.value, dict):
            return "[]", []
        
        comp_value = term.value
        comp_term = comp_value.get('term', {})
        comp_body = comp_value.get('body', [])
        
        comp_var = f"_comprehension_{self.variable_counter}"
        self.variable_counter += 1
        
        return f"{{'{comp_term}' | '{comp_body}'}}", []


class ExpressionTranslator:
    """Translates Rego expressions to ASP atoms and constraints"""
    
    def __init__(self):
        self.term_translator = TermTranslator()
        self.member_predicates = set()
    
    def translate_expression(self, expr: Expression) -> Tuple[List[ASPAtom], List[str]]:
        """Translate expression to ASP atoms and constraints"""
        atoms = []
        constraints = []
        
        if not expr.terms:
            return atoms, constraints

        # Handle 'some x in collection' declarations
        if expr.is_some_in():
            # print("expr.is_some_in():")
            return self._translate_some_in(expr)
        
        if expr.is_membership():
            return self._translate_membership(expr)
        elif expr.is_equality():
            return self._translate_equality(expr)
        elif expr.is_assignment():
            return self._translate_assignment(expr)
        elif expr.operator in ["neq", "!="]:
            return self._translate_inequality(expr)
        elif expr.operator in ["lt", "lte", "gt", "gte", "<", "<=", ">", ">="]:
            return self._translate_comparison(expr)
        elif expr.operator:
            return self._translate_operator_expr(expr)
        else:
            return self._translate_simple_expr(expr)
    
    def _translate_some_in(self, expr: Expression) -> Tuple[List[ASPAtom], List[str]]:
        """
        Translate 'some x in collection' to setup iterator context.
        
        Example: some t in data.tasks
        Sets up context: t -> (data_tasks, T)
        Returns: empty atoms (the actual atoms will be generated when fields are accessed)
        """
        atoms = []
        constraints = []
        
        iterator_info = expr.get_iterator_info()
        if not iterator_info:
            return atoms, constraints
        
        var_name, collection_term = iterator_info
        
        # Get the collection reference
        collection_ref = expr.get_collection_ref()
        if not collection_ref:
            return atoms, constraints
        
        # Build the collection predicate name
        # e.g., data.tasks -> data_tasks
        pred_parts = []
        for seg in collection_ref.segments:
            if seg.is_var() or seg.type == TermType.STRING.value:
                pred_parts.append(str(seg.value))
        
        collection_pred = "_".join(pred_parts)
        
        # Create ASP variable name (uppercase)
        var_asp = var_name.capitalize()
        
        # Set iterator context for future field access
        self.term_translator.set_iterator_context(var_name, collection_pred, var_asp)
        
        # Don't generate atoms here - they'll be generated when fields are accessed
        return atoms, constraints
    
    def _translate_membership(self, expr: Expression) -> Tuple[List[ASPAtom], List[str]]:
        """Translate membership: X in Y"""
        atoms = []
        constraints = []
        
        if len(expr.operands) < 2:
            return atoms, constraints
        
        elem_term = expr.operands[0]
        coll_term = expr.operands[1]

        elem_expr, elem_atoms = self.term_translator.translate_term(elem_term)
        atoms.extend(elem_atoms)
           
        coll_expr, coll_atoms = self.term_translator.translate_term(coll_term)

        # print("elem_expr: ", elem_expr)
        # print("elem_atoms: ", elem_atoms)
        # print("coll_expr: ", coll_expr)
        # print("coll_atoms: ", coll_atoms)

        for atom in coll_atoms:
            atom.set_args([elem_expr])
            if expr.negated:
                atom.set_negation(expr.negated)
        
        


        atoms.extend(coll_atoms)
        
        return atoms, constraints
    



    def _translate_equality(self, expr: Expression) -> Tuple[List[ASPAtom], List[str]]:
        """Translate equality: X == Y"""
        atoms = []
        constraints = []
        
        if len(expr.operands) < 2:
            return atoms, constraints
        
        left_expr, left_atoms = self.term_translator.translate_term(expr.operands[0])
        right_expr, right_atoms = self.term_translator.translate_term(expr.operands[1])

        atoms.extend(left_atoms)
        atoms.extend(right_atoms)
        
        if expr.negated:
            constraints.append(f"{left_expr} != {right_expr}")
        else:
            constraints.append(f"{left_expr} = {right_expr}")
        
        return atoms, constraints




    def _translate_assignment(self, expr: Expression) -> Tuple[List[ASPAtom], List[str]]:
        """Translate assignment: X := Y"""
        atoms = []
        constraints = []
        
        if len(expr.operands) < 2:
            return atoms, constraints
        
        left_term = expr.operands[0]
        right_term = expr.operands[1]
        
        left_expr, left_atoms = self.term_translator.translate_term(left_term)
        atoms.extend(left_atoms)
        
        if right_term.type == TermType.CALL.value:
            func_name = self.term_translator._extract_function_name(right_term.value[0])
            
            if func_name == "equal":
                if len(right_term.value) >= 3:
                    cmp_left = Term.from_dict(right_term.value[1])
                    cmp_right = Term.from_dict(right_term.value[2])
                    
                    cmp_left_expr, cmp_left_atoms = self.term_translator.translate_term(cmp_left)
                    cmp_right_expr, cmp_right_atoms = self.term_translator.translate_term(cmp_right)
                    
                    atoms.extend(cmp_left_atoms)
                    atoms.extend(cmp_right_atoms)
                    constraints.append(f"{cmp_left_expr} = {cmp_right_expr}")
                    return atoms, constraints
            
            right_expr, right_atoms = self.term_translator.translate_term(right_term)
            
            comparison_ops = ["<", ">", "<=", ">=", "!="]
            if any(op in right_expr for op in comparison_ops):
                if right_expr.startswith("(") and right_expr.endswith(")"):
                    right_expr = right_expr[1:-1].strip()
                atoms.extend(right_atoms)
                constraints.append(f"{right_expr}")
            else:
                atoms.extend(right_atoms)
                constraints.append(f"{left_expr} = {right_expr}")
        else:
            right_expr, right_atoms = self.term_translator.translate_term(right_term)
            atoms.extend(right_atoms)
            constraints.append(f"{left_expr} = {right_expr}")
        
        return atoms, constraints
    
    def _translate_inequality(self, expr: Expression) -> Tuple[List[ASPAtom], List[str]]:
        """Translate inequality: X != Y"""
        atoms = []
        constraints = []
        
        if len(expr.operands) < 2:
            return atoms, constraints
        
        left_expr, left_atoms = self.term_translator.translate_term(expr.operands[0])
        right_expr, right_atoms = self.term_translator.translate_term(expr.operands[1])
        
        atoms.extend(left_atoms)
        atoms.extend(right_atoms)
        
        constraints.append(f"{left_expr} != {right_expr}")
        
        return atoms, constraints
    
    def _translate_comparison(self, expr: Expression) -> Tuple[List[ASPAtom], List[str]]:
        """Translate comparison: X < Y, etc."""
        atoms = []
        constraints = []
        
        if len(expr.operands) < 2:
            return atoms, constraints
        
        left_expr, left_atoms = self.term_translator.translate_term(expr.operands[0])
        right_expr, right_atoms = self.term_translator.translate_term(expr.operands[1])
        
        atoms.extend(left_atoms)
        atoms.extend(right_atoms)
        
        op_map = {
            "lt": "<", "lte": "<=", "gt": ">", "gte": ">=",
            "<": "<", "<=": "<=", ">": ">", ">=": ">="
        }
        
        op = op_map.get(str(expr.operator), str(expr.operator))
        constraints.append(f"{left_expr} {op} {right_expr}")
        
        return atoms, constraints
    
    def _translate_operator_expr(self, expr: Expression) -> Tuple[List[ASPAtom], List[str]]:
        """Translate generic operator expression"""
        atoms = []
        constraints = []
        
        operand_exprs = []
        for operand in expr.operands:
            operand_expr, operand_atoms = self.term_translator.translate_term(operand)
            operand_exprs.append(operand_expr)
            atoms.extend(operand_atoms)
        
        if operand_exprs:
            predicate = str(expr.operator) if expr.operator else "unknown"
            atom = ASPAtom(predicate, operand_exprs, negated=expr.negated)
            atoms.append(atom)
        
        return atoms, constraints
    
    def _translate_simple_expr(self, expr: Expression) -> Tuple[List[ASPAtom], List[str]]:
        """Translate simple expression"""
        atoms = []
        constraints = []
        
        if expr.terms:
            if isinstance(expr.terms, dict):
                term = Term.from_dict(expr.terms)
            else:
                term = expr.terms[0] if isinstance(expr.terms, list) else expr.terms
            
            if hasattr(term, 'type') and term.type == 'var':
                var_name = term.value
                if var_name.islower():
                    atoms.append(ASPAtom(var_name, [], negated=expr.negated))
                else:
                    term_expr, term_atoms = self.term_translator.translate_term(term)
                    atoms.extend(term_atoms)
            else:
                term_expr, term_atoms = self.term_translator.translate_term(term)
                atoms.extend(term_atoms)
        
        return atoms, constraints


class RuleTranslator:
    """Translates Rego rules to ASP rules"""
    
    def __init__(self):
        self.expr_translator = ExpressionTranslator()
    
    def translate_rule(self, rule: Rule) -> Tuple[List[ASPRule], Set[str]]:
        """Translate a Rego rule to ASP rules and return member predicates"""
        # Clear iterator context at the start of each rule
        self.expr_translator.term_translator.clear_iterator_context()
        
        asp_rules = []
        rule_name = rule.get_rule_name()
        
        # Translate body
        body_atoms = []
        body_constraints = []
        
        for expr in rule.body:
            atoms, constraints = self.expr_translator.translate_expression(expr)
            
            for atom in atoms:
                if atom not in body_atoms:
                    body_atoms.append(atom)
            
            for constraint in constraints:
                if constraint not in body_constraints:
                    body_constraints.append(constraint)
        
        # Create head arguments
        head_args = []
        
        if rule.head.args:
            for arg_term in rule.head.args:
                arg_expr, _ = self.expr_translator.term_translator.translate_term(arg_term)
                head_args.append(arg_expr)
        
        if rule.head.key:
            key_expr, _ = self.expr_translator.term_translator.translate_term(rule.head.key)
            if key_expr not in head_args:
                head_args.append(key_expr)
        
        if rule.head.value:
            value_term = rule.head.value
            value_expr, _ = self.expr_translator.term_translator.translate_term(value_term)
            
            if value_term.type != TermType.BOOLEAN.value:
                head_args.append(value_expr)
        
        # Create ASP rule
        head = ASPAtom(rule_name, head_args)
        asp_rule = ASPRule(head=head, body=body_atoms, constraints=body_constraints)
        asp_rules.append(asp_rule)
        
        # Handle else clause
        if rule.else_body:
            else_body_atoms = []
            else_body_constraints = []
            
            for expr in rule.else_body:
                atoms, constraints = self.expr_translator.translate_expression(expr)
                else_body_atoms.extend(atoms)
                else_body_constraints.extend(constraints)
            
            else_rule = ASPRule(
                head=ASPAtom(rule_name, head_args), 
                body=else_body_atoms, 
                constraints=else_body_constraints
            )
            asp_rules.append(else_rule)
        
        return asp_rules, self.expr_translator.member_predicates


class ModuleTranslator:
    """Translates Rego modules to ASP programs"""
    
    def __init__(self):
        self.rule_translator = RuleTranslator()
    
    def should_ignore_rule(self, rule: Rule) -> bool:
        # 1. Check 1: Must be a Partial/Set Rule (has a key)
        if rule.head.key is None:
            # Rules without a key (e.g., allow = true) are core logic rules
            return False
        
        # Optional: Check if the key being assigned to is a known message variable
        key_name = rule.head.key.value if rule.head.key.is_var() else None
        if not key_name or key_name.lower() not in ["msg", "message", "output"]:
            # If it's a key but doesn't look like a message variable, treat as logic
            # (e.g., a complex set comprehension that is core to the policy)
            # However, for robustness, we prioritize the body check below.
            pass # Continue to step 2

        # 2. Check 2: Traverse the body for an assignment using 'sprintf'
        for expr in rule.body:
            if expr.operator == 'assign' and len(expr.operands) >= 2:
                
                assigned_term = expr.operands[0]
                value_term = expr.operands[1]
                
                # Check if we are assigning to the key variable from the head
                # For your example: assigned_term is 'msg' (or 'msghhh' in the first example)
                is_assigning_to_head_key = (
                    assigned_term.is_var() and 
                    assigned_term.value == key_name
                )

                # Check if the value being assigned comes from a 'call'
                if value_term.type == TermType.CALL.value:
                    # The first item in the call's value list is the function reference
                    if len(value_term.value) > 0 and isinstance(value_term.value[0], dict):
                        func_ref_data = value_term.value[0]
                        
                        # Check if the function reference points to 'sprintf'
                        if (func_ref_data.get('type') == 'ref' and 
                            len(func_ref_data.get('value', [])) > 0 and 
                            func_ref_data['value'][-1].get('value') == 'sprintf'):
                            
                            # We found a partial rule (head.key != None) that performs 
                            # a message construction (assign=sprintf). Ignore it.
                            return True
                            
        return False
    
    def translate_module(self, module: Module) -> ASPProgram:
        """Translate a complete Rego module to ASP program"""
        program = ASPProgram()
        
        for rule in module.rules:
            if self.should_ignore_rule(rule):
                continue
            elif len(rule.body) > 0:
                asp_rules, member_preds = self.rule_translator.translate_rule(rule)
                for asp_rule in asp_rules:
                    program.add_rule(asp_rule)
                for pred in member_preds:
                    program.add_member_definition(pred)
        
        return program