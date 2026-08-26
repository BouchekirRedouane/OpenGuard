"""
Core AST type definitions for OPA Rego to ASP translation.
Aligned with OPA v1 AST structure.
Enhanced to handle 'some x in collection' declarations.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum


class TermType(Enum):
    """OPA AST term types"""
    VAR = "var"
    STRING = "string"
    NUMBER = "number"
    BOOLEAN = "boolean"
    NULL = "null"
    REF = "ref"
    ARRAY = "array"
    OBJECT = "object"
    SET = "set"
    CALL = "call"
    COMPREHENSION = "arraycomprehension"


class OperatorType(Enum):
    """Common operators in OPA"""
    EQUAL = "equal"
    NEQ = "neq"
    LT = "lt"
    LTE = "lte"
    GT = "gt"
    GTE = "gte"
    PLUS = "plus"
    MINUS = "minus"
    MULTIPLY = "mul"
    DIVIDE = "div"
    MODULO = "rem"
    ASSIGN = "assign"
    MEMBER = "internal.member_2"  # 'in' operator
    MEMBER_3 = "internal.member_3"
    TIMES = "times"
    DIV = "div"
    MOD = "mod"
    SOME_IN = "some_in"  # 'some x in collection'

    @classmethod
    def arithmetic_ops(cls):
        """Return the set of arithmetic operator names."""
        return {
            cls.PLUS.value,
            cls.MINUS.value,
            cls.TIMES.value,
            cls.DIV.value,
            cls.MOD.value,
        }


@dataclass
class Location:
    """Source location information"""
    file: str = ""
    row: int = 0
    col: int = 0
    
    @classmethod
    def from_dict(cls, data: Optional[Dict]) -> 'Location':
        if not data:
            return cls()
        return cls(
            file=data.get("file", ""),
            row=data.get("row", 0),
            col=data.get("col", 0)
        )


@dataclass
class Term:
    """Base term in OPA AST"""
    type: str
    value: Any
    location: Optional[Location] = None
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Term':
        if not isinstance(data, dict):
            return cls(type="unknown", value=data)
        
        return cls(
            type=data.get("type", "unknown"),
            value=data.get("value"),
            location=Location.from_dict(data.get("location"))
        )
    
    def is_var(self) -> bool:
        return self.type == TermType.VAR.value
    
    def is_ref(self) -> bool:
        return self.type == TermType.REF.value
    
    def is_call(self) -> bool:
        return self.type == TermType.CALL.value
    
    def is_scalar(self) -> bool:
        return self.type in [
            TermType.STRING.value,
            TermType.NUMBER.value,
            TermType.BOOLEAN.value,
            TermType.NULL.value
        ]


@dataclass
class Ref:
    """Reference path (e.g., input.user.name, data.users[0])"""
    segments: List[Term] = field(default_factory=list)
    
    @classmethod
    def from_term(cls, term: Term) -> 'Ref':
        if not term.is_ref():
            return cls(segments=[term])
        
        segments = []
        if isinstance(term.value, list):
            for seg in term.value:
                if isinstance(seg, dict):
                    segments.append(Term.from_dict(seg))
                else:
                    segments.append(Term(type="unknown", value=seg))
        
        return cls(segments=segments)
    
    def is_input_ref(self) -> bool:
        """Check if ref starts with 'input'"""
        return (len(self.segments) > 0 and 
                self.segments[0].is_var() and 
                self.segments[0].value == "input")
    
    def is_data_ref(self) -> bool:
        """Check if ref starts with 'data'"""
        return (len(self.segments) > 0 and 
                self.segments[0].is_var() and 
                self.segments[0].value == "data")
    
    def get_root(self) -> Optional[str]:
        """Get root variable (input, data, etc.)"""
        if len(self.segments) > 0 and self.segments[0].is_var():
            return self.segments[0].value
        return None
    
    def get_path_segments(self) -> List[str]:
        """Get path segments as strings (excluding root var)"""
        path = []
        for seg in self.segments[1:]:
            if seg.type == TermType.STRING.value:
                path.append(seg.value)
            elif seg.type == TermType.NUMBER.value:
                path.append(f"[{seg.value}]")
            elif seg.is_var():
                path.append(f"[{seg.value}]")
        return path
    
    def to_string(self) -> str:
        """Convert reference to string representation"""
        parts = []
        for i, seg in enumerate(self.segments):
            if seg.is_var():
                if i == 0:
                    parts.append(seg.value)
                else:
                    parts.append(f"[{seg.value}]")
            elif seg.type == TermType.STRING.value:
                if i == 0:
                    parts.append(seg.value)
                else:
                    parts.append(f".{seg.value}")
            elif seg.type == TermType.NUMBER.value:
                parts.append(f"[{seg.value}]")
        return "".join(parts)


@dataclass
class Expression:
    """Single expression in rule body"""
    terms: List[Term] = field(default_factory=list)
    negated: bool = False
    index: int = 0
    location: Optional[Location] = None
    
    # Parsed components
    operator: Optional[str] = None
    operands: List[Any] = field(default_factory=list)
    
    # Special handling for 'some' statements
    is_some_declaration: bool = False
    iterator_var: Optional[str] = None
    iterator_collection: Optional[Term] = None
    # For `some k, v in coll` (internal.member_3), both the key var and
    # the value var are captured. `iterator_var` holds the value var
    # (the legacy single-variable form) and `iterator_key_var` holds the
    # key var. `iterator_val_var` is an alias for `iterator_var` for
    # readability at call sites.
    iterator_key_var: Optional[str] = None
    iterator_val_var: Optional[str] = None

    # Special handling for `every` quantifiers.
    # OPA's parsed JSON shape for `every k, v in coll { body }` puts the
    # quantifier on `terms` as a dict with keys: `body`, `domain`,
    # `key`, `value`. When detected we populate these fields so the
    # translator can lower the quantifier to negation-as-failure.
    is_every: bool = False
    every_key_var: Optional[str] = None
    every_val_var: Optional[str] = None
    every_collection: Optional[Term] = None
    every_body: List['Expression'] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict, index: int = 0) -> 'Expression':
        expr = cls(
            negated=data.get("negated", False),
            index=index,
            location=Location.from_dict(data.get("location"))
        )

        # Parse terms
        terms_data = data.get("terms", [])

        # Handle 'symbols' wrapper for 'some' declarations
        if isinstance(terms_data, dict) and "symbols" in terms_data:
            expr._parse_some_declaration(terms_data["symbols"])
        elif (
            isinstance(terms_data, dict)
            and "domain" in terms_data
            and "body" in terms_data
        ):
            # `every` quantifier shape: { domain, key, value, body }.
            expr._parse_every_declaration(terms_data)
        else:
            if isinstance(terms_data, dict):
                terms_data = [terms_data]

            expr.terms = [Term.from_dict(t) if isinstance(t, dict) else Term(type="unknown", value=t)
                          for t in terms_data]

            expr._parse_operator()


        return expr
    
    def _parse_some_declaration(self, symbols: List[Dict]):
        """Parse 'some x in collection' declarations.

        Two shapes:
          * internal.member_2(val_var, collection) -- `some v in coll`
          * internal.member_3(key_var, val_var, collection)
                  -- `some k, v in coll`
        For member_3 BOTH the key var and the value var are captured so
        the translator can emit a 3-arg `<coll>_field(idx, K, V)` literal
        instead of mistakenly collapsing both to a single iterator.
        """
        if not symbols:
            return

        symbol = symbols[0]
        if symbol.get("type") == "call":
            call_value = symbol.get("value", [])
            if len(call_value) >= 3:
                operator_term = Term.from_dict(call_value[0])

                # Check if this is internal.member_2 or internal.member_3
                if operator_term.is_ref():
                    ref = Ref.from_term(operator_term)
                    if (len(ref.segments) >= 2 and
                        ref.segments[0].value == "internal" and
                        ref.segments[1].value in ["member_2", "member_3"]):

                        # This is a 'some' declaration
                        self.is_some_declaration = True
                        self.operator = OperatorType.SOME_IN.value

                        is_member_3 = (
                            ref.segments[1].value == "member_3"
                            and len(call_value) >= 4
                        )

                        if is_member_3:
                            # member_3: (key_var, val_var, collection)
                            key_term = Term.from_dict(call_value[1])
                            val_term = Term.from_dict(call_value[2])
                            coll_idx = 3
                            if key_term.is_var():
                                self.iterator_key_var = key_term.value
                            if val_term.is_var():
                                # iterator_var holds the VALUE var so
                                # legacy single-var consumers still see
                                # the value (the more meaningful binding).
                                self.iterator_var = val_term.value
                                self.iterator_val_var = val_term.value
                        else:
                            # member_2: (val_var, collection)
                            var_term = Term.from_dict(call_value[1])
                            if var_term.is_var():
                                self.iterator_var = var_term.value
                                self.iterator_val_var = var_term.value
                            coll_idx = 2

                        # Extract collection
                        self.iterator_collection = Term.from_dict(
                            call_value[coll_idx]
                        )

                        # Store all terms for reference
                        self.terms = [Term.from_dict(t) for t in call_value]
                        self.operands = self.terms[1:]  # var(s) and collection
                        return

        # Fallback: treat as regular terms
        self.terms = [Term.from_dict(s) for s in symbols]
        self._parse_operator()

    def _parse_every_declaration(self, terms_data: Dict):
        """Parse `every k, v in coll { body }` quantifier declarations.

        OPA's parsed JSON encodes `every` as a dict on the expression's
        `terms` field with keys:
          * `domain`  -- the collection being iterated (Term/Ref)
          * `key`     -- the (optional) key var (Term, may be null)
          * `value`   -- the value var (Term)
          * `body`    -- a list of body expressions

        The translator lowers this to negation-as-failure: it synthesizes
        an auxiliary "some clause unsatisfied" predicate and puts a
        `not <aux>` literal into the parent rule.
        """
        self.is_every = True

        domain = terms_data.get("domain")
        if isinstance(domain, dict):
            self.every_collection = Term.from_dict(domain)

        key = terms_data.get("key")
        if isinstance(key, dict):
            key_term = Term.from_dict(key)
            if key_term.is_var():
                self.every_key_var = str(key_term.value)

        value = terms_data.get("value")
        if isinstance(value, dict):
            val_term = Term.from_dict(value)
            if val_term.is_var():
                self.every_val_var = str(val_term.value)

        body = terms_data.get("body", [])
        if isinstance(body, list):
            self.every_body = [
                Expression.from_dict(e, i) for i, e in enumerate(body)
            ]

    def is_every_quantifier(self) -> bool:
        """Return True if this expression is an `every` quantifier."""
        return self.is_every

    def get_every_collection_ref(self) -> Optional[Ref]:
        """Get the collection reference for `every` declarations."""
        if self.is_every and self.every_collection is not None:
            if self.every_collection.is_ref():
                return Ref.from_term(self.every_collection)
        return None

    def _parse_operator(self):
        """Extract operator and operands from terms"""
        if not self.terms:
            return
        
        first_term = self.terms[0]
        
        # Check if first term is a ref (operator)
        if first_term.is_ref():
            ref = Ref.from_term(first_term)
            if ref.segments:
                # Get operator name
                if len(ref.segments) >= 2:
                    # Handle internal.member_2 pattern
                    if (ref.segments[0].value == "internal" and 
                        ref.segments[1].type == TermType.STRING.value):
                        self.operator = f"{ref.segments[0].value}.{ref.segments[1].value}"
                    else:
                        self.operator = ref.segments[0].value
                else:
                    self.operator = ref.segments[0].value
            
            # Remaining terms are operands
            self.operands = self.terms[1:]
        else:
            # No operator, term itself is the operand
            self.operands = self.terms
    
    def is_trivial(self) -> bool:
        """Check if expression is trivially true"""
        if len(self.terms) == 1:
            term = self.terms[0]
            if term.type == TermType.BOOLEAN.value and term.value is True:
                return True
        return False
    
    def is_assignment(self) -> bool:
        """Check if this is an assignment expression"""
        return self.operator in ["assign", ":="]
    
    def is_equality(self) -> bool:
        """Check if this is an equality check"""
        return self.operator in ["equal", "==", "eq"]
    
    def is_membership(self) -> bool:
        """Check if this is a membership check (in operator)"""
        return self.operator in [OperatorType.MEMBER.value, "in"]
    
    def is_some_in(self) -> bool:
        """Check if this is a 'some x in collection' expression"""
        return self.is_some_declaration
    
    def get_iterator_info(self) -> Optional[Tuple[str, Term]]:
        """Get (variable, collection) for 'some' declarations.

        For `some k, v in coll` the VALUE var is returned (the more
        meaningful binding for downstream consumers). Use
        `get_iterator_kv_info` to retrieve both key and value.
        """
        if self.is_some_declaration and self.iterator_var and self.iterator_collection:
            return (self.iterator_var, self.iterator_collection)
        return None

    def get_iterator_kv_info(self) -> Optional[Tuple[str, str, Term]]:
        """Get (key_var, val_var, collection) for `some k, v in coll`.

        Returns None unless BOTH a key var and a value var were captured
        (i.e. the AST used internal.member_3). Callers can use this to
        decide whether to emit a 2-binding `<coll>_field` literal vs the
        single-binding `<coll>_at` literal.
        """
        if (
            self.is_some_declaration
            and self.iterator_key_var
            and self.iterator_val_var
            and self.iterator_collection
        ):
            return (
                self.iterator_key_var,
                self.iterator_val_var,
                self.iterator_collection,
            )
        return None
    
    def get_collection_ref(self) -> Optional[Ref]:
        """Get the collection reference for 'some' declarations"""
        if self.is_some_declaration and self.iterator_collection:
            if self.iterator_collection.is_ref():
                return Ref.from_term(self.iterator_collection)
        return None


@dataclass
class RuleHead:
    """Rule head containing name, key, value, and args"""
    name: str
    key: Optional[Term] = None
    value: Optional[Term] = None
    assign: bool = False
    ref: Optional[Ref] = None
    args: List[Term] = field(default_factory=list)
    location: Optional[Location] = None
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'RuleHead':
        head = cls(
            name=data.get("name", "rule"),
            assign=data.get("assign", False),
            location=Location.from_dict(data.get("location"))
        )
        
        # Parse key
        if "key" in data and data["key"]:
            head.key = Term.from_dict(data["key"])
        
        # Parse value
        if "value" in data and data["value"]:
            head.value = Term.from_dict(data["value"])
        
        # Parse ref (for rule names like package.rule)
        if "ref" in data and data["ref"]:
            ref_data = data["ref"]
            if isinstance(ref_data, list):
                segments = [Term.from_dict(seg) if isinstance(seg, dict) else Term(type="unknown", value=seg)
                           for seg in ref_data]
                head.ref = Ref(segments=segments)
            elif isinstance(ref_data, dict):
                ref_term = Term.from_dict(ref_data)
                if ref_term.is_ref():
                    head.ref = Ref.from_term(ref_term)
        
        # Parse args (for functions)
        if "args" in data and data["args"]:
            head.args = [Term.from_dict(arg) if isinstance(arg, dict) else Term(type="unknown", value=arg) 
                        for arg in data["args"]]
        
        return head
    
    def is_complete_rule(self) -> bool:
        """Check if this is a complete rule (has value assignment)"""
        return self.value is not None or self.assign


@dataclass
class Rule:
    """Complete rule with head and body"""
    head: RuleHead
    body: List[Expression] = field(default_factory=list)
    else_body: Optional[List[Expression]] = None
    location: Optional[Location] = None
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Rule':
        rule = cls(
            head=RuleHead.from_dict(data.get("head", {})),
            location=Location.from_dict(data.get("location"))
        )
        
        # Parse body expressions
        body_data = data.get("body", [])
        rule.body = [Expression.from_dict(expr, i) for i, expr in enumerate(body_data)]
        
        # Filter out trivial expressions
        rule.body = [expr for expr in rule.body if not expr.is_trivial()]
        
        # Parse else clause if present
        if "else" in data and data["else"]:
            else_data = data["else"]
            if "body" in else_data:
                rule.else_body = [Expression.from_dict(expr, i) 
                                 for i, expr in enumerate(else_data["body"])]
        
        return rule
    
    def get_rule_name(self) -> str:
        """Get the rule name"""
        if self.head.ref:
            # Use last segment of ref as name
            segments = self.head.ref.segments
            if segments:
                last_seg = segments[-1]
                return last_seg.value if last_seg.type in [TermType.STRING.value, TermType.VAR.value] else self.head.name
        return self.head.name
    
    def has_body(self) -> bool:
        """Check if rule has non-trivial body"""
        return len(self.body) > 0
    
    def get_some_declarations(self) -> List[Tuple[str, Term]]:
        """Get all 'some' declarations in this rule"""
        declarations = []
        for expr in self.body:
            if expr.is_some_in():
                info = expr.get_iterator_info()
                if info:
                    declarations.append(info)
        return declarations


@dataclass
class Import:
    """Import statement"""
    path: Ref
    alias: Optional[str] = None
    location: Optional[Location] = None
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Import':
        path_term = Term.from_dict(data.get("path", {}))
        path_ref = Ref.from_term(path_term) if path_term.is_ref() else Ref(segments=[path_term])
        
        return cls(
            path=path_ref,
            alias=data.get("alias"),
            location=Location.from_dict(data.get("location"))
        )


@dataclass
class Package:
    """Package declaration"""
    path: Ref
    location: Optional[Location] = None
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Package':
        path_data = data.get("path", [])
        
        # Handle both list and dict formats
        if isinstance(path_data, list):
            segments = [Term.from_dict(seg) if isinstance(seg, dict) else Term(type="string", value=seg) 
                       for seg in path_data]
        else:
            segments = [Term.from_dict(path_data)]
        
        return cls(
            path=Ref(segments=segments),
            location=Location.from_dict(data.get("location"))
        )
    
    def get_package_name(self) -> str:
        """Get package name as dotted path"""
        parts = []
        for seg in self.path.segments:
            if seg.type == TermType.VAR.value:
                parts.append(seg.value)
            elif seg.type == TermType.STRING.value:
                parts.append(seg.value)
        return ".".join(parts)


@dataclass
class Module:
    """Complete Rego module"""
    package: Package
    imports: List[Import] = field(default_factory=list)
    rules: List[Rule] = field(default_factory=list)
    comments: List[Dict] = field(default_factory=list)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Module':
        module = cls(
            package=Package.from_dict(data.get("package", {}))
        )
        
        # Parse imports
        if "imports" in data:
            module.imports = [Import.from_dict(imp) for imp in data["imports"]]
        
        # Parse rules
        if "rules" in data:
            module.rules = [Rule.from_dict(rule) for rule in data["rules"]]
        
        # Store comments
        if "comments" in data:
            module.comments = data["comments"]
        
        return module
    
    def get_all_variables(self) -> Set[str]:
        """Extract all variables used across all rules"""
        variables = set()
        for rule in self.rules:
            for expr in rule.body:
                for term in expr.terms:
                    if term.is_var():
                        variables.add(term.value)
        return variables
    
    def get_all_some_variables(self) -> Set[str]:
        """Extract all variables declared in 'some' statements"""
        some_vars = set()
        for rule in self.rules:
            for var, _ in rule.get_some_declarations():
                some_vars.add(var)
        return some_vars