from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class DataTranslator:
    prefix: str = "data"
    facts: List[str] = field(default_factory=list)
    aggregators: List[str] = field(default_factory=list)

    def __init__(self, prefix: str = "data"):
        self.prefix = prefix
        self.facts = []
        self.aggregators = []

    def translate(self, data: Any) -> str:
        """Translate JSON data to ASP facts"""
        self.facts = []
        self.aggregators = []
        self._process_value(data, parent_key=None)
        return "\n".join(self.facts + self.aggregators)

    # ----------------------------------------------------------------------
    # Dispatcher
    # ----------------------------------------------------------------------
    def _process_value(self, value: Any, parent_key: Optional[str]) -> bool:
        """
        Returns True if this value produces facts that can be directly queried
        (i.e., primitive values that create scalar facts)
        """
        if isinstance(value, dict):
            return self._process_dict(value, parent_key)
        elif isinstance(value, list):
            return self._process_list(value, parent_key)
        else:
            self._process_primitive(value, parent_key)
            return True  # Primitives can be directly queried

    # ----------------------------------------------------------------------
    # Dictionaries
    # ----------------------------------------------------------------------
    def _process_dict(self, obj: Dict[str, Any], parent_key: Optional[str]) -> bool:
        if not obj:
            return False
        
        child_keys = []
        for key, val in obj.items():
            new_key = f"{parent_key}_{key}" if parent_key else key
            self._process_value(val, new_key)
            child_keys.append(new_key)

        # Create aggregators for the parent object
        if parent_key and child_keys:
            # Existence check: parent exists if any child exists
            for ck in child_keys:
                self.aggregators.append(
                    f"{self.prefix}_{parent_key} :- {self.prefix}_{ck}(X)."
                )
            
            # Value aggregation: parent(X) if any child has value X
            for ck in child_keys:
                self.aggregators.append(
                    f"{self.prefix}_{parent_key}(X) :- {self.prefix}_{ck}(X)."
                )

        return False  # Dicts themselves don't produce directly queryable facts

    # ----------------------------------------------------------------------
    # Lists
    # ----------------------------------------------------------------------
    def _process_list(self, arr: List[Any], parent_key: Optional[str]) -> bool:
        if not parent_key:
            raise ValueError("Top-level arrays are not supported")

        if not arr:
            return False

        # Check if this is a primitive array (all elements are primitives)
        is_primitive_array = all(
            not isinstance(item, (dict, list)) for item in arr
        )

        if is_primitive_array:
            # Handle array of primitives (like ["hammer", "screwdriver", "wrench"])
            for idx, item in enumerate(arr):
                value_str = self._format_primitive(item)
                # Indexed fact: parent_key(index, value)
                self.facts.append(f"{self.prefix}_{parent_key}({idx}, {value_str}).")

            # Single aggregator rule for membership (without index)
            self.aggregators.append(
                f"{self.prefix}_{parent_key}(X) :- "
                f"{self.prefix}_{parent_key}(_, X)."
            )

            return True  # Primitive arrays produce directly queryable facts

        else:
            # Handle array of complex objects (like servers array)
            for idx, item in enumerate(arr):
                if isinstance(item, dict):
                    # Extract 'id' field if it exists for array indexing
                    if 'id' in item:
                        id_value = self._format_primitive(item['id'])
                        # Add indexed fact: parent_key_id(index, id_value)
                        self.facts.append(f"{self.prefix}_{parent_key}_id({idx}, {id_value}).")
                    
                    # Process each field of the object
                    for field_name, field_value in item.items():
                        # Skip 'id' field since it's already processed above
                        if field_name == 'id':
                            continue
                            
                        field_key = f"{parent_key}_{field_name}"
                        if isinstance(field_value, list):
                            # Handle nested arrays (like protocols, ports)
                            self._process_nested_array(field_value, field_key, idx)
                        else:
                            # Handle scalar fields
                            value_str = self._format_primitive(field_value)
                            self.facts.append(f"{self.prefix}_{field_key}({idx}, {value_str}).")
                else:
                    # Non-dict complex item
                    child_key = f"{parent_key}_{idx}"
                    self._process_value(item, child_key)

            # Add existence aggregator
            if arr and isinstance(arr[0], dict) and 'id' in arr[0]:
                self.aggregators.append(
                    f"{self.prefix}_{parent_key}(X) :- {self.prefix}_{parent_key}_id(_, X)."
                )

            return False  # Complex arrays don't produce directly queryable facts

    def _process_nested_array(self, arr: List[Any], field_key: str, parent_idx: int):
        """Handle arrays within objects (like servers[0].protocols)"""
        for sub_idx, item in enumerate(arr):
            value_str = self._format_primitive(item)
            # Use both parent index and sub-index: field_key(parent_idx, sub_idx, value)
            self.facts.append(f"{self.prefix}_{field_key}({parent_idx}, {sub_idx}, {value_str}).")
        
        # Add aggregator for membership without sub-index
        for sub_idx in range(len(arr)):
            self.aggregators.append(
                f"{self.prefix}_{field_key}({parent_idx}, X) :- "
                f"{self.prefix}_{field_key}({parent_idx}, {sub_idx}, X)."
            )

    # ----------------------------------------------------------------------
    # Primitive values
    # ----------------------------------------------------------------------
    def _process_primitive(self, value: Any, parent_key: Optional[str]):
        if parent_key is None:
            return

        value_str = self._format_primitive(value)
        fact = f"{self.prefix}_{parent_key}({value_str})."
        self.facts.append(fact)

    def _format_primitive(self, value: Any) -> str:
        if value is None or value == "null":
            return "null"
        elif isinstance(value, bool):
            return "true" if value else "false"
        elif isinstance(value, str):
            escaped = value.replace('"', '\\"')
            return f'"{escaped}"'
        elif isinstance(value, (int, float)):
            return str(value)
        else:
            escaped = str(value).replace('"', '\\"')
            return f'"{escaped}"'


# Convenience wrappers
def translate_data_file(data: Dict[str, Any], prefix: str = "data") -> str:
    translator = DataTranslator(prefix=prefix)
    return translator.translate(data)

def translate_input_file(data: Dict[str, Any]) -> str:
    return translate_data_file(data, prefix="input")