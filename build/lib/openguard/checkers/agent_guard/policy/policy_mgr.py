import re
from typing import Optional, List, Dict


class PolicyManager:
    """Manage a Rego policy: read, inspect, edit, save.

    Construct with an explicit rules-text string (e.g., the `rules_rego`
    field of an `intent_risk.PolicyBundle`) or with no arguments to fall
    back to the built-in STATIC_POLICY.

    Rego allows multiple rule heads with the same name (logical OR).
    `get_rule_by_name` and `set_rule_by_name` operate on the FIRST head
    found; `list_all_rules` returns names in document order including
    duplicates so the multiplicity is visible.
    """

    # Header pattern covers:
    #   name if { ... }
    #   name := <expr> if { ... }
    #   name(args)     if { ... }
    #   name(args) := <expr> if { ... }
    _HEAD_PATTERN = re.compile(
        r"(\w+)"                       # rule name
        r"(?:\([^)]*\))?"              # optional (args)
        r"(?:\s*:=\s*[^{]+?)?"         # optional := <expr>
        r"\s+if\s*\{"                  # if {
    )

    def __init__(self, rules_content: Optional[str] = None):
        self.content = rules_content 
        self.policy_rules: List[Dict] = []
        self.policy_file_path: Optional[str] = None
        self._extract_rules()

    # ------------------------------------------------------------------
    # Content management
    # ------------------------------------------------------------------


    def set_content(self, rules_content: str) -> None:
        """Replace the current policy content (e.g., from a fresh bundle)."""
        self.content = rules_content
        self._extract_rules()

    def get_content(self) -> str:
        if not self.content:
            raise ValueError("Policy content is not initialized.")
        return self.content

    def save_to_file(self, output_path: str) -> str:
        if self.content:
          with open(output_path, "w", encoding="utf-8") as f:
              f.write(self.content)
        self.policy_file_path = output_path
        return self.policy_file_path
    

    def get_policy_path(self) -> Optional[str]:
        return self.policy_file_path

    # ------------------------------------------------------------------
    # Rule extraction (balanced-brace, supports any nesting depth)
    # ------------------------------------------------------------------

    def _extract_rules(self) -> None:
        self.policy_rules = []
        if self.content:
          i, n = 0, len(self.content)
          while i < n:
              m = self._HEAD_PATTERN.search(self.content, i)
              if m is None:
                  break
              rule_start = m.start()
              body_open = m.end()  # index of first char INSIDE the body
              rule_name = m.group(1)

              # Walk forward, counting braces, to find the matching '}'.
              depth, j = 1, body_open
              while j < n and depth > 0:
                  ch = self.content[j]
                  if ch == "{":
                      depth += 1
                  elif ch == "}":
                      depth -= 1
                  j += 1
              if depth != 0:
                  # Unbalanced braces; bail rather than loop forever.
                  break

              body_end = j - 1
              self.policy_rules.append({
                  "name": rule_name,
                  "body": self.content[body_open:body_end].strip(),
                  "full_text": self.content[rule_start:j],
                  "start": rule_start,
                  "end": j,
              })
              i = j

    # ------------------------------------------------------------------
    # Rule lookup / mutation
    # ------------------------------------------------------------------

    def get_rule_by_name(self, rule_name: str) -> Optional[str]:
        for rule in self.policy_rules:
            if rule["name"] == rule_name:
                return rule["body"]
        return None

    def set_rule_by_name(self, rule_name: str, rule_content: str) -> None:
        """Update the FIRST rule head matching `rule_name`.

        `rule_content` can be:
          - a full rule (`name [...] if { body }`) — used as-is, but the
            outer name must match `rule_name`,
          - or just the body — wrapped automatically as `rule_name if { body }`.
        """
        if not self.policy_rules:
            self._extract_rules()

        stripped = rule_content.strip()
        head_match = self._HEAD_PATTERN.match(stripped)
        if head_match:
            # Full rule provided. Extract its body for the cache.
            body_open = head_match.end()
            depth, j = 1, body_open
            while j < len(stripped) and depth > 0:
                if stripped[j] == "{":
                    depth += 1
                elif stripped[j] == "}":
                    depth -= 1
                j += 1
            if depth != 0:
                raise ValueError("Malformed rule_content: unbalanced braces.")
            extracted_body = stripped[body_open:j - 1].strip()
            new_full_text = stripped
        else:
            extracted_body = stripped
            new_full_text = f"{rule_name} if {{\n\t{extracted_body}\n}}"

        for rule in self.policy_rules:
            if rule["name"] == rule_name:
              if self.content:
                self.content = self.content.replace(
                    rule["full_text"], new_full_text, 1
                )
                # Re-extract so cached offsets reflect the new content.
                self._extract_rules()
                return
        raise ValueError(f"Rule '{rule_name}' not found in policy")

    def list_all_rules(self) -> List[str]:
        return [rule["name"] for rule in self.policy_rules]