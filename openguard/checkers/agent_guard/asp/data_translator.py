"""
data_translator -- JSON  ->  ASP facts.

Walks a JSON tree (data.json or input.json) and emits flat ASP facts
under a single prefix.

Emission strategy
-----------------

At every dict we recurse TWO ways so the translator can ground both
access patterns the AgentGuard policy uses:

  * NAMESPACE recursion -- extend the predicate-name path with the key.
    Produces facts of shape  `data_<path>_<key>(<value>)`.
    Used for static accesses like `data.envelope.overall_level`.

  * TABLE recursion -- keep the predicate-name path, lift the key into
    the leading positional argument(s). Produces facts of shape
    `data_<path>_<field>(<key>, <value>)`.
    Used for indexed accesses like `data.catalogs.actions[X].category`.

For arrays we treat the integer index the same way: it becomes the
leading positional argument of every emitted fact for that element.

This roughly doubles the fact count per nesting level but guarantees
coverage. Clingo handles the extra facts in milliseconds for bundles
the size of AgentGuard's (~25k facts at most).

For object iteration (`some k, v in dict`), every dict also emits
`<pred>_field(<key_args>..., <key>, <value>)` facts so a 2-variable
`some` can unify against (key, value) pairs in a single literal.
"""
from __future__ import annotations

from typing import Any


_RESERVED = {"_id"}  # field names that survive sanitization verbatim


def _quote(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value))   # Clingo Number is integral
    s = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def _sanitize_key(key: str) -> str:
    out = []
    for ch in str(key):
        if ch.isalnum() or ch == "_":
            out.append(ch.lower())
        else:
            out.append("_")
    s = "".join(out)
    if not s or not (s[0].isalpha() or s[0] == "_"):
        s = "_" + s
    return s


class DataTranslator:
    """JSON -> ASP fact translator. Stateless across translate() calls."""

    # Path-prefix aliases. Each entry maps a SOURCE path prefix (as it
    # appears in the JSON tree) to a DESTINATION path prefix (as it
    # appears in the Rego policy). When a JSON walk descends into a
    # subtree whose path starts with the source, the translator emits
    # the SAME `_field` / `_at` / value facts a SECOND time under the
    # destination prefix so rule-side references can ground them.
    #
    # This is the surgical fix for cases where the JSON schema and the
    # Rego policy disagree on path naming -- e.g. the Rego literally
    # writes `data.risk_scale.weights[K]` but the JSON nests the table
    # under `action_domain.risk_scale.numeric_weights`.
    _ALIASES: dict[tuple[str, ...], tuple[str, ...]] = {
        ("action_domain", "risk_scale", "numeric_weights"):
            ("risk_scale", "weights"),
    }

    def __init__(self, prefix: str = "data") -> None:
        self.prefix = _sanitize_key(prefix)
        self._facts: list[str] = []
        self._seen: set[str] = set()    # dedup -- same fact may be reached
                                        # via multiple recursion paths

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def translate(self, payload: Any) -> str:
        self._facts = []
        self._seen = set()
        if isinstance(payload, dict):
            self._walk_dict(payload, path=[], key_args=())
        elif isinstance(payload, list):
            self._walk_list(payload, path=["_root_list"], key_args=())
        else:
            self._emit_fact([], [_quote(payload)])
        return "\n".join(self._facts)

    # ------------------------------------------------------------------
    # Walkers
    # ------------------------------------------------------------------

    def _walk_dict(
        self,
        obj: dict[str, Any],
        path: list[str],
        key_args: tuple[Any, ...],
    ) -> None:
        # `_at(<key_args>..., <key>)` marker so `some k in <pred>`
        # iterations have a binding source. Each key emitted as an ASP
        # string (quoted) so Clingo treats it as a constant.
        for key in obj.keys():
            args = list(key_args) + [_quote(key)]
            self._emit_fact(path + ["at"], args)
        # Bare-arity `_at(<key>)` marker for the root-level dict iteration
        # (e.g. `some atomic in data.atomic_intents` where there are no
        # outer key_args). For dict-of-dicts in a TABLE walk the outer
        # dict's at-marker is emitted by the PARENT.

        # `_field(<key_args>..., <key>, <value>)` for object key-value
        # iteration. Emitted for primitive-valued entries only -- nested
        # dicts get unfolded so iteration over them still finds them.
        # Also emit a bare 2-arity table-form `<pred>(<key>, <value>)` at
        # `path` itself so a Rego expression `data.X.Y[K]` grounds against
        # `<pred>(K, V)` directly (the form _translate_data_or_input_ref
        # generates for indexed accesses).
        for key, val in obj.items():
            if not isinstance(val, (dict, list)):
                args = list(key_args) + [_quote(key), _quote(val)]
                self._emit_fact(path + ["field"], args)
                self._emit_fact(path, args)

        # Per-entry walk.
        for raw_key, val in obj.items():
            key = (
                raw_key if raw_key in _RESERVED else _sanitize_key(raw_key)
            )
            child_path = path + [key]

            if val is None:
                args = list(key_args)
                self._emit_fact(child_path + ["null"], args)
            elif isinstance(val, list):
                self._walk_list(val, child_path, key_args)
            elif isinstance(val, dict):
                # NAMESPACE: extend path, keep key_args.
                self._walk_dict(val, child_path, key_args)
                # TABLE: keep path, lift raw_key into key_args as a
                # PRE-QUOTED ASP term so Clingo treats it as a string
                # constant, not a (variable) identifier.
                if val:
                    self._walk_dict(val, path, key_args + (_quote(raw_key),))
            else:
                args = list(key_args) + [_quote(val)]
                self._emit_fact(child_path, args)

    def _walk_list(
        self,
        arr: list[Any],
        path: list[str],
        key_args: tuple[Any, ...],
    ) -> None:
        size_args = list(key_args) + [str(len(arr))]
        self._emit_fact(path + ["size"], size_args)

        for idx, item in enumerate(arr):
            idx_term = str(idx)   # Clingo Number literal, used as-is
            # Index marker.
            self._emit_fact(path + ["at"], list(key_args) + [idx_term])

            if isinstance(item, dict):
                # Walk the record carrying idx as a leading arg.
                self._walk_dict(item, path, key_args + (idx_term,))
            elif isinstance(item, list):
                # Nested list (rare). Walk with synthetic key.
                self._walk_list(item, path + [f"i{idx}"], key_args)
            else:
                # Primitive element.
                idx_args = list(key_args) + [idx_term, _quote(item)]
                self._emit_fact(path + ["at"], idx_args)
                mem_args = list(key_args) + [_quote(item)]
                self._emit_fact(path, mem_args)

    # ------------------------------------------------------------------
    # Emission
    # ------------------------------------------------------------------

    def _aliased_paths(self, path: list[str]) -> list[list[str]]:
        """Return any alias-rewritten variants of `path`.

        For each (src_prefix -> dst_prefix) alias whose source matches
        the leading segments of `path`, yield a copy of `path` with the
        matching prefix substituted. Multiple aliases may match; each
        yields its own variant. The original `path` is NOT included.
        """
        out: list[list[str]] = []
        for src, dst in self._ALIASES.items():
            n = len(src)
            if len(path) >= n and tuple(path[:n]) == src:
                out.append(list(dst) + path[n:])
        return out

    def _emit_fact(self, path: list[str], args: list) -> None:
        pred = self._predicate(path)
        if args:
            # Coerce every arg to a string ASP term. int -> str, anything
            # else (already-formatted string) -> as-is.
            str_args = [a if isinstance(a, str) else str(a) for a in args]
            arg_str = ", ".join(str_args)
            fact = f"{pred}({arg_str})"
        else:
            arg_str = ""
            fact = pred
        if fact not in self._seen:
            self._seen.add(fact)
            self._facts.append(fact + ".")

        # Emit alias duplicates. Each aliased path yields the SAME args
        # but a rewritten predicate name. Dedup is handled by self._seen.
        for aliased in self._aliased_paths(path):
            apred = self._predicate(aliased)
            afact = f"{apred}({arg_str})" if args else apred
            if afact in self._seen:
                continue
            self._seen.add(afact)
            self._facts.append(afact + ".")

    def _predicate(self, path: list[str]) -> str:
        cleaned = [_sanitize_key(p) for p in path]
        return "_".join([self.prefix] + cleaned)


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------

def translate_data(payload: dict[str, Any]) -> str:
    return DataTranslator(prefix="data").translate(payload)


def translate_input(payload: dict[str, Any]) -> str:
    return DataTranslator(prefix="input").translate(payload)
