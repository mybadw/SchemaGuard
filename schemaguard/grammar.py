"""JSON Schema, GBNF grammar, and prompt generators for SchemaGuard.

Supports all experimental arms across three backward-compatible evolution regimes:
  - flat_single:   core required strings + 1 optional string
  - flat_multi:    core required strings + 2 optional strings (4 subset combinations)
  - nested_object: core required strings + 1 optional nested object {payment: {total: string}}

Supports all key-encoding and ordering arms:
  - legacy:         v1 schema (core fields only)
  - omit_last:      fixed-order GBNF, optional key(s) placed last
  - omit_first:     fixed-order GBNF, optional key(s) placed first
  - omit_free:      order-free GBNF allowing any permutation of present keys
  - nullable_last:  required-key nullable encoding (string | null), new key(s) last
  - nullable_first: required-key nullable encoding (string | null), new key(s) first
"""
from __future__ import annotations

from itertools import permutations, product
import json
from typing import Any

STRING_RULE = (
    'string ::= "\\"" ([^"\\\\\\x00-\\x1f] | "\\\\" (["\\\\/bfnrt] | '
    '"u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\\""'
)
NULLABLE_STRING_RULE = 'nullable-string ::= string | "null"'
# Bounded JSON whitespace matching llama.cpp's reference converter to prevent
# infinite whitespace generation loops under greedy constrained decoding.
WS_RULE = 'ws ::= ([ \\t] | "\\n" [ \\t]{0,4})?'


def _kv(key: str, val_rule: str = "string") -> str:
    return f'"\\"{key}\\"" ws ":" ws {val_rule}'


def _obj_seq(pairs: list[tuple[str, str]]) -> str:
    return ' ws "," ws '.join(_kv(k, r) for k, r in pairs)


def build_json_schema(record: dict[str, Any], arm: str) -> dict[str, Any]:
    """Build standard JSON Schema (Draft 2020-12) preserving declaration order."""
    core_names = [f["name"] for f in record["core"]]
    ext_names = [f["name"] for f in record["extensions"]]
    nested = record.get("nested_wrapper")

    def _prop_entry(name: str, nullable: bool = False) -> dict[str, Any]:
        if nested and name == nested["name"]:
            child = nested["child_field"]
            obj_schema: dict[str, Any] = {
                "type": "object",
                "properties": {child: {"type": "string"}},
                "required": [child],
                "additionalProperties": False,
            }
            if nullable:
                return {"anyOf": [obj_schema, {"type": "null"}]}
            return obj_schema
        return {"type": ["string", "null"]} if nullable else {"type": "string"}

    if arm == "legacy":
        props = {k: {"type": "string"} for k in core_names}
        return {
            "type": "object",
            "properties": props,
            "required": list(core_names),
            "additionalProperties": False,
        }

    added_keys = [nested["name"]] if nested else list(ext_names)
    is_nullable = arm.startswith("nullable_")
    is_first = arm.endswith("_first")

    ordered_keys = (added_keys + core_names) if is_first else (core_names + added_keys)
    props = {}
    for k in ordered_keys:
        if k in added_keys:
            props[k] = _prop_entry(k, nullable=is_nullable)
        else:
            props[k] = {"type": "string"}

    required = list(ordered_keys) if is_nullable else list(core_names)
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def build_gbnf(record: dict[str, Any], arm: str) -> str:
    """Build exact GBNF grammar matching the requested arm and regime."""
    core_names = [f["name"] for f in record["core"]]
    ext_names = [f["name"] for f in record["extensions"]]
    nested = record.get("nested_wrapper")

    extra_rules: list[str] = []
    if nested:
        child = nested["child_field"]
        extra_rules.append(f'payment-obj ::= "{{" ws {_kv(child, "string")} ws "}}"')
        extra_rules.append('nullable-payment ::= payment-obj | "null"')

    def _val_rule(key: str, nullable: bool) -> str:
        if nested and key == nested["name"]:
            return "nullable-payment" if nullable else "payment-obj"
        return "nullable-string" if nullable else "string"

    if arm == "legacy":
        body = _obj_seq([(k, "string") for k in core_names])
        rules = [f'root ::= ws "{{" ws ({body}) ws "}}" ws', STRING_RULE, WS_RULE]
        return "\n".join(rules) + "\n"

    added_keys = [nested["name"]] if nested else list(ext_names)

    if arm in ("nullable_last", "nullable_first"):
        ordered = (added_keys + core_names) if arm == "nullable_first" else (core_names + added_keys)
        pairs = [(k, _val_rule(k, k in added_keys)) for k in ordered]
        body = _obj_seq(pairs)
        rules = [f'root ::= ws "{{" ws ({body}) ws "}}" ws', STRING_RULE, NULLABLE_STRING_RULE]
        rules.extend(extra_rules)
        rules.append(WS_RULE)
        return "\n".join(rules) + "\n"

    # Optional-key omission arms: generate every permitted subset of added_keys
    # (all non-empty + empty subsets of added_keys combined with required core_names)
    subsets: list[list[str]] = []
    for bits in product([True, False], repeat=len(added_keys)):
        present_added = [k for k, keep in zip(added_keys, bits) if keep]
        subsets.append(present_added)

    branches: list[str] = []
    if arm == "omit_last":
        for present_added in subsets:
            seq = core_names + present_added
            branches.append(_obj_seq([(k, _val_rule(k, False)) for k in seq]))
    elif arm == "omit_first":
        for present_added in subsets:
            seq = present_added + core_names
            branches.append(_obj_seq([(k, _val_rule(k, False)) for k in seq]))
    elif arm == "omit_free":
        for present_added in subsets:
            keys = core_names + present_added
            for perm in permutations(keys):
                branches.append(_obj_seq([(k, _val_rule(k, False)) for k in perm]))
    else:
        raise ValueError(f"Unsupported arm: {arm}")

    body = " | ".join(branches)
    rules = [f'root ::= ws "{{" ws ({body}) ws "}}" ws', STRING_RULE]
    rules.extend(extra_rules)
    rules.append(WS_RULE)
    return "\n".join(rules) + "\n"


def build_prompt_messages(
    record: dict[str, Any],
    arm: str,
    prompt_order: str = "last",
) -> list[dict[str, str]]:
    """Build clean system + user chat messages for the given arm and prompt field order."""
    is_nullable = arm.startswith("nullable_")
    is_legacy = arm == "legacy"
    nested = record.get("nested_wrapper")

    if is_legacy:
        sys_msg = (
            "Extract the requested fields from the input into one JSON object. "
            "Use verbatim substrings of the input as string values. "
            "Return only the JSON object."
        )
    elif is_nullable:
        sys_msg = (
            "Extract fields from the input into one JSON object. "
            "Use verbatim substrings of the input as string values. "
            "Supply every required field that is stated. "
            "For any nullable field whose value is not stated in the input, output null instead of guessing. "
            "Return only the JSON object."
        )
    else:
        sys_msg = (
            "Extract fields from the input into one JSON object. "
            "Use verbatim substrings of the input as string values. "
            "Include a field only if its value is stated. "
            "Supply every required field that is stated. "
            "Omit an optional field when its value is unstated. "
            "Return only the JSON object."
        )

    core_lines = [f"{f['name']} (required): {f['description']}" for f in record["core"]]
    if is_legacy:
        field_lines = core_lines
    else:
        tag = "nullable" if is_nullable else "optional"
        if nested:
            ext_f = record["extensions"][0]
            ext_lines = [
                f"{nested['name']} ({tag} object with required string field '{nested['child_field']}'): "
                f"{ext_f['description']}"
            ]
        else:
            ext_lines = [f"{f['name']} ({tag}): {f['description']}" for f in record["extensions"]]
        field_lines = (ext_lines + core_lines) if prompt_order == "first" else (core_lines + ext_lines)

    user_msg = "Fields:\n" + "\n".join(field_lines) + "\n\nInput:\n" + record["text"]
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def build_conformance_fixtures(record: dict[str, Any], arm: str) -> list[tuple[str, bool, str]]:
    """Generate deterministic (json_text, expected_valid, label) fixtures for static verification."""
    core_names = [f["name"] for f in record["core"]]
    ext_names = [f["name"] for f in record["extensions"]]
    nested = record.get("nested_wrapper")
    added_keys = [nested["name"]] if nested else list(ext_names)

    def _sample_val(k: str) -> Any:
        if nested and k == nested["name"]:
            return {nested["child_field"]: "12.34"}
        return "fixture"

    fixtures: list[tuple[str, bool, str]] = []

    # 1. Core-only (all optional keys omitted)
    core_only = {k: "fixture" for k in core_names}
    is_nullable = arm.startswith("nullable_")
    fixtures.append((json.dumps(core_only), not is_nullable, "omitted_optional_core_only"))

    if arm != "legacy":
        # 2. Full object in last order
        full_last = {k: _sample_val(k) for k in core_names + added_keys}
        expect_last = arm in ("omit_last", "omit_free", "nullable_last")
        fixtures.append((json.dumps(full_last), expect_last, "full_optional_last"))

        # 3. Full object in first order
        full_first = {k: _sample_val(k) for k in added_keys + core_names}
        expect_first = arm in ("omit_first", "omit_free", "nullable_first")
        fixtures.append((json.dumps(full_first), expect_first, "full_optional_first"))

        # 4. Explicit null value for optional key
        null_last = {**core_only, **{k: None for k in added_keys}}
        fixtures.append((json.dumps(null_last), arm == "nullable_last", "null_optional_last"))
        null_first = {**{k: None for k in added_keys}, **core_only}
        fixtures.append((json.dumps(null_first), arm == "nullable_first", "null_optional_first"))

    # 5. Extra unknown key (always invalid)
    bad_extra = {**core_only, "_unexpected": "x"}
    fixtures.append((json.dumps(bad_extra), False, "extra_unknown_key"))
    return fixtures
