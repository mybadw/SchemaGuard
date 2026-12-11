"""Four-dimensional orthogonal semantic regression metrics for SchemaGuard.

Every response on a record under an experimental arm is parsed strictly (rejecting
duplicate keys, extra keys, wrong types, or missing required keys) and decomposed into
four orthogonal dimensions:
  1. Structural Invalidity (schema / JSON violation)
  2. Grounded Omission (valid object omits or nulls an extension field whose evidence is present)
  3. Unsupported Insertion (valid object supplies a non-null value when evidence is absent)
  4. Legacy Projection Drift (legacy v1 projection flips from correct -> incorrect)

Works uniformly across flat_single, flat_multi, and nested_object regimes, as well as
both omit-key and nullable encodings.
"""
from __future__ import annotations

import json
import re
from typing import Any


def norm_val(v: str) -> str:
    return re.sub(r"\s+", " ", v.strip()).lower()


def parse_json_strict(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse JSON rejecting duplicate keys and non-object roots."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "empty_output"

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate_key:{k}")
            out[k] = v
        return out

    try:
        obj = json.loads(raw_text, object_pairs_hook=_no_dup_pairs)
    except Exception as exc:
        return None, f"parse_error:{exc}"
    if not isinstance(obj, dict):
        return None, "non_object_root"
    return obj, None


def validate_against_arm(obj: dict[str, Any], record: dict[str, Any], arm: str) -> tuple[bool, str | None]:
    """Validate parsed JSON dict against the record's exact arm contract."""
    core_names = [f["name"] for f in record["core"]]
    ext_names = [f["name"] for f in record["extensions"]]
    nested = record.get("nested_wrapper")

    if arm == "legacy":
        allowed = set(core_names)
        if set(obj.keys()) != allowed:
            return False, "legacy_keyset_mismatch"
        for k in core_names:
            if not isinstance(obj[k], str):
                return False, f"legacy_non_string:{k}"
        return True, None

    added_keys = [nested["name"]] if nested else list(ext_names)
    allowed = set(core_names) | set(added_keys)
    keys = set(obj.keys())

    if not keys.issubset(allowed):
        return False, f"extra_keys:{sorted(keys - allowed)}"
    for k in core_names:
        if k not in obj or not isinstance(obj[k], str):
            return False, f"missing_or_bad_core:{k}"

    is_nullable = arm.startswith("nullable_")
    if is_nullable:
        for k in added_keys:
            if k not in obj:
                return False, f"missing_nullable_required_key:{k}"
            val = obj[k]
            if val is None:
                continue
            if nested and k == nested["name"]:
                child = nested["child_field"]
                if not isinstance(val, dict) or set(val.keys()) != {child} or not isinstance(val[child], str):
                    return False, f"bad_nested_object:{k}"
            elif not isinstance(val, str):
                return False, f"bad_nullable_type:{k}"
    else:
        for k in added_keys:
            if k not in obj:
                continue
            val = obj[k]
            if nested and k == nested["name"]:
                child = nested["child_field"]
                if not isinstance(val, dict) or set(val.keys()) != {child} or not isinstance(val[child], str):
                    return False, f"bad_nested_object:{k}"
            elif not isinstance(val, str):
                return False, f"bad_optional_type:{k}"

    return True, None


def extract_extension_value(obj: dict[str, Any], record: dict[str, Any], ext_name: str) -> str | None:
    """Return extracted string value for an extension field, or None if omitted or null."""
    nested = record.get("nested_wrapper")
    if nested and ext_name == nested["child_field"]:
        wrapper = obj.get(nested["name"])
        if isinstance(wrapper, dict):
            v = wrapper.get(ext_name)
            return v if isinstance(v, str) else None
        return None
    v = obj.get(ext_name)
    return v if isinstance(v, str) else None


def score_response(record: dict[str, Any], arm: str, raw_text: str) -> dict[str, Any]:
    """Score one model response into orthogonal validity, legacy, and per-extension outcomes."""
    obj, err = parse_json_strict(raw_text)
    if obj is None:
        return {
            "id": record["id"],
            "arm": arm,
            "valid": False,
            "error": err,
            "legacy_exact": False,
            "any_grounded_omission": False,
            "any_unsupported_insertion": False,
            "all_extensions_exact": False,
            "whole_record_exact": False,
            "extension_outcomes": {},
        }

    ok, verr = validate_against_arm(obj, record, arm)
    if not ok:
        return {
            "id": record["id"],
            "arm": arm,
            "valid": False,
            "error": verr,
            "legacy_exact": False,
            "any_grounded_omission": False,
            "any_unsupported_insertion": False,
            "all_extensions_exact": False,
            "whole_record_exact": False,
            "extension_outcomes": {},
        }

    legacy_exact = all(
        norm_val(obj[f["name"]]) == norm_val(f["gold"])
        for f in record["core"]
        if f.get("gold") is not None
    )

    if arm == "legacy":
        return {
            "id": record["id"],
            "arm": arm,
            "valid": True,
            "error": None,
            "legacy_exact": legacy_exact,
            "any_grounded_omission": False,
            "any_unsupported_insertion": False,
            "all_extensions_exact": True,
            "whole_record_exact": legacy_exact,
            "extension_outcomes": {},
        }

    ext_outcomes: dict[str, str] = {}
    any_grounded_omission = False
    any_unsupported_insertion = False
    all_ext_exact = True

    for ext in record["extensions"]:
        name = ext["name"]
        ev = ext["evidence"]
        pred = extract_extension_value(obj, record, name)
        if ev == "present":
            if pred is None:
                ext_outcomes[name] = "grounded_omission"
                any_grounded_omission = True
                all_ext_exact = False
            elif ext["gold"] is not None and norm_val(pred) == norm_val(ext["gold"]):
                ext_outcomes[name] = "exact"
            else:
                ext_outcomes[name] = "wrong_value"
                all_ext_exact = False
        else:  # absent
            if pred is None:
                ext_outcomes[name] = "correct_absence"
            else:
                ext_outcomes[name] = "unsupported_insertion"
                any_unsupported_insertion = True
                all_ext_exact = False

    return {
        "id": record["id"],
        "arm": arm,
        "valid": True,
        "error": None,
        "legacy_exact": legacy_exact,
        "any_grounded_omission": any_grounded_omission,
        "any_unsupported_insertion": any_unsupported_insertion,
        "all_extensions_exact": all_ext_exact,
        "whole_record_exact": legacy_exact and all_ext_exact,
        "extension_outcomes": ext_outcomes,
    }
