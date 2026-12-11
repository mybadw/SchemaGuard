"""Algorithm 1: SchemaGuard Static Schema-Grammar Hazard Analyzer.

Performs zero-inference static verification of a backward-compatible JSON Schema
evolution pair (v1 -> v2), its compiled decoding grammar (GBNF / JSON-Schema
strict-mode representation), and the prompt's field declaration order.

Detects four concrete pre-deployment hazard classes:
  1. PROJECTION_INCOMPATIBLE:
       v2 violates projection compatibility with v1 (dropped required legacy key,
       weakened legacy requirement, or incompatible legacy value type).
  2. OPTIONAL_COERCED_TO_REQUIRED:
       Compiler/grammar silently forces an optional v2 property to be emitted on
       every response (reproducing real-world compiler bugs such as node-llama-cpp's
       GbnfJsonObjectSchema subset).
  3. PREFIX_BRANCH_LOCKIN:
       In a fixed-order grammar, an optional key k_opt is placed before a required
       key k_req, and the grammar forbids emitting k_opt after k_req. Consequently,
       if the model emits k_req first (e.g., following prompt order or document
       layout), the FSM deterministically commits to the omission branch and makes
       k_opt unreachable.
  4. NULLABLE_ABSTENTION_RISK:
       v2 encodes optionality via required nullable keys ('string | null'). While
       immune to prefix-branch lock-in, prior literature (PhantomFill 2026) and our
       mixed-evidence results show nullable/required forms risk coerced fabrication
       when evidence is absent unless paired negative tests and abstention prompts
       are verified.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Callable


@dataclass
class Hazard:
    code: str
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "INFO"
    affected_keys: list[str]
    summary: str
    counterexample: str | None = None
    remediation: str = ""


@dataclass
class AnalysisReport:
    projection_compatible: bool
    v1_required: list[str]
    v2_required: list[str]
    v2_optional: list[str]
    v2_nullable_added: list[str]
    compiler_name: str
    grammar_key_orders: list[list[str]]
    hazards: list[Hazard] = field(default_factory=list)

    @property
    def max_severity(self) -> str:
        order = {"NONE": 0, "INFO": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
        best = "NONE"
        for h in self.hazards:
            if order.get(h.severity, 0) > order[best]:
                best = h.severity
        return best

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["max_severity"] = self.max_severity
        return d


def _is_nullable_prop(prop_schema: dict[str, Any]) -> bool:
    t = prop_schema.get("type")
    if isinstance(t, list) and "null" in t:
        return True
    for union_k in ("anyOf", "oneOf"):
        if union_k in prop_schema and isinstance(prop_schema[union_k], list):
            if any(isinstance(sub, dict) and sub.get("type") == "null" for sub in prop_schema[union_k]):
                return True
    return False


def _base_type_signature(prop_schema: dict[str, Any]) -> str:
    t = prop_schema.get("type")
    if isinstance(t, str):
        return t
    if isinstance(t, list):
        non_null = sorted(x for x in t if x != "null")
        return "|".join(non_null) if non_null else "null"
    for union_k in ("anyOf", "oneOf"):
        if union_k in prop_schema:
            subs = [s.get("type", "unknown") for s in prop_schema[union_k] if isinstance(s, dict) and s.get("type") != "null"]
            return "|".join(sorted(subs))
    return "any"


def check_projection_compatibility(v1: dict[str, Any], v2: dict[str, Any]) -> list[Hazard]:
    """Verify that projecting any valid v2 object onto v1 keys yields a valid v1 object."""
    hazards: list[Hazard] = []
    v1_props = v1.get("properties", {})
    v2_props = v2.get("properties", {})
    v1_req = set(v1.get("required", []))
    v2_req = set(v2.get("required", []))

    # 1. Every v1 required key must exist and remain required & non-nullable in v2
    for k in sorted(v1_req):
        if k not in v2_props:
            hazards.append(
                Hazard(
                    code="PROJECTION_INCOMPATIBLE",
                    severity="CRITICAL",
                    affected_keys=[k],
                    summary=f"Legacy required key '{k}' was removed in v2.",
                    remediation=f"Restore required key '{k}' in v2 to preserve backward projection.",
                )
            )
            continue
        if k not in v2_req:
            hazards.append(
                Hazard(
                    code="PROJECTION_INCOMPATIBLE",
                    severity="CRITICAL",
                    affected_keys=[k],
                    summary=f"Legacy required key '{k}' became optional in v2, breaking v1 projection.",
                    remediation=f"Keep '{k}' in v2.required.",
                )
            )
        if not _is_nullable_prop(v1_props[k]) and _is_nullable_prop(v2_props[k]):
            hazards.append(
                Hazard(
                    code="PROJECTION_INCOMPATIBLE",
                    severity="CRITICAL",
                    affected_keys=[k],
                    summary=f"Legacy non-null key '{k}' became nullable in v2.",
                    remediation=f"Disallow null for legacy key '{k}'.",
                )
            )
        if _base_type_signature(v1_props[k]) != _base_type_signature(v2_props[k]):
            hazards.append(
                Hazard(
                    code="PROJECTION_INCOMPATIBLE",
                    severity="CRITICAL",
                    affected_keys=[k],
                    summary=(
                        f"Legacy key '{k}' changed base type from "
                        f"'{_base_type_signature(v1_props[k])}' to '{_base_type_signature(v2_props[k])}'."
                    ),
                    remediation=f"Preserve v1 type for '{k}' and introduce a new additive key instead.",
                )
            )
    return hazards


def extract_gbnf_top_level_key_orders(gbnf_text: str, known_keys: list[str]) -> list[list[str]]:
    """Parse top-level JSON object key sequences permitted by a GBNF grammar.

    Handles both:
      - Explicit disjoint union branches: root ::= ws "{" ws (branch1 | branch2) ws "}" ws
      - Optional suffix/prefix clauses produced by llama.cpp json_schema_to_grammar:
          e.g., ( total-kv ("," rest)? )?  or  root ::= "{" space ( ... )? "}"
    """
    lines = [ln.strip() for ln in gbnf_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    rules: dict[str, str] = {}
    for ln in lines:
        if "::=" in ln:
            lhs, rhs = ln.split("::=", 1)
            rules[lhs.strip()] = rhs.strip()

    root_rhs = rules.get("root", "")
    if not root_rhs:
        return []

    # Inline non-recursive helper rules (depth-bounded) to reveal top-level key literals
    def _expand(expr: str, depth: int = 0) -> str:
        if depth > 6:
            return expr
        # Replace rule references that appear in rules (excluding string/ws/space/char/value)
        skip = {"string", "ws", "space", "char", "value", "number", "boolean", "null", "root"}
        tokens = re.findall(r"[a-zA-Z0-9_-]+", expr)
        changed = False
        for tok in sorted(set(tokens), key=len, reverse=True):
            if tok in rules and tok not in skip and tok not in known_keys:
                # Only inline if not self-referential
                if tok not in rules[tok]:
                    expr = re.sub(rf"(?<![a-zA-Z0-9_-]){re.escape(tok)}(?![a-zA-Z0-9_-])", f"({rules[tok]})", expr)
                    changed = True
        return _expand(expr, depth + 1) if changed else expr

    expanded = _expand(root_rhs)

    m_braces = re.search(r'"\{"(.*)"\}"', expanded)
    inner = m_braces.group(1) if m_braces else expanded

    # Recursive-descent GBNF expression parser -> enumerates key sequences for any
    # combination of concatenation, alternation (|), grouping (...), and optionality (...)?
    key_literal_pat = re.compile(r'^"\\"([A-Za-z0-9_.-]+)\\""')
    known_set = set(known_keys)

    def _tokenize(src: str) -> list[tuple[str, str]]:
        toks: list[tuple[str, str]] = []
        i, n = 0, len(src)
        while i < n:
            ch = src[i]
            if ch.isspace():
                i += 1
                continue
            if ch in "()|?*+":
                toks.append((ch, ch))
                i += 1
                continue
            if ch == '"':
                m = key_literal_pat.match(src[i:])
                if m and m.group(1) in known_set:
                    toks.append(("KEY", m.group(1)))
                    i += m.end()
                    continue
                # Consume arbitrary string literal
                j = i + 1
                while j < n:
                    if src[j] == "\\":
                        j += 2
                    elif src[j] == '"':
                        j += 1
                        break
                    else:
                        j += 1
                toks.append(("OTHER", src[i:j]))
                i = j
                continue
            if ch == "[":
                j = i + 1
                while j < n:
                    if src[j] == "\\":
                        j += 2
                    elif src[j] == "]":
                        j += 1
                        break
                    else:
                        j += 1
                toks.append(("OTHER", src[i:j]))
                i = j
                continue
            j = i
            while j < n and not src[j].isspace() and src[j] not in '()|?*+"[':
                j += 1
            toks.append(("OTHER", src[i:j]))
            i = j
        return toks

    tokens = _tokenize(inner)
    pos = [0]
    MAX_PATHS = 256

    def _combine(left: list[tuple[str, ...]], right: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
        out: list[tuple[str, ...]] = []
        seen_local: set[tuple[str, ...]] = set()
        for a in left:
            for b in right:
                merged = a + b
                if merged not in seen_local:
                    seen_local.add(merged)
                    out.append(merged)
                    if len(out) >= MAX_PATHS:
                        return out
        return out

    def _parse_expr() -> list[tuple[str, ...]]:
        res = _parse_seq()
        while pos[0] < len(tokens) and tokens[pos[0]][0] == "|":
            pos[0] += 1
            rhs = _parse_seq()
            for item in rhs:
                if item not in res and len(res) < MAX_PATHS:
                    res.append(item)
        return res

    def _parse_seq() -> list[tuple[str, ...]]:
        res: list[tuple[str, ...]] = [()]
        while pos[0] < len(tokens) and tokens[pos[0]][0] not in (")", "|"):
            atom = _parse_atom()
            res = _combine(res, atom)
        return res

    def _parse_atom() -> list[tuple[str, ...]]:
        kind, val = tokens[pos[0]]
        if kind == "(":
            pos[0] += 1
            sub = _parse_expr()
            if pos[0] < len(tokens) and tokens[pos[0]][0] == ")":
                pos[0] += 1
        elif kind == "KEY":
            pos[0] += 1
            sub = [(val,)]
        else:
            pos[0] += 1
            sub = [()]

        # Handle postfix quantifiers ?, *, +
        while pos[0] < len(tokens) and tokens[pos[0]][0] in ("?", "*", "+"):
            q = tokens[pos[0]][0]
            pos[0] += 1
            if q in ("?", "*"):
                if () not in sub:
                    sub = sub + [()]
        return sub

    raw_orders = _parse_expr()
    orders: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for tup in raw_orders:
        if tup and tup not in seen:
            seen.add(tup)
            orders.append(list(tup))
    return orders


def analyze_schema_evolution(
    v1_schema: dict[str, Any],
    v2_schema: dict[str, Any],
    gbnf_text: str | None = None,
    prompt_field_order: list[str] | None = None,
    compiler_name: str = "generic_gbnf",
    grammar_accepts_fn: Callable[[str], bool] | None = None,
    strict_fixed_order_assumed: bool = True,
) -> AnalysisReport:
    """Run Algorithm 1: Static Schema-Grammar Hazard Analysis on (v1, v2, grammar, prompt).

    Parameters
    ----------
    v1_schema : legacy JSON Schema dict
    v2_schema : upgraded JSON Schema dict
    gbnf_text : compiled GBNF grammar text (optional; if omitted, uses v2 property declaration order
                when strict_fixed_order_assumed=True, matching llama.cpp / XGrammar / Outlines defaults)
    prompt_field_order : ordered list of field names as listed in the prompt
    compiler_name : identifier of the compiler / backend being audited
    grammar_accepts_fn : optional runtime evaluator `fn(json_str) -> bool` for fixture probing
    strict_fixed_order_assumed : whether the backend enforces declaration order if gbnf_text is absent
    """
    v1_req = list(v1_schema.get("required", []))
    v2_props = v2_schema.get("properties", {})
    v2_prop_order = list(v2_props.keys())
    v2_req = list(v2_schema.get("required", []))
    v2_req_set = set(v2_req)
    v2_opt = [k for k in v2_prop_order if k not in v2_req_set]
    v2_added = [k for k in v2_prop_order if k not in v1_schema.get("properties", {})]
    v2_nullable_added = [k for k in v2_added if k in v2_req_set and _is_nullable_prop(v2_props[k])]

    hazards: list[Hazard] = []

    # Step 1: Projection compatibility
    proj_hazards = check_projection_compatibility(v1_schema, v2_schema)
    hazards.extend(proj_hazards)
    proj_ok = len(proj_hazards) == 0

    # Step 2: Determine permitted top-level key orders from GBNF (or schema declaration order)
    if gbnf_text is not None:
        key_orders = extract_gbnf_top_level_key_orders(gbnf_text, v2_prop_order)
    elif strict_fixed_order_assumed:
        # Simulate standard fixed-order JSON-schema compiler (subset of optional keys preserving declaration order)
        from itertools import product

        key_orders = []
        for bits in product([True, False], repeat=len(v2_opt)):
            keep_opt = {k for k, b in zip(v2_opt, bits) if b}
            seq = [k for k in v2_prop_order if k in v2_req_set or k in keep_opt]
            if seq:
                key_orders.append(seq)
    else:
        key_orders = []

    # Step 3: Check OPTIONAL_COERCED_TO_REQUIRED (Compiler bug detection)
    # Check both via static grammar key-order analysis AND optional runtime fixture probe
    for k_opt in v2_opt:
        omitted_allowed_static = any(k_opt not in seq for seq in key_orders) if key_orders else True
        omitted_allowed_probe = True
        if grammar_accepts_fn is not None:
            core_obj = {k: "fixture" for k in v2_req}
            import json as _json

            omitted_allowed_probe = grammar_accepts_fn(_json.dumps(core_obj))

        if (not omitted_allowed_static) or (not omitted_allowed_probe):
            hazards.append(
                Hazard(
                    code="OPTIONAL_COERCED_TO_REQUIRED",
                    severity="CRITICAL",
                    affected_keys=[k_opt],
                    summary=(
                        f"Compiler '{compiler_name}' silently coerces optional key '{k_opt}' "
                        f"into a required key; valid omission payloads are rejected."
                    ),
                    counterexample=f"Omission fixture with keys {v2_req} rejected by {compiler_name}.",
                    remediation=(
                        "Replace the compiler's object converter with an explicit optional-branch grammar, "
                        "an order-free grammar, or a nullable encoding ('type': ['string', 'null'])."
                    ),
                )
            )

    # Step 4: Check PREFIX_BRANCH_LOCKIN (Core mechanistic hazard!)
    # Subtype A (OPT_BEFORE_REQ_LOCKIN):
    #   Optional key k_opt appears strictly before required key k_req in all sequences
    #   containing k_opt, k_req can appear without k_opt, and k_opt is unreachable after k_req.
    # Subtype B (INTER_OPT_LOCKIN):
    #   For two optional keys (k_opt1, k_opt2), k_opt1 always precedes k_opt2 when both appear,
    #   a sequence with k_opt2 but without k_opt1 exists, and NO sequence places k_opt1 after k_opt2.
    #   Emitting k_opt2 first deterministically locks out k_opt1 — even in official llama.cpp!
    if key_orders:
        for k_opt in v2_opt:
            seqs_with = [s for s in key_orders if k_opt in s]
            seqs_without = [s for s in key_orders if k_opt not in s]
            if not seqs_with or not seqs_without:
                continue

            # Subtype A: Optional-before-Required lock-in
            locking_req_keys: list[str] = []
            for k_req in v2_req:
                opt_always_before_req = all(
                    (k_req in s and s.index(k_opt) < s.index(k_req)) for s in seqs_with
                )
                req_possible_without_opt = any(k_req in s for s in seqs_without)
                opt_reachable_after_req = any(
                    (k_req in s and s.index(k_req) < s.index(k_opt)) for s in seqs_with
                )
                if opt_always_before_req and req_possible_without_opt and not opt_reachable_after_req:
                    locking_req_keys.append(k_req)

            if locking_req_keys:
                prompt_conflict = False
                if prompt_field_order and k_opt in prompt_field_order:
                    opt_pos = prompt_field_order.index(k_opt)
                    for kr in locking_req_keys:
                        if kr in prompt_field_order and prompt_field_order.index(kr) < opt_pos:
                            prompt_conflict = True
                            break

                sev = "HIGH" if prompt_conflict else "MEDIUM"
                first_blocker = locking_req_keys[0]
                conflict_note = (
                    f" Prompt order places '{first_blocker}' before '{k_opt}', strongly inducing lock-in."
                    if prompt_conflict
                    else " Even with aligned prompt order, document layout or model prior favoring "
                    f"'{first_blocker}' first can still trigger lock-in."
                )
                hazards.append(
                    Hazard(
                        code="PREFIX_BRANCH_LOCKIN_OPT_REQ",
                        severity=sev,
                        affected_keys=[k_opt] + locking_req_keys,
                        summary=(
                            f"Fixed-order grammar places optional key '{k_opt}' strictly before required key(s) "
                            f"{locking_req_keys} with no post-required branch.{conflict_note}"
                        ),
                        counterexample=(
                            f"Emitting prefix '{{\"{first_blocker}\"' commits the grammar FSM to the omission "
                            f"branch ({seqs_without[0]}), making optional key '{k_opt}' syntactically unreachable."
                        ),
                        remediation=(
                            f"Move optional key '{k_opt}' after required keys in schema/grammar order, "
                            "switch to an order-free grammar, or encode as a required nullable key "
                            "(coupled with negative-evidence regression testing)."
                        ),
                    )
                )

            # Subtype B: Inter-Optional prefix-branch lock-in (e.g., official llama.cpp with >=2 optional keys!)
            locking_opt_keys: list[str] = []
            for k_other in v2_opt:
                if k_other == k_opt:
                    continue
                both_seqs = [s for s in seqs_with if k_other in s]
                if not both_seqs:
                    continue
                opt_always_before_other = all(s.index(k_opt) < s.index(k_other) for s in both_seqs)
                other_possible_without_opt = any(k_other in s for s in seqs_without)
                opt_reachable_after_other = any(s.index(k_other) < s.index(k_opt) for s in both_seqs)
                if opt_always_before_other and other_possible_without_opt and not opt_reachable_after_other:
                    locking_opt_keys.append(k_other)

            if locking_opt_keys:
                prompt_conflict = False
                if prompt_field_order and k_opt in prompt_field_order:
                    opt_pos = prompt_field_order.index(k_opt)
                    for ko in locking_opt_keys:
                        if ko in prompt_field_order and prompt_field_order.index(ko) < opt_pos:
                            prompt_conflict = True
                            break
                sev = "HIGH" if prompt_conflict else "MEDIUM"
                blocker = locking_opt_keys[0]
                hazards.append(
                    Hazard(
                        code="PREFIX_BRANCH_LOCKIN_INTER_OPT",
                        severity=sev,
                        affected_keys=[k_opt] + locking_opt_keys,
                        summary=(
                            f"Fixed-order grammar orders optional key '{k_opt}' strictly before optional key(s) "
                            f"{locking_opt_keys}; emitting '{blocker}' first irreversibly locks out '{k_opt}'."
                        ),
                        counterexample=(
                            f"Emitting optional key '{blocker}' before '{k_opt}' commits the FSM to the suffix "
                            f"branch without '{k_opt}', making '{k_opt}' unreachable."
                        ),
                        remediation=(
                            "Use an order-free optional group for small optional sets, align prompt/document order "
                            "with grammar declaration order, or use required nullable keys ('string | null')."
                        ),
                    )
                )

    # Step 5: Check NULLABLE_ABSTENTION_RISK (symmetric side connecting to PhantomFill 2026)
    if v2_nullable_added:
        hazards.append(
            Hazard(
                code="NULLABLE_ABSTENTION_RISK",
                severity="INFO",
                affected_keys=v2_nullable_added,
                summary=(
                    f"Added key(s) {v2_nullable_added} use required nullable encoding (immune to prefix-branch "
                    "lock-in, but prone to coerced fabrication on absent-evidence inputs if uncalibrated)."
                ),
                remediation=(
                    "Include explicit 'output null when unstated' prompt instructions and run paired "
                    "absent-evidence tests tracking Unsupported Insertion Rate in the release gate."
                ),
            )
        )

    return AnalysisReport(
        projection_compatible=proj_ok,
        v1_required=v1_req,
        v2_required=v2_req,
        v2_optional=v2_opt,
        v2_nullable_added=v2_nullable_added,
        compiler_name=compiler_name,
        grammar_key_orders=key_orders,
        hazards=hazards,
    )
