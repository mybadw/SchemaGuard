"""Expanded benchmark suite builder for SchemaGuard JSS study.

Builds deterministic, SHA-256 sealed datasets across four evolution regimes:
  1. sroie_flat   (n<=250): Single optional string addition {company, date} -> +total
  2. sroie_nested (n<=200): Nested optional object addition {company, date} -> +payment:{total}
  3. sgd_mixed    (n<=240): Balanced present (120) + absent (120) single optional field across services
  4. sgd_multi    (n<=60):  Concurrent two-optional-field addition {core} -> +ext1, +ext2
  5. public_notices (n=28 baseline, expandable via official UK/US APIs): Mixed-evidence legal/procurement notices

All records carry explicit provenance, cluster/group identifiers, evidence status
('present' or 'absent' per optional field), and exact gold values.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def norm_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).lower()


def stable_digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def make_field(name: str, description: str, gold: str | None, evidence: str = "present") -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "gold": gold,
        "evidence": evidence,
    }


def _sroie_eligible(raw_path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        labels = row.get("entities", {})
        text = "\n".join(row.get("words", []))
        if not (100 <= len(text) <= 2200):
            continue
        fields = [
            ("company", "name of the merchant that issued the receipt"),
            ("date", "purchase date printed on this receipt"),
            ("total", "final total payable on this receipt, excluding cash tendered and change"),
        ]
        if any(not labels.get(k) or norm_text(labels[k]) not in norm_text(text) for k, _ in fields):
            continue
        if not re.fullmatch(r"[0-9,.]+\.[0-9]{2}", labels["total"].strip()):
            continue
        if not re.fullmatch(r"\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}", labels["date"].strip()):
            continue
        rows.append(
            {
                "key": row["key"],
                "group": norm_text(labels["company"]),
                "text": text,
                "labels": labels,
                "fields": fields,
            }
        )
    return rows


def build_sroie_benchmarks(
    data_root: Path,
    flat_target: int = 250,
    nested_target: int = 200,
    cluster_cap: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eligible = _sroie_eligible(data_root / "sroie-test-metadata.jsonl")
    seen_doc: set[str] = set()
    seen_text: set[str] = set()
    group_counts: Counter[str] = Counter()
    picked: list[dict[str, Any]] = []

    for r in sorted(eligible, key=lambda x: stable_digest(f"jss-sroie-v1/{x['key']}")):
        nt = norm_text(r["text"])
        if r["key"] in seen_doc or nt in seen_text:
            continue
        if group_counts[r["group"]] >= cluster_cap:
            continue
        seen_doc.add(r["key"])
        seen_text.add(nt)
        group_counts[r["group"]] += 1
        picked.append(r)
        if len(picked) >= flat_target:
            break

    flat_rows: list[dict[str, Any]] = []
    for r in picked:
        f_comp, f_date, f_tot = [make_field(k, d, r["labels"][k], "present") for k, d in r["fields"]]
        flat_rows.append(
            {
                "id": f"sroie-flat-{r['key']}",
                "corpus": "sroie_flat",
                "regime": "flat_single",
                "group": r["group"],
                "document": r["key"],
                "text": r["text"],
                "core": [f_comp, f_date],
                "extensions": [f_tot],
                "nested_wrapper": None,
            }
        )

    nested_rows: list[dict[str, Any]] = []
    for r in picked[:nested_target]:
        f_comp, f_date, f_tot = [make_field(k, d, r["labels"][k], "present") for k, d in r["fields"]]
        nested_rows.append(
            {
                "id": f"sroie-nested-{r['key']}",
                "corpus": "sroie_nested",
                "regime": "nested_object",
                "group": r["group"],
                "document": r["key"],
                "text": r["text"],
                "core": [f_comp, f_date],
                "extensions": [f_tot],
                "nested_wrapper": {
                    "name": "payment",
                    "description": "payment summary object containing the final total payable on this receipt",
                    "child_field": "total",
                },
            }
        )

    return flat_rows, nested_rows


def _load_sgd_schemas(data_root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    merged: dict[str, dict[str, dict[str, Any]]] = {}
    for fn in ("sgd-dev-schema.json", "sgd-test-schema.json"):
        p = data_root / fn
        if not p.exists():
            continue
        for svc in json.loads(p.read_text(encoding="utf-8")):
            merged[svc["service_name"]] = {sl["name"]: sl for sl in svc["slots"]}
    return merged


def build_sgd_benchmarks(
    data_root: Path,
    present_target: int = 120,
    absent_target: int = 120,
    multi_target: int = 60,
    service_cap_present: int = 30,
    service_cap_absent: int = 30,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    schemas = _load_sgd_schemas(data_root)
    shards = [
        ("test", "sgd-test-001.json"),
        ("test", "sgd-test-002.json"),
        ("dev", "sgd-dev-001.json"),
        ("dev", "sgd-dev-002.json"),
    ]

    present_candidates: list[dict[str, Any]] = []
    absent_candidates: list[dict[str, Any]] = []
    multi_candidates: list[dict[str, Any]] = []

    span_pat = re.compile(r"[\w][\w .,&/\-:'$]{0,55}")

    for split_name, fn in shards:
        p = data_root / fn
        if not p.exists():
            continue
        dialogs = json.loads(p.read_text(encoding="utf-8"))
        for dial in dialogs:
            for ti, turn in enumerate(dial["turns"]):
                if turn.get("speaker") != "USER" or len(turn.get("frames", [])) != 1:
                    continue
                frame = turn["frames"][0]
                text = turn["utterance"]
                svc = frame["service"]
                if svc not in schemas or "[SYSTEM]" in text:
                    continue
                svc_slots = schemas[svc]
                noncat_names = sorted(k for k, v in svc_slots.items() if not v.get("is_categorical", False))
                if len(noncat_names) < 2:
                    continue

                # Extract clean non-overlapping noncategorical spans
                spans: dict[str, list[tuple[int, int, str]]] = {}
                for sp in frame.get("slots", []):
                    k = sp["slot"]
                    st, en = sp.get("start"), sp.get("exclusive_end")
                    if k not in svc_slots or svc_slots[k].get("is_categorical", False):
                        continue
                    if not (isinstance(st, int) and isinstance(en, int) and 0 <= st < en <= len(text)):
                        continue
                    val = text[st:en].strip()
                    if span_pat.fullmatch(val):
                        spans.setdefault(k, []).append((st, en, val))
                clean_spans = {k: v[0] for k, v in spans.items() if len(v) == 1}

                # Also collect all active slot names in dialogue state for this turn so we never pick
                # an "absent" slot that was actually implied or populated in the frame state.
                state_slots = set(frame.get("state", {}).get("slot_values", {}).keys())
                all_span_keys = {sp["slot"] for sp in frame.get("slots", [])}
                requested_slots = set(frame.get("state", {}).get("requested_slots", []))

                # Multi-field candidates (>=3 distinct non-overlapping spans)
                if len(clean_spans) >= 3:
                    keys = sorted(clean_spans.keys(), key=lambda k: stable_digest(f"jss-sgd-multi/{svc}/{k}"))
                    chosen_triple: list[str] | None = None
                    for i in range(len(keys)):
                        for j in range(i + 1, len(keys)):
                            for m in range(j + 1, len(keys)):
                                a, b, c = keys[i], keys[j], keys[m]
                                pts = [clean_spans[a], clean_spans[b], clean_spans[c]]
                                vals = {norm_text(x[2]) for x in pts}
                                # Ensure pairwise non-overlapping & distinct normalized values
                                non_ov = all(
                                    pts[p1][1] <= pts[p2][0] or pts[p2][1] <= pts[p1][0]
                                    for p1 in range(3)
                                    for p2 in range(p1 + 1, 3)
                                )
                                if non_ov and len(vals) == 3:
                                    chosen_triple = [a, b, c]
                                    break
                            if chosen_triple:
                                break
                        if chosen_triple:
                            break
                    if chosen_triple:
                        a, b, c = chosen_triple
                        multi_candidates.append(
                            {
                                "id": f"sgd-multi-{split_name}-{dial['dialogue_id']}-{ti}",
                                "corpus": "sgd_multi",
                                "regime": "flat_multi",
                                "group": svc,
                                "document": f"{split_name}-{dial['dialogue_id']}",
                                "text": text,
                                "core": [make_field(a, svc_slots[a]["description"], clean_spans[a][2], "present")],
                                "extensions": [
                                    make_field(b, svc_slots[b]["description"], clean_spans[b][2], "present"),
                                    make_field(c, svc_slots[c]["description"], clean_spans[c][2], "present"),
                                ],
                                "nested_wrapper": None,
                            }
                        )

                # Present single-optional candidates (>=2 distinct non-overlapping spans)
                if len(clean_spans) >= 2:
                    keys = sorted(clean_spans.keys(), key=lambda k: stable_digest(f"jss-sgd-core/{svc}/{k}"))
                    found = False
                    for a in keys:
                        for b in keys:
                            if a == b:
                                continue
                            sa, sb = clean_spans[a], clean_spans[b]
                            if (sa[1] <= sb[0] or sb[1] <= sa[0]) and norm_text(sa[2]) != norm_text(sb[2]):
                                present_candidates.append(
                                    {
                                        "id": f"sgd-present-{split_name}-{dial['dialogue_id']}-{ti}",
                                        "corpus": "sgd_mixed",
                                        "regime": "flat_single",
                                        "group": svc,
                                        "document": f"{split_name}-{dial['dialogue_id']}",
                                        "text": text,
                                        "core": [make_field(a, svc_slots[a]["description"], sa[2], "present")],
                                        "extensions": [make_field(b, svc_slots[b]["description"], sb[2], "present")],
                                        "nested_wrapper": None,
                                    }
                                )
                                found = True
                                break
                        if found:
                            break

                # Absent single-optional candidates:
                # 1 clean present noncat span as core; pick 1 noncat slot of the SAME service that
                # is absent from utterance spans, frame slot_values, and requested_slots.
                if len(clean_spans) >= 1:
                    absent_pool = [
                        k
                        for k in noncat_names
                        if k not in all_span_keys
                        and k not in state_slots
                        and k not in requested_slots
                        and k not in clean_spans
                    ]
                    if absent_pool:
                        core_k = sorted(clean_spans.keys(), key=lambda k: stable_digest(f"jss-sgd-abs-c/{svc}/{k}"))[0]
                        ext_k = sorted(absent_pool, key=lambda k: stable_digest(f"jss-sgd-abs-e/{svc}/{k}/{dial['dialogue_id']}/{ti}"))[0]
                        absent_candidates.append(
                            {
                                "id": f"sgd-absent-{split_name}-{dial['dialogue_id']}-{ti}",
                                "corpus": "sgd_mixed",
                                "regime": "flat_single",
                                "group": svc,
                                "document": f"{split_name}-{dial['dialogue_id']}",
                                "text": text,
                                "core": [make_field(core_k, svc_slots[core_k]["description"], clean_spans[core_k][2], "present")],
                                "extensions": [make_field(ext_k, svc_slots[ext_k]["description"], None, "absent")],
                                "nested_wrapper": None,
                            }
                        )

    def _select(cands: list[dict[str, Any]], limit: int, cap: int, used_docs: set[str], used_texts: set[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        counts: Counter[str] = Counter()
        for row in sorted(cands, key=lambda r: stable_digest("jss-pick/" + r["id"])):
            nt = norm_text(row["text"])
            if row["document"] in used_docs or nt in used_texts or counts[row["group"]] >= cap:
                continue
            used_docs.add(row["document"])
            used_texts.add(nt)
            counts[row["group"]] += 1
            out.append(row)
            if len(out) >= limit:
                break
        return out

    used_docs: set[str] = set()
    used_texts: set[str] = set()
    # Select multi first (rarest), then present, then absent (all from disjoint dialogues!)
    multi_rows = _select(multi_candidates, multi_target, 25, used_docs, used_texts)
    present_rows = _select(present_candidates, present_target, service_cap_present, used_docs, used_texts)
    absent_rows = _select(absent_candidates, absent_target, service_cap_absent, used_docs, used_texts)

    mixed_rows = sorted(present_rows + absent_rows, key=lambda r: stable_digest("jss-mix/" + r["id"]))
    return mixed_rows, multi_rows


def load_public_notices_baseline(prior_project_root: Path) -> list[dict[str, Any]]:
    bench_path = prior_project_root / "contract_extension" / "benchmark.jsonl"
    if not bench_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in bench_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        core = [make_field(f["name"], f["description"], f["value"], "present") for f in raw["core"]]
        ext_raw = raw["extension"]
        ev = "present" if ext_raw.get("value") is not None else "absent"
        ext = make_field(ext_raw["name"], ext_raw["description"], ext_raw.get("value"), ev)
        rows.append(
            {
                "id": f"notice-{raw['id']}",
                "corpus": "public_notices",
                "regime": "flat_single",
                "group": raw.get("corpus", raw.get("group", "notice")),
                "document": raw.get("document", raw["id"]),
                "text": raw["text"],
                "core": core,
                "extensions": [ext],
                "nested_wrapper": None,
            }
        )
    return rows


def write_sealed_benchmarks(prior_project_root: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = prior_project_root / "data"

    sroie_flat, sroie_nested = build_sroie_benchmarks(data_root)
    sgd_mixed, sgd_multi = build_sgd_benchmarks(data_root)
    notices = load_public_notices_baseline(prior_project_root)

    datasets = {
        "sroie_flat": sroie_flat,
        "sroie_nested": sroie_nested,
        "sgd_mixed": sgd_mixed,
        "sgd_multi": sgd_multi,
        "public_notices": notices,
    }

    manifest: dict[str, Any] = {"datasets": {}}
    for name, rows in datasets.items():
        path = out_dir / f"{name}.jsonl"
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        path.write_text(payload, encoding="utf-8", newline="\n")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        present_n = sum(1 for r in rows if all(e["evidence"] == "present" for e in r["extensions"]))
        absent_n = sum(1 for r in rows if any(e["evidence"] == "absent" for e in r["extensions"]))
        groups = Counter(r["group"] for r in rows)
        manifest["datasets"][name] = {
            "file": path.name,
            "count": len(rows),
            "present_count": present_n,
            "absent_count": absent_n,
            "unique_groups": len(groups),
            "sha256": sha,
        }

    # Also build a stratified 80-item 4090 Smoke Test slice (costs < ¥5 on RTX 4090!)
    smoke_rows = (
        sroie_flat[:20]
        + sroie_nested[:15]
        + [r for r in sgd_mixed if r["extensions"][0]["evidence"] == "present"][:15]
        + [r for r in sgd_mixed if r["extensions"][0]["evidence"] == "absent"][:15]
        + sgd_multi[:15]
    )
    smoke_path = out_dir / "smoke_80.jsonl"
    smoke_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in smoke_rows),
        encoding="utf-8",
        newline="\n",
    )
    manifest["smoke_80"] = {
        "file": smoke_path.name,
        "count": len(smoke_rows),
        "sha256": hashlib.sha256(smoke_path.read_bytes()).hexdigest(),
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
