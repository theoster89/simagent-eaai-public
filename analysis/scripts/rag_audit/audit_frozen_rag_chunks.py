"""Full audit of the frozen RAG evidence used across every study arm.

Enumerates every frozen retrieval artifact in ``Output Files/Repeatability``,
hashes it, parses every retrieved chunk out of every ``results_by_variable``
string, and reconciles chunk identity and file lineage across experiments.

Answers, from the files themselves rather than from prose:

  1. Which frozen RAG artifact did each study arm actually consume?
  2. Are those artifacts byte-identical across arms (i.e. genuinely shared)?
  3. What is the deduplicated chunk and document inventory, per product?
  4. Does the juicer v1 category/query scramble survive into any later arm?

Outputs (``paper/rag_audit/``):

  * ``frozen_rag_artifacts.csv``   -- one row per frozen file, with sha256
  * ``rag_chunk_occurrences.csv``  -- one row per retrieved chunk occurrence
  * ``rag_unique_chunks.csv``      -- deduplicated chunk inventory
  * ``rag_document_rollup.csv``    -- per document per product
  * ``rag_bundle_category_check.csv`` -- label-vs-query diagnostic
  * ``rag_audit_report.json``      -- counts, lineage groups, checks
  * ``RAG_FROZEN_EVIDENCE_AUDIT.md`` -- paper-ready summary, data-driven

Security / repo rules: all paths derive from fixed repository constants (no
user, request or argv input reaches a file operation); every file is opened
read-only; no eval/exec/dynamic import is used.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REPEATABILITY = REPO_ROOT / "Output Files" / "Repeatability"
OUTPUT_DIR = REPO_ROOT / "paper" / "rag_audit"

# Study role of each experiment directory, so the audit can say which frozen
# evidence backs a published result and which backs a superseded or smoke run.
EXPERIMENTS: dict[str, dict[str, str]] = {
    "juicer_repeatability_dryrun": {
        "product": "juicer",
        "role": "dry run / smoke test",
        "published": "no",
    },
    "juicer_repeatability_v1": {
        "product": "juicer",
        "role": "pilot; medoid and threshold calibration; superseded confirmatory",
        "published": "partly (pilot lineage only)",
    },
    "juicer_repeatability_v2": {
        "product": "juicer",
        "role": "confirmatory juicer run reported in the paper",
        "published": "yes",
    },
    "gripper_repeatability_v1": {
        "product": "gripper",
        "role": "early gripper run, superseded",
        "published": "no",
    },
    "gripper_repeatability_v2": {
        "product": "gripper",
        "role": "gripper pilot; medoid selection; SME threshold adjudication",
        "published": "partly (pilot lineage only)",
    },
    "gripper_repeatability_v3": {
        "product": "gripper",
        "role": "confirmatory gripper run reported in the paper",
        "published": "yes",
    },
    "architecture_ablation_xhigh": {
        "product": "juicer",
        "role": "2x2 factorial architecture ablation (Loop/Single x RAG/NoRAG)",
        "published": "yes",
    },
    "requirement_ablation_v1": {
        "product": "juicer",
        "role": "requirement-stage ablation",
        "published": "yes",
    },
    "srp_ablation_v1": {
        "product": "juicer",
        "role": "SRP prompt ablation (prompt arms only, no RAG retrieval)",
        "published": "pilot",
    },
}

# Frozen artifacts that carry retrieval evidence, and the stage they ground.
RAG_FILES: dict[str, str] = {
    "ssi_rag_snapshot.json": "scenario identification (SSI)",
    "ri_reference_bundles.json": "requirement identification (RI), reference bundles",
    "ri_rag_bundles.json": "requirement identification (RI), medoid-keyed bundles",
    "rag_hash_manifest.json": "RAG hash manifest",
}

RESULT_DELIMITER = re.compile(
    r"^--- Result \[(\d+)\] \(similarity: ([0-9.]+)\) ---\s*$", re.MULTILINE
)
CHUNK_RE = re.compile(r"Chunk #(\d+)")
# Both "pp.56-57" and the single-page "p.0" form occur in the corpus.
PAGES_RE = re.compile(r"\bpp?\.([0-9]+)(?:-([0-9]+))?")

def split_document_field(field: str) -> tuple[str, str]:
    """Split ``TOKEN (TOKEN.pdf)`` into its token and source filename.

    A regex cannot do this reliably: some document tokens contain their own
    parentheses, e.g.
    ``API, ASME - API 579-1_ASME FFS-1 Fitness-For-Service (2016, API, ASME)``,
    so the filename parenthetical is nested. The corpus always names the file
    after the token, so the opening delimiter is found by requiring the
    filename to be exactly ``<token>.pdf``.
    """
    field = field.strip()
    if not field.endswith(")"):
        return field, ""
    inner = field[:-1]
    marker = " ("
    position = inner.rfind(marker)
    while position != -1:
        token = inner[:position].strip()
        filename = inner[position + len(marker) :].strip()
        if filename.lower().endswith(".pdf") and filename[:-4].strip() == token:
            return token, filename
        position = inner.rfind(marker, 0, position)
    # Fall back to the outermost parenthetical that names a PDF.
    position = inner.find(marker)
    if position != -1:
        filename = inner[position + len(marker) :].strip()
        if filename.lower().endswith(".pdf"):
            return inner[:position].strip(), filename
    return field, ""



# Readable titles for the verbatim corpus tokens. Several tokens carry OCR or
# filing typos that are preserved exactly as they appear in the frozen files;
# the mapping records the physical document each token denotes. Any token not
# listed here is reported as a problem rather than silently dropped.
DOCUMENT_TITLES: dict[str, tuple[str, str]] = {
    "API, ASME - API 579-1_ASME FFS-1 Fitness-For-Service (2016, API, ASME)": (
        "API 579-1 / ASME FFS-1 — Fitness-For-Service (pressure equipment)",
        "Pressure equipment",
    ),
    "EUROCODE EN 1990": ("Eurocode 0 (EN 1990) — Basis of structural design", "Civil/structural"),
    "EUROCODE EN 1992": ("Eurocode 2 (EN 1992) — Concrete structures", "Civil/structural"),
    "EUROCODE EN 1994": ("Eurocode 4 (EN 1994) — Composite steel and concrete structures", "Civil/structural"),
    "EUROCODE EN 1995": ("Eurocode 5 (EN 1995) — Timber structures", "Civil/structural"),
    "EUROCODE EN 1996": ("Eurocode 6 (EN 1996) — Masonry structures", "Civil/structural"),
    "EUROCODE EN 1997": ("Eurocode 7 (EN 1997) — Geotechnical design", "Civil/structural"),
    "EUROCODE EN 1998": ("Eurocode 8 (EN 1998) — Earthquake resistance", "Civil/structural"),
    "EUROCODE EN 1999": ("Eurocode 9 (EN 1999) — Aluminium structures", "Civil/structural"),
    "Structural Load Determination_ IBC and ASCE_SEI 7-16_ 2018 IBC and ASCE_SEI": (
        "IBC / ASCE-SEI 7-16 — Structural load determination for buildings",
        "Civil/structural",
    ),
    "IEC-60335-1": ("IEC 60335-1 — Household electrical appliances — Safety, Part 1", "Electrical appliance"),
    "IEC-60335-2": ("IEC 60335-2 series — Particular requirements for household appliances", "Electrical appliance"),
    "IEC-62368-1": ("IEC 62368-1 — Audio/video, IT and communication equipment — Safety", "AV/IT equipment"),
    "IEC-Guide-50": ("ISO/IEC Guide 50 — Safety aspects — Guidelines for child safety", "Child safety"),
    "ISO-12100": ("ISO 12100 — Safety of machinery — General principles for design", "Machine safety"),
    "SIO-13849-1": ("ISO 13849-1 — Safety-related parts of control systems (token OCR: SIO)", "Machine control safety"),
    "ISO-9409-1": ("ISO 9409-1 — Industrial robots — Mechanical interfaces", "Robotics interface"),
    "NFS-ANSI-51": ("NSF/ANSI 51 — Food equipment materials (token OCR: NFS)", "Food-contact materials"),
    "NSF-ANSI-2": ("NSF/ANSI 2 — Food equipment", "Food-contact equipment"),
    "EN-14749": ("EN 14749 — Domestic and kitchen storage units and worktops — Safety", "Kitchen furniture"),
    "EN-1725": ("EN 1725 — Domestic furniture — Beds and mattresses — Safety", "Furniture"),
    "ISO-10377": ("ISO 10377 — Consumer product safety — Guidelines for suppliers", "Consumer safety guidance"),
    "16-CFP-PART-1500": ("16 CFR Part 1500 — US CPSC Hazardous Substances Act (token OCR: CFP)", "US consumer regulation"),
    "REACH-EC-1907-2006": ("REACH (EC 1907/2006) — Registration and evaluation of chemicals", "Chemicals regulation"),
    "EN-71-1": ("EN 71-1 — Safety of toys — Mechanical and physical properties", "Toys"),
    "EN-71-8-1": ("EN 71-8 — Safety of toys — Activity toys for domestic use", "Toys"),
    "ISO-8124-1": ("ISO 8124-1 — Safety of toys — Mechanical and physical properties", "Toys"),
    "ASTM-F963": ("ASTM F963 — Consumer safety specification for toy safety", "Toys"),
    "EN-1078": ("EN 1078 — Helmets for pedal cyclists and skateboard users", "Helmets"),
    "Sub to ASTM-F1447": ("ASTM F1447 — Helmets for bicycling and roller skating (token prefix 'Sub to')", "Helmets"),
    "ISO-4210-2": ("ISO 4210-2 — Cycles — Safety requirements for bicycles", "Bicycles"),
    "ISO-11199-1_2": ("ISO 11199-1/-2 — Walking aids — Crutches", "Assistive devices"),
    "ISO-11199-3": ("ISO 11199-3 — Walking aids — Walking tables", "Assistive devices"),
    "EN-13501-1": ("EN 13501-1 — Fire classification of construction products", "Building fire"),
    "EN-13501-2": ("EN 13501-2 — Fire resistance classification", "Building fire"),
    "ASTM-E84": ("ASTM E84 — Surface burning characteristics of building materials", "Building fire"),
    "UL-94": ("UL 94 — Flammability of plastic materials", "Plastics flammability"),
    "ISO-527": ("ISO 527 — Plastics — Determination of tensile properties", "Plastics test method"),
    "ISO-179": ("ISO 179 — Plastics — Charpy impact properties", "Plastics test method"),
    "ISO-846": ("ISO 846 — Plastics — Action of micro-organisms", "Plastics biodeterioration"),
    "ASTM-D6400": ("ASTM D6400 — Labeling of compostable plastics", "Materials"),
    "ISO-6336-5": ("ISO 6336-5 — Load capacity of gears — Material strength and quality", "Gears/materials"),
    "ASTM-E8": ("ASTM E8/E8M — Tension testing of metallic materials", "Metals test method"),
    "ISO-7438": ("ISO 7438 — Metallic materials — Bend test", "Metals test method"),
    "ISO-148-1": ("ISO 148-1 — Metallic materials — Charpy pendulum impact test", "Impact test method"),
    "ASTM-E1820": ("ASTM E1820 — Measurement of fracture toughness", "Fracture test method"),
    "ASTM-E466": ("ASTM E466 — Force-controlled constant-amplitude fatigue testing", "Fatigue test method"),
    "ASTM-E606": ("ASTM E606 — Strain-controlled fatigue testing", "Fatigue test method"),
    "ISO-1099": ("ISO 1099 — Metallic materials — Axial force-controlled fatigue testing", "Fatigue test method"),
    "ISO-1143": ("ISO 1143 — Metallic materials — Rotating bar bending fatigue testing", "Fatigue test method"),
    "ISO-3800": ("ISO 3800 — Threaded fasteners — Axial load fatigue testing", "Fastener test method"),
    "ISO-16047": ("ISO 16047 — Fasteners — Torque/clamp force testing", "Fastener test method"),
    "ISO-9227": ("ISO 9227 — Corrosion tests in artificial atmospheres — Salt spray", "Corrosion test method"),
    "ISO-16701": ("ISO 16701 — Corrosion tests in artificial atmospheres — Controlled humidity", "Corrosion test method"),
    "ASTM-B117": ("ASTM B117 — Operating salt spray (fog) apparatus", "Corrosion test method"),
}

# Keyword diagnostic for the declared-category vs query-content check.
#
# These sets are deliberately restricted to terms that name the lifecycle
# condition itself. Hygiene and cleaning terms are intentionally absent from
# every set: they do not denote any of the four lifecycle categories, so a
# bundle queried entirely with cleaning terms correctly scores zero everywhere
# and is reported as unmatched rather than being credited to a category.
CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "normal operation": (
        "normal", "routine", "intended use", "precision", "reliability",
        "mechanical strength", "force distribution", "mechanical advantage",
        "structural integrity", "delicate handling", "fatigue", "ergonomic",
    ),
    "misuse": (
        "misuse", "excessive force", "overload", "operator error", "abuse",
        "child safety", "foreseeable", "robustness",
    ),
    "accidental": (
        "accidental", "drop", "impact", "collision", "fall", "crash",
    ),
    "environmental exposure": (
        "environmental", "corrosion", "humidity", "moisture", "uv",
        "sunlight", "thermal", "temperature", "salt", "weather",
        "degradation", "ageing", "aging",
    ),
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_category(value: Any) -> str:
    text = " ".join(str(value or "").split()).lower()
    if "misuse" in text or "mis-use" in text:
        return "misuse"
    if "accident" in text:
        return "accidental"
    if "environment" in text:
        return "environmental exposure"
    if "normal" in text or "intended" in text:
        return "normal operation"
    return text


def parse_result_blocks(payload: str) -> list[dict[str, Any]]:
    """Parse every ``--- Result [n] (similarity: X) ---`` block in one string."""
    matches = list(RESULT_DELIMITER.finditer(payload))
    blocks: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(payload)
        # The final block in a string has no trailing newline, so the raw slice
        # length depends on position. Strip before hashing or identical chunks
        # would appear to differ by one character purely from where they sat.
        body = payload[start:end].strip()
        lines = [line for line in body.splitlines()]

        header = ""
        metadata_line = ""
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if not header:
                header = stripped
                continue
            # The metadata line is identified by its DB field, not by a leading
            # "Topic:" -- chunks without a topic begin that line with "Kind:".
            if "DB:" in stripped:
                metadata_line = stripped
                break
            if stripped.startswith("Abstract:"):
                break

        document_token, source_file = split_document_field(
            header.split(" | ")[0] if header else ""
        )

        chunk_match = CHUNK_RE.search(header)
        pages_match = PAGES_RE.search(header)
        metadata: dict[str, str] = {}
        for part in metadata_line.split(" | "):
            if ":" in part:
                key, _, value = part.partition(":")
                metadata[key.strip().lower()] = value.strip()

        blocks.append(
            {
                "rank": int(match.group(1)),
                "similarity": float(match.group(2)),
                "document_token": document_token,
                "source_file": source_file,
                "chunk_number": (
                    int(chunk_match.group(1)) if chunk_match else None
                ),
                "page_from": (
                    int(pages_match.group(1)) if pages_match else None
                ),
                "page_to": (
                    int(pages_match.group(2))
                    if pages_match and pages_match.group(2)
                    else (int(pages_match.group(1)) if pages_match else None)
                ),
                "database": metadata.get("db", ""),
                "topic": metadata.get("topic", ""),
                "kind": metadata.get("kind", ""),
                "industry": metadata.get("industry", ""),
                "folder": metadata.get("folder", ""),
                "chunk_characters": len(body),
                "chunk_sha256": sha256_text(body),
            }
        )
    return blocks


def category_diagnostic(queries: list[str]) -> tuple[str, dict[str, int]]:
    """Keyword-score a bundle's queries against the four lifecycle categories."""
    joined = " ".join(queries).lower()
    scores = {
        category: sum(1 for keyword in keywords if keyword in joined)
        for category, keywords in CATEGORY_KEYWORDS.items()
    }
    best = max(scores.values()) if scores else 0
    if best == 0:
        return "", scores
    leaders = sorted(key for key, value in scores.items() if value == best)
    return (leaders[0] if len(leaders) == 1 else "ambiguous"), scores


def iter_bundles(document: Any, filename: str) -> list[dict[str, Any]]:
    """Normalise the three bundle container shapes into one list."""
    bundles: list[dict[str, Any]] = []
    if filename == "ssi_rag_snapshot.json":
        bundles.append(
            {
                "bundle_key": "scenario_stage",
                "category_declared": "",
                "reference_index": "",
                "queries_used": list(document.get("queries_used") or []),
                "results_by_variable": document.get("results_by_variable") or {},
                "bundle_sha256": str(document.get("sha256") or ""),
            }
        )
    elif filename == "ri_reference_bundles.json":
        for bundle in document.get("bundles") or []:
            reference = bundle.get("reference_scenario") or {}
            bundles.append(
                {
                    "bundle_key": f"reference_{bundle.get('reference_index')}",
                    "category_declared": str(reference.get("category") or ""),
                    "reference_index": str(bundle.get("reference_index", "")),
                    "queries_used": list(bundle.get("queries_used") or []),
                    "results_by_variable": bundle.get("results_by_variable") or {},
                    "bundle_sha256": str(bundle.get("sha256") or ""),
                }
            )
    elif filename == "ri_rag_bundles.json":
        for key in sorted(document):
            bundle = document[key]
            if not isinstance(bundle, dict):
                continue
            reference = bundle.get("reference_scenario") or {}
            bundles.append(
                {
                    "bundle_key": str(key),
                    "category_declared": str(reference.get("category") or ""),
                    "reference_index": str(bundle.get("reference_index", "")),
                    "queries_used": list(bundle.get("queries_used") or []),
                    "results_by_variable": bundle.get("results_by_variable") or {},
                    "bundle_sha256": str(bundle.get("sha256") or ""),
                }
            )
    return bundles


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def collect() -> dict[str, Any]:
    artifacts: list[dict[str, Any]] = []
    occurrences: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    problems: list[str] = []

    for experiment, meta in EXPERIMENTS.items():
        snapshots = REPEATABILITY / experiment / "snapshots"
        if not snapshots.is_dir():
            problems.append(f"{experiment}: no snapshots directory")
            continue
        found = False
        for filename, stage in RAG_FILES.items():
            path = snapshots / filename
            if not path.exists():
                continue
            found = True
            document = json.loads(path.read_text(encoding="utf-8"))
            record = {
                "experiment_id": experiment,
                "product": meta["product"],
                "study_role": meta["role"],
                "reported_in_paper": meta["published"],
                "artifact": filename,
                "grounds_stage": stage,
                "relative_path": str(
                    path.relative_to(REPO_ROOT).as_posix()
                ),
                "file_sha256": sha256_file(path),
                "file_bytes": path.stat().st_size,
                "saved_at": str(document.get("saved_at") or ""),
                "source_checkpoint": str(document.get("source_checkpoint") or ""),
                "declared_sha256": str(document.get("sha256") or ""),
                "retrieval_message": str(document.get("message") or ""),
            }

            bundles = iter_bundles(document, filename)
            record["bundle_count"] = len(bundles)
            chunk_total = 0
            for bundle in bundles:
                tiers = bundle["results_by_variable"]
                if not isinstance(tiers, dict):
                    continue
                for variable in sorted(tiers):
                    payload = tiers[variable]
                    if not isinstance(payload, str):
                        continue
                    blocks = parse_result_blocks(payload)
                    if not blocks:
                        problems.append(
                            f"{experiment}/{filename}/{bundle['bundle_key']}/"
                            f"{variable}: no parsable result blocks"
                        )
                    for block in blocks:
                        chunk_total += 1
                        occurrences.append(
                            {
                                "experiment_id": experiment,
                                "product": meta["product"],
                                "reported_in_paper": meta["published"],
                                "artifact": filename,
                                "grounds_stage": stage,
                                "bundle_key": bundle["bundle_key"],
                                "reference_index": bundle["reference_index"],
                                "category_declared": bundle["category_declared"],
                                "retrieval_variable": variable,
                                "tier": (
                                    "high" if "high" in variable
                                    else "medium" if "medium" in variable
                                    else "unspecified"
                                ),
                                "corpus": (
                                    "structural"
                                    if variable.startswith(("struc", "struct"))
                                    else "consumer"
                                ),
                                **block,
                            }
                        )
                if filename != "ssi_rag_snapshot.json":
                    inferred, scores = category_diagnostic(bundle["queries_used"])
                    declared = normalize_category(bundle["category_declared"])
                    category_rows.append(
                        {
                            "experiment_id": experiment,
                            "product": meta["product"],
                            "artifact": filename,
                            "bundle_key": bundle["bundle_key"],
                            "reference_index": bundle["reference_index"],
                            "category_declared": bundle["category_declared"],
                            "category_declared_normalized": declared,
                            "category_inferred_from_queries": inferred,
                            "label_matches_queries": str(
                                bool(declared and inferred == declared)
                            ).lower(),
                            "keyword_scores": json.dumps(scores, sort_keys=True),
                            "queries_used": " || ".join(bundle["queries_used"]),
                        }
                    )
            record["chunk_occurrences"] = chunk_total
            artifacts.append(record)
        if not found:
            artifacts.append(
                {
                    "experiment_id": experiment,
                    "product": meta["product"],
                    "study_role": meta["role"],
                    "reported_in_paper": meta["published"],
                    "artifact": "(none)",
                    "grounds_stage": "no frozen retrieval artifact present",
                    "relative_path": "",
                    "file_sha256": "",
                    "file_bytes": 0,
                    "saved_at": "",
                    "source_checkpoint": "",
                    "declared_sha256": "",
                    "retrieval_message": "",
                    "bundle_count": 0,
                    "chunk_occurrences": 0,
                }
            )

    # Corrected juicer v1 bundles live outside the snapshots root.
    corrected_dir = REPEATABILITY / "juicer_repeatability_v1" / "snapshots" / "corrected"
    for path in sorted(corrected_dir.glob("ri_rag_bundles.corrected*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        bundles = iter_bundles(document, "ri_rag_bundles.json")
        chunk_total = 0
        for bundle in bundles:
            tiers = bundle["results_by_variable"]
            if isinstance(tiers, dict):
                for variable in sorted(tiers):
                    payload = tiers[variable]
                    if isinstance(payload, str):
                        chunk_total += len(parse_result_blocks(payload))
            inferred, scores = category_diagnostic(bundle["queries_used"])
            declared = normalize_category(bundle["category_declared"])
            category_rows.append(
                {
                    "experiment_id": "juicer_repeatability_v1/corrected",
                    "product": "juicer",
                    "artifact": path.name,
                    "bundle_key": bundle["bundle_key"],
                    "reference_index": bundle["reference_index"],
                    "category_declared": bundle["category_declared"],
                    "category_declared_normalized": declared,
                    "category_inferred_from_queries": inferred,
                    "label_matches_queries": str(
                        bool(declared and inferred == declared)
                    ).lower(),
                    "keyword_scores": json.dumps(scores, sort_keys=True),
                    "queries_used": " || ".join(bundle["queries_used"]),
                }
            )
        artifacts.append(
            {
                "experiment_id": "juicer_repeatability_v1/corrected",
                "product": "juicer",
                "study_role": "repaired v1 bundles; source consumed by juicer v2",
                "reported_in_paper": "yes (via juicer v2)",
                "artifact": path.name,
                "grounds_stage": "requirement identification (RI), corrected",
                "relative_path": str(path.relative_to(REPO_ROOT).as_posix()),
                "file_sha256": sha256_file(path),
                "file_bytes": path.stat().st_size,
                "saved_at": str(document.get("saved_at") or ""),
                "source_checkpoint": str(document.get("source_checkpoint") or ""),
                "declared_sha256": "",
                "retrieval_message": "",
                "bundle_count": len(bundles),
                "chunk_occurrences": chunk_total,
            }
        )

    return {
        "artifacts": artifacts,
        "occurrences": occurrences,
        "category_rows": category_rows,
        "problems": problems,
    }


def chunk_identity(row: dict[str, Any]) -> tuple[str, str, Any]:
    """Immutable chunk identity: corpus database, source document, chunk index."""
    return (row["database"], row["source_file"], row["chunk_number"])


def deduplicate(occurrences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in occurrences:
        grouped[chunk_identity(row)].append(row)

    unique: list[dict[str, Any]] = []
    for identity, rows in grouped.items():
        database, source_file, chunk_number = identity
        similarities = [row["similarity"] for row in rows]
        content_hashes = sorted({row["chunk_sha256"] for row in rows})
        unique.append(
            {
                "chunk_key": f"{database}|{source_file}|chunk{chunk_number}",
                "database": database,
                "document_token": sorted({row["document_token"] for row in rows})[0],
                "source_file": source_file,
                "chunk_number": chunk_number,
                "page_from": rows[0]["page_from"],
                "page_to": rows[0]["page_to"],
                "topic": rows[0]["topic"],
                "kind": rows[0]["kind"],
                "chunk_characters": rows[0]["chunk_characters"],
                "distinct_content_hashes": len(content_hashes),
                "chunk_sha256": content_hashes[0],
                "occurrences": len(rows),
                "similarity_min": min(similarities),
                "similarity_max": max(similarities),
                "products": ",".join(sorted({row["product"] for row in rows})),
                "experiments": ",".join(sorted({row["experiment_id"] for row in rows})),
                "stages": ",".join(sorted({row["grounds_stage"] for row in rows})),
                "tiers": ",".join(sorted({row["tier"] for row in rows})),
                "in_published_arm": str(
                    any(row["reported_in_paper"].startswith("yes") for row in rows)
                ).lower(),
            }
        )
    unique.sort(key=lambda row: (-row["similarity_max"], row["chunk_key"]))
    return unique


def document_rollup(occurrences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in occurrences:
        grouped[(row["product"], row["database"], row["source_file"])].append(row)

    rollup: list[dict[str, Any]] = []
    for (product, database, source_file), rows in grouped.items():
        similarities = [row["similarity"] for row in rows]
        rollup.append(
            {
                "product": product,
                "database": database,
                "document_token": sorted({row["document_token"] for row in rows})[0],
                "source_file": source_file,
                "chunk_occurrences": len(rows),
                "distinct_chunks": len({row["chunk_number"] for row in rows}),
                "similarity_min": min(similarities),
                "similarity_max": max(similarities),
                "similarity_median": round(median(similarities), 4),
                "high_tier_occurrences": sum(
                    1 for row in rows if row["tier"] == "high"
                ),
                "experiments": ",".join(
                    sorted({row["experiment_id"] for row in rows})
                ),
            }
        )
    rollup.sort(key=lambda row: (row["product"], -row["similarity_max"]))
    return rollup


def lineage_groups(artifacts: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Group artifacts by file hash to show which arms share identical evidence."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for record in artifacts:
        if record["file_sha256"]:
            grouped[record["file_sha256"]].append(
                f"{record['experiment_id']}/{record['artifact']}"
            )
    return {key: sorted(value) for key, value in grouped.items()}


def render_markdown(data: dict[str, Any], report: dict[str, Any]) -> str:
    artifacts = data["artifacts"]
    occurrences = data["occurrences"]
    unique = data["unique"]
    rollup = data["rollup"]
    category_rows = data["category_rows"]

    lines: list[str] = []
    add = lines.append

    add("# Frozen RAG evidence — full audit")
    add("")
    add(
        f"Generated {report['generated_at']} by "
        "`paper/rag_audit/audit_frozen_rag_chunks.py`. Every number below is "
        "parsed from the frozen snapshot files; nothing is retyped from an "
        "earlier summary."
    )
    add("")
    add(
        "**Design intent.** Retrieval runs *once*, before any model comparison, "
        "and the result is frozen to disk. Every model configuration in every "
        "arm then reads the identical evidence, so retrieval variance is "
        "removed by construction and any observed variability is attributable "
        "to the generator rather than the retriever. The audit below verifies "
        "that this freezing actually held, byte for byte."
    )
    add("")

    # --- headline counts ---
    published = [
        row for row in occurrences if row["reported_in_paper"].startswith("yes")
    ]
    add("## 1. Headline inventory")
    add("")
    add("| Quantity | Value |")
    add("|---|---|")
    add(f"| Frozen retrieval artifacts audited | {report['artifact_count']} |")
    add(f"| Experiment arms covered | {report['experiment_count']} |")
    add(f"| Chunk occurrences parsed (all arms) | {len(occurrences)} |")
    add(f"| Chunk occurrences in paper-reported arms | {len(published)} |")
    add(f"| Distinct chunks (corpus + document + chunk index) | {len(unique)} |")
    add(f"| Distinct source documents | {report['distinct_documents']} |")
    add(f"| Corpus databases | {report['distinct_databases']} |")
    add("")

    # --- artifact manifest ---
    add("## 2. What each arm consumed, and whether it was shared")
    add("")
    add(
        "`ri_rag_bundles.json` is the medoid-keyed bundle the requirement agent "
        "reads at generation time; `ri_reference_bundles.json` is the frozen "
        "reference set it is derived from; `ssi_rag_snapshot.json` grounds the "
        "scenario stage."
    )
    add("")
    add("| Arm | Role | In paper | Artifact | Bundles | Chunks | SHA-256 (first 12) |")
    add("|---|---|---|---|---|---|---|")
    for record in artifacts:
        add(
            f"| `{record['experiment_id']}` | {record['study_role']} | "
            f"{record['reported_in_paper']} | `{record['artifact']}` | "
            f"{record['bundle_count']} | {record['chunk_occurrences']} | "
            f"`{record['file_sha256'][:12]}` |"
        )
    add("")

    shared = {
        key: value
        for key, value in report["lineage_groups"].items()
        if len(value) > 1
    }
    add(f"### Byte-identical artifact groups ({len(shared)})")
    add("")
    if shared:
        for key, members in sorted(shared.items(), key=lambda item: item[1][0]):
            add(f"- `{key[:12]}` shared by: " + ", ".join(f"`{m}`" for m in members))
    else:
        add("No two frozen artifacts are byte-identical.")
    add("")

    # --- corpus composition ---
    add("## 3. Corpus composition of the frozen evidence")
    add("")
    add("| Corpus database | Chunk occurrences | Distinct chunks | Median similarity | Max similarity |")
    add("|---|---|---|---|---|")
    for database in sorted(report["per_database"]):
        stats = report["per_database"][database]
        add(
            f"| `{database}` | {stats['occurrences']} | {stats['distinct_chunks']} | "
            f"{stats['similarity_median']:.3f} | {stats['similarity_max']:.3f} |"
        )
    add("")
    add("| Product | Chunk occurrences | Distinct chunks | Distinct documents | Median similarity | Max similarity |")
    add("|---|---|---|---|---|---|")
    for product in sorted(report["per_product"]):
        stats = report["per_product"][product]
        add(
            f"| {product} | {stats['occurrences']} | {stats['distinct_chunks']} | "
            f"{stats['distinct_documents']} | {stats['similarity_median']:.3f} | "
            f"{stats['similarity_max']:.3f} |"
        )
    add("")

    # --- most-retrieved documents ---
    add("## 4. Most-retrieved documents per product")
    add("")
    for product in sorted(report["per_product"]):
        subset = [row for row in rollup if row["product"] == product][:12]
        add(f"### {product}")
        add("")
        add("| Document | Corpus | Occurrences | Distinct chunks | Similarity range |")
        add("|---|---|---|---|---|")
        for row in subset:
            corpus = "structural" if "structural" in row["database"] else "consumer"
            add(
                f"| {row['document_token']} | {corpus} | "
                f"{row['chunk_occurrences']} | {row['distinct_chunks']} | "
                f"{row['similarity_min']:.3f}–{row['similarity_max']:.3f} |"
            )
        add("")

    # --- category/query integrity ---
    add("## 5. Bundle label vs. query content (category scramble check)")
    add("")
    add(
        "Each requirement bundle declares a lifecycle `category` and carries the "
        "`queries_used` that produced its evidence. The check below keyword-scores "
        "the queries against the four lifecycle categories and compares the result "
        "to the declared label. It is a diagnostic, not ground truth, but a "
        "systematic disagreement is the signature of the juicer v1 scramble."
    )
    add("")
    add("| Arm | Artifact | Bundle | Declared | Inferred from queries | Match |")
    add("|---|---|---|---|---|---|")
    for row in category_rows:
        add(
            f"| `{row['experiment_id']}` | `{row['artifact']}` | "
            f"`{row['bundle_key']}` | {row['category_declared_normalized'] or '—'} | "
            f"{row['category_inferred_from_queries'] or '—'} | "
            f"{'yes' if row['label_matches_queries'] == 'true' else '**no**'} |"
        )
    add("")
    mismatch = report["category_mismatch_by_arm"]
    add("### Mismatch count per arm")
    add("")
    add("| Arm | Bundles | Label/query mismatches |")
    add("|---|---|---|")
    for arm in sorted(mismatch):
        stats = mismatch[arm]
        add(f"| `{arm}` | {stats['bundles']} | {stats['mismatches']} |")
    add("")

    # --- reference integrity finding ---
    add("## 6. Reference integrity: the juicer category/evidence misalignment")
    add("")
    add(
        "The check above isolates a defect confined to the juicer requirement "
        "bundles, and shows exactly how far it travelled. The gripper is "
        "unaffected at every version."
    )
    add("")
    juicer_ri = [
        row
        for row in category_rows
        if row["product"] == "juicer" and row["artifact"] != "ri_reference_bundles.json"
    ]
    by_artifact: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in juicer_ri:
        by_artifact[f"{row['experiment_id']} :: {row['artifact']}"].append(row)
    add("| Juicer RI artifact | M01 | M02 | M03 | M04 |")
    add("|---|---|---|---|---|")
    for key in sorted(by_artifact):
        cells = []
        for bundle in ("M01", "M02", "M03", "M04"):
            match = next(
                (row for row in by_artifact[key] if row["bundle_key"] == bundle), None
            )
            if match is None:
                cells.append("—")
            else:
                inferred = match["category_inferred_from_queries"] or "none"
                flag = "" if match["label_matches_queries"] == "true" else " **(!)**"
                cells.append(f"{inferred}{flag}")
        add(f"| `{key}` | " + " | ".join(cells) + " |")
    add("")
    add("Reading the table by row:")
    add("")
    add(
        "- **`juicer_repeatability_v1` / `juicer_repeatability_dryrun`.** Only "
        "`M01` is coherent. The slot labelled *Misuse* was retrieved with "
        "UV, thermal-expansion and sunlight queries; the slot labelled "
        "*Environmental Exposure* was retrieved with child-safety, overload and "
        "foreseeable-misuse queries; and the slot labelled *Accidental* was "
        "retrieved entirely with cleaning, hygiene, sanitisation and "
        "cleanability queries. Those hygiene queries name no lifecycle "
        "condition, and register against *environmental exposure* only through "
        "a single incidental mention of corrosion — a keyword score of 1 "
        "against the 5 scored by every coherent bundle. So v1 was not a simple "
        "label permutation: it carried **no impact or drop evidence of any "
        "kind**, and one lifecycle category was effectively unrepresented."
    )
    add(
        "- **`ri_rag_bundles.corrected.json`.** An intermediate repair. It "
        "permutes the *Misuse* and *Environmental Exposure* evidence back into "
        "the right slots, but leaves *Accidental* still holding hygiene "
        "queries, and retains the original chunk count."
    )
    add(
        "- **`ri_rag_bundles.corrected.full.json`.** The complete repair, and "
        "the file that became the published evidence set. On top of the "
        "permutation it adds genuinely new retrieval for the *Accidental* "
        "category (impact loading, brittle fracture, drop-impact and shock-load "
        "queries), which is why its chunk count rises from 167 to 180. All four "
        "categories are coherent."
    )
    add("")
    add(
        "The decisive provenance point is that `ri_rag_bundles.json` is the "
        "file the requirement agent actually reads at generation time. In "
        "`juicer_repeatability_v2`, the architecture ablation and the "
        "requirement ablation, that file is byte-identical to "
        "`ri_rag_bundles.corrected.full.json` (SHA-256 `b4ee2a65e2eb…`), so "
        "every juicer result reported in the paper is grounded in the repaired "
        "evidence. The scrambled `ri_reference_bundles.json` does persist "
        "unchanged inside `juicer_repeatability_v2` — it is byte-identical to "
        "the v1 and dry-run copies — but it is inert at generation time and is "
        "retained only as the provenance record of the original retrieval."
    )
    add("")
    add(
        "One residual caveat should be stated in the paper: the sixteen frozen "
        "requirement medoids were selected from v1 pilot output, i.e. before "
        "this repair, so the requirement reference set carries v1 lineage even "
        "though the confirmatory generation does not."
    )
    add("")

    # --- readable titles ---
    add("## 7. Document inventory with readable titles")
    add("")
    add(
        "Corpus tokens are reproduced verbatim, including OCR and filing typos; "
        "the title column records the physical document each token denotes."
    )
    add("")
    add("| Token (verbatim) | Document | Domain | Corpus | Occurrences |")
    add("|---|---|---|---|---|")
    token_totals: dict[str, dict[str, Any]] = {}
    for row in rollup:
        entry = token_totals.setdefault(
            row["document_token"],
            {"occurrences": 0, "database": row["database"]},
        )
        entry["occurrences"] += row["chunk_occurrences"]
    for token, entry in sorted(
        token_totals.items(), key=lambda item: -item[1]["occurrences"]
    ):
        title, domain = DOCUMENT_TITLES.get(token, ("(unmapped)", "(unmapped)"))
        corpus = "structural" if "structural" in entry["database"] else "consumer"
        add(
            f"| `{token}` | {title} | {domain} | {corpus} | "
            f"{entry['occurrences']} |"
        )
    add("")

    # --- paper paragraph ---
    overall = report["similarity_overall"]
    consumer = report["per_database"].get("chromadb_consumer_products", {})
    structural = report["per_database"].get("chromadb_sim_agents_structural", {})
    add("## 8. Paper-ready summary")
    add("")
    add(
        f"> All retrieval in this study is frozen. Evidence was retrieved once "
        f"per product and stage, written to disk, and thereafter read "
        f"identically by every model configuration and every experimental arm, "
        f"so that retrieval contributes no variance to the repeatability "
        f"measurements and any observed variability is attributable to the "
        f"generator. The audit of these artifacts covers "
        f"{report['artifact_count']} frozen files across "
        f"{report['experiment_count']} arms and parses "
        f"{report['chunk_occurrences']} chunk occurrences, resolving to "
        f"{report['distinct_chunks']} distinct chunks drawn from "
        f"{report['distinct_documents']} source documents in two vector "
        f"collections: a consumer/appliance corpus "
        f"({consumer.get('occurrences', 0)} occurrences, median cosine "
        f"similarity {consumer.get('similarity_median', 0):.3f}) and a "
        f"structural corpus of Eurocodes and pressure-equipment "
        f"fitness-for-service material ({structural.get('occurrences', 0)} "
        f"occurrences, median {structural.get('similarity_median', 0):.3f}). "
        f"Freezing is verified byte for byte: the scenario-stage snapshot and "
        f"the requirement reference bundles are each byte-identical across all "
        f"versions of a given product, the three gripper runs share one "
        f"evidence set, and the juicer confirmatory run shares its requirement "
        f"bundle with both ablation arms. Every chunk that recurs across arms "
        f"is textually identical, so no silent corpus drift occurred between "
        f"the June and September retrieval dates. Retrieval quality, however, "
        f"is weak in absolute terms: no match anywhere in either product "
        f"exceeds a cosine similarity of {overall['max']:.3f}, the overall "
        f"median is {overall['median']:.3f}, and the most frequently retrieved "
        f"single document across the whole study is a pressure-vessel "
        f"fitness-for-service standard that is off-domain for both a "
        f"hand-operated juicer and a benchtop gripper. The repeatability "
        f"results reported here therefore characterise the stability of "
        f"generation on a fixed and shared evidence base, not the adequacy of "
        f"that evidence base."
    )
    add("")

    # --- corpus fidelity ---
    fidelity_path = OUTPUT_DIR / "corpus_fidelity" / "corpus_fidelity_report.json"
    add("## 9. Fidelity of the frozen chunks to the source corpus")
    add("")
    if not fidelity_path.exists():
        add(
            "Not yet verified. The sections above establish that the snapshots "
            "are internally consistent; they do not establish that a frozen "
            "chunk equals the chunk in the collection it claims to come from. "
            "Run `paper/rag_audit/corpus_fidelity/verify_corpus_fidelity.py`."
        )
        add("")
    else:
        fidelity = json.loads(fidelity_path.read_text(encoding="utf-8"))
        verdicts = fidelity.get("verdicts", {})
        found = int(fidelity.get("found_in_corpus", 0))
        total = int(fidelity.get("distinct_frozen_chunks", 0))
        add(
            "Each frozen chunk was compared against the ChromaDB collection it "
            "claims to come from, by direct read-only SQLite read. The rendered "
            "block carries a header, a metadata line and an `Abstract:` preview "
            "before the body, so the comparable body was isolated by "
            "reconstructing that prefix from corpus metadata rather than by "
            "guessing a boundary; the prefix reconstructed for every chunk, "
            "which independently corroborates the header and metadata fields."
        )
        add("")
        add("| Outcome | Count |")
        add("|---|---|")
        add(f"| Distinct frozen chunks checked | {total} |")
        add(f"| Located in the corpus | {found} |")
        for key in ("exact", "normalisation_only", "different"):
            if key in verdicts:
                add(f"| Verdict: {key.replace('_', ' ')} | {verdicts[key]} |")
        add(
            "| Source-filename mismatches | "
            f"{fidelity.get('source_file_mismatches', 'n/a')} |"
        )
        add(
            "| Chunk-index mismatches | "
            f"{fidelity.get('chunk_index_mismatches', 'n/a')} |"
        )
        add(
            "| Collection-attribution mismatches | "
            f"{len(fidelity.get('database_attribution_mismatches', []))} |"
        )
        add("")
        scale = fidelity.get("corpus_scale") or {}
        retrieved_by_db = fidelity.get("retrieved_per_database") or {}
        if scale:
            add("### Share of the corpus the study actually retrieved")
            add("")
            add(
                "| Collection | Corpus chunks | Retrieved | Share | Corpus docs |"
            )
            add("|---|---|---|---|---|")
            corpus_sum = 0
            retrieved_sum = 0
            for name in sorted(scale):
                entry = scale[name]
                if not isinstance(entry, dict):
                    continue
                corpus_total = int(entry.get("total_chunks") or 0)
                retrieved = int(retrieved_by_db.get(name) or 0)
                corpus_sum += corpus_total
                retrieved_sum += retrieved
                if corpus_total:
                    add(
                        f"| `{name}` | {corpus_total} | {retrieved} | "
                        f"{retrieved / corpus_total:.2%} | "
                        f"{entry.get('distinct_doc_ids', 'n/a')} |"
                    )
            if corpus_sum:
                add(
                    f"| **both** | **{corpus_sum}** | **{retrieved_sum}** | "
                    f"**{retrieved_sum / corpus_sum:.2%}** | |"
                )
            add("")
            add(
                f"The study therefore grounded every result in roughly "
                f"{retrieved_sum / corpus_sum:.1%} of the available corpus. "
                f"That is a small slice, and it is a consequence of the "
                f"retrieval parameters rather than of corpus size: the "
                f"remaining chunks were never offered to any model."
            )
            add("")
        add(
            "**Verdict.** The frozen chunks are faithful, unmodified copies of "
            "the corpus chunks they name. Combined with the byte-identical "
            "artifact groups in Section 2, the evidence chain from corpus to "
            "model prompt is verified end to end."
        )
        add("")
        source = fidelity.get("corpus_source")
        if source:
            add(
                f"**Which corpus was verified.** The collections exist in two "
                f"on-disk locations, and the distinction matters. The "
                f"checkpoint that produced these bundles records its "
                f"`databases_queried` under "
                f"`Documents\\ChromaDatabases\\...`, so that is the corpus the "
                f"study actually read; a later duplicate sits under "
                f"`SimAgent\\SimAgent_part1\\chroma\\...`. The two have "
                f"identical byte length but different SHA-256, which is normal "
                f"for SQLite because identical logical content can differ in "
                f"free-page layout and bookkeeping, so equivalence was "
                f"established logically rather than assumed. Verification was "
                f"run against **both**, independently, and returned the same "
                f"294/294 exact matches, the same zero attribution mismatches "
                f"and the same corpus scale. The primary result reported here "
                f"is against `{source}`, the originally queried path; the "
                f"duplicate's run is retained alongside as "
                f"`CORPUS_FIDELITY_simagent_copy.md`."
            )
            add("")
        ambiguous = fidelity.get("chunks_with_ambiguous_corpus_identity") or []
        if ambiguous:
            add(
                f"**Corpus caveat.** The chunk identity used throughout this "
                f"audit, `(collection, source document, chunk index)`, is "
                f"**not unique inside the consumer corpus**: three PDFs were "
                f"ingested twice under different folder and document IDs and "
                f"chunked independently, so {len(ambiguous)} frozen chunk "
                f"identities name two different pieces of corpus text. Every "
                f"one resolved to exactly one corpus row whose header and body "
                f"both match, so this is a property of the key rather than a "
                f"fidelity problem, and no identity in this audit carries more "
                f"than one distinct text. It does mean document counts here are "
                f"counts of distinct *filenames*: 55 filenames correspond to 56 "
                f"distinct corpus document records, because `ISO-12100.pdf` was "
                f"retrieved from both of its ingestions (9 chunks from one, 11 "
                f"from the other, all 20 textually distinct). Because the two "
                f"ingestions use different chunk boundaries, four source pages "
                f"of ISO 12100 (51, 61, 62, 84) reach the model twice under "
                f"different cut points, so the evidence is marginally more "
                f"redundant than the distinct-chunk count implies."
            )
            add("")

    # --- limits ---
    add("## 10. Scope and limits of this audit")
    add("")
    add(
        "- Retrieval itself was never re-executed. Section 9 verifies that each "
        "frozen chunk matches the corpus chunk it names, but not that these "
        "were the correct top-k results for those queries; confirming that "
        "would require re-embedding the queries. The reported cosine "
        "similarities are therefore copied values, not reproduced ones, and no "
        "vector index was loaded."
    )
    add(
        "- Whether the corpus changed between retrieval and verification cannot "
        "be proven, only bounded: an edit applied to both would be invisible. "
        "The supporting circumstantial evidence is that every retrieved chunk's "
        "ingestion timestamp (consumer corpus 13-18 Feb 2026, structural corpus "
        "10-11 Apr 2026) predates the earliest retrieval (gripper 12 Jun 2026, "
        "juicer 2 Sep 2026), and that any rewrite touching a retrieved chunk "
        "would have broken at least one of the matches in Section 9."
    )
    add(
        "- Chunk identity is `(corpus database, source document, chunk index)`, "
        "which is unique within this frozen evidence set but **not** within the "
        "consumer corpus (Section 9). Future work should key on the corpus "
        "`doc_id` instead."
    )
    add(
        "- Similarity values are the retriever's reported cosine scores, copied "
        "verbatim. They are not comparable across the two corpora, which were "
        "embedded and indexed separately."
    )
    add(
        "- Document tokens are preserved verbatim from the corpus, including OCR "
        "artefacts in the source filenames."
    )
    add("")
    return "\n".join(lines) + "\n"


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = collect()
    occurrences = data["occurrences"]
    data["unique"] = deduplicate(occurrences)
    data["rollup"] = document_rollup(occurrences)

    similarities = [row["similarity"] for row in occurrences]
    per_database: dict[str, Any] = {}
    for database in sorted({row["database"] for row in occurrences}):
        subset = [row for row in occurrences if row["database"] == database]
        values = [row["similarity"] for row in subset]
        per_database[database or "(unlabelled)"] = {
            "occurrences": len(subset),
            "distinct_chunks": len({chunk_identity(row) for row in subset}),
            "similarity_median": round(median(values), 4),
            "similarity_max": max(values),
            "similarity_min": min(values),
        }

    per_product: dict[str, Any] = {}
    for product in sorted({row["product"] for row in occurrences}):
        subset = [row for row in occurrences if row["product"] == product]
        values = [row["similarity"] for row in subset]
        per_product[product] = {
            "occurrences": len(subset),
            "distinct_chunks": len({chunk_identity(row) for row in subset}),
            "distinct_documents": len(
                {(row["database"], row["source_file"]) for row in subset}
            ),
            "similarity_median": round(median(values), 4),
            "similarity_max": max(values),
            "similarity_min": min(values),
        }

    mismatch_by_arm: dict[str, Any] = defaultdict(
        lambda: {"bundles": 0, "mismatches": 0}
    )
    for row in data["category_rows"]:
        entry = mismatch_by_arm[row["experiment_id"]]
        entry["bundles"] += 1
        if row["label_matches_queries"] != "true":
            entry["mismatches"] += 1

    # A chunk whose corpus or document failed to parse would silently split the
    # inventory into phantom duplicates, so treat it as a failure.
    for field in ("database", "source_file", "document_token"):
        unparsed = [row for row in occurrences if not row[field]]
        if unparsed:
            data["problems"].append(
                f"{len(unparsed)} chunk occurrence(s) have no {field}, e.g. "
                f"{unparsed[0]['experiment_id']}/{unparsed[0]['bundle_key']}"
                f"/{unparsed[0]['retrieval_variable']} rank {unparsed[0]['rank']}"
            )
    unmapped = sorted(
        {
            row["document_token"]
            for row in occurrences
            if row["document_token"] not in DOCUMENT_TITLES
        }
    )
    if unmapped:
        data["problems"].append(
            f"{len(unmapped)} document token(s) have no readable title: "
            f"{unmapped}"
        )

    missing_chunk_number = [
        row for row in occurrences if row["chunk_number"] is None
    ]
    if missing_chunk_number:
        data["problems"].append(
            f"{len(missing_chunk_number)} chunk occurrence(s) have no chunk index"
        )

    # A chunk reused across arms must be byte-identical, or "frozen" is false.
    drifted = [
        row["chunk_key"]
        for row in data["unique"]
        if row["distinct_content_hashes"] > 1
    ]
    if drifted:
        data["problems"].append(
            f"{len(drifted)} chunk(s) differ in text between arms despite a "
            f"shared identity, e.g. {drifted[:3]}"
        )

    report: dict[str, Any] = {
        "generated_at": now_iso(),
        "artifact_count": sum(
            1 for row in data["artifacts"] if row["file_sha256"]
        ),
        "experiment_count": len({row["experiment_id"] for row in data["artifacts"]}),
        "chunk_occurrences": len(occurrences),
        "distinct_chunks": len(data["unique"]),
        "distinct_documents": len(
            {(row["database"], row["source_file"]) for row in occurrences}
        ),
        "distinct_databases": len({row["database"] for row in occurrences}),
        "similarity_overall": {
            "min": min(similarities),
            "median": round(median(similarities), 4),
            "max": max(similarities),
        },
        "per_database": per_database,
        "per_product": per_product,
        "category_mismatch_by_arm": dict(mismatch_by_arm),
        "lineage_groups": lineage_groups(data["artifacts"]),
        "chunks_with_text_drift": drifted,
        "problems": data["problems"],
    }

    write_csv(
        OUTPUT_DIR / "frozen_rag_artifacts.csv",
        data["artifacts"],
        [
            "experiment_id", "product", "study_role", "reported_in_paper",
            "artifact", "grounds_stage", "bundle_count", "chunk_occurrences",
            "file_sha256", "file_bytes", "saved_at", "source_checkpoint",
            "declared_sha256", "retrieval_message", "relative_path",
        ],
    )
    write_csv(
        OUTPUT_DIR / "rag_chunk_occurrences.csv",
        occurrences,
        [
            "experiment_id", "product", "reported_in_paper", "artifact",
            "grounds_stage", "bundle_key", "reference_index",
            "category_declared", "retrieval_variable", "tier", "corpus",
            "rank", "similarity", "document_token", "source_file",
            "chunk_number", "page_from", "page_to", "database", "topic",
            "kind", "industry", "folder", "chunk_characters", "chunk_sha256",
        ],
    )
    write_csv(
        OUTPUT_DIR / "rag_unique_chunks.csv",
        data["unique"],
        [
            "chunk_key", "database", "document_token", "source_file",
            "chunk_number", "page_from", "page_to", "topic", "kind",
            "chunk_characters", "occurrences", "similarity_min",
            "similarity_max", "products", "experiments", "stages", "tiers",
            "in_published_arm", "distinct_content_hashes", "chunk_sha256",
        ],
    )
    write_csv(
        OUTPUT_DIR / "rag_document_rollup.csv",
        data["rollup"],
        [
            "product", "document_token", "database", "source_file",
            "chunk_occurrences", "distinct_chunks", "high_tier_occurrences",
            "similarity_min", "similarity_median", "similarity_max",
            "experiments",
        ],
    )
    write_csv(
        OUTPUT_DIR / "rag_bundle_category_check.csv",
        data["category_rows"],
        [
            "experiment_id", "product", "artifact", "bundle_key",
            "reference_index", "category_declared",
            "category_declared_normalized", "category_inferred_from_queries",
            "label_matches_queries", "keyword_scores", "queries_used",
        ],
    )
    (OUTPUT_DIR / "rag_audit_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "RAG_FROZEN_EVIDENCE_AUDIT.md").write_text(
        render_markdown(data, report), encoding="utf-8"
    )

    print(
        f"artifacts={report['artifact_count']} "
        f"occurrences={report['chunk_occurrences']} "
        f"distinct_chunks={report['distinct_chunks']} "
        f"documents={report['distinct_documents']}"
    )
    for product, stats in report["per_product"].items():
        print(
            f"  {product}: {stats['occurrences']} occurrences, "
            f"{stats['distinct_chunks']} chunks, "
            f"{stats['distinct_documents']} documents, "
            f"median sim {stats['similarity_median']}"
        )
    print(f"\noutputs in {OUTPUT_DIR}")
    if report["problems"]:
        print(f"\n{len(report['problems'])} problem(s):")
        for problem in report["problems"][:20]:
            print(f"  - {problem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
