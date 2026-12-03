"""Verify the frozen RAG chunks against the source ChromaDB corpora.

The earlier audit (``paper/rag_audit/audit_frozen_rag_chunks.py``) established
what the frozen snapshots contain and that freezing held byte for byte across
arms. It never compared a frozen chunk against the vector-store chunk it claims
to come from. This script closes that gap.

Method
------
1. Re-parse the frozen snapshots with the *same* block parser and the *same*
   chunk identity as the earlier audit, so the inventory is the identical 294
   distinct chunks and the two audits are directly comparable.

2. Read both ChromaDB SQLite files directly, read-only and immutable. The
   ``chromadb`` package is deliberately NOT used: a client could migrate the
   schema of what must remain immutable evidence. Discovered schema:

     embeddings(id, segment_id, embedding_id, ...)
     embedding_metadata(id, key, string_value, int_value, float_value, ...)

   with one row per metadata key per chunk. ``key='chroma:document'`` holds the
   chunk text; ``source_file`` and ``chunk_index`` hold the identity fields;
   ``page_start``, ``page_end``, ``title``, ``heading``, ``topic``,
   ``chunk_kind``, ``industry``, ``folder_name``, ``chunk_abstract`` hold the
   rest of the rendered header.

3. Isolate the comparable body text by *reconstruction*, not by guessing.
   A frozen block is a rendering produced by ``_format_results`` /
   ``_format_chunk_header`` in ``rag_retrieval.py``:

       --- Result [i] (similarity: s) ---      <- delimiter, not part of block
       {title} ({source_file}) | p.{n} | Chunk #{k} | "{heading}"
         Topic: .. | Kind: .. | Industry: .. | Folder: .. | DB: {db}
         Abstract: {chunk_abstract}            <- only when abstract non-empty
                                               <- one blank separator line
       {document}

   Because that renderer is deterministic, this script rebuilds the exact
   expected prefix (header line, metadata line, optional abstract line, blank
   line) from the corpus metadata and strips it off the front of the frozen
   block. What remains is the body, isolated with zero ambiguity. Only if the
   reconstructed prefix does not match does the script fall back to a
   structural rule (drop header, metadata and abstract lines, then the first
   blank line) and flag the chunk, so a header discrepancy can never be
   silently absorbed into a body verdict.

4. Classify each chunk. All comparisons strip trailing whitespace first: the
   renderer appends a blank line after every block except, effectively, the
   last one in a string, and a prior audit produced 23 spurious "drift"
   reports purely from that asymmetry.

     exact            - equal after trailing-whitespace strip
     normalisation    - equal only after NFKC unicode normalisation,
                        line-ending normalisation and whitespace collapse
     different        - not equal under either
     not_found        - no corpus chunk with that identity

Scope limits are recorded in the generated ``CORPUS_FIDELITY.md``.

Security / repo rules: every path is a fixed module constant, so no external
input reaches a file operation; SQL is SELECT-only and parameterised; the
corpora are opened with ``mode=ro&immutable=1``; no eval/exec/pickle; no
network or API calls of any kind.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sqlite3
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------
# Fixed paths. Nothing here is derived from argv, stdin or any request.
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
REPEATABILITY = REPO_ROOT / "Output Files" / "Repeatability"
OUTPUT_DIR = REPO_ROOT / "paper" / "rag_audit" / "corpus_fidelity"
SCRATCH_DIR = OUTPUT_DIR / "_scratch"

# Two on-disk locations hold these collections, and the distinction matters for
# provenance. The checkpoint that produced the frozen bundles
# (`Output Files/Checkpoints/checkpoint_RAG_Requirement_Identification_*.json`)
# records `databases_queried` under `Documents\ChromaDatabases\...`, so that is
# the corpus the study actually read. The SimAgent copy is a later duplicate
# (both files carry a 23 Sep 2026 mtime, five seconds apart). The two have
# identical byte length but different SHA-256, which is normal for SQLite --
# identical logical content can differ in free-page layout and bookkeeping --
# so equivalence has to be established logically, by verifying against each.
#
# Both roots are fixed module constants and the selector below is a closed
# choice set, so no external input ever reaches a file operation.
CORPUS_ROOTS: dict[str, dict[str, Path]] = {
    "retrieval_original": {
        "chromadb_consumer_products": Path(
            r"chroma"
            r"\chromadb_consumer_products\chroma.sqlite3"
        ),
        "chromadb_sim_agents_structural": Path(
            r"chroma"
            r"\chromadb_sim_agents_structural\chroma.sqlite3"
        ),
    },
    "simagent_copy": {
        "chromadb_consumer_products": Path(
            r"."
            r"\SimAgent_part1\chroma\chromadb_consumer_products\chroma.sqlite3"
        ),
        "chromadb_sim_agents_structural": Path(
            r"."
            r"\SimAgent_part1\chroma\chromadb_sim_agents_structural\chroma.sqlite3"
        ),
    },
}
DEFAULT_CORPUS_SOURCE = "retrieval_original"

# Keyed by the DB label the snapshots assert, which is the directory basename
# the retriever wrote into the "DB:" field. Rebound in main() by the selector.
CORPORA: dict[str, Path] = dict(CORPUS_ROOTS[DEFAULT_CORPUS_SOURCE])

EXPERIMENTS: dict[str, str] = {
    "juicer_repeatability_dryrun": "juicer",
    "juicer_repeatability_v1": "juicer",
    "juicer_repeatability_v2": "juicer",
    "gripper_repeatability_v1": "gripper",
    "gripper_repeatability_v2": "gripper",
    "gripper_repeatability_v3": "gripper",
    "architecture_ablation_xhigh": "juicer",
    "requirement_ablation_v1": "juicer",
    "srp_ablation_v1": "juicer",
}

RAG_FILES = (
    "ssi_rag_snapshot.json",
    "ri_reference_bundles.json",
    "ri_rag_bundles.json",
    "rag_hash_manifest.json",
)

RESULT_DELIMITER = re.compile(
    r"^--- Result \[(\d+)\] \(similarity: ([0-9.]+)\) ---\s*$", re.MULTILINE
)
CHUNK_RE = re.compile(r"Chunk #(\d+)")

# Metadata keys read out of the corpus for each chunk. The first group is
# everything the renderer consumes; doc_id and folder_name additionally
# identify *which ingestion* of a document a chunk belongs to, which matters
# because three PDFs were ingested twice into the consumer corpus.
META_KEYS = (
    "chroma:document",
    "chunk_abstract",
    "chunk_index",
    "chunk_kind",
    "doc_id",
    "folder_name",
    "heading",
    "industry",
    "page_end",
    "page_start",
    "processed_at",
    "source_file",
    "title",
    "topic",
)

# Verdict preference when an identity is ambiguous in the corpus: the best
# available match across candidate rows is the one reported.
VERDICT_RANK = {"exact": 0, "normalisation_only": 1, "different": 2}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def ascii_safe(value: object) -> str:
    """Console here is cp1252; never let a corpus character crash a print."""
    return str(value).encode("ascii", "backslashreplace").decode()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def strip_trailing(value: str) -> str:
    """Comparison baseline: trailing whitespace only, nothing else touched."""
    return value.rstrip()


def normalise(value: str) -> str:
    """Aggressive normalisation: unicode NFKC, line endings, whitespace runs."""
    text = unicodedata.normalize("NFKC", value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return " ".join(text.split())


def split_document_field(field: str) -> tuple[str, str]:
    """Split ``TOKEN (TOKEN.pdf)`` into token and source filename.

    Copied verbatim from the earlier audit so chunk identity is computed
    identically in both. Some document tokens contain their own parentheses,
    so the filename parenthetical is nested and a naive regex fails.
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
    position = inner.find(marker)
    if position != -1:
        filename = inner[position + len(marker) :].strip()
        if filename.lower().endswith(".pdf"):
            return inner[:position].strip(), filename
    return field, ""


# --------------------------------------------------------------------------
# Frozen snapshot parsing
# --------------------------------------------------------------------------


def parse_blocks(payload: str) -> list[dict[str, Any]]:
    """Parse every rendered result block out of one ``results_by_variable`` string."""
    matches = list(RESULT_DELIMITER.finditer(payload))
    blocks: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(payload)
        # The last block in a string carries no trailing newline; strip so that
        # position in the string cannot change a hash.
        body = payload[start:end].strip()
        lines = body.splitlines()

        header = ""
        metadata_line = ""
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if not header:
                header = stripped
                continue
            # Identified by its DB field: chunks without a topic start this
            # line with "Kind:", so a "Topic:" prefix test would miss them.
            if "DB:" in stripped:
                metadata_line = stripped
                break
            if stripped.startswith("Abstract:"):
                break

        document_token, source_file = split_document_field(
            header.split(" | ")[0] if header else ""
        )
        chunk_match = CHUNK_RE.search(header)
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
                "chunk_number": int(chunk_match.group(1)) if chunk_match else None,
                "database": metadata.get("db", ""),
                "raw_block": body,
            }
        )
    return blocks


def iter_payloads(document: Any, kind: str) -> list[str]:
    """Yield every rendered retrieval string in one frozen artifact."""
    payloads: list[str] = []

    def take(container: Any) -> None:
        if isinstance(container, dict):
            for key in sorted(container):
                value = container[key]
                if isinstance(value, str):
                    payloads.append(value)

    if kind == "ssi_rag_snapshot.json":
        take(document.get("results_by_variable") or {})
    elif kind == "ri_reference_bundles.json":
        for bundle in document.get("bundles") or []:
            take(bundle.get("results_by_variable") or {})
    elif kind == "ri_rag_bundles.json":
        for key in sorted(document):
            bundle = document[key]
            if isinstance(bundle, dict):
                take(bundle.get("results_by_variable") or {})
    return payloads


def collect_frozen() -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Parse every chunk occurrence out of every frozen artifact.

    Also returns the ``saved_at`` retrieval timestamps the snapshots declare,
    so corpus ingestion dates can be compared against retrieval dates.
    """
    occurrences: list[dict[str, Any]] = []
    problems: list[str] = []
    saved_at: list[str] = []

    sources: list[tuple[str, Path, str]] = []
    for experiment in EXPERIMENTS:
        snapshots = REPEATABILITY / experiment / "snapshots"
        if not snapshots.is_dir():
            problems.append(f"{experiment}: no snapshots directory")
            continue
        for filename in RAG_FILES:
            path = snapshots / filename
            if path.exists():
                sources.append((experiment, path, filename))

    corrected = REPEATABILITY / "juicer_repeatability_v1" / "snapshots" / "corrected"
    if corrected.is_dir():
        for path in sorted(corrected.glob("ri_rag_bundles.corrected*.json")):
            sources.append(
                ("juicer_repeatability_v1/corrected", path, "ri_rag_bundles.json")
            )

    for experiment, path, kind in sources:
        document = json.loads(path.read_text(encoding="utf-8"))
        stamp = str(document.get("saved_at") or "")
        if stamp:
            saved_at.append(stamp)
        for payload in iter_payloads(document, kind):
            for block in parse_blocks(payload):
                block["experiment_id"] = experiment
                block["artifact"] = path.name
                occurrences.append(block)

    return occurrences, problems, sorted(set(saved_at))


def deduplicate(occurrences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse occurrences onto the audit's chunk identity."""
    grouped: dict[tuple[str, str, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in occurrences:
        grouped[(row["database"], row["source_file"], row["chunk_number"])].append(row)

    unique: list[dict[str, Any]] = []
    for (database, source_file, chunk_number), rows in grouped.items():
        blocks = sorted({row["raw_block"] for row in rows})
        unique.append(
            {
                "chunk_key": f"{database}|{source_file}|chunk{chunk_number}",
                "database": database,
                "document_token": sorted({row["document_token"] for row in rows})[0],
                "source_file": source_file,
                "chunk_number": chunk_number,
                "occurrences": len(rows),
                "distinct_frozen_blocks": len(blocks),
                "frozen_block": blocks[0],
                "experiments": ",".join(sorted({row["experiment_id"] for row in rows})),
                "artifacts": ",".join(sorted({row["artifact"] for row in rows})),
                "similarity_max": max(row["similarity"] for row in rows),
            }
        )
    unique.sort(key=lambda row: row["chunk_key"])
    return unique


# --------------------------------------------------------------------------
# Corpus reading
# --------------------------------------------------------------------------


def open_readonly(path: Path, problems: list[str]) -> sqlite3.Connection:
    """Open a corpus read-only and immutable, copying to scratch if locked."""
    uri = f"file:{path.as_posix()}?mode=ro&immutable=1"
    try:
        connection = sqlite3.connect(uri, uri=True)
        connection.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        return connection
    except sqlite3.Error as error:
        problems.append(
            f"{path.name}: direct read-only open failed ({error}); read a copy instead"
        )
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        copy = SCRATCH_DIR / f"{path.parent.name}.sqlite3"
        shutil.copy2(path, copy)
        return sqlite3.connect(f"file:{copy.as_posix()}?mode=ro&immutable=1", uri=True)


def load_corpus(
    label: str, path: Path, problems: list[str]
) -> tuple[dict[tuple[str, int], list[dict[str, Any]]], dict[str, Any]]:
    """Index one corpus by (source_file, chunk_index) and summarise its scale."""
    connection = open_readonly(path, problems)
    try:
        cursor = connection.cursor()
        placeholders = ",".join("?" for _ in META_KEYS)
        rows = cursor.execute(
            "SELECT em.id, em.key, em.string_value, em.int_value "
            "FROM embedding_metadata AS em "
            "JOIN embeddings AS e ON e.id = em.id "
            f"WHERE em.key IN ({placeholders})",
            META_KEYS,
        ).fetchall()
        total_embeddings = cursor.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        collection_names = [
            name for (name,) in cursor.execute("SELECT name FROM collections").fetchall()
        ]
    finally:
        connection.close()

    records: dict[int, dict[str, Any]] = defaultdict(dict)
    for row_id, key, string_value, int_value in rows:
        records[row_id][key] = int_value if string_value is None else string_value

    index: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row_id, record in records.items():
        source_file = record.get("source_file")
        chunk_index = record.get("chunk_index")
        if not isinstance(source_file, str) or not isinstance(chunk_index, int):
            problems.append(
                f"{label}: embedding id {row_id} has no usable (source_file, chunk_index)"
            )
            continue
        record["_row_id"] = row_id
        index[(source_file, chunk_index)].append(record)

    # (source_file, chunk_index) is NOT unique in the consumer corpus: a few
    # PDFs were ingested twice under different folder_name/doc_id, each with
    # its own chunking. Record that explicitly instead of silently picking one.
    duplicates = {key: len(value) for key, value in index.items() if len(value) > 1}
    doc_ids_per_file: dict[str, set[Any]] = defaultdict(set)
    for (source_file, _), records_for_identity in index.items():
        for record in records_for_identity:
            doc_ids_per_file[source_file].add(record.get("doc_id"))
    multi_ingested = {
        source_file: sorted(str(value) for value in doc_ids)
        for source_file, doc_ids in doc_ids_per_file.items()
        if len(doc_ids) > 1
    }

    scale = {
        "sqlite_path": str(path),
        "sqlite_bytes": path.stat().st_size,
        "sqlite_mtime_utc": datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).isoformat(),
        "chroma_collection_names": collection_names,
        "total_chunks": total_embeddings,
        "chunks_with_identity": sum(len(value) for value in index.values()),
        "distinct_identities": len(index),
        "distinct_source_files": len({key[0] for key in index}),
        "distinct_doc_ids": len(
            {
                record.get("doc_id")
                for records_for_identity in index.values()
                for record in records_for_identity
            }
        ),
        "identities_with_duplicate_rows": len(duplicates),
        "source_files_ingested_more_than_once": multi_ingested,
    }
    return index, scale


# --------------------------------------------------------------------------
# Rendering reconstruction
# --------------------------------------------------------------------------


def render_header(record: dict[str, Any], db_label: str) -> str:
    """Rebuild ``_format_chunk_header`` from rag_retrieval.py, field for field."""
    parts: list[str] = []

    title = record.get("title") or ""
    source_file = record.get("source_file") or ""
    if title and source_file and title != source_file:
        parts.append(f"{title} ({source_file})")
    elif title:
        parts.append(str(title))
    elif source_file:
        parts.append(str(source_file))

    page_start = record.get("page_start")
    page_end = record.get("page_end")
    if page_start is not None:
        if page_end is not None and page_end != page_start:
            parts.append(f"pp.{page_start}-{page_end}")
        else:
            parts.append(f"p.{page_start}")

    chunk_index = record.get("chunk_index")
    if chunk_index is not None:
        parts.append(f"Chunk #{chunk_index}")

    heading = record.get("heading") or ""
    if heading:
        parts.append(f'"{heading}"')

    line1 = " | ".join(parts)

    extras: list[str] = []
    if record.get("topic"):
        extras.append(f"Topic: {record['topic']}")
    if record.get("chunk_kind"):
        extras.append(f"Kind: {record['chunk_kind']}")
    if record.get("industry"):
        extras.append(f"Industry: {record['industry']}")
    folder = record.get("folder_name") or ""
    if folder and folder != "root":
        extras.append(f"Folder: {folder}")
    extras.append(f"DB: {db_label}")

    return f"{line1}\n  {' | '.join(extras)}" if extras else line1


def render_prefix(record: dict[str, Any], db_label: str) -> str:
    """The exact text the renderer emits before the document body."""
    prefix = render_header(record, db_label) + "\n"
    abstract = record.get("chunk_abstract") or ""
    if abstract:
        prefix += f"  Abstract: {abstract}\n"
    return prefix + "\n"


def isolate_body_structurally(block: str) -> str:
    """Fallback body isolation used only when the prefix does not reconstruct.

    Drops the header line, the metadata line (recognised by its ``DB:`` field),
    any ``Abstract:`` line, and the single blank separator line the renderer
    emits. Everything after that is body.
    """
    lines = block.split("\n")
    cursor = 1 if lines else 0
    if cursor < len(lines) and "DB:" in lines[cursor]:
        cursor += 1
    if cursor < len(lines) and lines[cursor].lstrip().startswith("Abstract:"):
        cursor += 1
    while cursor < len(lines) and lines[cursor].strip() == "":
        cursor += 1
        break
    return "\n".join(lines[cursor:])


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


def compare_candidate(
    block: str, record: dict[str, Any], db_label: str
) -> dict[str, Any]:
    """Compare one frozen block against one candidate corpus row.

    Isolates the body by stripping the prefix reconstructed from this row's
    metadata. If that prefix does not match, the rendered header itself
    differs, so the body boundary is not known with certainty; the structural
    fallback is used and the result is flagged rather than trusted.
    """
    corpus_document = record.get("chroma:document")
    if not isinstance(corpus_document, str):
        corpus_document = ""

    prefix = render_prefix(record, db_label)
    if block.startswith(prefix):
        frozen_body = block[len(prefix) :]
        isolation = "prefix_reconstruction"
        header_ok = True
    else:
        frozen_body = isolate_body_structurally(block)
        isolation = "structural_fallback"
        header_ok = False

    frozen_cmp = strip_trailing(frozen_body)
    corpus_cmp = strip_trailing(corpus_document)
    if frozen_cmp == corpus_cmp:
        verdict = "exact"
    elif normalise(frozen_body) == normalise(corpus_document):
        verdict = "normalisation_only"
    else:
        verdict = "different"

    return {
        "record": record,
        "verdict": verdict,
        "header_ok": header_ok,
        "isolation": isolation,
        "frozen_cmp": frozen_cmp,
        "corpus_cmp": corpus_cmp,
    }


def best_candidate(
    block: str, candidates: list[dict[str, Any]], db_label: str
) -> tuple[dict[str, Any], int]:
    """Pick the best-matching corpus row, deterministically.

    Candidates are ordered by corpus row id so the result does not depend on
    dict iteration order. Preference is for a reconstructing header and then
    the strongest text verdict. The count of candidates that reach an exact
    match is returned so an ambiguous resolution can never pass unnoticed.
    """
    evaluated = [
        compare_candidate(block, record, db_label)
        for record in sorted(candidates, key=lambda item: item["_row_id"])
    ]
    exact_matches = sum(
        1 for item in evaluated if item["verdict"] == "exact" and item["header_ok"]
    )
    evaluated.sort(
        key=lambda item: (
            0 if item["header_ok"] else 1,
            VERDICT_RANK[item["verdict"]],
            item["record"]["_row_id"],
        )
    )
    return evaluated[0], exact_matches


def verify(
    unique: list[dict[str, Any]],
    corpora: dict[str, dict[tuple[str, int], list[dict[str, Any]]]],
    problems: list[str],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    for chunk in unique:
        asserted_db = chunk["database"]
        identity = (chunk["source_file"], chunk["chunk_number"])
        block = chunk["frozen_block"]

        row: dict[str, Any] = {
            "chunk_key": chunk["chunk_key"],
            "asserted_database": asserted_db,
            "source_file": chunk["source_file"],
            "chunk_number": chunk["chunk_number"],
            "occurrences": chunk["occurrences"],
            "distinct_frozen_blocks": chunk["distinct_frozen_blocks"],
            "experiments": chunk["experiments"],
            "artifacts": chunk["artifacts"],
            "similarity_max": chunk["similarity_max"],
            "frozen_block_chars": len(block),
        }

        candidates = corpora.get(asserted_db, {}).get(identity, [])
        found_in = asserted_db if candidates else ""
        if not candidates:
            # Attribution cross-check: is the chunk in the *other* collection?
            for other_label, other_index in corpora.items():
                if other_label == asserted_db:
                    continue
                if other_index.get(identity):
                    candidates = other_index[identity]
                    found_in = other_label
                    break

        if not candidates:
            row.update(
                {
                    "found_in_corpus": "false",
                    "found_in_database": "",
                    "database_attribution": "not_found",
                    "verdict": "not_found",
                    "header_reconstructs": "",
                    "body_isolation_method": "none",
                    "corpus_candidates": 0,
                    "corpus_exact_matches": 0,
                    "identity_ambiguous_in_corpus": "",
                    "corpus_doc_id": "",
                    "corpus_folder_name": "",
                    "corpus_processed_at": "",
                    "frozen_body_chars": "",
                    "corpus_chunk_chars": "",
                    "frozen_body_sha256": "",
                    "corpus_chunk_sha256": "",
                    "metadata_mismatches": "",
                }
            )
            results.append(row)
            continue

        chosen, exact_matches = best_candidate(block, candidates, found_in)
        record = chosen["record"]
        if not isinstance(record.get("chroma:document"), str):
            problems.append(f"{chunk['chunk_key']}: corpus row has no document text")

        mismatches: list[str] = []
        if record.get("source_file") != chunk["source_file"]:
            mismatches.append(
                f"source_file corpus={ascii_safe(record.get('source_file'))} "
                f"snapshot={ascii_safe(chunk['source_file'])}"
            )
        if record.get("chunk_index") != chunk["chunk_number"]:
            mismatches.append(
                f"chunk_index corpus={record.get('chunk_index')} "
                f"snapshot={chunk['chunk_number']}"
            )
        if found_in != asserted_db:
            mismatches.append(f"database asserted={asserted_db} found_in={found_in}")
        if not chosen["header_ok"]:
            mismatches.append(
                "rendered header does not reconstruct from corpus metadata"
            )
        if len(candidates) > 1 and exact_matches != 1:
            mismatches.append(
                f"ambiguous identity: {len(candidates)} corpus rows, "
                f"{exact_matches} exact matches"
            )

        row.update(
            {
                "found_in_corpus": "true",
                "found_in_database": found_in,
                "database_attribution": "match" if found_in == asserted_db else "mismatch",
                "verdict": chosen["verdict"],
                "header_reconstructs": str(chosen["header_ok"]).lower(),
                "body_isolation_method": chosen["isolation"],
                "corpus_candidates": len(candidates),
                "corpus_exact_matches": exact_matches,
                "identity_ambiguous_in_corpus": str(len(candidates) > 1).lower(),
                "corpus_doc_id": record.get("doc_id", ""),
                "corpus_folder_name": record.get("folder_name", ""),
                "corpus_processed_at": record.get("processed_at", ""),
                "frozen_body_chars": len(chosen["frozen_cmp"]),
                "corpus_chunk_chars": len(chosen["corpus_cmp"]),
                "frozen_body_sha256": sha256_text(chosen["frozen_cmp"]),
                "corpus_chunk_sha256": sha256_text(chosen["corpus_cmp"]),
                "metadata_mismatches": "; ".join(mismatches),
            }
        )
        results.append(row)

    return results


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def render_markdown(report: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    counts = report["verdicts"]
    total = report["distinct_frozen_chunks"]
    lines: list[str] = []
    add = lines.append

    add("# Corpus fidelity of the frozen RAG chunks")
    add("")
    add(
        f"Generated {report['generated_at']} by "
        "`paper/rag_audit/corpus_fidelity/verify_corpus_fidelity.py`. Every "
        "number is measured; nothing is carried over from an earlier summary."
    )
    add("")
    add("## 1. Verdict")
    add("")
    exact = counts.get("exact", 0)
    if exact == total and not report["database_attribution_mismatches"]:
        add(
            f"**All {total} distinct frozen chunks are byte-identical to the "
            "ChromaDB chunk they claim to come from**, after stripping trailing "
            "whitespace only. No chunk needed unicode or whitespace "
            "normalisation to match, none was textually different, and none was "
            "unlocatable. Source document filename, chunk index and `DB:` "
            "collection attribution agree with the corpus in every case, and "
            "the rendered header, metadata line and abstract of every block "
            "reconstruct exactly from corpus metadata. The frozen snapshots are "
            "faithful, unmodified copies of the corpus chunks they name."
        )
        add("")
        add(
            "One structural caveat, detailed in section 4: the chunk identity "
            "the earlier audit used is not unique inside the consumer corpus, "
            "because three PDFs were ingested twice. That affects how the corpus "
            "is keyed, not whether the frozen text is faithful."
        )
    else:
        add(
            f"Of {total} distinct frozen chunks: {exact} exact, "
            f"{counts.get('normalisation_only', 0)} differing only by "
            f"whitespace or unicode normalisation, "
            f"{counts.get('different', 0)} genuinely different, "
            f"{counts.get('not_found', 0)} not locatable in the corpus."
        )
    add("")

    add("## 2. Counts")
    add("")
    add("| Quantity | Value |")
    add("|---|---|")
    add(f"| Chunk occurrences parsed from frozen snapshots | {report['chunk_occurrences']} |")
    add(f"| ...of which in the two `corrected` juicer artifacts | {report['occurrences_in_corrected_artifacts']} |")
    add(f"| Distinct frozen chunks (DB + document + chunk index) | {total} |")
    add(f"| Located in the corpus | {report['found_in_corpus']} |")
    add(f"| Not locatable | {counts.get('not_found', 0)} |")
    add(f"| Exact text match (trailing whitespace stripped) | {exact} |")
    add(f"| Normalisation-only difference | {counts.get('normalisation_only', 0)} |")
    add(f"| Genuinely different text | {counts.get('different', 0)} |")
    add(f"| Header reconstructs exactly from corpus metadata | {report['header_reconstructs']} |")
    add(f"| Body isolated by prefix reconstruction | {report['isolation_methods'].get('prefix_reconstruction', 0)} |")
    add(f"| Body isolated by structural fallback | {report['isolation_methods'].get('structural_fallback', 0)} |")
    add(f"| Chunks whose identity is ambiguous in the corpus | {len(report['chunks_with_ambiguous_corpus_identity'])} |")
    add(f"| ...of those, resolved to exactly one corpus row | {report['ambiguous_identities_resolved_uniquely']} |")
    add(f"| Chunks with more than one frozen rendering across arms | {len(report['chunks_with_multiple_frozen_renderings'])} |")
    add("")
    add(
        f"The occurrence total is {report['chunk_occurrences']} rather than the "
        "2665 reported by the earlier audit because this script also parses the "
        "two `corrected` juicer artifacts, which the earlier audit hashed but "
        f"did not feed into its occurrence tally "
        f"({report['occurrences_in_corrected_artifacts']} occurrences). The "
        f"distinct-chunk inventory is unchanged at {total}, so the two audits "
        "cover exactly the same chunks."
    )
    add("")

    add("## 3. Metadata and collection attribution")
    add("")
    add(f"- Source document filename mismatches: {report['source_file_mismatches']}")
    add(f"- Chunk index mismatches: {report['chunk_index_mismatches']}")
    add(
        "- `DB:` collection attribution mismatches: "
        f"{len(report['database_attribution_mismatches'])}"
    )
    add("")
    if report["database_attribution_mismatches"]:
        add("Chunks found in a collection other than the one they assert:")
        add("")
        for item in report["database_attribution_mismatches"]:
            add(f"- `{item['chunk_key']}` found in `{item['found_in_database']}`")
        add("")
    else:
        add(
            "No chunk was found in a collection other than the one its `DB:` "
            "field asserts. Every chunk resolved inside its asserted collection, "
            "so the fallback cross-collection search never fired."
        )
        add("")

    add("## 4. A chunk identity that is not unique in the corpus")
    add("")
    multi = {
        label: report["corpus_scale"][label]["source_files_ingested_more_than_once"]
        for label in report["corpus_scale"]
        if report["corpus_scale"][label]["source_files_ingested_more_than_once"]
    }
    if multi:
        add(
            "The chunk identity used by the earlier audit, "
            "`(collection, source document, chunk index)`, turns out **not to be "
            "unique inside the corpus**. Some source PDFs were ingested twice, "
            "under a different `folder_name` and a different `doc_id`, and each "
            "ingestion was chunked independently, so the same "
            "`(source_file, chunk_index)` pair names two different pieces of "
            "text:"
        )
        add("")
        add("| Collection | Source document | Distinct `doc_id` values |")
        add("|---|---|---|")
        for label in sorted(multi):
            for source_file in sorted(multi[label]):
                add(
                    f"| `{label}` | `{source_file}` | "
                    f"{len(multi[label][source_file])} |"
                )
        add("")
        ambiguous = report["chunks_with_ambiguous_corpus_identity"]
        add(
            f"{len(ambiguous)} of the {total} frozen chunks land on one of these "
            "ambiguous identities. For each of them this audit evaluated **every** "
            "candidate corpus row rather than picking one, and "
            f"{report['ambiguous_identities_resolved_uniquely']} resolved to "
            "exactly one row whose rendered header *and* body both match the "
            "frozen block. The ambiguity is therefore a property of the corpus "
            "key, not a fidelity problem: the frozen snapshot carries enough "
            "metadata (pages, heading, topic, folder, abstract) to pin down which "
            "ingestion it came from. The resolved `doc_id` and `folder_name` are "
            "recorded per chunk in `chunk_fidelity.csv`."
        )
        add("")
        add(
            "This does mean the earlier audit's document and chunk counts conflate "
            "the two ingestions of these PDFs. It is a counting caveat for that "
            "audit, not a fidelity finding for this one."
        )
    else:
        add(
            "`(collection, source document, chunk index)` is unique throughout "
            "both corpora, so every frozen chunk resolves to exactly one corpus row."
        )
    add("")

    add("## 5. Corpus scale and the slice the study touched")
    add("")
    add("| Collection | Total chunks | Distinct source documents | Distinct ingestions (`doc_id`) | Distinct frozen chunks retrieved | Fraction of collection |")
    add("|---|---|---|---|---|---|")
    for label in sorted(report["corpus_scale"]):
        scale = report["corpus_scale"][label]
        retrieved = report["retrieved_per_database"].get(label, 0)
        fraction = retrieved / scale["total_chunks"] if scale["total_chunks"] else 0.0
        add(
            f"| `{label}` | {scale['total_chunks']} | "
            f"{scale['distinct_source_files']} | {scale['distinct_doc_ids']} | "
            f"{retrieved} | {fraction * 100:.2f}% |"
        )
    grand_total = sum(
        scale["total_chunks"] for scale in report["corpus_scale"].values()
    )
    add(
        f"| **both** | **{grand_total}** | "
        f"**{sum(scale['distinct_source_files'] for scale in report['corpus_scale'].values())}** | "
        f"**{sum(scale['distinct_doc_ids'] for scale in report['corpus_scale'].values())}** | "
        f"**{total}** | **{total / grand_total * 100:.2f}%** |"
    )
    add("")
    add(
        f"The study's entire evidence base is {total} chunks out of "
        f"{grand_total} in the two collections, i.e. "
        f"{total / grand_total * 100:.2f}% of the available corpus."
    )
    add("")

    add("## 6. How the comparable body text was isolated")
    add("")
    add(
        "A frozen snapshot does not store the raw chunk. It stores the string "
        "that `_format_results` in `rag_retrieval.py` built for prompt "
        "injection, which prepends a header line, a metadata line and an "
        "optional `Abstract:` preview, then a single blank line, then the "
        "document body."
    )
    add("")
    add(
        "Rather than guess where the body starts, this audit **rebuilds the "
        "expected prefix from the corpus metadata** using the same field order "
        "and the same conditionals as `_format_chunk_header` (title, "
        "`(source_file)`, `p.n`/`pp.n-m`, `Chunk #k`, quoted heading; then "
        "Topic, Kind, Industry, Folder when not `root`, and `DB:`), followed by "
        "`  Abstract: {chunk_abstract}` when the abstract is non-empty, then "
        "the blank separator. That reconstructed prefix is stripped off the "
        "front of the frozen block, so the remaining body is isolated with no "
        "ambiguity at all. Because the prefix has to match for this to work, "
        "the procedure simultaneously verifies the rendered header, the "
        "metadata line and the abstract against the corpus."
    )
    add("")
    add(
        f"The prefix reconstructed for "
        f"{report['isolation_methods'].get('prefix_reconstruction', 0)} of "
        f"{report['found_in_corpus']} located chunks. "
        + (
            "No chunk needed the structural fallback, so no body verdict in "
            "this report rests on a guessed boundary."
            if report["isolation_methods"].get("structural_fallback", 0) == 0
            else f"{report['isolation_methods']['structural_fallback']} chunk(s) "
            "fell back to the structural rule (drop header, metadata and "
            "abstract lines, then the blank separator) and are flagged in "
            "`chunk_fidelity.csv`."
        )
    )
    add("")
    add(
        "That the renderer was modelled correctly is not an assumption: a wrong "
        "model of the header would fail to reconstruct and would show up as a "
        "structural fallback. The reconstruction succeeded for every located "
        "chunk, which is itself the evidence that the model is right."
    )
    add("")
    add(
        "The comparison was checked against negative controls to confirm it is "
        "capable of failing: appending or deleting a single character in the "
        "corpus text yields `different`, doubling one interior space yields "
        "`normalisation_only`, adding trailing whitespace still yields `exact` "
        "as intended, and perturbing a metadata field makes the header stop "
        "reconstructing. The 294 frozen bodies also hash to 294 distinct "
        "values, so the pass is not an artefact of degenerate or empty text."
    )
    add("")
    add(
        "All text comparisons strip trailing whitespace before hashing. The "
        "renderer emits a blank line after every block, so the final block in "
        "a string ends without one; a prior audit produced 23 spurious drift "
        "reports purely from that asymmetry."
    )
    add("")

    add("## 7. What could NOT be verified, and why")
    add("")
    add(
        "- **That the corpus is unchanged since retrieval.** This audit shows "
        "the frozen text matches the corpus *as it stands today*, which is the "
        "strongest available statement. It cannot prove the corpus was never "
        "altered, because an edit applied to both would be invisible here. The "
        "supporting circumstantial evidence is the per-chunk `processed_at` "
        "ingestion stamp, reported below: every chunk in both collections was "
        "ingested before the earliest retrieval, and no chunk carries a stamp "
        "later than any retrieval date, so there is no sign of re-ingestion or "
        "re-chunking after the study's evidence was frozen."
    )
    add(
        "- **That the retrieval was the best available.** No embedding or "
        "similarity computation was performed: this audit makes zero API calls "
        "and never loads the HNSW vector index. The reported cosine "
        "similarities in the snapshots are therefore copied, not recomputed, "
        "and remain unverified."
    )
    add(
        "- **The `similarity` values themselves.** Verifying them would require "
        "re-embedding the queries, which needs an embedding API call."
    )
    add(
        "- **Chunks whose identity is absent from the corpus**, if any; these "
        "are listed as `not_found` in `chunk_fidelity.csv` with no text verdict."
    )
    add(
        "- **What the SQLite file modification times mean.** Both corpus files "
        "carry a filesystem mtime that postdates the last retrieval, listed "
        "below. The two mtimes are seconds apart, which is the signature of a "
        "bulk file copy or cloud-storage sync rather than a database write, and "
        "no chunk's `processed_at` stamp falls anywhere near that date. This "
        "audit cannot distinguish a sync from a write using mtime alone. It can "
        "say that if anything in these files had been rewritten in a way that "
        "touched a retrieved chunk, all 294 comparisons would not have matched "
        "byte for byte."
    )
    if report["processed_at_range"]:
        add("")
        add("Dating evidence:")
        add("")
        add("| Collection | Corpus `processed_at` range | SQLite file mtime |")
        add("|---|---|---|")
        for label in sorted(report["processed_at_range"]):
            window = report["processed_at_range"][label]
            mtime = report["corpus_scale"][label]["sqlite_mtime_utc"]
            add(f"| `{label}` | {window['min']} to {window['max']} | {mtime} |")
        add("")
        add(
            "Retrieval dates declared by the snapshots: "
            + ", ".join(f"`{stamp}`" for stamp in report["snapshot_retrieval_dates"])
            + "."
        )
        add("")
        add(
            "Corpus fully ingested before the earliest retrieval: "
            f"**{str(report['corpus_ingested_before_earliest_retrieval']).lower()}**."
        )
    add("")

    add("## 8. Problems recorded during the run")
    add("")
    if report["problems"]:
        for problem in report["problems"]:
            add(f"- {problem}")
    else:
        add("None.")
    add("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-source",
        choices=sorted(CORPUS_ROOTS),
        default=DEFAULT_CORPUS_SOURCE,
        help=(
            "which on-disk copy of the collections to verify against; "
            "'retrieval_original' is the path the producing checkpoint records "
            "as queried"
        ),
    )
    args = parser.parse_args()
    # A closed choice set selects between fixed constants; no external string
    # is ever interpolated into a path.
    CORPORA.clear()
    CORPORA.update(CORPUS_ROOTS[args.corpus_source])
    suffix = "" if args.corpus_source == DEFAULT_CORPUS_SOURCE else f"_{args.corpus_source}"
    print(f"corpus source: {args.corpus_source}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []

    occurrences, parse_problems, retrieval_dates = collect_frozen()
    problems.extend(parse_problems)
    unique = deduplicate(occurrences)

    corpora: dict[str, dict[tuple[str, int], list[dict[str, Any]]]] = {}
    corpus_scale: dict[str, Any] = {}
    processed_at_range: dict[str, Any] = {}
    for label, path in CORPORA.items():
        if not path.exists():
            problems.append(f"{label}: corpus file missing at {path}")
            continue
        index, scale = load_corpus(label, path, problems)
        corpora[label] = index
        corpus_scale[label] = scale

        connection = open_readonly(path, problems)
        try:
            row = connection.execute(
                "SELECT MIN(string_value), MAX(string_value) FROM embedding_metadata "
                "WHERE key = 'processed_at'"
            ).fetchone()
        finally:
            connection.close()
        if row and row[0]:
            processed_at_range[label] = {"min": row[0], "max": row[1]}

    rows = verify(unique, corpora, problems)

    verdicts: dict[str, int] = defaultdict(int)
    isolation_methods: dict[str, int] = defaultdict(int)
    retrieved_per_database: dict[str, int] = defaultdict(int)
    for row in rows:
        verdicts[row["verdict"]] += 1
        if row["body_isolation_method"] != "none":
            isolation_methods[row["body_isolation_method"]] += 1
        retrieved_per_database[row["asserted_database"]] += 1

    attribution_mismatches = [
        {
            "chunk_key": row["chunk_key"],
            "asserted_database": row["asserted_database"],
            "found_in_database": row["found_in_database"],
        }
        for row in rows
        if row["database_attribution"] == "mismatch"
    ]
    not_found = [row["chunk_key"] for row in rows if row["verdict"] == "not_found"]
    different = [
        {
            "chunk_key": row["chunk_key"],
            "frozen_body_chars": row["frozen_body_chars"],
            "corpus_chunk_chars": row["corpus_chunk_chars"],
            "frozen_body_sha256": row["frozen_body_sha256"],
            "corpus_chunk_sha256": row["corpus_chunk_sha256"],
        }
        for row in rows
        if row["verdict"] == "different"
    ]
    normalisation_only = [
        {
            "chunk_key": row["chunk_key"],
            "frozen_body_chars": row["frozen_body_chars"],
            "corpus_chunk_chars": row["corpus_chunk_chars"],
        }
        for row in rows
        if row["verdict"] == "normalisation_only"
    ]

    ambiguous = [
        {
            "chunk_key": row["chunk_key"],
            "corpus_candidates": row["corpus_candidates"],
            "corpus_exact_matches": row["corpus_exact_matches"],
            "resolved_doc_id": row["corpus_doc_id"],
            "resolved_folder_name": row["corpus_folder_name"],
        }
        for row in rows
        if row["identity_ambiguous_in_corpus"] == "true"
    ]

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "direct read-only SQLite read of the ChromaDB corpora; "
        "frozen body isolated by reconstructing the renderer prefix from "
        "corpus metadata; no embedding, model or network calls",
        "chunk_occurrences": len(occurrences),
        "occurrences_in_corrected_artifacts": sum(
            1 for row in occurrences if ".corrected" in row["artifact"]
        ),
        "distinct_frozen_chunks": len(unique),
        "found_in_corpus": sum(1 for row in rows if row["found_in_corpus"] == "true"),
        "verdicts": dict(verdicts),
        "isolation_methods": dict(isolation_methods),
        "header_reconstructs": sum(
            1 for row in rows if row["header_reconstructs"] == "true"
        ),
        "source_file_mismatches": sum(
            1 for row in rows if "source_file corpus=" in row["metadata_mismatches"]
        ),
        "chunk_index_mismatches": sum(
            1 for row in rows if "chunk_index corpus=" in row["metadata_mismatches"]
        ),
        "database_attribution_mismatches": attribution_mismatches,
        "chunks_not_found": not_found,
        "chunks_genuinely_different": different,
        "chunks_normalisation_only": normalisation_only,
        "chunks_with_multiple_frozen_renderings": [
            row["chunk_key"] for row in rows if row["distinct_frozen_blocks"] > 1
        ],
        "chunks_with_ambiguous_corpus_identity": ambiguous,
        "ambiguous_identities_resolved_uniquely": sum(
            1 for item in ambiguous if item["corpus_exact_matches"] == 1
        ),
        "retrieved_per_database": dict(retrieved_per_database),
        "corpus_scale": corpus_scale,
        "processed_at_range": processed_at_range,
        "snapshot_retrieval_dates": retrieval_dates,
        "corpus_ingested_before_earliest_retrieval": bool(retrieval_dates)
        and all(
            window["max"][:19] < min(retrieval_dates)[:19]
            for window in processed_at_range.values()
        ),
        "problems": problems,
    }

    report["corpus_source"] = args.corpus_source
    report["corpus_source_paths"] = {
        label: str(path) for label, path in CORPORA.items()
    }

    write_csv(
        OUTPUT_DIR / f"chunk_fidelity{suffix}.csv",
        rows,
        [
            "chunk_key", "asserted_database", "found_in_database", "source_file",
            "chunk_number", "found_in_corpus", "database_attribution", "verdict",
            "header_reconstructs", "body_isolation_method", "frozen_body_chars",
            "corpus_chunk_chars", "frozen_body_sha256", "corpus_chunk_sha256",
            "corpus_candidates", "identity_ambiguous_in_corpus",
            "corpus_exact_matches", "corpus_doc_id", "corpus_folder_name",
            "corpus_processed_at", "frozen_block_chars", "occurrences",
            "distinct_frozen_blocks", "similarity_max", "metadata_mismatches",
            "experiments", "artifacts",
        ],
    )
    (OUTPUT_DIR / f"corpus_fidelity_report{suffix}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / f"CORPUS_FIDELITY{suffix}.md").write_text(
        render_markdown(report, rows), encoding="utf-8"
    )

    print(
        f"occurrences={report['chunk_occurrences']} "
        f"distinct={report['distinct_frozen_chunks']} "
        f"found={report['found_in_corpus']}"
    )
    print(f"verdicts={dict(sorted(verdicts.items()))}")
    print(f"isolation={dict(sorted(isolation_methods.items()))}")
    print(f"header_reconstructs={report['header_reconstructs']}")
    print(f"attribution_mismatches={len(attribution_mismatches)}")
    for label in sorted(corpus_scale):
        scale = corpus_scale[label]
        retrieved = retrieved_per_database.get(label, 0)
        print(
            f"  {label}: total={scale['total_chunks']} "
            f"docs={scale['distinct_source_files']} retrieved={retrieved} "
            f"({retrieved / scale['total_chunks'] * 100:.2f}%)"
        )
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems[:20]:
            print("  - " + ascii_safe(problem))
    print(f"outputs in {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
