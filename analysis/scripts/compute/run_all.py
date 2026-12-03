"""Run every manuscript-facing compute script in sequence (about 1 minute in total).

Each script prints its own checks and a final PASS/FAIL line and writes a ``*_regenerated``
file next to the stored result it validates; a summary of the steps follows at the end. Step
labels use the table, figure and section numbering of the submitted manuscript. The
supplementary ``repeatability_confidence_intervals.py`` (about 15-20 minutes; not quoted in
the manuscript) is not included; run it on its own.
Security note (workspace Secure-Python rules 6/9): static imports only; no subprocesses.
"""
from __future__ import annotations

import contextlib
import io
import re
import sys

import appendix_g_excerpts
import assessor_accuracy
import cluster_richness
import factorial_effects
import fig7_isolation_reference
import hac_clustering
import off_reference_tests
import reference_alignment_tables
import reference_matching
import reference_sensitivity
import requirement_full_scores
import retrieval_audit
import stored_value_checks
import threshold_calibration
import threshold_sensitivity

STEPS = (
    ("Table 2, Tables E1-E4: threshold calibration", threshold_calibration),
    ("Table 5, Fig. A2: HAC partitions and cluster counts", hac_clustering),
    ("Table 5, Appendix A.2: Chao1, Good-Turing, rarefaction", cluster_richness),
    ("Fig. 9, Figs. A1 and A3, Appendix A.2: clustering sensitivity", threshold_sensitivity),
    ("Table 6, Section 4.2, Figs. 6 and 8, Table 7, Fig. 11a, Eq. D.8: reference alignment and coverage", reference_alignment_tables),
    ("Table 6, Fig. 6, Appendix D.2.1, Eqs. D.2-D.7: per-trial reference matching rebuilt from stored similarities", reference_matching),
    ("Fig. 7, Appendix A.2: end-to-end vs isolated reference outcomes", fig7_isolation_reference),
    ("Tables A1-A2, Section 4.1: scenario off-reference tests", off_reference_tests),
    ("Fig. 11b, Appendix A.2: factorial effects", factorial_effects),
    ("Fig. 11c, Appendix A.2: reference-set sensitivity", reference_sensitivity),
    ("Table 8, Figs. 12-13: assessor statistics", assessor_accuracy),
    ("Table D3, Table 7 rating column, Section 4.4, abstract: full-score ratings", requirement_full_scores),
    ("Table B1, Section 4.3: retrieval audit", retrieval_audit),
    ("Tables 1, 4, D2; Sections 2.3, 3.2.1, 3.4; Figs. 4-5: stored-record values", stored_value_checks),
    ("Appendix G: stage excerpts vs shipped example records", appendix_g_excerpts),
)
FAIL_RE = re.compile(r"\bFAIL\b|\bMISMATCH\b")


class _Tee(io.TextIOBase):
    """Forward writes to the console while keeping a copy for the end-of-run summary."""

    def __init__(self, stream: io.TextIOBase) -> None:
        self.stream = stream
        self.parts: list[str] = []

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.parts.append(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()


def main() -> None:
    results = []
    for title, module in STEPS:
        print(f"\n{'=' * 100}\n{title}  ({module.__name__}.py)\n{'=' * 100}")
        tee = _Tee(sys.stdout)
        with contextlib.redirect_stdout(tee):
            module.main()
        results.append((title, module.__name__, not FAIL_RE.search("".join(tee.parts))))
    print(f"\n{'=' * 100}\nSummary\n{'=' * 100}")
    for title, name, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}.py: {title}")
    passed = sum(ok for _, _, ok in results)
    print(f"\n{passed}/{len(results)} steps passed")


if __name__ == "__main__":
    main()
