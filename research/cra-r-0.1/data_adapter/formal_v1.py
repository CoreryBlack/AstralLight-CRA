"""Explicit candidate-only mapping from specialist formal-math v1 envelopes."""

from hashlib import sha256
from typing import Mapping

from .records import VERSION


def adapt_formal_candidate(text_row: Mapping, meta: Mapping, *, partition: str, row_index: int) -> dict:
    if partition != "candidate" or meta.get("status") != "local_candidate_not_admitted":
        raise ValueError("this adapter only accepts unsealed specialist candidates")
    if row_index < 1 or row_index != meta.get("row_index") or not meta.get("instance_id"):
        raise ValueError("formal candidate text row and metadata disagree")
    text = text_row["text"]
    if sha256(text.encode("utf-8")).hexdigest() != meta.get("text_sha256"):
        raise ValueError("formal candidate text digest mismatch")
    return {
        "schema_version": VERSION, "sample_id": meta["instance_id"],
        "task_family": meta["expression_schema"], "text": text,
        "prompt": meta["question"], "answer": meta["answer"],
        "dependency_graph": meta["proof_graph"],
        "source": {"partition": partition, "canonical_instance_sha256": meta["canonical_instance_sha256"],
                   "prompt_sha256": meta["prompt_sha256"], "gap_id": meta["gap_id"]},
    }
