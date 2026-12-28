"""Read-only bridge for the specialist cra-hv-ir-v1 research envelopes."""

from hashlib import sha256
from typing import Mapping

from .records import VERSION


def adapt_hv_research(text_row: Mapping, metadata: Mapping, auxiliary: Mapping, exclusion: Mapping) -> dict:
    # This stage does not have authorization to process train/dev/blind payloads.
    if exclusion.get("split") != "research" or exclusion.get("source") != "cra-hv-v1":
        raise ValueError("only the independent HV research split is accepted")
    identity = text_row["id"]
    if not isinstance(identity, str) or not identity or any(
        row.get("id") != identity for row in (metadata, auxiliary, exclusion)
    ):
        raise ValueError("HV sidecars and text IDs disagree")
    ir = metadata["ir"]
    if ir.get("schema") != "cra-hv-ir-v1" or metadata.get("cluster_id") != exclusion.get("cluster_id"):
        raise ValueError("HV schema or cluster mismatch")
    text = text_row["text"]
    raw = text.encode("utf-8")
    size = metadata["problem_bytes"]
    if (type(size) is not int or not 0 < size < len(raw) or raw[size:size + 1] != b"\n"
            or sha256(raw[:size]).hexdigest() != metadata["problem_sha256"]):
        raise ValueError("HV problem prefix digest or boundary mismatch")
    normalized = {
        "schema_version": VERSION, "sample_id": identity, "task_family": metadata["recipe"],
        "text": text, "prompt": raw[:size].decode("utf-8"),
        "dependency_graph": {name: ir[name] for name in ("nodes", "edges")},
        "target": ir["target"], "answer": ir["answer"], "solution_paths": ir["paths"],
        "state_transitions": auxiliary.get("state_transitions", []),
        "complexity": metadata["dimensions"], "structure_signature": exclusion["structure_signature"],
        "source": {name: exclusion[name] for name in ("split", "source", "cluster_id", "canonical_instance_sha256",
                                                       "semantic_signature", "dependency_signature")},
        # Preserve producer annotations, but never infer token spans, path legality or labels from IR IDs.
        "producer_annotations": {name: auxiliary.get(name, []) for name in
                                 ("entity_spans", "relation_annotations", "legal_relation_candidates", "irrelevant_facts")},
    }
    if metadata.get("pair") is not None:
        normalized["counterfactual_group"] = metadata["cluster_id"]
    return normalized
