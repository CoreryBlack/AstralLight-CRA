"""Versioned normalized research records; no tokenizer or model dependency."""

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .alignment import Alignment, Occurrence, TokenOffset
from .labels import Endpoint, Relation, VisibleTarget, visible_targets

VERSION = "cra-composition/0.1"


@dataclass(frozen=True, slots=True)
class Supervision:
    by_query: dict[int, frozenset[tuple[int, int]]]


def _sequence(value: Any, field: str) -> Sequence:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be an array")
    return value


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("identifiers must be nonempty strings")
    return value


def _endpoint(data: Mapping) -> Endpoint:
    binding = data.get("binding_id")
    return Endpoint(
        _identifier(data["entity_id"]),
        _identifier(binding) if binding is not None else None,
        tuple(map(_identifier, _sequence(data.get("occurrence_ids", []), "occurrence_ids"))),
    )


def _integer(value: Any) -> int:
    if type(value) is not int:
        raise ValueError("span offsets and query positions must be integers")
    return value


def _span(item: Mapping, key: str) -> tuple[int, int] | None:
    if key not in item:
        return None
    lo, hi = _sequence(item[key], key)
    return _integer(lo), _integer(hi)


def adapt(samples: Mapping[int, Mapping], tokens: Sequence[TokenOffset]) -> Supervision:
    """Adapt packed samples. Stored query indices are document-local, include specials."""
    for record in samples.values():
        if record.get("schema_version") != VERSION:
            raise ValueError("unsupported semantic schema version")
        _identifier(record["sample_id"])
        if not isinstance(record["text"], str):
            raise ValueError("text must be Unicode")
    alignment = Alignment({document: record["text"] for document, record in samples.items()}, tokens)
    packed_positions: dict[int, list[int]] = {}
    for pos, token in enumerate(tokens):
        packed_positions.setdefault(token.document, []).append(pos)
    by_query = {}
    for document, record in samples.items():
        positions = packed_positions.get(document, [])
        targets = _sequence(record.get("causal_visibility", []), "causal_visibility")
        declared = [_identifier(item["entity_id"]) for item in _sequence(record.get("entities", []), "entities")]
        if len(declared) != len(set(declared)):
            raise ValueError("duplicate entity ID")
        declared_set = set(declared)
        occurrences = []
        for item in _sequence(record.get("entity_spans", []), "entity_spans"):
            entity = _identifier(item["entity_id"])
            if entity not in declared_set:
                raise ValueError("occurrence references an undeclared entity")
            binding = item.get("binding_id")
            occurrences.append(Occurrence(_identifier(item["occurrence_id"]), entity, document,
                                          _span(item, "char_span"), _span(item, "byte_span"),
                                          _identifier(binding) if binding is not None else None))
        relations = [
            Relation(_identifier(item["relation_id"]), _endpoint(item["left"]), _endpoint(item["right"]),
                     item.get("relation_type"))
            for item in _sequence(record.get("relations", []), "relations")
        ]
        if any(ep.entity_id not in declared_set for rel in relations for ep in (rel.left, rel.right)):
            raise ValueError("relation references an undeclared entity")
        for item in targets:
            local = _integer(item["query_token"])
            earliest = _integer(item.get("available_from", 0))
            if not 0 <= local < len(positions) or not 0 <= earliest < len(positions):
                raise ValueError("query or availability outside a packed document")
            query = positions[local]
            if query in by_query:
                raise ValueError("provide alternatives in one target per query")
            alternatives = tuple(
                tuple(map(_identifier, _sequence(path, "path alternative")))
                for path in _sequence(item["relation_alternatives"], "relation_alternatives")
            )
            by_query[query] = visible_targets(
                alignment, occurrences, relations, VisibleTarget(query, alternatives, positions[earliest]),
            )
    return Supervision(by_query)
