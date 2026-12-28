"""Map alternative legal relations to candidate pairs, outside model forward."""

from dataclasses import dataclass
from typing import Iterable

from .alignment import Alignment, Occurrence


@dataclass(frozen=True, slots=True)
class Endpoint:
    entity_id: str
    binding_id: str | None = None
    occurrence_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Relation:
    relation_id: str
    left: Endpoint
    right: Endpoint
    relation_type: str | None = None


@dataclass(frozen=True, slots=True)
class VisibleTarget:
    query: int
    path_alternatives: tuple[tuple[str, ...], ...]
    # Earliest information-legal prediction position, not provided to model forward.
    available_from: int = 0


def visible_targets(
    alignment: Alignment,
    occurrences: Iterable[Occurrence],
    relations: Iterable[Relation],
    target: VisibleTarget,
) -> frozenset[tuple[int, int]]:
    """Union of legal next relations, not supervision of a unique path or of a sequence."""
    if not 0 <= target.query < len(alignment.tokens) or target.available_from < 0:
        raise ValueError("invalid supervision position")
    table = {}
    by_entity: dict[str, list[Occurrence]] = {}
    for occurrence in occurrences:
        if occurrence.occurrence_id in table:
            raise ValueError("duplicate occurrence ID")
        alignment.position_span(occurrence)
        table[occurrence.occurrence_id] = occurrence
        by_entity.setdefault(occurrence.entity_id, []).append(occurrence)
    by_relation = {}
    for relation in relations:
        if relation.relation_id in by_relation:
            raise ValueError("duplicate relation ID")
        by_relation[relation.relation_id] = relation

    def resolve(endpoint: Endpoint) -> tuple[Occurrence, ...]:
        if endpoint.entity_id not in by_entity:
            raise ValueError("relation endpoint has no annotated occurrence")
        if endpoint.occurrence_ids:
            if not all(oid in table for oid in endpoint.occurrence_ids):
                raise ValueError("unknown endpoint occurrence ID")
            choices = [table[oid] for oid in endpoint.occurrence_ids]
        else:
            choices = by_entity[endpoint.entity_id]
        matched = tuple(item for item in choices if item.entity_id == endpoint.entity_id and (
            endpoint.binding_id is None or item.binding_id == endpoint.binding_id
        ))
        if not matched or (endpoint.occurrence_ids and len(choices) != len(matched)):
            raise ValueError("endpoint and occurrence entity/binding disagree")
        bindings = {item.binding_id for item in matched}
        if len(bindings) > 1:
            raise ValueError("ambiguous endpoint binding; annotate the intended binding or occurrences")
        return matched

    ids = set().union(*map(set, target.path_alternatives))
    if not ids.issubset(by_relation):
        raise ValueError("unknown supervised relation ID")
    pairs = set()
    for relation_id in ids:
        relation = by_relation[relation_id]
        left, right = resolve(relation.left), resolve(relation.right)
        if target.query >= target.available_from:
            pairs.update(alignment.legal_pairs(left, right, target.query))
    for pair in pairs:
        alignment.validate_pair(target.query, pair)
    return frozenset(pairs)
