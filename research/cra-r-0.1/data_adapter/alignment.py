"""Read-only alignment of mathematical occurrences to model-visible token positions."""

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True, slots=True)
class TokenOffset:
    document: int
    # Byte offsets in the unmodified UTF-8 text of this document; None is special/padding.
    span: tuple[int, int] | None


@dataclass(frozen=True, slots=True)
class Occurrence:
    occurrence_id: str
    entity_id: str
    document: int
    char_span: tuple[int, int] | None = None
    byte_span: tuple[int, int] | None = None
    binding_id: str | None = None


class Alignment:
    def __init__(self, texts: dict[int, str], tokens: Sequence[TokenOffset]):
        self.tokens = tuple(tokens)
        self._boundaries = {}
        self._token_ranges: dict[int, list[tuple[int, int, int]]] = {}
        for document, text in texts.items():
            offsets = [0]
            for char in text:
                offsets.append(offsets[-1] + len(char.encode("utf-8")))
            self._boundaries[document] = offsets
        completed = set()
        last_document = None
        last_start = -1
        for i, token in enumerate(self.tokens):
            if token.document not in self._boundaries:
                raise ValueError("unknown token document")
            if token.document != last_document:
                if token.document in completed:
                    raise ValueError("packed document IDs must occupy contiguous runs")
                if last_document is not None:
                    completed.add(last_document)
                last_document, last_start = token.document, -1
            if token.span is None:
                continue
            lo, hi = token.span
            if not last_start <= lo < hi <= self._boundaries[token.document][-1] or lo < 0:
                raise ValueError("invalid or unsorted token byte span")
            self._token_ranges.setdefault(token.document, []).append((lo, hi, i))
            last_start = lo

    def position_span(self, occurrence: Occurrence) -> tuple[int, ...]:
        offsets = self._boundaries[occurrence.document]
        byte_span = occurrence.byte_span
        if occurrence.char_span is not None:
            lo, hi = occurrence.char_span
            if not 0 <= lo < hi < len(offsets):
                raise ValueError("invalid character span")
            converted = (offsets[lo], offsets[hi])
            if byte_span is not None and byte_span != converted:
                raise ValueError("character and byte spans disagree")
            byte_span = converted
        if byte_span is None:
            raise ValueError("an occurrence requires a character or byte span")
        lo, hi = byte_span
        if not 0 <= lo < hi <= offsets[-1]:
            raise ValueError("invalid occurrence byte span")
        covered, positions = lo, []
        for start, stop, i in self._token_ranges.get(occurrence.document, ()):
            if stop <= lo:
                continue
            if start >= hi:
                break
            if covered < start:
                break
            covered = max(covered, stop)
            positions.append(i)
        if covered < hi:
            raise ValueError("token offsets do not cover the full occurrence")
        return tuple(positions)

    def visible_positions(self, occurrences: Iterable[Occurrence], query: int) -> tuple[int, ...]:
        if not 0 <= query < len(self.tokens):
            raise ValueError("query is outside the packed row")
        document = self.tokens[query].document
        positions = set()
        for occurrence in occurrences:
            if occurrence.document != document:
                continue
            span = self.position_span(occurrence)
            if span[-1] <= query:
                positions.update(span)
        return tuple(sorted(positions))

    def validate_pair(self, query: int, pair: tuple[int, int]) -> None:
        left, right = pair
        if not 0 <= left < right <= query < len(self.tokens):
            raise ValueError("pair is not distinct, ordered and causally visible")
        a, b, q = self.tokens[left], self.tokens[right], self.tokens[query]
        if a.document != q.document or b.document != q.document or a.span is None or b.span is None:
            raise ValueError("supervised endpoints must be lexical tokens in the query document")

    def legal_pairs(
        self,
        left: Iterable[Occurrence],
        right: Iterable[Occurrence],
        query: int,
    ) -> frozenset[tuple[int, int]]:
        a, b = self.visible_positions(left, query), self.visible_positions(right, query)
        return frozenset((min(i, j), max(i, j)) for i in a for j in b if i != j)
