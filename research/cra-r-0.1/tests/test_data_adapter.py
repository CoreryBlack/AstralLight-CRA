import json
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from data_adapter.alignment import Alignment, Occurrence, TokenOffset
from data_adapter.formal_v1 import adapt_formal_candidate
from data_adapter.hv_v1 import adapt_hv_research
from data_adapter.records import VERSION, adapt


def character_offsets(document, text):
    pos = 0
    for character in text:
        stop = pos + len(character.encode("utf-8"))
        yield TokenOffset(document, (pos, stop))
        pos = stop


class AdapterTests(unittest.TestCase):
    def test_utf8_split_occurrence_and_shared_bpe_token(self):
        layout = Alignment({0: "éxy"}, [TokenOffset(0, (0, 1)), TokenOffset(0, (1, 2)),
                                         TokenOffset(0, (2, 4)), TokenOffset(0, None)])
        a, b, c = (Occurrence(ch, ch, 0, (i, i + 1)) for i, ch in enumerate("éxy"))
        self.assertEqual(layout.position_span(a), (0, 1))
        self.assertEqual(layout.position_span(b), layout.position_span(c))
        self.assertEqual(layout.visible_positions([a], 0), ())
        self.assertEqual(layout.legal_pairs([a], [c], 2), {(0, 2), (1, 2)})
        self.assertEqual(layout.legal_pairs([b], [c], 2), set())
        with self.assertRaises(ValueError):
            layout.position_span(Occurrence("a0", "a", 0, (0, 1), (0, 1)))
        with self.assertRaises(ValueError):
            layout.validate_pair(3, (1, 3))

    def test_branch_merge_multi_path_and_packed_document(self):
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "branch_merge.json"
        record = json.loads(fixture.read_text())
        text = record["text"]
        prefix = {"sample_id": "distractor", "schema_version": VERSION, "text": "decoy"}
        tokens = [TokenOffset(3, (0, 5)), TokenOffset(3, None)]
        tokens.extend(character_offsets(4, text))
        got = adapt({3: prefix, 4: record}, tokens).by_query
        self.assertEqual(got[3], set())
        self.assertEqual(got[5], {(2, 4)})
        self.assertEqual(got[11], {(2, 4), (2, 8), (4, 10), (8, 10)})
        self.assertEqual(got[17], {(6, 12), (6, 16), (12, 14), (14, 16)})
        layout = Alignment({3: "decoy", 4: text}, tokens)
        with self.assertRaisesRegex(ValueError, "query document"):
            layout.validate_pair(5, (0, 4))
        changed = deepcopy(record)
        changed["causal_visibility"][1]["available_from"] = 4
        self.assertEqual(adapt({3: prefix, 4: changed}, tokens).by_query[5], set())
        changed["entity_spans"][3]["binding_id"] = "unrelated_b"
        self.assertEqual(adapt({3: prefix, 4: changed}, tokens).by_query[11], {(2, 4), (4, 10)})

    def test_plain_text_needs_no_auxiliary_fields(self):
        record = {"schema_version": VERSION, "sample_id": "plain", "text": "test"}
        self.assertEqual(adapt({0: record}, list(character_offsets(0, record["text"]))).by_query, {})
        with self.assertRaisesRegex(ValueError, "version"):
            adapt({0: record | {"schema_version": "unknown"}}, [])

    def test_hv_research_sidecars_remain_data_not_supervision(self):
        identity, prompt, cluster = "hv-research-fixture", "甲=1; 寻找甲", "group-1"
        row = {"id": identity, "text": prompt + "\n答案：1"}
        meta = {"id": identity, "cluster_id": cluster, "recipe": "recurrence", "problem_bytes": len(prompt.encode()),
                "problem_sha256": sha256(prompt.encode()).hexdigest(), "dimensions": {"S": 2},
                "pair": {"with": "other", "kind": "counterfactual"}, "ir": {
                    "schema": "cra-hv-ir-v1", "nodes": [], "edges": [], "target": "a", "answer": 1, "paths": [],
                }}
        aux = {"id": identity, "state_transitions": [{"from": "a", "to": "b", "op": "write"}],
               "relation_annotations": [{"node": "n", "inputs": ["a", "b"], "output_visible_after": 3}]}
        exclusions = {"id": identity, "split": "research", "source": "cra-hv-v1", "cluster_id": cluster,
                      "structure_signature": "s", "canonical_instance_sha256": "c",
                      "semantic_signature": "m", "dependency_signature": "d"}
        record = adapt_hv_research(row, meta, aux, exclusions)
        self.assertEqual(record["prompt"], prompt)
        self.assertEqual(record["counterfactual_group"], cluster)
        self.assertEqual(record["producer_annotations"]["relation_annotations"], aux["relation_annotations"])
        self.assertEqual(adapt({1: record}, list(character_offsets(1, row["text"]))).by_query, {})
        with self.assertRaisesRegex(ValueError, "research split"):
            adapt_hv_research(row, meta, aux, exclusions | {"split": "blind"})
        with self.assertRaisesRegex(ValueError, "digest"):
            adapt_hv_research(row, meta | {"problem_bytes": 1}, aux, exclusions)

    def test_formal_candidate_mapping_is_fail_closed(self):
        text = "Synthetic 1+2=3"
        meta = {"row_index": 2, "instance_id": "fixture-candidate", "status": "local_candidate_not_admitted",
                "expression_schema": "affine_fixture", "question": "1+2?", "answer": {"integer": 3},
                "proof_graph": {"nodes": []}, "canonical_instance_sha256": "fixture-canon",
                "prompt_sha256": "fixture-prompt", "gap_id": "F", "text_sha256": sha256(text.encode()).hexdigest()}
        row = {"text": text}
        adapted = adapt_formal_candidate(row, meta, partition="candidate", row_index=2)
        self.assertEqual(adapted["dependency_graph"], meta["proof_graph"])
        self.assertNotIn("entity_spans", adapted)
        self.assertEqual(adapt({0: adapted}, list(character_offsets(0, text))).by_query, {})
        with self.assertRaisesRegex(ValueError, "unsealed"):
            adapt_formal_candidate(row, meta, partition="blind", row_index=2)
        with self.assertRaisesRegex(ValueError, "digest"):
            adapt_formal_candidate({"text": text + "?"}, meta, partition="candidate", row_index=2)
        with self.assertRaisesRegex(ValueError, "disagree"):
            adapt_formal_candidate(row, meta, partition="candidate", row_index=1)
