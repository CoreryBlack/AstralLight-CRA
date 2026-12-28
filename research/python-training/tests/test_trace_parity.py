"""Read-by-read trace parity: branch normalization, gates, writes and pooling.

The archived decoder fixtures compare final logits and gradients.  This test
additionally compares the internal continuous trace of the first CRA block
against the independent oracle: positional softmax weights, ordered-pair
weights, mix gate, mixed read, post-write slot state, pooling weights and the
pooled head output.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parity_utils import FIXTURE_ROOT, REPOSITORY, build_model, case_tensors  # noqa: E402

from cra_training.model import cra_attention, rms_norm  # noqa: E402
from cra_training.selection import segment_layout  # noqa: E402


def load_oracle():
    path = REPOSITORY / "reference/pytorch/decoder.py"
    spec = importlib.util.spec_from_file_location("decoder_oracle", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TraceParity(unittest.TestCase):
    def test_first_cra_block_continuous_trace(self):
        oracle = load_oracle()
        case = json.loads((FIXTURE_ROOT / "C0.input.json").read_text())
        arm, config, batch, raw = oracle._read_case(case)
        leaves = oracle._make_leaves(raw, torch.float64)
        blocks = oracle._make_blocks(leaves, arm, config)
        head_width = config["width"] // config["heads"]
        slot_width = config["slot_width"]
        slots = config["slots"]
        rounds = config["rounds"]

        model, backend = build_model(case, "fp64")
        tokens, segments, lengths = case_tensors(case)
        layout = segment_layout(segments)
        block = model.block.__getattr__("1")
        embedded = torch.nn.functional.embedding(tokens, model.embedding.weight)
        offsets = (
            torch.arange(tokens.shape[0]) * tokens.shape[1]
        ).unsqueeze(-1)
        states = embedded.reshape(-1, config["width"])[
            (layout.order + offsets).reshape(-1)
        ]
        states = states * layout.valid.reshape(-1, 1).double()
        states = states.reshape(tokens.shape[0], tokens.shape[1], config["width"])
        normalized = rms_norm(states, block.attention_norm)
        _, _, trace = cra_attention(
            block.attention,  # type: ignore[arg-type]
            normalized,
            layout,
            backend,
            model.config,
            record_trace=True,
        )
        assert trace is not None

        tolerance = 1e-11
        total_reads = 0
        total_pools = 0
        for sample, sample_rows in enumerate(batch):
            segment_list = [
                None if row is None else row["segment"] for row in sample_rows
            ]
            zeros = leaves["embedding.weight"].new_zeros(config["width"])
            rows = [
                leaves["embedding.weight"][row["token"]] if row is not None else zeros
                for row in sample_rows
            ]
            normalized_rows = [
                oracle._rms_norm(row, blocks[0]["attention_norm"]) for row in rows
            ]
            history = {"pairs": [], "continuous": []}
            oracle._cra_attention(
                normalized_rows, segment_list, blocks[0], config, history
            )
            flat = history["continuous"]
            pair_reads = history["pairs"]
            position = 0
            read_index = 0
            prefix_lengths = {}
            for row_index, row in enumerate(sample_rows):
                if row is None:
                    continue
                ordinal = sum(
                    1
                    for previous in segment_list[: row_index + 1]
                    if previous == row["segment"]
                )
                prefix_lengths[row_index] = ordinal
            for row_index in range(len(sample_rows)):
                if sample_rows[row_index] is None:
                    continue
                sorted_row = int(layout.inverse[sample, row_index])
                start = int(layout.start[sample, sorted_row])
                prefix_length = sorted_row - start + 1
                self.assertEqual(prefix_length, prefix_lengths[row_index])
                for head in range(config["heads"]):
                    for round_index in range(rounds):
                        for slot in range(slots):
                            pairs = pair_reads[read_index]
                            position_weights = flat[position : position + prefix_length]
                            position += prefix_length
                            pair_weights = flat[position : position + len(pairs)]
                            position += len(pairs)
                            gate = flat[position]
                            position += 1
                            read = flat[position : position + head_width]
                            position += head_width
                            state_after = flat[position : position + slot_width]
                            position += slot_width

                            ours_position = trace["rounds"][round_index][
                                "position_weights"
                            ][sample, sorted_row, head, slot, start : start + prefix_length]
                            self.assertLess(
                                float(
                                    (
                                        ours_position.double()
                                        - torch.tensor(position_weights, dtype=torch.float64)
                                    ).abs().max()
                                ),
                                tolerance,
                                msg=f"position weights sample {sample} row {row_index}",
                            )
                            ours_pairs = trace["rounds"][round_index]["pair_weights"][
                                sample, sorted_row, head, slot, : len(pairs)
                            ]
                            if len(pairs):
                                self.assertLess(
                                    float(
                                        (
                                            ours_pairs.double()
                                            - torch.tensor(pair_weights, dtype=torch.float64)
                                        ).abs().max()
                                    ),
                                    tolerance,
                                    msg=f"pair weights sample {sample} row {row_index}",
                                )
                            ours_gate = trace["rounds"][round_index]["mix_gate"][
                                sample, sorted_row, head, slot
                            ]
                            self.assertLess(
                                abs(float(ours_gate) - gate),
                                tolerance,
                                msg="mix gate",
                            )
                            ours_read = trace["rounds"][round_index]["read"][
                                sample, sorted_row, head, slot
                            ]
                            self.assertLess(
                                float(
                                    (ours_read.double() - torch.tensor(read, dtype=torch.float64)).abs().max()
                                ),
                                tolerance,
                                msg="mixed read",
                            )
                            ours_state = trace["rounds"][round_index]["state_after"][
                                sample, sorted_row, head, slot
                            ]
                            self.assertLess(
                                float(
                                    (
                                        ours_state.double()
                                        - torch.tensor(state_after, dtype=torch.float64)
                                    ).abs().max()
                                ),
                                tolerance,
                                msg="slot writeback",
                            )
                            read_index += 1
                            total_reads += 1
                    pool_weights = flat[position : position + slots]
                    position += slots
                    pooled = flat[position : position + head_width]
                    position += head_width
                    ours_pool = trace["pool_weights"][sample, sorted_row, head]
                    self.assertLess(
                        float(
                            (ours_pool.double() - torch.tensor(pool_weights, dtype=torch.float64)).abs().max()
                        ),
                        tolerance,
                        msg="pool weights",
                    )
                    pooled_ours = torch.sum(
                        trace["pool_weights"][sample, sorted_row, head][:, None]
                        * trace["rounds"][-1]["read"][sample, sorted_row, head],
                        dim=0,
                    )
                    self.assertLess(
                        float((pooled_ours.double() - torch.tensor(pooled, dtype=torch.float64)).abs().max()),
                        tolerance,
                        msg="pooled output",
                    )
                    total_pools += 1
            self.assertEqual(position, len(flat))
        self.assertGreater(total_reads, 0)
        self.assertGreater(total_pools, 0)


if __name__ == "__main__":
    unittest.main()
