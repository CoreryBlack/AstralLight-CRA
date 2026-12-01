# CRA corpus source ledger v1

Task 3; local acquisition and review evidence only. This ledger is neither a corpus manifest nor an admission, split, training, tokenizer-fit, retrieval, or evaluation release. It contains no original passages, problems, answers, model reasoning, or private holdout content. Earlier records remain unchanged.

## Evidence and coverage

- `ledger.json` covers 15 acquisition entries (14 textbook manifestations, including editions or overlapping copies, and one formal code library). It matches 76 files listed in the acquisition and processed-text checksum manifests and records edition/revision evidence, local license locators, marker hashes and scope. It separately matches seven files in the historical audit bundles, eight mounted theorem-review files and three mounted candidate files against their saved manifests. These are local integrity and attribution observations, not authentication of a publisher or clearance of all asset rights. The PDF license markers were checked in the saved extracts, not by rendering the PDFs again. The Mathematics in Lean release comparison found 14/14 byte matches (13 published chapters and the license-bearing index); it does not equate those files with the separate literate author revision.
- Open Logic: seven records, nine raw spans. Basic Analysis: 14 selection and four dependency records, 60 raw span instances. All 69 statement/proof/context instances matched exact line slices of the pinned local archives. The syntax scan found balanced braces in all 69 spans and 958 candidate prompts; it did not parse TeX, expand macros, render, or verify a proof. Recorded PDF pages were carried as evidence, not freshly located. Dependency closure remains open.
- Nemotron: two locally hash-checked candidate shards from a bounded 11-window extraction, 958 distinct rows (721 with canonical StackExchange post links, 237 AoPS with no original problem URL). The 721 linked rows map to 712 posts, with eight repeated-post groups; all eight contain differing answer strings, which is not evidence of mathematical disagreement. Five hash-bound, nonrandom answer spot checks found four consistent under standard interpretations and one conditional on an unspecified complex-log branch. Original post revisions and rights, solution quality, and corpus-wide correctness were not verified. All 958 candidates remain quarantined. The two already-quarantined textbook entries remain so; the retired seed directory was located but its payload was neither read nor reused.
- Comparison: 1,027 span/candidate units gave three raw and three whitespace-folded collision groups, all reuse within the Basic Analysis review material. One conservative numeric-shape hint among 810 eligible units linked two candidate variants already in the same post group. Twenty whole documents (six PDF text extracts, four Active Calculus XML sections, five OpenIntro TeX sections, five linear algebra chapter entry points) gave zero whole-document folded collisions, 12 shared long folded line keys, and two whole-unit containment hits in the Basic Analysis Volume I extract (both existing context spans; 989 eligible units × 20 documents). This is not fuzzy or semantic deduplication. It did not compare against pooled v2 train/validation/reserve, other programmatic corpora, the rest of each archive, the full upstream dataset, or any private holdout.

Earlier artifact references under `data/corpus-store/...` are mount-relative locators and are unavailable when the default mount is absent. The run used the existing `data/al-mathcorpus-10gb.sparsebundle` at a separate temporary read-only mount. No external retrieval was made. In the ledger, mounted locators are relative to that explicit mount; historical artifacts remain in their original workspace paths.

## Metadata bridge and private exclusion check

`fingerprint_version` is `cra-corpus-text-v1`. Theorem keys are `theorem_spans.open_logic.records[].spans[]` and `theorem_spans.basic_analysis.records[].spans[]`. Real candidate keys are `real_math_candidates.records[]`. Each exports `id`, `exact_sha256`, `normalized_sha256`, and `structure_sha256`. `comparison.document_comparison.documents[]` exports full-document `path` and `normalized_sha256` (not span digests). Exact hashes use original UTF-8 bytes. Normalized hashes use SHA-256 of Rust `text.split_whitespace().collect::<Vec<_>>().join(" ")`; case, punctuation, Unicode and mathematical notation are not otherwise changed. Structure hashes additionally replace each contiguous ASCII digit run with U+241F, `N`, U+241F unless the run touches a letter, underscore or backslash. Interpret structural hashes only as blocking hints, never semantic matches or clearance.

```text
corpus-source-ledger check-contract <review.json> <private-exclusions.json> <trusted-private-sha256>
```

Both JSON envelopes contain exactly `schema`, `fingerprint_version`, and `records`. Use `cra-reviewed-source-metadata-v1` for the review envelope and `cra-private-exclusion-index-v1` for the separately held, byte-pinned exclusion envelope. Both use the same `identity` object with these required fields:

| Fields | Constraints |
| --- | --- |
| `id`, `source_id`, `source_family` | Opaque matching identifiers; 1–96 lowercase ASCII alphanumeric/hyphen characters, starting alphanumeric. |
| `source_revision` | Nonzero lowercase 40- or 64-hex digest. |
| `source_artifact_sha256`, `locator_sha256`, `exact_sha256`, `normalized_sha256`, `structure_sha256` | Nonzero lowercase 64-hex digests. Use consistent source, locator and fingerprint construction across the three partitions. |

Each review record has exactly `identity`, `license_evidence_sha256`, `syntax_review_sha256`, and `math_review_sha256`; review evidence values are nonzero lowercase SHA-256 references, not approvals. Each exclusion record has exactly `identity` and `holdout`, with `holdout` set to `blind` or `exam`. All three partitions must be nonempty. Unknown fields (including payload fields), duplicate record IDs, a missing/mismatched trusted exclusion byte hash, or an intersection in any identity field between any two partitions fail closed. Success prints counts and `metadata_disjoint_only`, not private identities, hashes, locators, or an approval. The check does not authenticate the trusted digest, recompute keys from private material, prove completeness or review quality, or prevent the use of allowed fields as covert channels. Keep the private index, its unkeyed hashes and the process output in a trusted review context. No actual private exclusion manifest was supplied or checked; current blind/exam clearance is **blocked**.

## Verification

Task `CRA-3-source-ledger-v1`; one responsible agent, locating and assembling local evidence without delegation. The final run used macOS arm64, Rust `1.99.0`, Cargo `1.99.0`, cached dependencies with `--locked --offline`, and a newly created temporary read-only image mount. Working directory: independent CRA root. Commands below use `$root` for that root and `$t` for a fresh temporary run directory. The isolated manifest was made by copying `Cargo.lock` and `crates/{cra-data,cra-models,cra-reference}` into `$t/build`, then by `perl -pe 's/, "crates\/cra-gpu"//g' Cargo.toml > "$t/build/Cargo.toml"`. No shared manifests were edited for this task. The root locked run was blocked during a concurrent GPU workspace/lock update; the isolated run does not cover `cra-gpu` or a full workspace gate.

```sh
rustfmt --edition 2024 --check crates/cra-data/src/bin/corpus-source-ledger.rs
cargo check --locked --offline --manifest-path "$t/build/Cargo.toml" -p cra-data --bin corpus-source-ledger
cargo test --locked --offline --manifest-path "$t/build/Cargo.toml" -p cra-data --bin corpus-source-ledger
cargo clippy --locked --offline --manifest-path "$t/build/Cargo.toml" -p cra-data --bin corpus-source-ledger -- -D warnings
hdiutil attach -readonly -noautoopen -nobrowse -mountpoint "$t/mount" "$root/data/al-mathcorpus-10gb.sparsebundle"
cargo run --locked --offline --manifest-path "$t/build/Cargo.toml" -p cra-data --bin corpus-source-ledger -- inventory "$root" "$t/mount" > "$t/ledger.json"
cmp "$t/ledger.json" "$root/experiments/verification/corpus-source-ledger-v1/ledger.json"
shasum -a 256 "$t/ledger.json"
hdiutil detach "$t/mount"
```

Final run: `2026-12-01T12:45:38Z`–`12:45:58Z`, exit 0; eight Rust tests passed, zero failed/ignored/filtered. Earlier inventory development probes failed on tar metadata, a license marker, and a source-path field and were corrected against local inputs. The first isolated lint found two style warnings; both were corrected. The final rerun produced a byte-identical ledger and detached the mount. `SHA256SUMS` pins the delivered ledger. The real holdout check, full workspace gate, upstream verification, training and tokenizer execution were not run. No production call, policy, persistence, recovery or audit chain was changed.
