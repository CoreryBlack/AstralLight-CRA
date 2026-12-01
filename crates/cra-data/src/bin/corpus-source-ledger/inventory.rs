use super::compare::{Document, Unit, brace_status, compare, keys};
use super::spans::{self, archive_files};
use super::{FINGERPRINT_VERSION, Result, lower_hex, require, sha256};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Component, Path};

const ACQUISITION: &str = "data/al-mathcorpus/acquisition/textbook-sources.tsv";
const FORMAL: &str = "experiments/verification/formal-corpus-admission-v1";
const PRIOR_NEMOTRON: &str = "experiments/verification/nemotron-candidate-audit-v1";
const NEMOTRON: &str = "nemotron/candidates";
const RETIRED: &str = "data/quarantine/retired-theorem-seed-v0.1";
const NEMOTRON_REV: &str = "ff4439c1073c87e006ab7ee5f1e5e28c4790dab3";

pub(super) fn json_file(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

pub(super) fn json_lines(path: &Path) -> Result<Vec<Value>> {
    fs::read_to_string(path)?
        .lines()
        .map(|line| Ok(serde_json::from_str(line)?))
        .collect()
}

pub(super) fn text<'a>(row: &'a Value, key: &str) -> Result<&'a str> {
    row[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("missing string field {key}").into())
}

fn file_sha(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(format!("{hash:x}", hash = hash.finalize()))
}

fn manifest(base: &Path, directory: &str) -> Result<Value> {
    let parent = base.join(directory);
    let spec = fs::read_to_string(parent.join("SHA256SUMS"))?;
    let mut unique = BTreeSet::new();
    let mut files = Vec::new();
    for line in spec.lines() {
        let (expected, name) = line.split_once("  ").ok_or("bad local SHA256SUMS syntax")?;
        let relative = Path::new(name);
        require(
            lower_hex(expected, 64)
                && !name.is_empty()
                && relative
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
                && unique.insert(name),
            "invalid or duplicate checksum entry",
        )?;
        let p = parent.join(relative);
        require(
            p.canonicalize()?.starts_with(parent.canonicalize()?)
                && p.symlink_metadata()?.is_file(),
            "checksum target is not a local regular file",
        )?;
        require(
            file_sha(&p)? == expected,
            format!("checksum mismatch at {directory}/{name}"),
        )?;
        files.push(json!({"path": format!("{directory}/{name}"), "sha256":expected, "bytes":p.metadata()?.len()}));
    }
    require(
        !files.is_empty(),
        format!("empty checksum manifest at {directory}"),
    )?;
    Ok(
        json!({"path":format!("{directory}/SHA256SUMS"),"sha256":sha256(spec),"matched_files":files}),
    )
}

struct LicenseEvidence {
    file: String,
    archive: Option<(&'static str, &'static str)>,
    marker: &'static str,
    edition_marker: Option<&'static str>,
    confidence: &'static str,
}

fn license_for(id: &str, path: &str) -> Result<LicenseEvidence> {
    const ARCHIVE: &str = "source.tar.gz";
    let pdf = |marker, edition_marker| LicenseEvidence {
        file: format!("processed/textbooks/{id}/book.txt"),
        archive: None,
        marker,
        edition_marker: Some(edition_marker),
        confidence: "marker_in_local_pdf_text_extract",
    };
    let local = |file, marker, confidence| LicenseEvidence {
        file: format!("{path}/{file}"),
        archive: None,
        marker,
        edition_marker: None,
        confidence,
    };
    let archive = |root, member, marker, confidence| LicenseEvidence {
        file: format!("{path}/{ARCHIVE}"),
        archive: Some((root, member)),
        marker,
        edition_marker: None,
        confidence,
    };
    Ok(match id {
        "ernst-intro-to-proof" => pdf("Attribution-Share Alike 4.0", "Version Fall 2026"),
        "open-logic-complete" => pdf("Commons Attribution 4.0", "2e19d09 (2026-11-24)"),
        "active-calculus-multivariable" => pdf("Attribution-ShareAlike 4.0", "2nd Edition"),
        "basic-analysis-i" | "basic-analysis-ii" => {
            pdf("Attribution-Share Alike 4.0", "version 6.3")
        }
        "notes-on-diffy-qs" => pdf("Attribution-Share Alike 4.0", "version 6.11"),
        "active-calculus-single" => local(
            "colophon.xml",
            "Creative Commons BY-SA license",
            "license_family_only_version_unverified",
        ),
        "openintro-statistics" => local(
            "LICENSE.md",
            "Attribution-ShareAlike 3.0 Unported",
            "local_text_license_figure_exceptions",
        ),
        "first-course-linear-algebra" => local(
            "bookinfo.xml",
            "Version 1.2 or any later version",
            "local_gfdl_marker_incomplete_source_and_compatibility_unreviewed",
        ),
        "basic-analysis-v6.3-source" => archive(
            "ra-00f5a8635cfba0d908cd95da53068572f30687b1",
            "LICENSE.md",
            "by-sa/4.0",
            "local_archive_license_marker",
        ),
        "open-logic-2e19d09-source" => archive(
            "OpenLogic-2e19d0957dca5effe1e739efb13018573bbc41ce",
            "LICENSE.md",
            "Attribution 4.0 International",
            "local_archive_license_marker",
        ),
        "mathlib4-v4.19.0" => archive(
            "mathlib4-c44e0c8ee63ca166450922a373c7409c5d26b00b",
            "LICENSE",
            "Apache License",
            "local_archive_code_license_marker",
        ),
        "mathematics-in-lean" => local(
            "license-index.html",
            "Text licensed under CC BY 4.0",
            "local_rendered_text_license_code_separate",
        ),
        "mathematics-in-lean-cff0128-release" => archive(
            "mathematics_in_lean-cff01285931648054c4fe6817baed0ccd45c0372",
            "html/index.html",
            "Text licensed under CC BY 4.0",
            "local_release_text_license_code_and_figures_separate",
        ),
        "mathematics-in-lean-author-v4.34.0" => archive(
            "mathematics_in_lean_source-f19ec8a45c4a2fbfe04a65cb1eb212931e3eb4db",
            "LICENSE",
            "Apache License",
            "local_archive_code_license_only_prose_mapping_pending",
        ),
        _ => {
            return Err(
                "unknown acquisition row: add a review scope before inventorying it".into(),
            );
        }
    })
}

fn textbooks(root: &Path, store: &Path, docs: &mut Vec<Document>) -> Result<Vec<Value>> {
    let table = fs::read_to_string(root.join(ACQUISITION))?;
    let mut seen = BTreeSet::new();
    let mut sources = Vec::new();
    for row in table.lines().skip(1).filter(|s| !s.is_empty()) {
        let [
            id,
            scope,
            edition,
            license_claim,
            dir,
            publisher,
            prior_status,
        ]: [&str; 7] = row
            .split('\t')
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| "incorrect acquisition TSV column count")?;
        let spec = license_for(id, dir)?;
        require(
            seen.insert(id)
                && dir.starts_with("textbooks/")
                && dir.split('/').count() == 2
                && Path::new(dir)
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
                && publisher.starts_with("https://"),
            "invalid or duplicate acquisition identity",
        )?;
        let mut file_manifests = vec![manifest(store, dir)?];
        let content = if let Some((arc_root, member)) = spec.archive {
            archive_files(
                &store.join(&spec.file),
                arc_root,
                &BTreeSet::from([member.to_string()]),
            )?
            .remove(member)
            .ok_or("license archive member missing")?
        } else {
            fs::read_to_string(store.join(&spec.file))?
        };
        require(
            content.contains(spec.marker),
            format!("local license marker not found: {id}"),
        )?;
        if let Some(edition_marker) = spec.edition_marker {
            require(
                content
                    .lines()
                    .take(180)
                    .any(|line| line.contains(edition_marker)),
                format!("PDF text edition marker not found: {id}"),
            )?;
            file_manifests.push(manifest(store, &format!("processed/textbooks/{id}"))?);
            docs.push(Document {
                id: spec.file.clone(),
                text: content.clone(),
            });
        }
        let revision = edition
            .split(|c: char| c.is_whitespace() || c == ',')
            .find(|s| lower_hex(s, 40));
        if let Some(hash) = revision {
            require(
                publisher.contains(hash)
                    && spec.archive.is_none_or(|(root, _)| root.ends_with(hash)),
                "inconsistent recorded revision locator",
            )?;
        }
        if id == "mathematics-in-lean" {
            file_manifests.push(manifest(store, &format!("{dir}/rendered"))?);
        }
        if matches!(
            id,
            "active-calculus-single" | "openintro-statistics" | "first-course-linear-algebra"
        ) {
            for file in file_manifests[0]["matched_files"]
                .as_array()
                .ok_or("missing checksummed files")?
            {
                let file = text(file, "path")?;
                let name = Path::new(file)
                    .file_name()
                    .and_then(|f| f.to_str())
                    .ok_or("invalid acquisition file name")?;
                if (name.starts_with("sec-") && name.ends_with(".xml"))
                    || name.ends_with("_distribution.tex")
                    || (name.starts_with("chapter-") && name.ends_with(".xml"))
                {
                    docs.push(Document {
                        id: file.to_string(),
                        text: fs::read_to_string(store.join(file))?,
                    });
                }
            }
        }
        let family = match id {
            "open-logic-complete" | "open-logic-2e19d09-source" => "open-logic",
            "basic-analysis-i" | "basic-analysis-ii" | "basic-analysis-v6.3-source" => {
                "basic-analysis"
            }
            "active-calculus-single" | "active-calculus-multivariable" => "active-calculus",
            "mathematics-in-lean"
            | "mathematics-in-lean-cff0128-release"
            | "mathematics-in-lean-author-v4.34.0" => "mathematics-in-lean",
            _ => id,
        };
        sources.push(json!({"id":id,"source_family_hint":family,"kind":if id=="mathlib4-v4.19.0" {"formal_library_not_textbook"} else {"textbook_acquisition"},
            "scope":scope,"recorded_edition":edition,"recorded_commit":revision,"publisher_locator":publisher,
            "revision_evidence":match (spec.archive,revision,spec.edition_marker) {
                (Some(_),Some(_),_)=>"archive_root_and_recorded_pinned_locator_agree",
                (None,Some(_),Some(_))=>"pinned_locator_recorded_and_pdf_edition_marker_seen",
                (None,Some(_),None)=>"pinned_locator_recorded_not_independently_authenticated",
                (_,None,Some(_))=>"pdf_edition_marker_seen_no_full_commit_checked", _=>"recorded_only"},
            "license":{"recorded_claim":license_claim,"local_locator":spec.archive.map_or_else(||spec.file.clone(),|(r,m)|format!("{}!/{r}/{m}",spec.file)),
                "marker":spec.marker,"marker_source_sha256":sha256(content),"scope":spec.confidence},
            "previous_status":prior_status,"approved_for_any_formal_use":false,"local_integrity":file_manifests}));
    }
    require(sources.len() == 15, "unexpected recorded acquisition count")?;
    Ok(sources)
}

fn rendered_check(store: &Path) -> Result<Value> {
    let base = "textbooks/mathematics-in-lean";
    let dir = store.join(format!("{base}/rendered"));
    let pairs = fs::read_dir(&dir)?
        .map(|p| {
            Ok(p?
                .file_name()
                .into_string()
                .map_err(|_| "non-UTF8 rendered chapter name")?)
        })
        .collect::<Result<BTreeSet<_>>>()?
        .into_iter()
        .filter(|f| f.ends_with(".html"))
        .map(|f| (format!("html/{f}"), dir.join(f)))
        .chain([(
            "html/index.html".to_string(),
            store.join(format!("{base}/license-index.html")),
        )])
        .collect::<BTreeMap<_, _>>();
    require(
        pairs.len() == 14,
        "unexpected rendered chapter/locator count",
    )?;
    let archive = archive_files(
        &store.join("textbooks/mathematics-in-lean-cff0128-source/source.tar.gz"),
        "mathematics_in_lean-cff01285931648054c4fe6817baed0ccd45c0372",
        &pairs.keys().cloned().collect(),
    )?;
    let matches = pairs.iter().map(|(name,file)| Ok(json!({"archive_member":name,
        "byte_equal":fs::read(file)? == archive.get(name).ok_or("rendered archive file missing")?.as_bytes()})))
        .collect::<Result<Vec<_>>>()?;
    Ok(
        json!({"compared_pairs":matches.len(),"byte_equal_pairs":matches.iter().filter(|r|r["byte_equal"]==true).count(),
        "files":matches,"author_literate_revision_equivalence":"not_reviewed"}),
    )
}

fn canonical_post(url: &str) -> Option<String> {
    let (host, resource) = url.strip_prefix("https://")?.split_once("/questions/")?;
    if !matches!(host, "math.stackexchange.com" | "mathoverflow.net") {
        return None;
    }
    let n = resource.split(['/', '?', '#']).next()?;
    if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n = n.parse::<u64>().ok()?;
    (n > 0).then(|| format!("https://{host}/questions/{n}"))
}

const SPOT: &[(&str, &str, &str, &str, &str)] = &[
    (
        "d24bf0ec-426e-487a-b190-02e83293a5dd",
        "53f09af6630ea63a4712bd4ebcc11cdc6b01be24abeed350dc6d5689aaf23c74",
        "ec4f597ff3f0455b3736a24a3dca64709a7cd9c723430384712254c3b1832b41",
        "consistent_under_standard_interpretation",
        "Choose three vertices on each side of the complete bipartite graph; each resulting K3,3 has six cycles (delete one of its six perfect matchings).",
    ),
    (
        "77d7f318-8078-402c-ad46-b24ecdb235d5",
        "940786b321e99c0bf489013d5d6b5c406299a568d1fda09bfe5fc6c7f2511f40",
        "5b066845c72a17c83aa5256326d01f1c3e4b2cd6a54c7e10282587d9101a2649",
        "consistent_under_standard_interpretation",
        "Integrate half the squared radius over one petal, from zero to pi/2, then sum four disjoint petals.",
    ),
    (
        "71ecaf39-964c-496b-ad57-ac7019d6e048",
        "93483c3610b46481f7159ec814c4cca296dd265833bb4ceb421fbb7f386859ce",
        "8d2ae737a50f8462c330da807a8b5c47219f98e5e84501c67ab394b43f3be5aa",
        "conditional_prompt_does_not_specify_branch",
        "The principal logarithm gives exp(-pi/2), consistent to five decimals. Other logarithm branches give other positive real values; uniqueness is unproved without a convention.",
    ),
    (
        "b2efd8c5-df4a-4ff7-bf0d-1f35b5d952d8",
        "275de06357d111c40f11ffe81b820e312bb5d9545b86a6128509c38e3a074e29",
        "3fdba35f04dc8c462986c992bcf875546257113072a909c162f7e470e581e278",
        "consistent_under_standard_interpretation",
        "Factor the squared odd leg as (hypotenuse minus other leg) times (hypotenuse plus other leg); the equal factor pair is degenerate. Three distinct prime factors yield 27 divisors and 13 unequal pairs.",
    ),
    (
        "382fe4ad-6fd9-43b1-971b-0e47948250e5",
        "bbf57dca499ecaa06d7f41e472250501d63c793b8137c70d088ee2e2ea041544",
        "c17edaae86e4016a583e098582f6dbf3eccade8ef83747df9ba617ded9d31309",
        "consistent_under_standard_interpretation",
        "Combine the conjugate factors to get one plus a cube, raised to the 100th power, times one plus x. The two sets of 101 positive-coefficient monomials have distinct residues modulo 3.",
    ),
];

fn candidates(root: &Path, store: &Path, units: &mut Vec<Unit>) -> Result<Value> {
    let history = json_file(&root.join(PRIOR_NEMOTRON).join("report.json"))?;
    let quarry = json_file(&root.join(FORMAL).join("nemotron-quarantine.json"))?;
    let local = manifest(store, NEMOTRON)?;
    let mut ids = BTreeSet::new();
    let mut posts: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut rows = Vec::new();
    let mut spot = Vec::new();
    let mut counts = [0usize; 2];
    for (i, name) in ["stackexchange-cc-by-sa.jsonl", "missing-source-url.jsonl"]
        .into_iter()
        .enumerate()
    {
        let path = store.join(NEMOTRON).join(name);
        let digest = file_sha(&path)?;
        require(
            history["pinned_dataset_revision"] == NEMOTRON_REV
                && quarry["pinned_dataset_revision"] == NEMOTRON_REV
                && history["shards_sha256"][name] == digest
                && quarry["shards_sha256"][name] == digest,
            "Nemotron shard fails prior independent checksum",
        )?;
        for (line, raw) in json_lines(&path)?.iter().enumerate() {
            let id = text(raw, "uuid")?;
            require(
                id.len() == 36
                    && id.split('-').map(str::len).eq([8, 4, 4, 4, 12])
                    && id.split('-').all(|s| lower_hex(s, s.len()))
                    && ids.insert(id.to_string())
                    && raw["review_status"] == "candidate_unverified",
                "invalid duplicate candidate or changed status",
            )?;
            counts[i] += 1;
            let post = canonical_post(text(raw, "url")?);
            require(
                if i == 0 {
                    post.is_some()
                        && raw["data_source"] == "StackExchange-Math"
                        && raw["provenance_status"] == "source_url_available"
                } else {
                    post.is_none()
                        && raw["url"] == "N/A"
                        && raw["data_source"] == "AoPS"
                        && raw["provenance_status"] == "quarantined_missing_source_url"
                },
                "unexpected candidate provenance",
            )?;
            let problem = text(raw, "problem")?;
            let answer = text(raw, "expected_answer")?;
            let (exact, normalized, structure) = keys(problem);
            let answer_sha = sha256(answer);
            if let Some(post) = &post {
                posts
                    .entry(post.clone())
                    .or_default()
                    .push((id.to_string(), answer_sha.clone()));
            }
            if let Some((_, p, a, status, note)) = SPOT.iter().find(|s| s.0 == id) {
                require(
                    *p == exact && *a == answer_sha,
                    "candidate payload differs from manually reviewed case",
                )?;
                spot.push(json!({"id":id,"status":status,"review_basis":note}));
            }
            rows.push(json!({"id":id,"shard":name,"line_one_based":line+1,"source_offset_bytes":raw["source_offset_bytes"],
                "publisher_post_locator":post,"publisher_source_revision":null,"original_rights_status":"unverified",
                "dataset_license_claim":text(raw,"license")?,"exact_sha256":exact,"normalized_sha256":normalized,"structure_sha256":structure,
                "syntax_review":brace_status(problem,false),"status":"quarantined"}));
            units.push(Unit {
                id: id.to_string(),
                group: if i == 0 {
                    "nemotron_stackexchange"
                } else {
                    "nemotron_aops"
                },
                text: problem.to_string(),
            });
        }
    }
    let post_groups:Vec<_>=posts.iter().filter(|(_,rows)|rows.len()>1).map(|(p,rows)|json!({"post_locator":p,
        "ids":rows.iter().map(|r|&r.0).collect::<Vec<_>>(),"distinct_answer_string_count":rows.iter().map(|r|&r.1).collect::<BTreeSet<_>>().len()})).collect();
    require(
        history["candidate_rows"] == rows.len()
            && history["missing_source_rows"] == counts[1]
            && history["distinct_publisher_posts"] == posts.len()
            && history["post_collision_keys"] == post_groups.len()
            && spot.len() == SPOT.len(),
        "candidate coverage differs from prior evidence",
    )?;
    Ok(
        json!({"dataset":"NVIDIA Nemotron Math candidate windows","dataset_revision":NEMOTRON_REV,
        "upstream_dataset_locator":"not verified from the saved candidate-audit evidence; dataset revision is recorded, not an original problem locator",
        "input_windows":json_file(&store.join(NEMOTRON).join("report.json"))?["input_windows"],"local_integrity":local,"candidate_count":rows.len(),
        "linked_count":counts[0],"missing_source_count":counts[1],"distinct_publisher_posts":posts.len(),"post_collision_group_count":post_groups.len(),
        "post_collisions":post_groups,"records":rows,"manual_math_spot_checks":spot,
        "scope":"Only five hash-bound answer checks (nonrandom, chosen for short independent derivations); no corpus-wide validation, full solution/reasoning review, answer reconciliation, source-rights clearance or admission. Linked publisher IDs are not post revisions."}),
    )
}

pub(super) fn run(root: &Path, store: &Path) -> Result<Value> {
    require(
        store.join("textbooks").is_dir(),
        "local acquisition content unavailable; mount the existing image read-only or provide its local source root",
    )?;
    let historical = root.join(FORMAL);
    let policy_path = root.join("data/al-mathcorpus/theorem-admission.json");
    let policy = json_file(&policy_path)?;
    let retired = &policy["permanently_retired"][0];
    require(
        policy["language"] == "en"
            && ["training_shards", "knowledge_retrieval_shards"]
                .iter()
                .all(|s| policy[s].as_array().is_some_and(Vec::is_empty))
            && retired["archive_path"] == RETIRED
            && [
                "training",
                "tokenizer_fit",
                "knowledge_retrieval",
                "derived_reentry",
            ]
            .iter()
            .all(|s| retired[s] == false),
        "theorem policy no longer matches this inventory snapshot",
    )?;
    let formal = json_file(&historical.join("admission.json"))?;
    let counts = &formal["counts"];
    require(
        formal["decision"] == "NO_FORMAL_ADMISSION"
            && formal["formal_split_assignment"]["status"] == "not_frozen"
            && ["train", "dev", "test", "exam"].iter().all(|s| {
                formal["formal_split_assignment"][s]
                    .as_array()
                    .is_some_and(Vec::is_empty)
            })
            && ["training", "dev", "test", "exam", "retrieval"]
                .iter()
                .all(|s| counts[format!("formal_{s}_admitted")] == 0),
        "prior formal decision no longer matches this snapshot",
    )?;
    let old_pins = vec![manifest(root, FORMAL)?, manifest(root, PRIOR_NEMOTRON)?];
    let mut mounted_pins = Vec::new();
    for dir in [
        "basic-analysis-v6.3",
        "basic-analysis-v6.3-dependencies-v0.1",
        "open-logic-2e19d09-review-v0.1",
    ] {
        mounted_pins.push(manifest(store, &format!("processed/theorem-cards/{dir}"))?);
    }
    for (section, source, pdf) in [
        (
            "open_logic",
            spans::LOGIC,
            "textbooks/open-logic-complete/book.pdf",
        ),
        (
            "basic_analysis",
            spans::BASIC,
            "textbooks/basic-analysis-i/book.pdf",
        ),
    ] {
        require(
            formal[section]["source_archive_sha256"] == file_sha(&store.join(source))?
                && formal[section]["pdf_sha256"] == file_sha(&store.join(pdf))?,
            "theorem source PDF or archive disagrees with historical artifact",
        )?;
    }
    let mut docs = Vec::new();
    let acquisitions = textbooks(root, store, &mut docs)?;
    let mut units = Vec::new();
    let theorem = spans::review(store, &historical, &mut units)?;
    let real = candidates(root, store, &mut units)?;
    let comparison = compare(&units, &docs);
    let retired_present = root.join(RETIRED).is_dir();
    let protocol = "experiments/protocol/evaluation_protocol.yaml";
    let protocol_draft = fs::read_to_string(root.join(protocol))?.contains("draft_not_frozen");
    Ok(
        json!({"schema":"cra-corpus-source-ledger-v1","fingerprint_version":FINGERPRINT_VERSION,
        "formal_admission":false,"source_of_truth":"local verification evidence only; no official admission role",
        "counts":{"acquisitions":acquisitions.len(),"theorem_review_records":theorem["open_logic"]["records_count"].as_u64().unwrap_or(0)+theorem["basic_analysis"]["records_count"].as_u64().unwrap_or(0),
            "span_and_candidate_comparison_units":units.len(),"real_candidate_rows":real["candidate_count"],"formal_admitted":0},
        "inputs":{"acquisition":{"path":ACQUISITION,"sha256":file_sha(&root.join(ACQUISITION))?},"historical_verification":old_pins,"mounted_review_artifacts":mounted_pins,
            "theorem_policy":{"path":"data/al-mathcorpus/theorem-admission.json","sha256":file_sha(&policy_path)?},"protocol":{"path":protocol,"sha256":file_sha(&root.join(protocol))?,"draft_marker_present":protocol_draft}},
        "storage":{"default_store_has_local_textbooks":root.join("data/corpus-store/textbooks").is_dir(),
            "note":"Prior references to data/corpus-store/... are historical mount-relative locators and unavailable at that literal path without a mount. This audit read a separate explicit local source root; no remote lookups."},
        "acquisitions":acquisitions,"rendered_release_comparison":rendered_check(store)?,"theorem_spans":theorem,"real_math_candidates":real,"comparison":comparison,
        "quarantine":{"nemotron_all_rows":true,"textbook_quarantined_ids":["active-calculus-single","first-course-linear-algebra"],
            "retired_seed_locator":RETIRED,"retired_seed_directory_present":retired_present,"retired_seed_payload_opened":false,
            "retired_seed_policy_counts":{"theorem_cards":retired["theorem_cards"],"linked_problems":retired["linked_problems_quarantined"]},
            "theorem_review_only":true,"all_local_acquisitions_excluded_from_formal_use":true},
        "blind_and_exam":{"status":"blocked_no_frozen_private_index_supplied_or_checked","checked_blind_records":0,"checked_exam_records":0,"formal_exclusion_clearance":false},
        "unknowns":["No network or signature authentication of publisher revisions; exact matching is local and bounded.",
            "License markers are attribution evidence, not use approval; exception assets, figure rights, original Nemotron rights and Mathematics in Lean prose/code mapping remain open.",
            "Not all English textbook spans, archive contents, raw upstream windows or programmatic corpora were searched; no global uniqueness claim.",
            "No independent end-to-end proof closure, complete mathematical review, or semantic contamination clearance."]}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_locator_canonicalization_is_host_and_question_id_scoped() {
        assert_eq!(
            canonical_post("https://math.stackexchange.com/questions/43/title#5").as_deref(),
            Some("https://math.stackexchange.com/questions/43")
        );
        for u in [
            "http://math.stackexchange.com/questions/43",
            "https://math.stackexchange.com.evil.test/questions/43",
            "https://mathoverflow.net/questions/0",
            "https://mathoverflow.net/questions/+43",
            "N/A",
        ] {
            assert_eq!(canonical_post(u), None);
        }
    }
}
