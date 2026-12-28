//! Single-use experimental arms. Network updates never occur on the read-only path.
use crate::{
    Archive, Executor, Journal, SNAPSHOT, Strategy, World,
    baselines::{Arm, CONTEXT, Exposure, Memory, VOCAB},
    neural::CraBaseline,
};
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// Deterministic random initializations only establish plumbing. They are
/// labeled separately to prevent interpreting their accuracy as a trained control.
pub fn neural_start(source: &str) -> Result<CraBaseline> {
    let model = if let Some(seed) = source.strip_prefix("init=") {
        CraBaseline::new(VOCAB, CONTEXT, seed.parse()?)?
    } else {
        CraBaseline::load(source)?
    };
    ensure!(
        (model.vocab(), model.context()) == (VOCAB, CONTEXT),
        "wrong control profile"
    );
    Ok(model)
}

pub fn transcript_id(rows: &[Exposure]) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(rows)?)))
}

#[derive(Clone, Copy, Serialize)]
pub struct Protocol {
    pub seed_a: u64,
    pub seed_b: u64,
    pub questions: u8,
    pub strategy: Strategy,
}

impl Protocol {
    pub fn pair(&self) -> Result<[World; 2]> {
        ensure!(self.questions <= 16, "question budget exceeds protocol");
        let a = World::new(0, self.seed_a)?;
        let b = World::new(1, self.seed_b)?;
        ensure!(
            (0..3).any(|op| (0..64).any(|x| a.answer(x, &[op]) != b.answer(x, &[op]))),
            "identical worlds"
        );
        Ok([a, b])
    }

    /// Each arm gets exactly the same visible rows. None of the solution
    /// structures, model predictions or verifier feedback go into this file.
    pub fn contacts(&self) -> Result<[Vec<Exposure>; 2]> {
        let [a, b] = self.pair()?;
        let mut m = Archive::default();
        let first = m.inspect(&a, self.strategy, self.questions)?.transcript();
        let second = m.inspect(&b, self.strategy, self.questions)?.transcript();
        Ok([first, second])
    }

    /// A -> serialize and clear -> B -> serialize and clear -> A and B.
    /// The CLI also permits separate processes for the persistence control.
    pub fn symbolic(&self) -> Result<Value> {
        let [a, b] = self.pair()?;
        let reader = Executor::frozen()?;
        let (pre, first, now, durable) = {
            let mut memory = Archive::default();
            let pre = a.score(&memory, &reader)?;
            let first = memory.inspect(&a, self.strategy, self.questions)?;
            let now = a.score(&memory, &reader)?;
            (pre, first, now, memory.encode()?)
        };
        let (restored, second, merged) = {
            let mut memory = Archive::decode(&durable)?;
            let restored = a.score(&memory, &reader)?;
            ensure!(now == restored, "persistence mismatch");
            let second = memory.inspect(&b, self.strategy, self.questions)?;
            (restored, second, memory.encode()?)
        };
        let reload = Archive::decode(&merged)?;
        let second_after = b.score(&reload, &reader)?;
        let first_after = a.score(&reload, &reader)?;
        let retention = restored.compare(&first_after)?;
        let conflicts = first_after.contrast(&second_after, &a, &b)?;
        Ok(json!({
            "schema":"cra-finite-knowledge-v1","protocol":self, "snapshot":SNAPSHOT,"optimizer_steps":0,
            "initial":pre.groups,"after_a":now,"reload_equal":true,"after_b":second_after,"a_after_b":first_after,
            "retention":retention,"conflicts":conflicts,"journal_a":summary(&first)?,"journal_b":summary(&second)?,
            "without_proof":[a.unverified_control(&first.transcript())?,b.unverified_control(&second.transcript())?],
            "stored_bytes":[durable.len(),merged.len()]
        }))
    }

    /// Frozen LM baselines. Keep gradient-enabled training in a distinct binary.
    pub fn neural(&self, model: &CraBaseline) -> Result<Value> {
        ensure!(
            (model.vocab(), model.context()) == (VOCAB, CONTEXT),
            "incompatible baseline"
        );
        let before = (model.steps(), model.fingerprint());
        let [a, b] = self.pair()?;
        let [ra, rb] = self.contacts()?;
        let mut m = Memory::default();
        let initial = a.score_neural(model, &m, Arm::Bare)?;
        m.ingest(&ra)?;
        let icl = a.score_neural(model, &m, Arm::Icl)?;
        let retrieval = a.score_neural(model, &m, Arm::Rag)?;
        m.clear_context();
        let after_clear = a.score_neural(model, &m, Arm::Icl)?;
        ensure!(
            initial == after_clear,
            "unexpected dependence on cleared context"
        );
        m.ingest(&rb)?;
        let icl_b = b.score_neural(model, &m, Arm::Icl)?;
        let retrieval_b = b.score_neural(model, &m, Arm::Rag)?;
        let retrieval_old = a.score_neural(model, &m, Arm::Rag)?;
        m.erase_retrieval();
        let no_index = a.score_neural(model, &m, Arm::Rag)?;
        ensure!(
            no_index == initial && before == (model.steps(), model.fingerprint()),
            "frozen baseline changed"
        );
        Ok(json!({
            "schema":"cra-frozen-controls-v1","protocol":self,"initial_weights":before.1,
            "initial_step":before.0,"untrained_initializer":before.0==0,"parameters":model.parameter_count(),"optimizer_steps":0,
            "contacts":[ra.len(),rb.len()],"transcripts":[transcript_id(&ra)?,transcript_id(&rb)?],
            "before_a":initial,"icl_a":icl,"rag_a":retrieval,"icl_a_after_clear":after_clear,
            "icl_b":icl_b,"rag_b":retrieval_b,"rag_a_after_b":retrieval_old,"rag_a_after_erasure":no_index
        }))
    }
}

pub fn summary(log: &Journal) -> Result<Value> {
    let rows = log.transcript();
    Ok(
        json!({"contact_count":rows.len(),"transcript_sha256":transcript_id(&rows)?,
        "questions":log.probes.len(),"tentative_refuted":log.probes.iter().filter(|p|p.initial_guess!=p.question.output).count(),
        "resolved":log.decisions.iter().filter(|p|p.rule.is_some()).count(),
        "rule_evaluations":log.rule_evaluations,"partition_evaluations":log.partitions,
        "proof_calls":log.proof_calls,"prior_audits":log.prior_audits,"events":log}),
    )
}

/// Fixed, exposed implementation fixtures only. No post-hoc selection of
/// successful worlds. No optimization, gradient calls or neural fitting.
pub fn fixture() -> Result<Value> {
    let plan = Protocol {
        seed_a: 17,
        seed_b: 29,
        questions: 16,
        strategy: Strategy::Disagreement,
    };
    let [a, b] = plan.pair()?;
    let reader = Executor::frozen()?;
    let mut trials = vec![];
    for world in [&a, &b] {
        for budget in [0, 2, 4, 8, 16] {
            for policy in [Strategy::Disagreement, Strategy::Random(101)] {
                let mut local = Archive::default();
                let log = local.inspect(world, policy, budget)?;
                let report = world.score(&local, &reader)?;
                let counts = &report.groups["all"];
                trials.push(json!({"world":world.id(),"budget":budget,"strategy":policy,
                    "asked":log.probes.len(),"certified":local.bindings(world.id())?.iter().flatten().count(),
                    "proofs":log.proof_calls,"partitions":log.partitions,"rule_evaluations":log.rule_evaluations,
                    "attempted":counts.attempted,"cases":counts.cases,"correct":counts.correct,
                    "factored_correct":counts.factored_correct}));
            }
        }
    }
    let mut learned = Archive::default();
    let first = learned.inspect(&a, plan.strategy, plan.questions)?;
    learned.inspect(&b, plan.strategy, plan.questions)?;
    let mut ablation = learned.clone();
    ablation.chapters[0] = ablation.chapters[1].clone();
    let collided = a.score(&ablation, &reader)?;
    let mut partial = Archive::default();
    let twin = a.hidden_exception();
    let refused = partial.inspect(&twin, plan.strategy, plan.questions)?;
    ensure!(
        first.transcript() == refused.transcript(),
        "different visible examples"
    );
    let checked = twin.score(&partial, &reader)?;
    let no_gate = twin.unverified_control(&refused.transcript())?;
    let probe = learned.review(0, 39, &[4, 3, 1, 2], &[27, 54, 45, 29])?;
    let law = learned.discover(0)?;
    let mut changed = learned.clone();
    let revision = changed.inspect(&a.revised(), plan.strategy, plan.questions)?;
    ensure!(
        learned.bindings(1)? == changed.bindings(1)?,
        "intervention changed B"
    );
    let outside = learned.inspect(&a.nonlocal(), plan.strategy, plan.questions)?;
    Ok(json!({
        "schema":"cra-math-acquisition-fixture-v1","status":"public_logic_fixtures_only",
        "optimizer_steps":0,"pair":plan.symbolic()?,"query_curves":trials,
        "controlled_transfer":crate::transfer_fixture()?,
        "replace_a_with_b":collided.groups["all"],"example_review":probe,
        "known_rules_discovery":law,"revision":summary(&revision)?,"out_of_language":summary(&outside)?,
        "hidden_exception":{"same_public_transcript":true,"verified":checked.groups["all"],
            "unchecked_control":no_gate,"journal":summary(&refused)?}
    }))
}
