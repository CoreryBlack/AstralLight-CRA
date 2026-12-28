use super::*;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    prior: Vec<Method>,
    log: Vec<Response>,
}
impl Record {
    fn replay(&self) -> Result<Study> {
        ensure!(
            self.prior.len() <= 32 && self.log.len() <= 256,
            "oversized transcript"
        );
        for m in &self.prior {
            ensure!(
                (3..=4).contains(&m.word.len())
                    && m.word.chars().all(|c| OPS.contains(&c))
                    && m.sources.len() == m.word.len(),
                "bad context"
            );
        }
        struct Replay<'a>(std::slice::Iter<'a, Response>);
        impl Teacher for Replay<'_> {
            fn answer(&mut self, q: &str) -> Result<Number> {
                let r = self.0.next().context("missing response")?;
                ensure!(q == r.expression, "unexpected question");
                let (n, d) = r.answer.split_once('/').unwrap_or((&r.answer, "1"));
                Number::ratio(n.parse()?, d.parse()?)
            }
        }
        let study = investigate(&mut Replay(self.log.iter()), self.log.len(), &self.prior)?;
        ensure!(
            study.transcript == self.log,
            "unused or inconsistent response"
        );
        Ok(study)
    }
}
impl Study {
    pub fn save(&self, path: &Path) -> Result<()> {
        let archive = Record {
            prior: self.library.clone(),
            log: self.transcript.clone(),
        };
        archive.replay()?;
        let hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&archive)?));
        let bytes = serde_json::to_vec(&("cra-inquiry-v8", hash, archive))?;
        let mut file = fs::File::create_new(path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Self> {
        ensure!(fs::metadata(path)?.len() <= 1 << 20, "oversized archive");
        let (schema, hash, archive): (String, String, Record) =
            serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            schema == "cra-inquiry-v8"
                && hash == format!("{:x}", Sha256::digest(serde_json::to_vec(&archive)?)),
            "corrupt archive"
        );
        archive.replay()
    }
}
