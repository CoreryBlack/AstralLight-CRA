//! Optional layout inference for repeated, fixed-width records. There is no
//! delimiter vocabulary and no access to the query, targets, or outputs here.
//! Treating invariant columns as formatting is a caller-supplied assumption.
use super::*;

const MAX: usize = 16;
const SUPPORT: usize = 4;

impl Decoder {
    /// Permit a previously learned two-byte role to act on the two changing
    /// columns of equal-width records. Requires supported routes. Intended for
    /// structured inputs, not prose: constant bytes may carry semantic meaning.
    /// Affects inference only. The main path always sees the unmodified bytes.
    pub fn with_record_pairs(mut self, on: bool) -> Result<Self> {
        if on && !self.supported_routes() {
            return Err(Error::Config(
                "record pairs require supported routes".into(),
            ));
        }
        if let Some(profile) = self.spans.as_mut() {
            profile.record_pairs = on;
        }
        Ok(self)
    }

    pub fn record_pairs(&self) -> bool {
        self.spans.as_ref().is_some_and(|p| p.record_pairs)
    }
}

// A third changing position disproves an alignment even for partial rows.
fn changes(prefix: &[u8], width: usize) -> Option<u16> {
    let mut seen = 0u16;
    for (column, &value) in prefix.iter().enumerate().skip(width) {
        let j = column % width;
        if value != prefix[j] {
            seen |= 1 << j;
            if seen.count_ones() > 2 {
                return None;
            }
        }
    }
    Some(seen)
}

// Only use the leading rows here. The complete check is done on a requested
// read. Incremental decoding must not repeatedly rescan a growing prefix.
pub(super) fn possible(previous: &[u8], new: &[u8]) -> bool {
    const BOUND: usize = MAX * SUPPORT;
    if previous.len() >= BOUND || previous.len() + new.len() <= MAX + 2 {
        return true;
    }
    let mut head = [0u8; BOUND];
    let n = previous.len();
    let extra = new.len().min(BOUND - n);
    head[..n].copy_from_slice(previous);
    head[n..n + extra].copy_from_slice(&new[..extra]);
    (3..=MAX).any(|w| changes(&head[..n + extra], w).is_some())
}

pub(super) fn pairs(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut unique = None;
    for w in 3..=MAX.min(prefix.len() / SUPPORT) {
        if prefix.len() % w != 0 {
            continue;
        }
        let Some(bits) = changes(prefix, w).filter(|bits| bits.count_ones() == 2) else {
            continue;
        };
        let fields = [
            bits.trailing_zeros() as usize,
            (u16::BITS - 1 - bits.leading_zeros()) as usize,
        ];
        // Both symbols must be single printable bytes. UTF-8 is allowed in
        // the fixed decoration, but cannot be split into separate symbols.
        if !fields.iter().all(|&j| {
            let mut distinct = [0; 4];
            let mut count = 0;
            for row in prefix.chunks_exact(w) {
                if !row[j].is_ascii_graphic() {
                    return false;
                }
                count += usize::from(transfer::insert(&mut distinct, row[j]));
            }
            count >= SUPPORT
        }) {
            continue;
        }
        if unique.is_some() {
            return None;
        }
        unique = Some((w, fields));
    }
    let (w, [k, v]) = unique?;
    Some(
        prefix
            .chunks_exact(w)
            .flat_map(|row| [row[k], row[v]])
            .collect(),
    )
}
