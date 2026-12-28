//! Bounded acquisition of the same raw history as the offline trial API.
use super::*;

/// One stream of chronological frames at 250 Hz. Each frame is in
/// [`ELECTRODES`] order. Reset at a trial boundary or any gap in acquisition.
/// Only the most recent 50 frames are retained, with no filter state.
#[derive(Clone)]
pub struct HistoryBuffer {
    values: [f64; CHANNELS * HISTORY],
    next: usize,
    len: usize,
}

impl Default for HistoryBuffer {
    fn default() -> Self {
        Self {
            values: [0.; CHANNELS * HISTORY],
            next: 0,
            len: 0,
        }
    }
}

impl HistoryBuffer {
    /// Append one or more consecutive frames. Validate the entire block before
    /// accepting it so a bad measurement cannot shift the forecast origin.
    pub fn extend(&mut self, frames: &[[f64; CHANNELS]]) -> Result<()> {
        if frames.is_empty() {
            return Err(Error::Shape("empty waveform block".into()));
        }
        if frames.iter().any(|frame| !math::all_finite(frame)) {
            return Err(Error::NonFinite("waveform frame".into()));
        }
        for frame in frames {
            for (row, &value) in self.values.chunks_exact_mut(HISTORY).zip(frame) {
                row[self.next] = value;
            }
            self.next = (self.next + 1) % HISTORY;
        }
        self.len = HISTORY.min(self.len.saturating_add(frames.len()));
        Ok(())
    }

    /// Frames still required before a forecast is possible.
    pub fn needed(&self) -> usize {
        HISTORY - self.len
    }

    /// Returns an independent, channel-major snapshot. No zero padding.
    pub fn history(&self) -> Option<History> {
        if self.needed() != 0 {
            return None;
        }
        let mut h = History(self.values);
        for row in h.0.chunks_exact_mut(HISTORY) {
            row.rotate_left(self.next);
        }
        Some(h)
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chronology_matches_direct_history_across_wraps_and_gaps() -> Result<()> {
        let frames: Vec<_> = (0..227)
            .map(|t| std::array::from_fn(|c| (c * 1000 + t) as f64))
            .collect();
        let mut ring = HistoryBuffer::default();
        for (i, frame) in frames.iter().enumerate() {
            ring.extend(std::slice::from_ref(frame))?;
            if i + 1 < HISTORY {
                assert!(ring.history().is_none());
                assert_eq!(ring.needed(), HISTORY - i - 1);
            } else {
                let h = ring.history().unwrap();
                for c in 0..CHANNELS {
                    for k in 0..HISTORY {
                        assert_eq!(h.samples()[c * HISTORY + k], frames[i + 1 - HISTORY + k][c]);
                    }
                }
            }
        }
        let snapshot = ring.history();
        assert!(
            ring.extend(&[[1.; CHANNELS], [f64::NAN; CHANNELS]])
                .is_err()
        );
        assert!(ring.extend(&[]).is_err());
        assert_eq!(ring.history(), snapshot);
        ring.reset();
        assert!(ring.history().is_none());
        assert_eq!(ring.needed(), HISTORY);
        ring.extend(&frames)?;
        assert_eq!(ring.history(), snapshot);
        Ok(())
    }
}
