use anyhow::{Result, ensure};

/// Buffers only an incomplete UTF-8 sequence and a possible stop-string prefix.
pub struct TextStream<'a> {
    stops: &'a [String],
    pending: Vec<u8>,
    matched: Option<usize>,
}

impl<'a> TextStream<'a> {
    pub fn new(stops: &'a [String]) -> Result<Self> {
        ensure!(
            stops.iter().all(|stop| !stop.is_empty()),
            "empty stop string"
        );
        Ok(Self {
            stops,
            pending: Vec::new(),
            matched: None,
        })
    }

    pub fn matched(&self) -> Option<&str> {
        self.matched
            .and_then(|index| self.stops.get(index))
            .map(String::as_str)
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        if self.matched.is_some() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let stop = self
            .stops
            .iter()
            .enumerate()
            .filter_map(|(index, stop)| {
                self.pending
                    .windows(stop.len())
                    .position(|window| window == stop.as_bytes())
                    .map(|start| (start, index))
            })
            .min();
        if let Some((start, index)) = stop {
            self.matched = Some(index);
            self.pending.truncate(start);
            return self.finish();
        }
        let held = self
            .stops
            .iter()
            .map(|stop| {
                (1..stop.len().min(self.pending.len() + 1))
                    .rev()
                    .find(|&length| {
                        stop.as_bytes()
                            .get(..length)
                            .is_some_and(|prefix| self.pending.ends_with(prefix))
                    })
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let limit = self.pending.len() - held;
        let Some(bytes) = self.pending.get(..limit) else {
            return String::new();
        };
        let mut emitted = bytes.len();
        let mut rest = bytes;
        while let Err(error) = std::str::from_utf8(rest) {
            if let Some(length) = error.error_len() {
                let Some(tail) = rest.get(error.valid_up_to() + length..) else {
                    break;
                };
                rest = tail;
            } else {
                emitted -= rest.len() - error.valid_up_to();
                break;
            }
        }
        String::from_utf8_lossy(&self.pending.drain(..emitted).collect::<Vec<_>>()).into_owned()
    }

    pub fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_partial_utf8_and_stops_across_pieces() -> Result<()> {
        let stops = ["END".to_owned()];
        let mut stream = TextStream::new(&stops)?;
        assert_eq!(stream.push(b"\xf0\x9f"), "");
        assert_eq!(stream.push(b"\x91\x8bE"), "\u{1f44b}");
        assert_eq!(stream.push(b"N"), "");
        assert_eq!(stream.push(b"D discarded"), "");
        assert_eq!(stream.matched(), Some("END"));
        assert_eq!(stream.finish(), "");
        Ok(())
    }

    #[test]
    fn flushes_invalid_bytes_and_unmatched_stop_prefix() -> Result<()> {
        let stops = ["END".to_owned()];
        let mut stream = TextStream::new(&stops)?;
        assert_eq!(stream.push(b"\xffE"), "\u{fffd}");
        assert_eq!(stream.finish(), "E");
        Ok(())
    }
}
