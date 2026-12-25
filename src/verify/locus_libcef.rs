use super::locus::Slice;
use serde::Serialize;

/// A recording, the file position its first sample should land on, and the
/// later upload of the same sound if there is one.
pub struct Expected {
    pub track: u8,
    pub first_byte: i64,
    pub repeat: Option<u8>,
}

const fn slice(track: u8, first_byte: i64, repeat: Option<u8>) -> Expected {
    Expected {
        track,
        first_byte,
        repeat,
    }
}

/// Where earlier work put each slice. Only compared after an unguided search.
pub const SLICES: [Expected; 9] = [
    slice(3, 1_810_535, Some(10)),
    slice(1, 6_527_431, None),
    slice(15, 11_244_327, None),
    slice(7, 15_961_224, Some(12)),
    slice(8, 20_678_120, None),
    slice(0, 28_143_565, Some(5)),
    slice(13, 42_294_327, None),
    slice(4, 47_011_224, None),
    slice(9, 56_445_016, Some(11)),
];

#[derive(Serialize)]
pub struct Placed {
    pub track: u8,
    pub expected_first_byte: i64,
    pub as_expected: bool,
    pub repeat: Option<u8>,
    /// The repeat decodes to exactly the same samples.
    pub repeat_identical: Option<bool>,
    pub slice: Slice,
}

impl Placed {
    pub fn new(expected: &Expected, slice: Slice, repeat_identical: Option<bool>) -> Self {
        Self {
            track: expected.track,
            expected_first_byte: expected.first_byte,
            // A start near the edge of a byte can round to either side.
            as_expected: slice.found.offset.abs_diff(expected.first_byte) <= 1,
            repeat: expected.repeat,
            repeat_identical,
            slice,
        }
    }

    pub fn passed(&self) -> bool {
        self.slice.passed() && self.as_expected && self.repeat_identical != Some(false)
    }
}

/// How much of the file the slices play, counting any overlap once.
pub fn coverage<'a>(slices: impl Iterator<Item = &'a Slice>, len: usize) -> f64 {
    let covered = super::union_span(slices.map(|s| (s.start.max(0.0), s.end.min(len as f64))));
    covered / len as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::locus::testing::{bytes, cut_binary, play};
    use crate::verify::locus::{heard, place};

    fn placed(range: std::ops::Range<usize>, expected: i64, identical: Option<bool>) -> Placed {
        let file = cut_binary(150_000, 3, &[range.start, range.end]);
        let pcm = play(bytes(&file, range));
        let found = place(&pcm, &heard(&pcm).unwrap(), 5_000, &file).unwrap();
        Placed::new(&slice(0, expected, identical.map(|_| 1)), found, identical)
    }

    #[test]
    fn a_slice_must_sit_where_it_is_expected() {
        // Thirteen silent bytes come before the sound.
        assert!(placed(40_000..80_000, 39_987, None).passed());
        assert!(!placed(40_000..80_000, 39_990, None).passed());
    }

    #[test]
    fn a_repeat_must_be_the_same_sound() {
        assert!(placed(40_000..80_000, 39_987, Some(true)).passed());
        assert!(!placed(40_000..80_000, 39_987, Some(false)).passed());
    }

    #[test]
    fn coverage_counts_an_overlap_once() {
        let slices = [40_000..80_000, 70_000..110_000].map(|r| placed(r, 0, None).slice);
        let covered = coverage(slices.iter(), 150_000);
        assert!((covered - 70_000.0 / 150_000.0).abs() < 1e-4, "{covered}");
    }
}
