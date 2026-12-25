use super::locus::{self, Binary, Slice};
use crate::error::Result;
use serde::Serialize;

/// The recordings in the order that plays the game file from its first byte.
pub const TRACKS: [u8; 3] = [2, 14, 6];
/// Where earlier work put the pieces. Only compared after an unguided search.
const LAUNCHER_TICK: f64 = 2_485_347.0;
const CUTS: [f64; 4] = [0.0, 1_120_332.0, 5_837_228.0, 10_554_125.0];

#[derive(Debug, Serialize)]
pub struct Report {
    /// Bytes LOCUS 2 plays before the launcher begins.
    pub launcher_tick: f64,
    pub launcher: Slice,
    pub game: Vec<Slice>,
    /// Bytes missing at each join, or repeated when negative. The first is
    /// between the launcher and the game, the others between recordings.
    pub gaps: Vec<f64>,
    pub as_expected: bool,
    /// The launcher searched for in a recording that should not hold it.
    pub control: Slice,
}

impl Report {
    /// The launcher is there to its end, and whole to within a few bytes at the
    /// start. Losing two or three there changes the sound too little to notice.
    pub fn launcher_whole(&self, len: usize) -> bool {
        self.launcher.passed()
            && self.launcher.sharp()
            && self.launcher.start.round() == 0.0
            && self.launcher.end.round() == len as f64
    }

    /// Nothing is missing or repeated where one piece hands over to the next.
    pub fn seamless(&self) -> bool {
        self.gaps.iter().all(|gap| gap.round() == 0.0)
    }

    pub fn passed(&self, launcher_len: usize) -> bool {
        self.launcher_whole(launcher_len)
            && self.game.iter().all(Slice::passed)
            && self.seamless()
            && self.control.rejected(&self.launcher)
    }
}

pub fn check(
    launcher: &Binary,
    game: &Binary,
    recordings: &[Vec<f32>; 3],
    seed_at: usize,
) -> Result<Report> {
    let [first, second, third] = recordings;
    let sound = locus::heard(first)?;
    let played = locus::locate(first, launcher)?;
    // The rest of the first recording belongs to whatever follows the launcher.
    let game = [
        locus::place(first, &(played.end..sound.end), seed_at, game)?,
        locus::place(second, &locus::heard(second)?, seed_at, game)?,
        locus::place(third, &locus::heard(third)?, seed_at, game)?,
    ];
    let cuts = [game[0].start, game[1].start, game[2].start, game[2].end];
    // As long as the launcher, so that only the sound differs.
    let other = locus::heard(second)?;
    let other = other.start..other.start + launcher.len() as f64;
    Ok(Report {
        launcher_tick: played.start,
        launcher: locus::place(first, &played, launcher.len() / 2, launcher)?,
        gaps: vec![
            game[0].start,
            game[1].start - game[0].end,
            game[2].start - game[1].end,
        ],
        // A cut inside a byte can round to either side of it.
        as_expected: (played.start - LAUNCHER_TICK).abs() <= 1.0
            && cuts
                .iter()
                .zip(CUTS)
                .all(|(cut, at)| (cut - at).abs() <= 1.0),
        control: locus::place(second, &other, launcher.len() / 2, launcher)?,
        game: game.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::locus::testing::{binary, bytes, cut_binary, play};

    const LAUNCHER: usize = 40_000;

    fn run(cuts: [usize; 2], resume: [usize; 2], launcher_from: usize) -> (Report, bool) {
        let (before, launcher, game) = (
            binary(9_000, 1),
            binary(LAUNCHER, 2),
            cut_binary(150_000, 3, &[30_001, 85_002, 140_000]),
        );
        let first = [
            bytes(&before, 0..9_000),
            bytes(&launcher, launcher_from..LAUNCHER),
            bytes(&game, 0..cuts[0]),
        ]
        .concat();
        let recordings = [
            play(&first),
            play(bytes(&game, resume[0]..cuts[1])),
            play(bytes(&game, resume[1]..140_000)),
        ];
        let report = check(&launcher, &game, &recordings, 5_000).unwrap();
        let passed = report.passed(LAUNCHER);
        (report, passed)
    }

    #[test]
    fn whole_launcher_and_seamless_joins_pass() {
        let (report, passed) = run([30_001, 85_002], [30_001, 85_002], 0);
        assert!(passed, "{report:?}");
        assert!((report.launcher_tick - 9_013.0).abs() <= 1.0);
        assert!(report.control.rejected(&report.launcher));
        // The planted places are not the real ones.
        assert!(!report.as_expected);
    }

    #[test]
    fn a_byte_lost_or_repeated_at_a_join_is_noticed() {
        for resume in [[30_002, 85_002], [30_001, 85_001]] {
            let (report, passed) = run([30_001, 85_002], resume, 0);
            assert!(report.game.iter().all(Slice::passed), "{report:?}");
            assert!(!report.seamless() && !passed, "{:?}", report.gaps);
        }
    }

    #[test]
    fn a_launcher_without_its_first_bytes_is_not_whole() {
        // Only a few missing bytes can pass, when the rest keeps the right shape.
        for missing in [8, 30, 600] {
            let (report, passed) = run([30_001, 85_002], [30_001, 85_002], missing);
            assert!(report.launcher.passed() && report.seamless());
            assert!(!report.launcher_whole(LAUNCHER) && !passed);
        }
    }
}
