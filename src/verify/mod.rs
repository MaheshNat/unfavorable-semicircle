pub mod binary_scan;
pub mod breadth_screw;
pub mod brine;
pub mod bring_period;
pub mod correlate;
mod dualcon;
pub mod fond_dualcon;
mod geometry;
pub mod golden_10586;
pub mod golden_evtx;
pub mod holdout;
pub mod hull_ue4;
pub mod lock_binaries;
pub mod locus;
pub mod locus_cnc3;
pub mod locus_libcef;
pub mod locus_mirror;
pub mod loyal_audio;
pub mod moth_grid;
pub mod pe;
pub mod rapid_step55;
pub mod s15_56849_vox;
pub mod s15_73671;
mod sampling;
pub mod slim_stream;
pub mod sn_brother_green;
pub mod stretch;
mod video;

pub(crate) const HALF: f64 = 0.5;

/// Total length covered by `[start, end)` intervals, counting overlaps once.
pub(crate) fn union_span(intervals: impl IntoIterator<Item = (f64, f64)>) -> f64 {
    let mut spans: Vec<(f64, f64)> = intervals.into_iter().filter(|(s, e)| e > s).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut total, mut reached) = (0.0, f64::NEG_INFINITY);
    for (start, end) in spans {
        let from = start.max(reached);
        if end > from {
            total += end - from;
            reached = end;
        }
    }
    total
}
