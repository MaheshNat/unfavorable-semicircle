//! Color measurements on native 50 × 50, 4:2:0 frames.

pub(super) type Frame = [u8; 3750];

/// The upper median agrees with selecting the central order statistic.
pub(super) fn median(plane: &[u8]) -> u8 {
    let mut counts = [0_u16; 256];
    for &sample in plane {
        counts[usize::from(sample)] += 1;
    }
    let mut n = 0;
    for (k, count) in counts.into_iter().enumerate() {
        n += usize::from(count);
        if n > plane.len() / 2 {
            return k as u8;
        }
    }
    0
}

pub(super) fn planes(frame: &Frame) -> [&[u8]; 3] {
    [&frame[..2500], &frame[2500..3125], &frame[3125..]]
}

/// Studio-range BT.601. Keep all out-of-gamut values for matrix diagnostics.
pub(super) fn bt601([y, u, v]: [f64; 3]) -> [f64; 3] {
    let l = (y - 16.) * 255. / 219.;
    let cb = (u - 128.) * 255. / 224.;
    let cr = (v - 128.) * 255. / 224.;
    [
        l + 1.402 * cr,
        l - 0.344136 * cb - 0.714136 * cr,
        l + 1.772 * cb,
    ]
}

/// Reproduce the fixed-point BT.601 conversion of the audited RGB stream.
/// Its 13-bit multiply-high terms truncate separately before addition.
/// Converting the whole pixel in floating point, or letting the host pick
/// its SIMD path, changes the joins right at the 3.5-level boundary.
pub(super) fn pixel(y: u8, u: u8, v: u8) -> [u8; 3] {
    let (u, v) = (i32::from(u) - 128, i32::from(v) - 128);
    let y = (9539 * (i32::from(y) - 16)) >> 13;
    [
        y + ((13075 * v) >> 13),
        y + ((-3209 * u) >> 13) + ((-6660 * v) >> 13),
        y + ((16525 * u) >> 13),
    ]
    .map(|x| x.clamp(0, 255) as u8)
}
