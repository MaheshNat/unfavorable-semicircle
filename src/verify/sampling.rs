//! Reproducible randomization for permutation controls and synthetic data.

/// SplitMix64, with a separate seed per experiment. No platform RNG is used.
pub(super) struct Sampler(pub(super) u64);

impl Sampler {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(super) fn index(&mut self, n: usize) -> usize {
        ((u128::from(self.next()) * n as u128) >> 64) as usize
    }

    pub(super) fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            values.swap(i, self.index(i + 1));
        }
    }
}

/// Paired trials use the same degradation on the planted data and its rival.
#[cfg(test)]
pub(super) fn calibrate(mut trial: impl FnMut(&mut Sampler) -> (bool, bool)) {
    const N: usize = 50;
    let mut hits = 0;
    let mut false_calls = 0;
    for seed in 0..N {
        let (hit, wrong) = trial(&mut Sampler(seed as u64));
        hits += usize::from(hit);
        false_calls += usize::from(wrong);
    }
    println!("degraded plants {hits}/{N}, paired false calls {false_calls}/{N}");
    assert!(hits * 10 >= 9 * N && false_calls * 20 < N);
}
