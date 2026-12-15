//! External preprocessor for the repeat-purchase control. The bundled
//! decimal keys are nonempty ASCII. Do not call the library encoder here.

// Independent byte-at-a-time MurmurHash3 x86 32, seed 0. Magnitude
// precedes reduction, including for negative signed results.
pub fn bucket(key: &str, count: usize) -> usize {
    let scramble = |v: u32| {
        v.wrapping_mul(3_432_918_353)
            .rotate_left(15)
            .wrapping_mul(461_845_907)
    };
    let mut state = 0u32;
    let mut word = 0u32;
    for (i, b) in key.bytes().enumerate() {
        word |= u32::from(b) << (8 * (i % 4));
        if i % 4 == 3 {
            state = (state ^ scramble(word))
                .rotate_left(13)
                .wrapping_mul(5)
                .wrapping_add(3_864_292_196);
            word = 0;
        }
    }
    state ^= scramble(word) ^ key.len() as u32;
    state ^= state >> 16;
    state = state.wrapping_mul(2_246_822_507);
    state ^= state >> 13;
    state = state.wrapping_mul(3_266_489_909);
    state ^= state >> 16;
    (state as i32).unsigned_abs() as usize % count
}
