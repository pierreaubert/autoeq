//! Deterministic seeded fuzz tests for `roomeq-cli`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use roomeq_cli::convert_recording::convert_legacy_str_to_room_config;
use roomeq_cli::roomeq::validate_config_file_with_context;

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xA0C1_F005_0000_0009);
    let iters = std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    (ChaCha8Rng::seed_from_u64(seed), iters)
}

fn rand_bytes(rng: &mut ChaCha8Rng, max_len: usize) -> Vec<u8> {
    let len = rng.random_range(0..=max_len);
    (0..len).map(|_| rng.random::<u8>()).collect()
}

#[test]
fn fuzz_legacy_recording_converter_and_config_validator_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg_path = dir.path().join("fuzz_config.json");

    let seeds = [
        "{}",
        "{\"channels\":[]}",
        "{\"speakers\":{},\"optimizer\":{}}",
        "{\"recordings\":[{\"channel\":\"L\",\"csv_path\":\"missing.csv\"}]}",
    ];

    for i in 0..iters {
        let payload = if i < seeds.len() {
            seeds[i].as_bytes().to_vec()
        } else if rng.random_bool(0.4) {
            let mut b = seeds[rng.random_range(0..seeds.len())].as_bytes().to_vec();
            for _ in 0..rng.random_range(1..=6) {
                if !b.is_empty() {
                    let idx = rng.random_range(0..b.len());
                    b[idx] ^= rng.random::<u8>();
                }
            }
            b
        } else {
            rand_bytes(&mut rng, 512)
        };

        let text = String::from_utf8_lossy(&payload);
        let _ = convert_legacy_str_to_room_config(&text);

        std::fs::write(&cfg_path, &payload).expect("write fuzz config");
        let _ = validate_config_file_with_context(&cfg_path, None);
    }
}
