
use super::consts::MAX_BUNDLE_MEMBER_BYTES;
use super::helpers::io_invalid;
use sha2::{Digest, Sha256};
use std::io::{self, Read};
use std::path::Path;

pub(super) fn sha256_file_bounded(path: &Path, maximum_bytes: u64) -> io::Result<(u64, String)> {
    let file = std::fs::File::open(path)?;
    let mut file = file.take(maximum_bytes.saturating_add(1));
    let mut digest = Sha256::new();
    let mut total = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        total = total
            .checked_add(read as u64)
            .ok_or_else(|| io_invalid("artifact bundle member size overflow"))?;
        if total > maximum_bytes {
            return Err(io_invalid("artifact bundle member exceeds its size limit"));
        }
        digest.update(&buffer[..read]);
    }
    let encoded = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok((total, encoded))
}

pub(super) fn sha256_file(path: &Path) -> io::Result<(u64, String)> {
    sha256_file_bounded(path, MAX_BUNDLE_MEMBER_BYTES)
}
