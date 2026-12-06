
use super::helpers::hex_bytes;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

pub(super) fn current_executable_sha256() -> Result<String, String> {
    let executable = std::env::current_exe()
        .map_err(|_| "cannot identify current executable for RoomEQ recovery".to_owned())?;
    let file = File::open(&executable)
        .map_err(|_| "cannot open current executable for RoomEQ recovery".to_owned())?;
    let metadata = file
        .metadata()
        .map_err(|_| "cannot inspect current executable for RoomEQ recovery".to_owned())?;
    if !metadata.is_file() {
        return Err("current executable is not a regular file for RoomEQ recovery".into());
    }
    // Keep memory bounded while making the persisted identity depend on the
    // exact executable file bytes at session open.
    const MAX_EXECUTABLE_BYTES: u64 = 512 * 1024 * 1024;
    if metadata.len() > MAX_EXECUTABLE_BYTES {
        return Err("current executable exceeds the RoomEQ recovery identity size limit".into());
    }
    sha256_reader(file).map_err(|_| "cannot hash current executable for RoomEQ recovery".to_owned())
}

pub(super) fn sha256_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    format!("sha256:{}", hex_bytes(digest.as_slice()))
}

pub(super) fn sha256_file(path: &Path) -> Result<String, String> {
    let file = File::open(path)
        .map_err(|error| format!("cannot read recovery input {}: {error}", path.display()))?;
    sha256_reader(file)
        .map_err(|error| format!("cannot hash recovery input {}: {error}", path.display()))
}

pub(super) fn sha256_reader(mut reader: impl Read) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!(
        "sha256:{}",
        hex_bytes(hasher.finalize().as_slice())
    ))
}
