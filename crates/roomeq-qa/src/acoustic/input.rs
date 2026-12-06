
use super::helpers::sha256_hex;
use super::types::InputFileIdentity;
use super::types::InputSnapshot;
use anyhow::Result;

pub(super) fn input_identities(snapshots: &[InputSnapshot]) -> Vec<InputFileIdentity> {
    let mut identities: Vec<_> = snapshots
        .iter()
        .map(|snapshot| snapshot.identity.clone())
        .collect();
    identities.sort_by(|left, right| {
        left.path
            .cmp(&right.path)
            .then_with(|| left.role.cmp(&right.role))
    });
    identities
}

pub(super) fn input_inventory_sha256(inputs: &[InputFileIdentity]) -> Result<String> {
    Ok(sha256_hex(&serde_json::to_vec(inputs)?))
}
