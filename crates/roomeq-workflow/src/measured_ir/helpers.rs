
/// Name heuristic for subwoofer/LFE channels, mirroring the fallback in
/// `room_optimization::helpers::is_subwoofer_channel`.
pub(super) fn is_sub_channel(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower == "lfe" || lower == "sub" || lower.starts_with("sub") || lower.ends_with("_sub")
}
