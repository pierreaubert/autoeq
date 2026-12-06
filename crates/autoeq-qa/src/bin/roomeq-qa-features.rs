//! Executable entry point for crate-owned feature-progression QA.

// Rust guideline compliant 2026-02-21

fn main() -> anyhow::Result<()> {
    autoeq_qa::roomeq_qa::features::run()
}
