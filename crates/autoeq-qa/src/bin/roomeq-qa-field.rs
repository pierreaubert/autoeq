//! Executable entry point for the 5-room physical field recapture & blind A/B/X QA lane (§5.7).

fn main() -> anyhow::Result<()> {
    autoeq_qa::roomeq_qa::field::run_cli()
}
