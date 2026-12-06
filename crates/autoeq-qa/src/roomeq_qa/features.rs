//! RoomEQ QA: Feature Progression Tests
//!
//! For each recording in `data_tests/roomeq/measured/*/recordings.json`, runs two
//! progression passes (flat target, then Harman tilt), enabling features
//! cumulatively. Validates that:
//! - Each step's optimization improves over its own pre-score
//! - Step-over-step flat-score regression stays within tolerance (skipped
//!   when a step changes the loss function)
//! - EPA preference (perceptual quality) does not decrease vs baseline, except
//!   for feature steps that intentionally trade response flatness for safety or
//!   region-specific constraints
//! - Flat-target baseline curve slope stays within tolerance
//! - The full feature stack improves over raw measurement
//!
//! Usage:
//!   cargo run --bin roomeq-qa-features --no-default-features --release -- [--scenario 5.1_kef]

use anyhow::{Context, Result};
use clap::Parser;
use roomeq_workflow::load_config;

mod consts;
mod helpers;
mod run;
mod step_result;
mod types;

use helpers::discover_recordings;
use helpers::find_project_root;
use run::run_pass;
use step_result::print_pass_results;
use step_result::validate_pass;

#[derive(Debug, Parser)]
#[command(
    name = "roomeq-qa-features",
    about = "Run RoomEQ feature progression QA"
)]
struct Args {
    /// Run only the named recording directory, for example `5.1_kef`.
    #[arg(long)]
    scenario: Option<String>,
}

pub fn run() -> Result<()> {
    let registry = crate::roomeq_qa::registry::load_registry()?;
    let suite = registry
        .suite_for_runner("features")
        .ok_or_else(|| anyhow::anyhow!("RoomEQ QA registry has no features suite"))?;
    for required_claim in ["mandatory_epa", "feature_progression"] {
        anyhow::ensure!(
            suite.claims.iter().any(|claim| claim == required_claim),
            "features registry suite is missing claim '{required_claim}'"
        );
    }
    let args = Args::parse();
    let project_root = find_project_root()?;
    let recordings = discover_recordings(&project_root, args.scenario.as_deref())?;

    println!(
        "RoomEQ Feature Progression QA — {} recording(s)\n",
        recordings.len()
    );

    let mut all_errors: Vec<String> = Vec::new();
    let mut pass_count = 0;
    let mut fail_count = 0;

    for (name, config_path) in &recordings {
        println!("=== Recording: {} ===", name);

        let (base_config, _config_dir, _validation) = load_config(config_path, None)
            .with_context(|| format!("Failed to load {}", config_path.display()))?;

        let mut recording_ok = true;

        // --- Pass A: Flat target ---
        println!("--- Pass A: Flat target ---");
        let pass_a = run_pass(name, &base_config, false)?;
        print_pass_results(&pass_a);
        let errors_a = validate_pass("Pass A", &pass_a, true);
        if errors_a.is_empty() {
            println!("  => PASS");
        } else {
            println!("  => FAIL");
            recording_ok = false;
            for e in &errors_a {
                println!("{}", e);
            }
            all_errors.extend(errors_a);
        }

        // --- Pass B: Harman tilt ---
        println!("--- Pass B: Harman tilt ---");
        let pass_b = run_pass(name, &base_config, true)?;
        print_pass_results(&pass_b);
        let errors_b = validate_pass("Pass B", &pass_b, false);
        if errors_b.is_empty() {
            println!("  => PASS");
        } else {
            println!("  => FAIL");
            recording_ok = false;
            for e in &errors_b {
                println!("{}", e);
            }
            all_errors.extend(errors_b);
        }

        if recording_ok {
            pass_count += 1;
        } else {
            fail_count += 1;
        }

        println!();
    }

    // Summary
    let total = pass_count + fail_count;
    if all_errors.is_empty() {
        println!("=== Summary: {}/{} recordings PASS ===", pass_count, total);
        Ok(())
    } else {
        println!("=== Summary: {}/{} recordings FAIL ===", fail_count, total);
        for e in &all_errors {
            eprintln!("{}", e);
        }
        anyhow::bail!("{fail_count}/{total} feature-progression recordings failed");
    }
}

#[cfg(test)]
mod tests {
    use super::Args;
    use clap::Parser;

    #[test]
    fn scenario_flag_is_optional() {
        let args = Args::try_parse_from(["roomeq-qa-features"]).unwrap();
        assert!(args.scenario.is_none());
    }

    #[test]
    fn scenario_flag_selects_a_named_recording() {
        let args = Args::try_parse_from(["roomeq-qa-features", "--scenario", "5.1_kef"]).unwrap();
        assert_eq!(args.scenario.as_deref(), Some("5.1_kef"));
    }
}
