//! Wolfram cross-check: multi-channel `DelayLedger::apply_advance` relative-timing conservation (RE11).
//!
//! Oracle: `wolfram/re25_delay_ledger_advance.wls`.
//! Verifies that advancing a channel by more than its current delay zeroes that channel,
//! increments `common_latency_s`, AND adds `added_common_s` to every other channel so
//! pairwise physical relative delays shift by exactly `-advance_s`.

use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use roomeq_engine::summation_search::{AdvanceOutcome, DelayEntry, DelayLedger};

const CASE: &str = "re25_delay_ledger_advance";
const CASE_ID: &str = "autoeq-qa.re25-delay-ledger-advance.v1";
const TOL: f64 = 1e-12;

fn vec_f64(v: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

#[test]
fn wolfram_re25_delay_ledger_advance() {
    let ref_json = require_reference(CASE, "re25_delay_ledger_advance.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    let sr = ref_json["sample_rate_hz"].as_f64().unwrap();
    let init = vec_f64(&ref_json["init_delays_s"]);
    let advance = ref_json["advance_sub_s"].as_f64().unwrap();
    let expected_delays = vec_f64(&ref_json["expected_delays_s"]);
    let expected_common = ref_json["expected_common_latency_s"].as_f64().unwrap();
    let expected_added = ref_json["expected_added_common_s"].as_f64().unwrap();

    let mut ledger = DelayLedger {
        entries: vec![
            DelayEntry {
                label: "main-L".to_string(),
                delay_s: init[0],
                sample_rate_hz: sr,
            },
            DelayEntry {
                label: "main-R".to_string(),
                delay_s: init[1],
                sample_rate_hz: sr,
            },
            DelayEntry {
                label: "sub".to_string(),
                delay_s: init[2],
                sample_rate_hz: sr,
            },
        ],
        common_latency_s: 0.0,
    };

    let outcome = ledger.apply_advance("sub", advance).unwrap();
    match outcome {
        AdvanceOutcome::AddedCommonLatency {
            label,
            added_common_s,
        } => {
            assert_eq!(label, "sub");
            let err = (added_common_s - expected_added).abs();
            assert!(
                err <= TOL,
                "{CASE}: added_common_s={added_common_s:.12e} expected={expected_added:.12e}"
            );
            max_err = max_err.max(err);
        }
        other => panic!("{CASE}: expected AddedCommonLatency, got {other:?}"),
    }

    for (i, (entry, &want)) in ledger.entries.iter().zip(expected_delays.iter()).enumerate() {
        let err = (entry.delay_s - want).abs();
        assert!(
            err <= TOL,
            "{CASE}: entry[{i}] ({}) delay_s={:.12e} expected={want:.12e} abs_err={err:.3e}",
            entry.label,
            entry.delay_s
        );
        max_err = max_err.max(err);
    }

    let c_err = (ledger.common_latency_s - expected_common).abs();
    assert!(
        c_err <= TOL,
        "{CASE}: common_latency_s={:.12e} expected={expected_common:.12e}",
        ledger.common_latency_s
    );
    max_err = max_err.max(c_err);

    // Pairwise physical relative delay conservation: (D'_sub - D'_mainL) == (D_sub - D_mainL) - advance
    let rel_sub_l = (ledger.entries[2].delay_s - ledger.entries[0].delay_s)
        - ((init[2] - init[0]) - advance);
    let rel_sub_r = (ledger.entries[2].delay_s - ledger.entries[1].delay_s)
        - ((init[2] - init[1]) - advance);
    assert!(
        rel_sub_l.abs() <= TOL && rel_sub_r.abs() <= TOL,
        "{CASE}: pairwise relative timing not conserved: sub-L err={rel_sub_l:.3e}, sub-R err={rel_sub_r:.3e}"
    );
    max_err = max_err.max(rel_sub_l.abs()).max(rel_sub_r.abs());

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        max_rel_error: 0.0,
        max_abs_error: max_err,
        tolerance: TOL,
        tolerance_kind: "abs".to_string(),
        provenance: provenance(),
    });
}
