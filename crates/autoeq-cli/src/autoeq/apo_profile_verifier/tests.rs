use super::helpers::core_coefficients;
use super::helpers::source_shelf_coefficients;
use super::types::VerifiedApoText;
use super::verify::verify_emitted_apo_text;
use autoeq::iir::{Biquad, BiquadFilterType, DEFAULT_Q_HIGH_LOW_PASS};
use autoeq::workflow::PROFILED_APO_SHELF_COEFFICIENT_EPSILON_MULTIPLIER;

fn peak_filter() -> Biquad {
    Biquad::new(BiquadFilterType::Peak, 1_000.0, 48_000.0, 1.0, 6.0)
}

fn verify_fixture(text: &[u8]) -> Result<VerifiedApoText, String> {
    verify_emitted_apo_text(
        text,
        48_000.0,
        &[peak_filter()],
        -3.0,
        &[100.0, 1_000.0, 10_000.0],
    )
}

#[test]
fn independent_known_value_fixture_checks_full_delivered_transfer() {
    // This fixture is handwritten; it does not use peq_format_apo.
    let verified = verify_fixture(
            b"# independent known-value preset\nPreamp: -3.0 dB\n\nFilter 1: ON PK Fc 1000 Hz Gain +6.00 dB Q 1.00\n",
        )
        .unwrap();
    let center_db = verified.preamp_db + verified.filters[0].log_result(1_000.0);
    assert!((center_db - 3.0).abs() < 1e-12);
    assert_eq!(verified.sample_rate_hz, 48_000.0);
    assert_eq!(verified.max_transfer_delta_db, 0.0);
}

#[test]
fn legacy_ls_and_hs_text_is_refused_in_profiled_output() {
    for (kind, filter_type) in [
        ("LS", BiquadFilterType::Lowshelf),
        ("HS", BiquadFilterType::Highshelf),
    ] {
        let shelf = Biquad::new(filter_type, 100.0, 48_000.0, 0.71, 3.0);
        let text = format!(
            "# independent shelf fixture\nPreamp: -3.0 dB\nFilter 1: ON {kind} Fc 100 Hz Gain +3.00 dB Q 0.71\n"
        );
        let error = verify_emitted_apo_text(
            text.as_bytes(),
            48_000.0,
            &[shelf],
            -3.0,
            &[50.0, 100.0, 1_000.0],
        )
        .expect_err("profiled path must not equate core and consumer shelf semantics");
        assert!(
            error.contains("requires") && error.contains("12 dB"),
            "{error}"
        );
    }
}

#[test]
fn lsc_and_hsc_require_the_exact_center_slope_form() {
    let shelf = Biquad::new(BiquadFilterType::Lowshelf, 100.0, 48_000.0, 0.71, 3.0);
    let malformed = [
        "Filter 1: ON LSC 6 dB Fc 100 Hz Gain +3.00 dB",
        "Filter 1: ON LSC Fc 100 Hz 12 dB Gain +3.00 dB",
        "Filter 1: ON LSC 12 dB Fc 100 Hz Gain +3.00 dB Q 0.71",
        "Filter 1: ON LSC 12 dB Fc 100.0 Hz Gain +3.00 dB",
    ];
    for filter_line in malformed {
        let text = format!("Preamp: 0.0 dB\n{filter_line}\n");
        assert!(
            verify_emitted_apo_text(
                text.as_bytes(),
                48_000.0,
                std::slice::from_ref(&shelf),
                0.0,
                &[50.0, 100.0, 1_000.0],
            )
            .is_err(),
            "malformed shelf line should be refused: {filter_line}"
        );
    }
    let high_shelf = Biquad::new(BiquadFilterType::Highshelf, 100.0, 48_000.0, 1.4, -3.0);
    assert!(
        verify_emitted_apo_text(
            b"Preamp: 0.0 dB\nFilter 1: ON LSC 12 dB Fc 100 Hz Gain -3.00 dB\n",
            48_000.0,
            &[high_shelf],
            0.0,
            &[50.0, 100.0, 1_000.0],
        )
        .is_err(),
        "low/high shelf token mismatches must fail"
    );
}

#[test]
fn source_formula_coefficients_match_independent_official_reference_vectors() {
    // Fixed values were calculated independently from the Equalizer APO
    // bbfcc3e source equations. This test does not call the production
    // source-equation reconstruction below.
    let cases: [(BiquadFilterType, f64, f64, f64, [f64; 5]); 4] = [
        (
            BiquadFilterType::Lowshelf,
            6.0,
            1_000.0,
            48_000.0,
            [
                1.0325624832475901,
                -1.8388568718996405,
                0.828_747_684_312_469_8,
                -1.8444568671609198,
                0.855_710_172_298_780_8,
            ],
        ),
        (
            BiquadFilterType::Highshelf,
            -6.0,
            10_000.0,
            44_100.0,
            [
                0.687_392_156_331_420_6,
                0.021_044_882_595_103_83,
                0.11805174933139004,
                -0.3692965111837429,
                0.19578529944165726,
            ],
        ),
        (
            BiquadFilterType::Lowshelf,
            24.0,
            1.0,
            44_100.0,
            [
                1.000_150_532_885_394,
                -1.9998989772826405,
                0.999_748_525_206_413_9,
                -1.9998990151378668,
                0.999_899_020_236_580_6,
            ],
        ),
        (
            BiquadFilterType::Highshelf,
            -24.0,
            22_049.0,
            44_100.0,
            [
                0.999_849_489_771_345,
                1.999_598_009_879_812,
                0.999_748_525_206_413_2,
                1.9995979720302828,
                0.999_598_052_827_287_6,
            ],
        ),
    ];
    for (filter_type, gain, frequency, sample_rate, reference) in cases {
        let actual = Biquad::new(
            filter_type,
            frequency,
            sample_rate,
            DEFAULT_Q_HIGH_LOW_PASS,
            gain,
        );
        let actual = core_coefficients(&actual);
        let scale = reference
            .iter()
            .fold(1.0_f64, |maximum, value| maximum.max((*value).abs()));
        for (actual, expected) in actual.iter().zip(reference) {
            assert!(
                (actual - expected).abs()
                    <= f64::EPSILON
                        * f64::from(PROFILED_APO_SHELF_COEFFICIENT_EPSILON_MULTIPLIER)
                        * scale,
                "{filter_type:?} coefficient differs from frozen source reference: {actual:.17e} vs {expected:.17e}"
            );
        }
    }

    let low: Biquad<f64> = Biquad::new(
        BiquadFilterType::Lowshelf,
        1_000.0,
        48_000.0,
        DEFAULT_Q_HIGH_LOW_PASS,
        6.0,
    );
    let low_reference = [
        1.0325624832475901,
        -1.8388568718996405,
        0.828_747_684_312_469_8,
        -1.8444568671609198,
        0.855_710_172_298_780_8,
    ];
    let high: Biquad<f64> = Biquad::new(
        BiquadFilterType::Highshelf,
        10_000.0,
        44_100.0,
        DEFAULT_Q_HIGH_LOW_PASS,
        -6.0,
    );
    let high_reference = [
        0.687_392_156_331_420_6,
        0.021_044_882_595_103_83,
        0.11805174933139004,
        -0.3692965111837429,
        0.19578529944165726,
    ];
    for (filter, coefficients, frequency, sample_rate) in [
        (&low, low_reference, 1_200.0, 48_000.0),
        (&high, high_reference, 7_300.0, 44_100.0),
    ] {
        let expected = reference_response(&coefficients, frequency, sample_rate);
        let actual = filter.complex_response(frequency);
        let phase_delta = (actual.im.atan2(actual.re) - expected.1.atan2(expected.0)).abs();
        assert!((actual.re - expected.0).abs() < 1.0e-14);
        assert!((actual.im - expected.1).abs() < 1.0e-14);
        assert!(
            phase_delta < 1.0e-14,
            "complex phase delta was {phase_delta:e}"
        );
    }
}

#[test]
fn source_shelf_check_covers_rates_gain_and_frequency_limits() {
    for sample_rate in [44_100.0_f64, 48_000.0, 96_000.0, 192_000.0] {
        let nyquist = sample_rate / 2.0;
        let frequencies = [20.0, (sample_rate * 0.45).round()];
        for frequency in frequencies {
            if frequency <= 0.0 || frequency >= nyquist {
                continue;
            }
            for gain in [-24.0, -6.0, 0.0, 6.0, 24.0] {
                for (kind, filter_type) in [
                    ("LSC", BiquadFilterType::Lowshelf),
                    ("HSC", BiquadFilterType::Highshelf),
                ] {
                    let filter = Biquad::new(
                        filter_type,
                        frequency,
                        sample_rate,
                        DEFAULT_Q_HIGH_LOW_PASS,
                        gain,
                    );
                    let line = format!(
                        "Preamp: 0.0 dB\nFilter 1: ON {kind} 12 dB Fc {frequency:.0} Hz Gain {gain:+.2} dB\n"
                    );
                    let verified = verify_emitted_apo_text(
                        line.as_bytes(),
                        sample_rate,
                        &[filter],
                        0.0,
                        &[1.0, 20.0, frequency.min(nyquist - 0.5), nyquist - 1.0],
                    )
                    .unwrap_or_else(|error| {
                        panic!("{kind} gain={gain} Fc={frequency} Fs={sample_rate}: {error}")
                    });
                    assert_eq!(verified.max_transfer_delta_db, 0.0);
                    assert!(verified.max_shelf_scaled_coefficient_delta <= 16.0 * f64::EPSILON);
                    assert!(verified.max_shelf_source_transfer_delta_db <= 1.0e-10);
                    assert_eq!(verified.emitted_filters[0].kind, kind);
                    assert_eq!(verified.emitted_filters[0].q, None);
                    assert_eq!(verified.emitted_filters[0].slope_db_per_octave, Some(12));
                    assert_eq!(
                        verified.emitted_filters[0].frequency_convention,
                        Some("center_frequency_fc")
                    );
                }
            }
        }
    }
}

#[test]
fn low_frequency_center_remains_within_the_declared_source_bounds() {
    let filter = Biquad::new(
        BiquadFilterType::Lowshelf,
        1.0,
        44_100.0,
        DEFAULT_Q_HIGH_LOW_PASS,
        24.0,
    );
    let text = b"Preamp: 0.0 dB\nFilter 1: ON LSC 12 dB Fc 1 Hz Gain +24.00 dB\n";
    let verified = verify_emitted_apo_text(text, 44_100.0, &[filter], 0.0, &[0.5, 1.0, 20.0])
        .expect("low-frequency shelf should pass when it satisfies both numeric bounds");
    assert_eq!(verified.max_transfer_delta_db, 0.0);
    assert!(verified.max_shelf_scaled_coefficient_delta <= 16.0 * f64::EPSILON);
    assert!(verified.max_shelf_source_transfer_delta_db <= 1.0e-10);
}

#[test]
fn ill_conditioned_near_nyquist_roundtrip_is_refused_without_relaxing_bounds() {
    let filter = Biquad::new(
        BiquadFilterType::Highshelf,
        22_049.0,
        44_100.0,
        DEFAULT_Q_HIGH_LOW_PASS,
        -6.0,
    );
    let text = b"Preamp: 0.0 dB\nFilter 1: ON HSC 12 dB Fc 22049 Hz Gain -6.00 dB\n";
    let error = verify_emitted_apo_text(text, 44_100.0, &[filter], 0.0, &[1.0, 20.0, 22_049.0])
        .expect_err("non-finite or out-of-bound responses must fail closed");
    assert!(
        error.contains("transfer comparison is non-finite"),
        "the reported limitation must remain tied to the failed comparison: {error}"
    );
}

#[test]
fn non_representable_shelf_source_equations_fail_closed() {
    assert!(source_shelf_coefficients("LSC", 100.0, 100_000.0, 48_000.0).is_err());
    let invalid = Biquad::new(
        BiquadFilterType::Lowshelf,
        100.0,
        48_000.0,
        DEFAULT_Q_HIGH_LOW_PASS,
        100_000.0,
    );
    let text = b"Preamp: 0.0 dB\nFilter 1: ON LSC 12 dB Fc 100 Hz Gain +100000.00 dB\n";
    assert!(
        verify_emitted_apo_text(text, 48_000.0, &[invalid], 0.0, &[50.0, 100.0, 1_000.0]).is_err()
    );

    // Non-S=1 approved shelf Q must also fail closed when text omits Q and specifies 12 dB/oct.
    let non_s1 = Biquad::new(BiquadFilterType::Lowshelf, 100.0, 48_000.0, 1.37, 3.0);
    let s1_text = b"Preamp: 0.0 dB\nFilter 1: ON LSC 12 dB Fc 100 Hz Gain +3.00 dB\n";
    assert!(
        verify_emitted_apo_text(s1_text, 48_000.0, &[non_s1], 0.0, &[50.0, 100.0, 1_000.0])
            .is_err()
    );
}

fn reference_response(
    coefficients: &[f64; 5],
    frequency_hz: f64,
    sample_rate_hz: f64,
) -> (f64, f64) {
    let omega = std::f64::consts::TAU * frequency_hz / sample_rate_hz;
    let (sin1, cos1) = omega.sin_cos();
    let (sin2, cos2) = (2.0 * omega).sin_cos();
    let [b0, b1, b2, a1, a2] = *coefficients;
    let numerator_re = b0 + b1 * cos1 + b2 * cos2;
    let numerator_im = -b1 * sin1 - b2 * sin2;
    let denominator_re = 1.0 + a1 * cos1 + a2 * cos2;
    let denominator_im = -a1 * sin1 - a2 * sin2;
    let denominator_power = denominator_re * denominator_re + denominator_im * denominator_im;
    (
        (numerator_re * denominator_re + numerator_im * denominator_im) / denominator_power,
        (numerator_im * denominator_re - numerator_re * denominator_im) / denominator_power,
    )
}

#[test]
fn hpq_and_lpq_fixtures_accept_explicit_q_fields() {
    // These handwritten lines cover the variable-Q commands separately
    // from the legacy HP/LP forms that omit Q at the default value.
    let highpass = Biquad::new(
        BiquadFilterType::HighpassVariableQ,
        125.0,
        48_000.0,
        0.70,
        0.0,
    );
    let lowpass = Biquad::new(BiquadFilterType::Lowpass, 12_000.0, 48_000.0, 0.80, 0.0);
    let verified = verify_emitted_apo_text(
            b"# independent explicit-Q fixture\nPreamp: 0.0 dB\nFilter 1: ON HPQ Fc 125 Hz Q 0.70\nFilter 2: ON LPQ Fc 12000 Hz Q 0.80\n",
            48_000.0,
            &[highpass, lowpass],
            0.0,
            &[50.0, 125.0, 1_000.0, 12_000.0, 20_000.0],
        )
        .unwrap();

    assert_eq!(verified.filters.len(), 2);
    assert_eq!(
        verified.filters[0].filter_type,
        BiquadFilterType::HighpassVariableQ
    );
    assert_eq!(verified.filters[0].q, 0.70);
    assert_eq!(verified.filters[1].filter_type, BiquadFilterType::Lowpass);
    assert_eq!(verified.filters[1].q, 0.80);
    assert_eq!(verified.max_transfer_delta_db, 0.0);
}

#[test]
fn hp_and_lp_omitted_q_use_the_approved_default_q() {
    // Equalizer APO's HP/LP spellings omit Q. The approved model is valid
    // for that spelling only at the writer's established default Q.
    let highpass = Biquad::new(
        BiquadFilterType::Highpass,
        80.0,
        48_000.0,
        DEFAULT_Q_HIGH_LOW_PASS,
        0.0,
    );
    let lowpass = Biquad::new(
        BiquadFilterType::Lowpass,
        16_000.0,
        48_000.0,
        DEFAULT_Q_HIGH_LOW_PASS,
        0.0,
    );
    let verified = verify_emitted_apo_text(
            b"# independent default-Q fixture\nPreamp: 0.0 dB\nFilter 1: ON HP Fc 80 Hz\nFilter 2: ON LP Fc 16000 Hz\n",
            48_000.0,
            &[highpass, lowpass],
            0.0,
            &[40.0, 80.0, 1_000.0, 16_000.0, 20_000.0],
        )
        .unwrap();

    assert_eq!(verified.filters.len(), 2);
    assert_eq!(verified.filters[0].q, DEFAULT_Q_HIGH_LOW_PASS);
    assert_eq!(verified.filters[1].q, DEFAULT_Q_HIGH_LOW_PASS);
    assert_eq!(verified.max_transfer_delta_db, 0.0);
    assert!(
        (verified.filters[0].log_result(80.0) + 3.0103).abs() < 0.02,
        "default-Q high-pass should have the known second-order cutoff response"
    );
}

#[test]
fn unsupported_commands_and_filter_semantics_fail_closed() {
    for text in [
        b"Preamp: -3.0 dB\nFilter 1: ON PK Fc 1000 Hz Gain +6.00 dB Q 1.00\nChannel: L\n"
            .as_slice(),
        b"Preamp: -3.0 dB\nInclude: other.txt\nFilter 1: ON PK Fc 1000 Hz Gain +6.00 dB Q 1.00\n",
        b"Preamp: -3.0 dB\nFilter 1: ON PK Fc 1000 Hz Gain +5.99 dB Q 1.00\n",
        b"Preamp: -2.9 dB\nFilter 1: ON PK Fc 1000 Hz Gain +6.00 dB Q 1.00\n",
        b"Preamp: -3.0 dB\nFilter 2: ON PK Fc 1000 Hz Gain +6.00 dB Q 1.00\n",
        b"Preamp: -3.0 dB\nFilter 1: OFF PK Fc 1000 Hz Gain +6.00 dB Q 1.00\n",
        b"Preamp: -3.0 dB\nFilter 1: ON NO Fc 1000 Hz Gain +6.00 dB Q 1.00\n",
        b"Preamp: -3.0 dB\nFilter 1: ON BP Fc 1000 Hz Gain +6.00 dB Q 1.00\n",
        b"Preamp: -3.0 dB\nFilter 1: ON LSO Fc 1000 Hz Gain +6.00 dB Q 1.00\n",
        b"Preamp: -3.0 dB\nFilter 1: ON PK Fc 1000 Hz Gain +6.00 dB Q 1.0\n",
    ] {
        assert!(verify_fixture(text).is_err(), "accepted {text:?}");
    }
}

#[test]
fn duplicate_late_or_positive_preamp_is_refused() {
    for text in [
        b"Preamp: -3.0 dB\nPreamp: -3.0 dB\nFilter 1: ON PK Fc 1000 Hz Gain +6.00 dB Q 1.00\n"
            .as_slice(),
        b"Filter 1: ON PK Fc 1000 Hz Gain +6.00 dB Q 1.00\nPreamp: -3.0 dB\n",
        b"Preamp: +1.0 dB\nFilter 1: ON PK Fc 1000 Hz Gain +6.00 dB Q 1.00\n",
    ] {
        assert!(verify_fixture(text).is_err(), "accepted {text:?}");
    }
}
