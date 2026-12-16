use roomeq_engine::home_cinema::*;

#[test]
fn role_for_channel_standard_names() {
    assert_eq!(role_for_channel("L"), HomeCinemaRole::FrontLeft);
    assert_eq!(role_for_channel("Left"), HomeCinemaRole::FrontLeft);
    assert_eq!(role_for_channel("FL"), HomeCinemaRole::FrontLeft);
    assert_eq!(role_for_channel("front_left"), HomeCinemaRole::FrontLeft);

    assert_eq!(role_for_channel("R"), HomeCinemaRole::FrontRight);
    assert_eq!(role_for_channel("Right"), HomeCinemaRole::FrontRight);
    assert_eq!(role_for_channel("FR"), HomeCinemaRole::FrontRight);
    assert_eq!(role_for_channel("front_right"), HomeCinemaRole::FrontRight);

    assert_eq!(role_for_channel("C"), HomeCinemaRole::Center);
    assert_eq!(role_for_channel("Center"), HomeCinemaRole::Center);
    assert_eq!(role_for_channel("Centre"), HomeCinemaRole::Center);

    assert_eq!(role_for_channel("LFE"), HomeCinemaRole::Lfe);
    assert_eq!(role_for_channel("LF"), HomeCinemaRole::Lfe);

    assert_eq!(role_for_channel("Sub"), HomeCinemaRole::Subwoofer);
    assert_eq!(role_for_channel("Subwoofer"), HomeCinemaRole::Subwoofer);
    assert_eq!(role_for_channel("SW"), HomeCinemaRole::Subwoofer);
    assert_eq!(role_for_channel("Sub1"), HomeCinemaRole::Subwoofer);
    assert_eq!(role_for_channel("Sub2"), HomeCinemaRole::Subwoofer);
}

#[test]
fn role_for_channel_surround_names() {
    assert_eq!(role_for_channel("SL"), HomeCinemaRole::SideSurroundLeft);
    assert_eq!(role_for_channel("LS"), HomeCinemaRole::SideSurroundLeft);
    assert_eq!(
        role_for_channel("SurroundLeft"),
        HomeCinemaRole::SideSurroundLeft
    );
    assert_eq!(
        role_for_channel("SideLeft"),
        HomeCinemaRole::SideSurroundLeft
    );

    assert_eq!(role_for_channel("SR"), HomeCinemaRole::SideSurroundRight);
    assert_eq!(role_for_channel("RS"), HomeCinemaRole::SideSurroundRight);
    assert_eq!(
        role_for_channel("SurroundRight"),
        HomeCinemaRole::SideSurroundRight
    );
    assert_eq!(
        role_for_channel("SideRight"),
        HomeCinemaRole::SideSurroundRight
    );

    assert_eq!(role_for_channel("BL"), HomeCinemaRole::RearSurroundLeft);
    assert_eq!(role_for_channel("RL"), HomeCinemaRole::RearSurroundLeft);
    assert_eq!(role_for_channel("SBL"), HomeCinemaRole::RearSurroundLeft);
    assert_eq!(
        role_for_channel("RearLeft"),
        HomeCinemaRole::RearSurroundLeft
    );
    assert_eq!(
        role_for_channel("BackLeft"),
        HomeCinemaRole::RearSurroundLeft
    );
    assert_eq!(
        role_for_channel("SurroundBackLeft"),
        HomeCinemaRole::RearSurroundLeft
    );

    assert_eq!(role_for_channel("BR"), HomeCinemaRole::RearSurroundRight);
    assert_eq!(role_for_channel("RR"), HomeCinemaRole::RearSurroundRight);
    assert_eq!(role_for_channel("SBR"), HomeCinemaRole::RearSurroundRight);
    assert_eq!(
        role_for_channel("RearRight"),
        HomeCinemaRole::RearSurroundRight
    );
    assert_eq!(
        role_for_channel("BackRight"),
        HomeCinemaRole::RearSurroundRight
    );
    assert_eq!(
        role_for_channel("SurroundBackRight"),
        HomeCinemaRole::RearSurroundRight
    );
}

#[test]
fn role_for_channel_wide_and_height_names() {
    assert_eq!(role_for_channel("WL"), HomeCinemaRole::WideLeft);
    assert_eq!(role_for_channel("WideLeft"), HomeCinemaRole::WideLeft);
    assert_eq!(role_for_channel("FrontWideLeft"), HomeCinemaRole::WideLeft);

    assert_eq!(role_for_channel("WR"), HomeCinemaRole::WideRight);
    assert_eq!(role_for_channel("WideRight"), HomeCinemaRole::WideRight);
    assert_eq!(
        role_for_channel("FrontWideRight"),
        HomeCinemaRole::WideRight
    );

    assert_eq!(role_for_channel("TFL"), HomeCinemaRole::TopFrontLeft);
    assert_eq!(role_for_channel("FHL"), HomeCinemaRole::TopFrontLeft);
    assert_eq!(
        role_for_channel("TopFrontLeft"),
        HomeCinemaRole::TopFrontLeft
    );
    assert_eq!(
        role_for_channel("FrontHeightLeft"),
        HomeCinemaRole::TopFrontLeft
    );

    assert_eq!(role_for_channel("TFR"), HomeCinemaRole::TopFrontRight);
    assert_eq!(role_for_channel("FHR"), HomeCinemaRole::TopFrontRight);
    assert_eq!(
        role_for_channel("TopFrontRight"),
        HomeCinemaRole::TopFrontRight
    );
    assert_eq!(
        role_for_channel("FrontHeightRight"),
        HomeCinemaRole::TopFrontRight
    );

    assert_eq!(role_for_channel("TML"), HomeCinemaRole::TopMiddleLeft);
    assert_eq!(
        role_for_channel("TopMiddleLeft"),
        HomeCinemaRole::TopMiddleLeft
    );

    assert_eq!(role_for_channel("TMR"), HomeCinemaRole::TopMiddleRight);
    assert_eq!(
        role_for_channel("TopMiddleRight"),
        HomeCinemaRole::TopMiddleRight
    );

    assert_eq!(role_for_channel("TBL"), HomeCinemaRole::TopRearLeft);
    assert_eq!(role_for_channel("TRL"), HomeCinemaRole::TopRearLeft);
    assert_eq!(role_for_channel("RHL"), HomeCinemaRole::TopRearLeft);
    assert_eq!(role_for_channel("TopBackLeft"), HomeCinemaRole::TopRearLeft);
    assert_eq!(role_for_channel("TopRearLeft"), HomeCinemaRole::TopRearLeft);
    assert_eq!(
        role_for_channel("RearHeightLeft"),
        HomeCinemaRole::TopRearLeft
    );

    assert_eq!(role_for_channel("TBR"), HomeCinemaRole::TopRearRight);
    assert_eq!(role_for_channel("TRR"), HomeCinemaRole::TopRearRight);
    assert_eq!(role_for_channel("RHR"), HomeCinemaRole::TopRearRight);
    assert_eq!(
        role_for_channel("TopBackRight"),
        HomeCinemaRole::TopRearRight
    );
    assert_eq!(
        role_for_channel("TopRearRight"),
        HomeCinemaRole::TopRearRight
    );
    assert_eq!(
        role_for_channel("RearHeightRight"),
        HomeCinemaRole::TopRearRight
    );
}

#[test]
fn role_for_channel_heuristic_fallthrough() {
    assert_eq!(role_for_channel("sub_rear"), HomeCinemaRole::Subwoofer);
    assert_eq!(role_for_channel("lfe2"), HomeCinemaRole::Lfe);
    assert_eq!(role_for_channel("random"), HomeCinemaRole::Unknown);
    assert_eq!(role_for_channel(""), HomeCinemaRole::Unknown);
}

#[test]
fn audit_role_for_channel_does_not_match_incidental_substrings() {
    assert_eq!(role_for_channel("subtle"), HomeCinemaRole::Unknown);
    assert_eq!(role_for_channel("shelfed"), HomeCinemaRole::Unknown);
    assert_eq!(role_for_channel("sub3"), HomeCinemaRole::Subwoofer);
    assert_eq!(role_for_channel("lfe3"), HomeCinemaRole::Lfe);
}

mod apply_tests {
    use ndarray::Array1;
    

    fn flat_curve() -> roomeq_engine::Curve {
        roomeq_engine::Curve {
            freq: Array1::logspace(10.0, f64::log10(20.0), f64::log10(20000.0), 96),
            spl: Array1::from_elem(96, 80.0),
            phase: None,
            ..Default::default()
        }
    }

}

mod coverage_tests {
    
    
    use ndarray::array;
    use roomeq_engine::Curve;
    
    
    

    fn flat_curve() -> Curve {
        Curve {
            freq: array![100.0, 200.0, 400.0, 800.0, 1600.0],
            spl: array![80.0, 80.0, 80.0, 80.0, 80.0],
            phase: None,
            ..Default::default()
        }
    }

}
