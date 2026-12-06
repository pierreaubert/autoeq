use roomeq_engine::dsp_realization::{NoConvolutionIr, RealizedDsp};
use roomeq_engine::physical_routing::physical_route_plugins;
use roomeq_model::{ChannelDspChain, PhysicalRoute, PhysicalRouteCrossover, PhysicalRoutePass};

#[test]
fn physical_route_crossover_must_be_below_playback_nyquist() {
    for (cutoff, expected_ok) in [(23_999.0, true), (24_000.0, false), (24_001.0, false)] {
        let route = PhysicalRoute {
            input_index: 0,
            output_index: 0,
            gain_db: 0.0,
            polarity_inverted: false,
            delay_ms: 0.0,
            crossover: Some(PhysicalRouteCrossover {
                crossover_type: "LR24".into(),
                frequency_hz: cutoff,
                pass: PhysicalRoutePass::Low,
            }),
        };
        let mut chain: ChannelDspChain =
            serde_json::from_value(serde_json::json!({"channel": "L", "plugins": []})).unwrap();
        chain.plugins = physical_route_plugins(&route);
        let mut provider = NoConvolutionIr;
        let result = RealizedDsp::new(&chain, 48_000.0, &mut provider)
            .unwrap()
            .response_at(1_000.0);
        assert_eq!(result.is_ok(), expected_ok, "cutoff {cutoff}: {result:?}");
    }
}
