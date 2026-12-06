use super::option_override::OptionOverride;
use crate::roomeq_qa::registry::QaTier;
use crate::roomeq_qa::registry::QualityCaseKind;
use crate::roomeq_qa::registry::ScenarioExpect;
use crate::roomeq_qa::registry::load_registry;

pub(super) struct RegisteredTestCase {
    pub(super) id: String,
    pub(super) claims: Vec<String>,
    pub(super) expect: ScenarioExpect,
    pub(super) case: TestCase,
}

#[derive(Clone)]
pub(super) enum TestCase {
    /// Stereo/Home Cinema workflow test (IIR mutations)
    Workflow {
        name: String,
        fem_subdir: String,
        optim_subdir: String,
    },
    /// Generic path test (all 3 modes: IIR, FIR, Mixed)
    Generic {
        name: String,
        fem_subdir: String,
        optim_subdir: String,
    },
    /// Cross-mode convergence: IIR vs FIR vs Mixed frequency response similarity
    CrossModeConvergence {
        name: String,
        fem_subdir: String,
        optim_subdir: String,
        config_path: Option<String>,
        override_dir: Option<String>,
        preserve_system: bool,
        strict: bool,
    },
    /// Per-option A/B test: baseline vs with-option(s)
    /// Supports single options and combinations.
    OptionEffect {
        name: String,
        fem_subdir: String,
        optim_subdir: String,
        options: Vec<OptionOverride>,
    },
}

impl TestCase {
    pub(super) fn name(&self) -> &str {
        match self {
            TestCase::Workflow { name, .. } => name,
            TestCase::Generic { name, .. } => name,
            TestCase::CrossModeConvergence { name, .. } => name,
            TestCase::OptionEffect { name, .. } => name,
        }
    }
}

impl RegisteredTestCase {
    pub(super) fn name(&self) -> &str {
        self.case.name()
    }
}

pub(super) fn all_test_cases() -> Vec<RegisteredTestCase> {
    let registry = load_registry().expect("RoomEQ QA registry must be valid");
    registry
        .quality_cases_for(QaTier::Nightly)
        .map(|spec| {
            let options = spec
                .options
                .iter()
                .map(|name| {
                    OptionOverride::from_registry_name(name).unwrap_or_else(|| {
                        panic!(
                            "unknown quality option '{name}' in registry case {}",
                            spec.id
                        )
                    })
                })
                .collect();
            let case = match &spec.kind {
                QualityCaseKind::Workflow => TestCase::Workflow {
                    name: spec.name.clone(),
                    fem_subdir: spec.fem_subdir.clone(),
                    optim_subdir: spec.optim_subdir.clone(),
                },
                QualityCaseKind::Generic => TestCase::Generic {
                    name: spec.name.clone(),
                    fem_subdir: spec.fem_subdir.clone(),
                    optim_subdir: spec.optim_subdir.clone(),
                },
                QualityCaseKind::CrossModeConvergence => TestCase::CrossModeConvergence {
                    name: spec.name.clone(),
                    fem_subdir: spec.fem_subdir.clone(),
                    optim_subdir: spec.optim_subdir.clone(),
                    config_path: spec.config_path.clone(),
                    override_dir: spec.override_dir.clone(),
                    preserve_system: spec.preserve_system,
                    strict: spec.strict_cross_mode,
                },
                QualityCaseKind::OptionEffect => TestCase::OptionEffect {
                    name: spec.name.clone(),
                    fem_subdir: spec.fem_subdir.clone(),
                    optim_subdir: spec.optim_subdir.clone(),
                    options,
                },
            };
            RegisteredTestCase {
                id: spec.id.clone(),
                claims: spec.claims.clone(),
                expect: spec.expect,
                case,
            }
        })
        .collect()
}

#[cfg(test)]
mod registry_tests {
    use super::*;

    #[test]
    fn quality_matrix_is_registry_driven_and_all_options_parse() {
        let cases = all_test_cases();
        assert_eq!(cases.len(), 38);
        assert!(
            cases
                .iter()
                .any(|case| matches!(&case.case, TestCase::CrossModeConvergence { .. }))
        );
        assert!(cases.iter().any(|case| {
            case.id == "quality/cross_mode/fidelia_20"
                && matches!(&case.case, TestCase::CrossModeConvergence { .. })
        }));
        assert!(cases.iter().any(
            |case| matches!(&case.case, TestCase::OptionEffect { options, .. } if options.len() >= 6)
        ));
        let variance_labels = cases
            .iter()
            .flat_map(|case| match &case.case {
                TestCase::OptionEffect { options, .. } => options
                    .iter()
                    .map(ToString::to_string)
                    .filter(|label| label.starts_with("multi_measurement_variance"))
                    .collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .collect::<Vec<_>>();
        assert!(variance_labels.iter().any(|label| label.contains("0.25")));
        assert!(variance_labels.iter().any(|label| label.contains("0.10")));
    }
}
