use super::helpers::clamp_initial;
use super::helpers::validate_problem;
use super::scalar_optim_config::ScalarOptimConfig;
use super::types::ScalarOptimResult;
use crate::optim::registry;
use math_audio_optimisation::cobra::{CobraConfig, CobraIntermediate, cobra};
use math_audio_optimisation::cobyla::{CobylaRhoBegin, cobyla};
use math_audio_optimisation::{
    CmaEsConfig, CobylaConfig, CobylaStopTols, DEConfigBuilder, Init, IsresConfig, Mutation,
    Strategy, differential_evolution, isres,
};
use ndarray::Array1;
use std::str::FromStr;

/// Minimize `objective` over box bounds using a configured AutoEQ optimizer.
pub fn optimize_bounded_scalar<F>(
    bounds: &[(f64, f64)],
    initial: &[f64],
    config: &ScalarOptimConfig,
    objective: F,
) -> Result<ScalarOptimResult, String>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    optimize_bounded_scalar_with_callback(bounds, initial, config, objective, None)
}

/// Cancel DE/CMA-ES at generation boundaries and COBRA after surrogate infill.
/// A stopped run returns an error, never a deliverable best-effort candidate.
/// Backends without native callbacks reject callback requests before scoring.
/// This does not interrupt an active evaluation, initial design, or model search.
pub fn optimize_bounded_scalar_with_callback<F>(
    bounds: &[(f64, f64)],
    initial: &[f64],
    config: &ScalarOptimConfig,
    objective: F,
    callback: Option<super::super::OptimProgressCallback>,
) -> Result<ScalarOptimResult, String>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    if callback.is_some()
        && registry::resolve(&config.algorithm).is_some_and(|backend| {
            !matches!(
                backend.name(),
                "autoeq:cmaes" | "autoeq:hybrid-lm" | "autoeq:de" | "autoeq:cobra"
            )
        })
    {
        return Err(format!(
            "native scalar cancellation is not supported by {}",
            config.algorithm
        ));
    }
    optimize_bounded_scalar_with_control(bounds, initial, config, objective, callback, None)
}

/// Minimize a scalar objective with shared strict budgets and cancellation.
///
/// Backend iteration/generation limits retain their existing interpretation.
/// The optional control imposes a separate hard cap on actual objective calls.
/// Budget exhaustion returns the best finite scored candidate as best effort;
/// user cancellation or deadline expiry never returns a deliverable candidate.
///
/// # Errors
///
/// Returns an error for invalid problems, unsupported dispatch/callbacks,
/// cancellation, deadlines, or a run without a finite scored candidate.
pub fn optimize_bounded_scalar_with_control<F>(
    bounds: &[(f64, f64)],
    initial: &[f64],
    config: &ScalarOptimConfig,
    objective: F,
    mut callback: Option<super::super::OptimProgressCallback>,
    control: Option<&super::super::run_control::OptimizerRunControl>,
) -> Result<ScalarOptimResult, String>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    validate_problem(bounds, initial)?;

    let backend = registry::resolve(&config.algorithm)
        .ok_or_else(|| format!("Unknown algorithm: {}", config.algorithm))?;
    let canonical = backend.name().to_string();

    let stopped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let native_callback = matches!(
        canonical.as_str(),
        "autoeq:cmaes" | "autoeq:hybrid-lm" | "autoeq:de" | "autoeq:cobra"
    );
    // Backends without native task callbacks still poll an observer after each
    // admitted objective. Once stopped, no further expensive score is computed.
    let evaluation_callback = if native_callback {
        None
    } else {
        callback.take().map(Mutex::new)
    };
    let callback = (callback.is_some() || (control.is_some() && native_callback)).then(|| {
        let stopped = stopped.clone();
        let control = control.cloned();
        Box::new(move |iteration, loss, preference| {
            if control.as_ref().is_some_and(|control| {
                let snapshot = control.snapshot();
                snapshot.cancellation_requested
                    || snapshot.deadline_reached
                    || control.remaining_evaluations() == 0
            }) {
                return crate::de::CallbackAction::Stop;
            }
            let action = callback
                .as_mut()
                .map_or(crate::de::CallbackAction::Continue, |callback| {
                    callback(iteration, loss, preference)
                });
            if matches!(action, crate::de::CallbackAction::Stop) {
                stopped.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            action
        }) as super::super::OptimProgressCallback
    });

    let evaluation_limit = control.map(|control| control.remaining_evaluations());
    let evaluations = AtomicUsize::new(0);
    let best = Mutex::new(None::<(Vec<f64>, f64)>);
    let start = std::time::Instant::now();
    let f = |x: &Array1<f64>| {
        if stopped.load(Ordering::Relaxed) {
            return f64::INFINITY;
        }
        let score = || {
            let evaluation = evaluations.fetch_add(1, Ordering::Relaxed) + 1;
            let value = x.as_slice().map_or(f64::INFINITY, &objective);
            if control.is_some() && value.is_finite() {
                let mut best = best
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if best.as_ref().is_none_or(|(_, previous)| value < *previous) {
                    *best = Some((x.to_vec(), value));
                }
            }
            if let Some(callback) = &evaluation_callback {
                let action = callback
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)(
                    evaluation, value, None
                );
                if matches!(action, crate::de::CallbackAction::Stop) {
                    stopped.store(true, Ordering::Relaxed);
                }
            }
            value
        };
        control.map_or_else(score, |control| {
            control
                .evaluate(super::super::run_control::EvaluationStage::Search, 1, score)
                .unwrap_or(f64::INFINITY)
        })
    };
    let x0 = || clamp_initial(initial, bounds);

    let result = match canonical.as_str() {
        "autoeq:hybrid-lm" => {
            optimize_hybrid_scalar(&canonical, bounds, x0(), config, &f, callback)
        }
        "autoeq:cmaes" => optimize_cmaes(&canonical, bounds, x0(), config, &f, callback),
        "autoeq:de" => optimize_de(&canonical, bounds, x0(), config, &f, callback),
        "autoeq:cobra" => optimize_cobra(&canonical, bounds, config, &f, callback),
        "autoeq:cobyla" | "autoeq:lm" => optimize_cobyla(&canonical, bounds, x0(), config, &f),
        "autoeq:isres" => optimize_isres(&canonical, bounds, x0(), config, &f),
        other => Err(format!(
            "Algorithm '{}' is registered for PEQ filter optimization but is not supported for bounded scalar RoomEQ objectives",
            other
        )),
    };
    if stopped.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(format!("{canonical} scalar optimization stopped by user"));
    }
    if control.is_some_and(|control| {
        let snapshot = control.snapshot();
        snapshot.cancellation_requested || snapshot.deadline_reached
    }) {
        return Err(format!(
            "{canonical} scalar optimization cancelled or deadline reached"
        ));
    }
    let capped = control.is_some_and(|control| control.remaining_evaluations() == 0);
    let mut result = if capped {
        let (x, fun) = best
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ok_or_else(|| format!("{canonical} evaluation budget has no finite candidate"))?;
        ScalarOptimResult {
            x,
            fun,
            algorithm: canonical,
            success: false,
            message: "strict objective evaluation budget exhausted".into(),
            evaluation_count: 0,
            evaluation_limit: None,
            elapsed_ms: 0.0,
        }
    } else {
        result?
    };
    result.evaluation_count = evaluations.load(Ordering::Relaxed);
    result.evaluation_limit = evaluation_limit;
    result.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(result)
}

/// Fast bounded scalar solver for `"autoeq:hybrid-lm"`: compact diagonal
/// sep-CMA-ES exploration (capped at `<= 800` evaluations) followed by a tight
/// COBYLA local polish instead of the 50,000-evaluation full CMA-ES fallback.
pub(super) fn optimize_hybrid_scalar<F>(
    canonical: &str,
    bounds: &[(f64, f64)],
    x0: Array1<f64>,
    config: &ScalarOptimConfig,
    f: &F,
    callback: Option<super::super::OptimProgressCallback>,
) -> Result<ScalarOptimResult, String>
where
    F: Fn(&Array1<f64>) -> f64 + Sync,
{
    let dim = bounds.len().max(1);
    let default_lambda = (4.0 + 3.0 * (dim as f64).ln()).ceil() as usize;
    let lambda = default_lambda.clamp(8, 24);
    let total_budget = config.max_iter.min(800).max(lambda * 4);
    let global_budget = (total_budget * 3 / 4).max(lambda + 1);
    let polish_budget = total_budget.saturating_sub(global_budget).max(40);

    let global_report = super::super::cmaes::run_bounded_cma_es(
        f,
        CmaEsConfig {
            bounds: bounds.to_vec(),
            x0: Some(x0),
            sigma0: Some(0.20),
            lambda,
            mu: 0,
            maxeval: global_budget,
            seed: Some(config.seed.unwrap_or(crate::DEFAULT_SEED)),
            f_tol: config.atolerance.max(1e-12),
            stagnation_window: 30,
            covariance: math_audio_optimisation::cmaes::CmaCovariance::Diagonal,
            callback: callback.map(|mut callback| {
                Box::new(
                    move |progress: &math_audio_optimisation::cmaes::CmaEsIntermediate| {
                        callback(progress.iter, progress.fun, None)
                    },
                ) as math_audio_optimisation::cmaes::CmaEsCallback
            }),
            ..Default::default()
        },
    )
    .map_err(|e| format!("Hybrid scalar sep-CMA-ES failed: {e:?}"))?;

    let mut best_x = global_report.x.clone();
    let mut best_fun = global_report.fun;
    let mut success = global_report.success;
    let mut message = global_report.message;

    if let Ok(polish) = cobyla(
        f,
        &[],
        CobylaConfig {
            x0: global_report.x,
            bounds: bounds.to_vec(),
            rho_begin: CobylaRhoBegin::All(0.1),
            maxeval: polish_budget,
            stop_tol: CobylaStopTols {
                ftol_abs: config.atolerance,
                ftol_rel: config.tolerance,
                ..Default::default()
            },
        },
    ) && polish.fun.is_finite()
        && polish.fun < best_fun
    {
        best_x = polish.x;
        best_fun = polish.fun;
        success = polish.success || success;
        message = format!("sep-CMA-ES + COBYLA polish: {}", polish.message);
    }

    Ok(ScalarOptimResult {
        evaluation_count: 0,
        evaluation_limit: None,
        elapsed_ms: 0.0,
        x: best_x.to_vec(),
        fun: best_fun,
        algorithm: canonical.to_string(),
        success,
        message,
    })
}

pub(super) fn optimize_cmaes<F>(
    canonical: &str,
    bounds: &[(f64, f64)],
    x0: Array1<f64>,
    config: &ScalarOptimConfig,
    f: &F,
    callback: Option<super::super::OptimProgressCallback>,
) -> Result<ScalarOptimResult, String>
where
    F: Fn(&Array1<f64>) -> f64 + Sync,
{
    let lambda = config.population.max(4);
    let report = super::super::cmaes::run_bounded_cma_es(
        f,
        CmaEsConfig {
            bounds: bounds.to_vec(),
            x0: Some(x0),
            sigma0: Some(0.20),
            lambda,
            mu: 0,
            maxeval: config.max_iter.max(lambda + 1),
            seed: Some(config.seed.unwrap_or(crate::DEFAULT_SEED)),
            f_tol: config.atolerance.max(1e-12),
            stagnation_window: 80,
            callback: callback.map(|mut callback| {
                Box::new(
                    move |progress: &math_audio_optimisation::cmaes::CmaEsIntermediate| {
                        callback(progress.iter, progress.fun, None)
                    },
                ) as math_audio_optimisation::cmaes::CmaEsCallback
            }),
            ..Default::default()
        },
    )
    .map_err(|e| format!("CMA-ES failed: {e:?}"))?;

    Ok(ScalarOptimResult {
        evaluation_count: 0,
        evaluation_limit: None,
        elapsed_ms: 0.0,
        x: report.x.to_vec(),
        fun: report.fun,
        algorithm: canonical.to_string(),
        success: report.success,
        message: report.message,
    })
}

pub(super) fn optimize_de<F>(
    canonical: &str,
    bounds: &[(f64, f64)],
    x0: Array1<f64>,
    config: &ScalarOptimConfig,
    f: &F,
    callback: Option<super::super::OptimProgressCallback>,
) -> Result<ScalarOptimResult, String>
where
    F: Fn(&Array1<f64>) -> f64 + Sync,
{
    let strategy = Strategy::from_str(&config.strategy).unwrap_or(Strategy::LShadeBin);
    let mut builder = DEConfigBuilder::new()
        .maxiter(config.max_iter)
        .popsize(config.population.max(4))
        .tol(config.tolerance)
        .atol(config.atolerance)
        .strategy(strategy)
        .mutation(Mutation::Range { min: 0.4, max: 1.2 })
        .init(Init::LatinHypercube)
        .x0(x0)
        .disp(false);
    builder = builder.seed(config.seed.unwrap_or(crate::DEFAULT_SEED));
    if let Some(mut callback) = callback {
        builder = builder.callback(Box::new(move |progress| {
            callback(progress.iter, progress.fun, None)
        }));
    }

    let de_config = builder
        .build()
        .map_err(|e| format!("DE config error: {e:?}"))?;
    let report =
        differential_evolution(f, bounds, de_config).map_err(|e| format!("DE failed: {e:?}"))?;

    Ok(ScalarOptimResult {
        evaluation_count: 0,
        evaluation_limit: None,
        elapsed_ms: 0.0,
        x: report.x.to_vec(),
        fun: report.fun,
        algorithm: canonical.to_string(),
        success: report.success,
        message: report.message,
    })
}

pub(super) fn optimize_cobra<F>(
    canonical: &str,
    bounds: &[(f64, f64)],
    config: &ScalarOptimConfig,
    f: &F,
    callback: Option<super::super::OptimProgressCallback>,
) -> Result<ScalarOptimResult, String>
where
    F: Fn(&Array1<f64>) -> f64 + Sync,
{
    if bounds
        .iter()
        .any(|(lo, hi)| !lo.is_finite() || !hi.is_finite())
    {
        return Err("COBRA requires finite bounds".to_string());
    }
    let report = cobra(
        f,
        &[],
        CobraConfig {
            bounds: bounds.to_vec(),
            maxeval: config.max_iter.max(1),
            seed: Some(config.seed.unwrap_or(crate::DEFAULT_SEED)),
            // The native initial design does not accept an incoming candidate.
            // Disable callback-free polish and its estimated evaluation count.
            polish_fraction: 0.0,
            callback: callback.map(|mut callback| {
                Box::new(move |progress: &CobraIntermediate| {
                    callback(progress.iter, progress.fun, None)
                }) as math_audio_optimisation::cobra::CobraCallback
            }),
            ..Default::default()
        },
    )
    .map_err(|error| format!("COBRA failed: {error:?}"))?;
    if !report.fun.is_finite() || report.x.iter().any(|x| !x.is_finite()) {
        return Err("COBRA returned no finite scalar candidate".to_string());
    }
    Ok(ScalarOptimResult {
        evaluation_count: 0,
        evaluation_limit: None,
        elapsed_ms: 0.0,
        x: report.x.to_vec(),
        fun: report.fun,
        algorithm: canonical.to_string(),
        // Budget exhaustion or callback stop does not establish convergence.
        success: false,
        message: format!("{} (not converged, nfev={})", report.message, report.nfev),
    })
}

pub(super) fn optimize_cobyla<F>(
    canonical: &str,
    bounds: &[(f64, f64)],
    x0: Array1<f64>,
    config: &ScalarOptimConfig,
    f: &F,
) -> Result<ScalarOptimResult, String>
where
    F: Fn(&Array1<f64>) -> f64 + Sync,
{
    let report = cobyla(
        f,
        &[],
        CobylaConfig {
            x0,
            bounds: bounds.to_vec(),
            rho_begin: CobylaRhoBegin::All(0.2),
            maxeval: config.max_iter,
            stop_tol: CobylaStopTols {
                ftol_abs: config.atolerance,
                ftol_rel: config.tolerance,
                ..Default::default()
            },
        },
    )
    .map_err(|e| format!("COBYLA failed: {e:?}"))?;

    Ok(ScalarOptimResult {
        evaluation_count: 0,
        evaluation_limit: None,
        elapsed_ms: 0.0,
        x: report.x.to_vec(),
        fun: report.fun,
        algorithm: canonical.to_string(),
        success: report.success,
        message: report.message,
    })
}

pub(super) fn optimize_isres<F>(
    canonical: &str,
    bounds: &[(f64, f64)],
    x0: Array1<f64>,
    config: &ScalarOptimConfig,
    f: &F,
) -> Result<ScalarOptimResult, String>
where
    F: Fn(&Array1<f64>) -> f64 + Sync,
{
    let mu = config.population.max(2);
    let report = isres(
        f,
        &[],
        IsresConfig {
            bounds: bounds.to_vec(),
            x0: Some(x0),
            mu,
            lambda: 0,
            maxeval: config.max_iter.max(mu * 7),
            seed: Some(config.seed.unwrap_or(crate::DEFAULT_SEED)),
            f_tol: config.atolerance.max(1e-12),
            ..Default::default()
        },
    )
    .map_err(|e| format!("ISRES failed: {e:?}"))?;

    Ok(ScalarOptimResult {
        evaluation_count: 0,
        evaluation_limit: None,
        elapsed_ms: 0.0,
        x: report.x.to_vec(),
        fun: report.fun,
        algorithm: canonical.to_string(),
        success: report.success,
        message: report.message,
    })
}
