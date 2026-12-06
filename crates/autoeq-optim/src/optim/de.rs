/// Re-exported for the optim.rs wrapper that adds EPA progress to callbacks.
///
/// The unified [`FilterOptimizer::optimize`] passes callbacks through with
/// `epa = None`. The EPA-aware wrapper in [`super::optimize_filters_with_callback`]
/// builds its own typed `DEIntermediate` callback and calls this entry point
/// directly, bypassing the trait.
pub use self::optimize_filters_autoeq_with_callback as autoeq_de_with_callback_typed;

mod autoeq_de_backend;
mod create;
mod helpers;
mod optimize;
#[cfg(test)]
mod tests;
mod types;

pub use autoeq_de_backend::*;
pub use create::*;
pub use helpers::*;
pub use optimize::*;
pub use types::*;
