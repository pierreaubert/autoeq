//! AutoEQ - A library for audio equalization and filter optimization
//!
//! Copyright (C) 2025-2026 Pierre Aubert pierre(at)spinorama(dot)org
//!
//! This program is free software: you can redistribute and/or modify
//! it under the terms of the GNU General Public License as published by
//! the Free Software Foundation, either version 3 of the License, or
//! (at your option) any later version.
//!
//! This program is distributed in the hope that it will be useful,
//! but WITHOUT ANY WARRANTY; without even the implied warranty of
//! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//! GNU General Public License for more details.
//!
//! You should have received a copy of the GNU General Public License
//! along with this program.  If not, see <https://www.gnu.org/licenses/>.


#[path = "autoeq/apo_profile_verifier.rs"]
mod apo_profile_verifier;
#[path = "autoeq/load.rs"]
mod load;
#[cfg(test)]
#[path = "autoeq/load_tests.rs"]
mod load_tests;
#[path = "autoeq/postscore.rs"]
mod postscore;
#[cfg(test)]
#[path = "autoeq/postscore_tests.rs"]
mod postscore_tests;
#[path = "autoeq/prescore.rs"]
mod prescore;
#[cfg(test)]
#[path = "autoeq/prescore_tests.rs"]
mod prescore_tests;
#[path = "autoeq/progress.rs"]
mod progress;
#[path = "autoeq/qa.rs"]
pub(crate) mod qa;
#[cfg(test)]
#[path = "autoeq/qa_tests.rs"]
mod qa_tests;
#[path = "autoeq/runopt.rs"]
mod runopt;
#[cfg(test)]
#[path = "autoeq/runopt_tests.rs"]
mod runopt_tests;
#[path = "autoeq/save.rs"]
mod save;
#[cfg(test)]
#[path = "autoeq/save_tests.rs"]
mod save_tests;
#[path = "autoeq/spacing.rs"]
pub(crate) mod spacing;
#[cfg(test)]
#[path = "autoeq/spacing_tests.rs"]
mod spacing_tests;

#[path = "autoeq_command/cli.rs"]
mod cli;
#[path = "autoeq_command/cli_checkpoint_identity.rs"]
mod cli_checkpoint_identity;
#[path = "autoeq_command/max.rs"]
mod max;
#[path = "autoeq_command/helpers.rs"]
mod helpers;
#[path = "autoeq_command/run.rs"]
mod run;
#[cfg(test)]
#[path = "autoeq_command/tests.rs"]
mod tests;
#[path = "autoeq_command/validate.rs"]
mod validate;

#[cfg(test)]
use cli::cli_checkpoint_callback;
#[cfg(test)]
use cli_checkpoint_identity::CliCheckpointIdentity;
pub use run::*;
