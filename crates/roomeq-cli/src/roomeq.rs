//! Room EQ - Multi-channel room equalization optimizer
//!
//! Copyright (C) 2025-2026 Pierre Aubert pierre(at)spinorama(dot)org
//!
//! This program is free software: you can redistribute it and/or modify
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

#[path = "roomeq/channel.rs"]
mod channel;
#[path = "roomeq/consts.rs"]
mod consts;
#[path = "roomeq/execute.rs"]
mod execute;
#[path = "roomeq/helpers.rs"]
mod helpers;
#[path = "roomeq/intersect.rs"]
mod intersect;
#[path = "roomeq/multisub.rs"]
mod multisub;
#[path = "roomeq/read.rs"]
mod read;
#[path = "roomeq/require.rs"]
mod require;
#[path = "roomeq/resolve.rs"]
mod resolve;
#[path = "roomeq/rme_adi2.rs"]
mod rme_adi2;
#[path = "roomeq/run.rs"]
mod run;
#[path = "roomeq/run_manifest.rs"]
mod run_manifest;
#[path = "roomeq/summarize.rs"]
mod summarize;
#[cfg(test)]
#[path = "roomeq/tests.rs"]
mod tests;
#[path = "roomeq/types.rs"]
mod types;
#[path = "roomeq/validate.rs"]
mod validate;

#[cfg(test)]
pub use helpers::*;
pub use require::*;
pub use run::*;
pub use summarize::*;
pub use types::*;
pub use validate::*;
