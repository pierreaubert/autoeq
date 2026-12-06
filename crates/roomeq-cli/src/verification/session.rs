//! Resumable operator verification sessions backed by immutable evidence identities.


mod field;
mod report;

#[path = "session/artifact.rs"]
mod artifact;
#[path = "session/graph.rs"]
mod graph;
#[path = "session/helpers.rs"]
mod helpers;
#[path = "session/read.rs"]
mod read;
#[path = "session/run.rs"]
mod run;
#[path = "session/take.rs"]
mod take;
#[path = "session/types.rs"]
mod types;

pub use run::*;
pub(crate) use types::*;

use artifact::artifact;
use artifact::current;
use helpers::root;
use read::read_artifact;
use types::Artifact;
use types::Baseline;
use types::Revision;
use types::affected;
