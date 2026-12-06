//! Filesystem bundle for RoomEQ native outputs.
//!
//! A run writes a small `dsp.json` next to a sibling `<stem>_files`
//! directory (e.g. `dsp.json` + `dsp_files/`). All generated WAV sidecars,
//! extracted measurement curves/CSVs, diagnostic text files, the run
//! manifest, and the run log live inside that directory; nothing is written
//! to the process working directory.
//!
//! The slim JSON keeps the exact `DspGraph` schema with DSP data (plugins,
//! metadata, ledger). Heavy measurement blobs (`CurveData`, `IrWaveform`,
//! waterfall/wavelet/early-late grids, deployed curves) are extracted to
//! CSV/JSON files in the assets directory and stripped from the saved JSON.
//! Publication keeps the canonical support-directory path for existing
//! consumers. Public readers, recovery, and writers share a parent-directory
//! advisory lock across the directory swap. Different bundles in one parent
//! intentionally serialize, and the sibling lock file is persistent. The Python loader refuses to
//! return a partial result while a journal remains. Non-Unix directory-entry
//! flushes are best-effort.
//! The Python viewer (`scripts/src/loaders.py`) re-injects them from the
//! sibling directory, so plots are unchanged while `dsp.json` stays small.


pub use crate::artifacts::FsArtifactStore;
#[doc(inline)]
pub use playback::load_playback_graph;

pub(crate) mod external_journal;
mod playback;

#[path = "output_bundle/capture.rs"]
mod capture;
#[path = "output_bundle/collect.rs"]
mod collect;
#[path = "output_bundle/consts.rs"]
mod consts;
#[path = "output_bundle/copy.rs"]
mod copy;
#[path = "output_bundle/extract.rs"]
mod extract;
#[path = "output_bundle/frozen.rs"]
mod frozen;
#[path = "output_bundle/frozen_bundle_resource.rs"]
mod frozen_bundle_resource;
#[path = "output_bundle/frozen_output_bundle.rs"]
mod frozen_output_bundle;
#[path = "output_bundle/indexed.rs"]
mod indexed;
#[path = "output_bundle/load.rs"]
mod load;
#[path = "output_bundle/helpers.rs"]
mod helpers;
#[path = "output_bundle/output_bundle_locks.rs"]
mod output_bundle_locks;
#[path = "output_bundle/publish.rs"]
mod publish;
#[path = "output_bundle/read.rs"]
mod read;
#[path = "output_bundle/record.rs"]
mod record;
#[path = "output_bundle/recover.rs"]
mod recover;
#[path = "output_bundle/rewrite.rs"]
mod rewrite;
#[path = "output_bundle/save.rs"]
mod save;
#[path = "output_bundle/sha256.rs"]
mod sha256;
#[path = "output_bundle/sync.rs"]
mod sync;
#[cfg(test)]
#[path = "output_bundle/tests.rs"]
mod tests;
#[path = "output_bundle/types.rs"]
mod types;
#[path = "output_bundle/validate.rs"]
mod validate;
#[path = "output_bundle/verify.rs"]
mod verify;
#[path = "output_bundle/write.rs"]
mod write;

pub(crate) use capture::*;
pub use consts::*;
pub use extract::*;
pub use frozen_bundle_resource::*;
pub use frozen_output_bundle::*;
pub use load::*;
pub use helpers::*;
pub use publish::*;
pub use read::*;
pub use recover::*;
pub use save::*;
pub use types::*;

use consts::BUNDLE_DIRECTORY_LOCK_FILE_NAME;
use consts::bundle_transaction_path;
use load::load_output_bundle_frozen_snapshot;
use output_bundle_locks::lock_output_bundle_paths;
use recover::recover_output_bundle_transactions_locked;
#[cfg(not(unix))]
use sync::sync_directory;
