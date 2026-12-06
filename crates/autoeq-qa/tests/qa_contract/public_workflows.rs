//! Registry-backed public workflow contracts for CTC, DBA, supporting-source,
//! and explicit multiway speaker topologies.


#[path = "public_workflows/consts.rs"]
mod consts;
#[path = "public_workflows/ctc.rs"]
mod ctc;
#[path = "public_workflows/execute.rs"]
mod execute;
#[path = "public_workflows/fixture_file.rs"]
mod fixture_file;
#[path = "public_workflows/helpers.rs"]
mod helpers;
#[path = "public_workflows/parse.rs"]
mod parse;
#[path = "public_workflows/scratch_directory.rs"]
mod scratch_directory;
#[cfg(test)]
#[path = "public_workflows/tests.rs"]
mod tests;
#[path = "public_workflows/types.rs"]
mod types;
#[path = "public_workflows/write.rs"]
mod write;
