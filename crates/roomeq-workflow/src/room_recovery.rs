//! Durable recovery for the narrowly supported single-channel RoomEQ DE path.
//!
//! A recovery file atomically couples the exact math checkpoint with the
//! workflow disposition. A successful call to the math checkpoint callback is
//! the caller's durability acknowledgement; the optimizer itself does not
//! provide an `fsync` guarantee.


#[path = "room_recovery/add.rs"]
mod add;
#[path = "room_recovery/allows.rs"]
mod allows;
#[path = "room_recovery/bounded_writer.rs"]
mod bounded_writer;
#[path = "room_recovery/consts.rs"]
mod consts;
#[path = "room_recovery/is.rs"]
mod is;
#[path = "room_recovery/helpers.rs"]
mod helpers;
#[path = "room_recovery/room_recovery_session.rs"]
mod room_recovery_session;
#[path = "room_recovery/sha256.rs"]
mod sha256;
#[cfg(test)]
#[path = "room_recovery/tests.rs"]
mod tests;
#[path = "room_recovery/types.rs"]
mod types;
#[path = "room_recovery/validate.rs"]
mod validate;

pub use consts::*;
pub use room_recovery_session::*;
pub use types::*;
