//! dlcore: the GS / VIF / VU1 pipeline shared by dl-shot and dl-play (one compile of the heavy generated VU1
//! programs). The GPU renderer is the separate crate dlhw (src/hw.rs, dlshot/hw/Cargo.toml).
pub mod gsfull;
