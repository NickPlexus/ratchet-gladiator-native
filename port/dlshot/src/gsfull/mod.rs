//! GS-full: the game's own complete picture. ee-oracle runs the retail EE code and hands every graphics DMA transfer of
//! a field over as a `Job`; this module runs the VIF1 stream and the VU1 microprograms (`vif`, `vu1`, `vu1aot`) and
//! rasterises all three GIF paths with a software GS (`gs`, `gs_raster`, `gs_queue`, `gs_mem`), then shows the display
//! buffer. `pipe` ties it together and runs it on a thread of its own (retail mode, RAC_GSFULL=1 / `--gsfull`).
//! Notes: <dev>/scratch_gsfull/GSFULL.md, <dev>/scratch_play/handoff/GS_integrate.md.
pub mod crtc;
pub mod gs;
pub mod gs_mem;
mod pcsx2_textures;
pub mod gs_queue;
pub mod gs_raster;
pub mod pipe;
pub mod ties;
pub mod vif;
pub mod vu1;
pub mod vu1aot;
pub mod wide;

/// The game's main draw buffer (Gladiator PAL: FBP 0xF0, FBW 8, 512 x 448 drawn (the CRTC shows it on 512 lines); Deadlocked NTSC-U was 0xF4, 512 x 448).
pub const MAIN_FBP: u32 = 0xf0;
/// Gladiator offsets its NTSC render target by four GS pages.
pub fn video_main_fbp() -> u32 {
    if ee_oracle::ver::ntsc() { 0xf4 } else { MAIN_FBP }
}
pub const MAIN_FBW: u32 = 8;
pub const MAIN_W: u32 = 512;
pub const MAIN_H: u32 = 448; // the game shows 448 lines (rows 448..511 of the 512-row buffer are other buffers' data: do not show)
pub fn hd_keys(dir: &std::path::Path) -> std::io::Result<()> {
    pcsx2_textures::hd_keys(dir)
}

pub fn main_height(fbp: u32) -> u32 {
    if fbp == 0xf4 { 416 } else { MAIN_H }
}
