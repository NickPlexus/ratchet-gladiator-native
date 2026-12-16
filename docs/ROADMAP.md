# Roadmap

## Done (November 2026)

- Static recompilation of the game's EE code: ~17 000 functions, PAL function table mapped and split to a fixpoint, code-hash guards for level overlays.
- Cold boot straight from the disc image: no BIOS, no savestates; disc streaming, level loading, 989snd and memory-card RPC answered natively.
- The game's PAL 60 Hz mode from boot, with 59.94 Hz target pacing and widescreen presentation.
- GPU renderer (wgpu, Direct3D 12 / Vulkan): the GS stream on the GPU with the GS's own blend, LOD, texture-function and palette maths; render targets and texture-from-target effects on the GPU; destination alpha through the stencil; shadows with rasterizer-ordered views; glow chain at native scale; 2–3× internal resolution, MSAA, anisotropic filtering, brightness option.
- Correct textures: floor garbage (PSMT8H/CLUT), texture change after VRAM writes, Ratchet's face (XGKICK chains), black arena screens, ripples between lamps.
- Speed work: AOT-compiled VU1 and VU0 programs, an inline GS queue, split recompiled groups and faster ISO reads.
- Ratchet's skeleton fixed (VU0/VU1 maths).
- Stability: host stack leak, GPU thread death on large mip chains, stream-loader hang, all fixed.
- Pause menu with its live background (GS → EE readback).
- Persistent saves (`%APPDATA%\Gladiator\saves`, backup copy, atomic writes).
- Keyboard and mouse, mouse released in menus, DPI-aware borderless window, monitor choice, Alt+F4.
- Deterministic input recording and headless replay (`dl-shot`), GPU-vs-software checks, built-in profiler.
- Russian translation as a sixth language, with a no-Python patcher.

## Done (December 2026)

- Sound: the game's own 989snd driver and astrm streams in a thread of their own; audio output with a ~67 ms reserve and ±0.5 % speed control.
- FMV movies on; movies no longer start black with GPU preparation on.
- Gamepad for player one (SDL2, tested with a DualShock 4).
- Co-op on a split screen and local multiplayer tested in the port.
- Correct shadows on every level (VU DIV/SQRT/RSQRT status flags), per-sample ROV shadows, MSAA up to 16×, a soft shadows mode.
- Any level's code can be compiled from the disc's level program (`port/tools/level_aot_prep.py`); Sarathos is compiled.
- VU1 packet path without extra copies: DreadZone Station from 81 to ~91–98 FPS in the recorded-play benchmark.

## Current preview

- The Windows EXE installer creates a desktop shortcut, verifies the PAL ISO and keeps the installed copy. The shortcut launches the game with a splash logo and without a console.
- Widescreen HUD placement and on-screen FPS and game-speed counters are available. F10 toggles the counters.
- Station co-op has independent inputs and two full-width views. Automatic controller selection is enabled on Station.

## Next

1. Reproduce colored cutscene artifacts, transparent surfaces disappearing, and edge-of-view culling.
2. Isolate lower-view draw loss and missing P2 vendor prompt text. Validate two physical controllers and extend coverage beyond Station.
3. Stabilize frame pacing and audio under real play, with a matching recorded input for comparisons.
4. Verify shop layouts and fix the remaining overlay clipping and subtitle timing.
5. Add an in-game graphics settings page and controller remapping.
6. Extend disc support using verified region-specific address maps.

## Enhancements

- **Modern lighting**: a switchable look with reflections, local lights and light scattering, drawn from the game's scene data (the high-level renderer path: mobies, ties, terrain, sky and particles from game memory).
- **Skins**: the game's multiplayer skins in the story, models from the other Ratchet & Clank games, a skin menu. A replacement-model pass that draws any rigged model on Ratchet's own bones is in development.
- **Subtitles where the game has none**: arena hosts, Clank's hints, side stories; transcribed, proofread and translated.
- **Over-the-shoulder aiming** as an option.
- **HD texture packs**: PCSX2-format packs load in game (`replacements` folder / `DL_PCSX2_HD_DIR`); more coverage is being added.
- **Water and lava** materials, sharper fonts, high refresh rates.

## Other platforms

- **PS Vita**: a separate port on the same recompiled code is in development; the first level already opens.
- **Android**: planned after the PC version. The recompiled game is plain Rust and the renderer is wgpu (Vulkan), both run on Android/ARM, and the Vita port already runs the same game code on ARM.
