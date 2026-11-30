# Roadmap

## Done (November 2026)

- Static recompilation of the game's EE code: ~17 000 functions, PAL function table mapped and split to a fixpoint, code-hash guards for level overlays.
- Cold boot straight from the disc image: no BIOS, no savestates; disc streaming, level loading, 989snd and memory-card RPC answered natively.
- The game's own 60 Hz mode from boot, 16:9 locked on, frame pacing at 59.94 Hz.
- GPU renderer (wgpu, Direct3D 12 / Vulkan): the GS stream on the GPU with the GS's own blend, LOD, texture-function and palette maths; render targets and texture-from-target effects on the GPU; destination alpha through the stencil; shadows with rasterizer-ordered views; glow chain at native scale; 2–3× internal resolution, MSAA, anisotropic filtering, brightness option.
- Correct textures: floor garbage (PSMT8H/CLUT), texture change after VRAM writes, Ratchet's face (XGKICK chains), black arena screens, ripples between lamps.
- Speed: AOT-compiled VU1 and VU0 programs, inline GS queue, split recompiled groups, fast ISO reads; heavy scenes from 20 to 60 FPS.
- Ratchet's skeleton fixed (VU0/VU1 maths).
- Stability: host stack leak, GPU thread death on large mip chains, stream-loader hang, all fixed.
- Pause menu with its live background (GS → EE readback).
- Persistent saves (`%APPDATA%\Gladiator\saves`, backup copy, atomic writes).
- Keyboard and mouse, mouse released in menus, DPI-aware borderless window, monitor choice, Alt+F4.
- Deterministic input recording and headless replay (`dl-shot`), GPU-vs-software checks, built-in profiler.
- Russian translation as a sixth language, with a no-Python patcher.

## Next

1. **Sound and music.** The game's own 989snd driver running natively (test bench `port/iop989`: kernel, SIF, SPU2 voices, libsd, reverb presets), then output through the system audio.
2. **FMV movies back on**: they work and are switched off for now to keep testing simple.
3. **Rare one-frame skeleton twitches** on sharp camera turns: trace the joint matrices on a recorded session.
4. **Gamepads** (XInput / DualShock / DualSense) and key remapping.
5. **Multiplayer, co-op and split-screen**: test, emulate a second controller.
6. **Frame-time spikes** in the heaviest scenes.
7. **Graphics menu** inside the game: resolution, window mode, render scale, brightness, MSAA, anisotropy.
8. **USA and Japan discs**: address maps from the PAL build.

## Enhancements

- **Modern lighting**: a switchable look with soft shadows, reflections, local lights and light scattering, drawn from the game's scene data (the high-level renderer path: mobies, ties, terrain, sky and particles from game memory).
- **Skins**: the game's multiplayer skins in the story, models from the other Ratchet & Clank games, a skin menu. A replacement-model pass that draws any rigged model on Ratchet's own bones is in development.
- **Subtitles where the game has none**: arena hosts, Clank's hints, side stories; transcribed, proofread and translated.
- **Over-the-shoulder aiming** as an option.
- **HD texture packs**: PCSX2-format packs load in game (`replacements` folder / `DL_PCSX2_HD_DIR`); more coverage is being added.
- **Water and lava** materials, sharper fonts, high refresh rates.

## Other platforms

- **PS Vita**: a separate port on the same recompiled code is in development; the first level already opens.
- **Android**: planned after the PC version. The recompiled game is plain Rust and the renderer is wgpu (Vulkan), both run on Android/ARM, and the Vita port already runs the same game code on ARM.
