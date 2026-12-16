# Ratchet: Gladiator — native PC port

## Install on Windows

1. Download [GladiatorPC-Setup-2026.12.16.exe](../../releases/download/v2026.12.16/GladiatorPC-Setup-2026.12.16.exe) from the [2026.12.16 test release](../../releases/tag/v2026.12.16).
2. Run the EXE and select your original PAL ISO of **Ratchet: Gladiator (Europe, Australia) (En,Fr,De,Es,It)**, disc ID **SCES-53285**. The download contains the port and installer. You supply the disc image.
3. Choose an installation folder. The default is **Program Files** and may prompt for Windows administrator approval. Optionally select the Russian translation.
4. Click **Install** and wait for the installer to verify and copy the disc image. It creates a **Ratchet꞉ Gladiator** desktop shortcut. Launch the game with that shortcut. It uses the ISO copy in the installation folder.

Windows 10/11 x64 and a Direct3D 12 or Vulkan GPU are required. Keep about 6 GB free for installation, or 11 GB with the Russian translation, plus space for the download.

**Ratchet: Gladiator** (PAL, SCES-53285; *Ratchet: Deadlocked* in North America) running natively on Windows. The game's own code is recompiled ahead of time into native code, and our own GPU renderer draws the picture.

[Русская версия](README.ru.md) · [Build from source](docs/BUILD.md) · [Roadmap](docs/ROADMAP.md) · [Russian translation](docs/RUSSIAN.md)

Contributor notes: [Controller routing](docs/preview-2026.12.16/CONTROLLERS.md) · [Rendering and performance](docs/preview-2026.12.16/RENDERING.md) · [Build and packaging](docs/preview-2026.12.16/PACKAGING.md)

![Sarathos in the port, 1080p](docs/img/sarathos_combat.webp)

## What changed in 2026.12.16

The test release adds the EXE installer, automatic controller routing and full-width views in Station co-op, and a stabilization change for shop menus. See the [release notes](../../releases/tag/v2026.12.16) for limitations.

## What works

### The game
- **Boots straight from your disc image**: logos, main menu, new game, difficulty, levels. No BIOS, no savestates, no emulator.
- **The whole single-player campaign is playable**: story levels, arena challenges, vendor, in-engine cutscenes, FMV movies, pause menu.
- **Co-op and multiplayer work**: split-screen co-op and local multiplayer matches have been played through in the port.
- **Sound**: the game's own 989snd driver and astrm streams, loaded from the disc and run in a thread of their own. The audio output keeps a ~67 ms reserve and adjusts its speed by up to ±0.5 %, so a single slow frame no longer cracks.
- **Native 60 Hz mode** enabled at boot on the PAL disc, **native 16:9** (the game's own widescreen mode).
- **Persistent saves**: the memory card is a file in `%APPDATA%\Gladiator\saves`, written atomically with a backup copy.
- **Keyboard and mouse**: mouse camera, mouse released in menus, borderless full screen on the monitor of your choice, sharp on high-DPI screens, Alt+F4.
- **Gamepad for player one** through SDL2: both sticks, buttons and triggers. Tested with a DualShock 4.
- **Russian as a sixth language** (see below).

### The picture
- **Own GPU renderer** (wgpu, Direct3D 12 / Vulkan) that runs the PS2 Graphics Synthesizer stream on the GPU with the GS's own blending, LOD, texture-function and palette maths. Render targets stay on the GPU; effects read textures from targets; destination alpha goes through the stencil.
- **Correct shadows on every level.** Shadows are drawn with rasterizer-ordered views on Direct3D 12 in the same order as on the console, per MSAA sample. The capsule shadows that used to break came from a VU maths bug: the VU DIV, SQRT and RSQRT instructions now set the divide and invalid flags exactly like the hardware.
- **Soft shadows mode** (`Play Soft Shadows.bat` or `DL_SOFT_SHADOWS=1`): shadow edges are blurred into a penumbra instead of the console's hard edges. `DL_SOFT_SHADOW_RADIUS=1..8` sets the softness.
- **Clean image**: 2–3× internal resolution, MSAA up to 16× (as far as the GPU allows; the RX 5700 XT stops at 8×), anisotropic filtering up to 16×, glow drawn at native scale so lamps keep their look when upscaled, brightness option.
- **Textures right**: floors (PSMT8H/CLUT palettes, target widths), texture switching after VRAM writes, 24-bit uploads, Ratchet's face (XGKICK chains), arena screens, the pause menu's live background (GS → EE readback).
- **HD textures**: the game loads PCSX2-format texture replacement packs (a `replacements` folder next to the game, or `DL_PCSX2_HD_DIR`). Matching is exact (TEX0 and palette), mipmaps are generated on load, alpha is kept from the original. The [optional HD pack](https://github.com/NickPlexus/ratchet-gladiator-native/releases/download/v2026.11.30.1/replacements-hd-pack.zip) contains 415 PNG textures. **The textures are not ours:** it is a community texture pack made for PCSX2 and shared publicly; we will credit the author as soon as they are known.

### Speed
- **Every level can now be compiled, not only the ones we profiled.** Before, only DreadZone Station and part of Catacrom ran as native code, and later levels ran in the interpreter: that is why Sarathos was slow. A new pipeline (`port/tools/level_aot_prep.py`) takes a level's program straight from the disc (via OpenRAC's `levels.py`) and compiles all its functions, no play session or RAM dump needed. Sarathos is compiled now: on real Sarathos memory 160 of its 168 code groups match and run natively. Every group checks the hash of the code it was made from, so a wrong guess costs speed, never correctness. `DL_AOT_OFF=4` switches the compiled level code off for A/B checks.
- **VU1 thread**: the packet path no longer copies every buffer and reuses its memory: VU1 time on DreadZone Station fell from 10.3 to 6.4 ms per field, and the station went from 81 to about 91–98 FPS in our recorded-play benchmark (RX 5700 XT, 144 Hz, MSAA 8×), with the same frame and the same 5 601 million game instructions.
- **VU1 and VU0 microprograms compiled ahead of time**, including the EFU unit and computed jump tables; native code is checked against the interpreter run by run (`VU1AOT=diff`).
- Automatic quality: integrated graphics start with lighter settings; explicit `DL_*` settings always win.

### Stability and tools
- **No crashes in long sessions**: host stack leak, GPU thread death on large mip chains, stream-loader hang, VU1 endless loops, all fixed.
- **Movies no longer start black**: with GPU preparation on, movie frames used to wait behind game frames and never reached the screen.
- **Every session records its input**; `dl-shot` and `dl-play` replay it field by field, render any moment on the GPU, compare it with a software GS, dump RAM and GS primitives, profile any field.
- **Sound test bench** (`port/iop989`): the game's own 989snd driver running natively on our IOP interpreter.

## How it is built, and how it differs from OpenRAC

[OpenRAC](https://github.com/OpenRAC/rac4-decomp) decompiles the whole game back to C, function by function. That is the long road to a clean source tree, and their function list and level tools helped us a lot. We took a different road on purpose:

- **The game code is recompiled, not rewritten.** The game runs as the developers shipped it, from day one.
- **We rewrite natively only the parts that matter**, one at a time: the renderer, VU programs, memory card, disc, frame pacing, input. Each one makes the port faster or better looking while the game stays complete and playable.
- **Every change is checked on recorded play.**

This is a separate project with its own code and its own direction. The runtime started from [rac-rs](https://github.com/AsobiCodes/rac-rs) (Ratchet & Clank 1, GPL-3.0) and was adapted to Gladiator's PAL build.

| | |
|---|---|
| ![Arena training](docs/img/arena_training.webp) | ![Magma Cannon in the arena](docs/img/arena_magma_cannon.webp) |
| ![In-engine cutscene](docs/img/cutscene_ratchet_clank.webp) | ![Sarathos, jetpack troopers](docs/img/sarathos_jetpacks.webp) |
| ![Sarathos boss](docs/img/sarathos_boss.webp) | ![Split-screen co-op](docs/img/coop_splitscreen.webp) |
| ![Multiplayer match](docs/img/multiplayer.webp) | |

## Play

| Action | Keys |
|---|---|
| Move / camera | WASD / mouse |
| Jump / fire | Space / left mouse |
| Square, Circle | E, C |
| Triangle (weapon select) | right mouse or Q |
| L1, L2, R2, L3, R3 | Shift, Ctrl, F, R, mouse wheel |
| D-pad, Start, Select | arrows, Enter or Esc, Tab |
| Mouse capture on/off, quit | F11, Alt+F4 |
| FPS and game-speed counter on/off | F10 |

Requirements: Windows 10/11 x64, a Direct3D 12 or Vulkan GPU (tested on an RX 5700 XT), 8 GB RAM.

## Known issues

[Previous test build v2026.12.13.1](../../releases/tag/v2026.12.13.1) adds AOT for Shaar and Orxon and requires a fresh press to skip prerecorded movies.

[v2026.12.13](https://github.com/NickPlexus/ratchet-gladiator-native/releases/tag/v2026.12.13) — Experimental PAL build: validates the dimensions of the scene grid in 12 campaign overlays before filling the buffer. Tested offline on Kronos with the interpreter, AOT and interrupt dispatch. The ship reached Shaar in a local playtest. Blue full-screen flashes still recur during its opening scene. Full playback of the Kronos arrival and Shellshock introduction remains unverified.

We are actively working on these.

- **Grey artifacts in in-engine cutscenes** (for example Ratchet and Clank on the station, the Gleeman Vox video and the scenes after it). They are not caused by shadows; the cause is under investigation.
- **A white square** can appear for a moment when the Magma Cannon fires, at random, on DreadZone Station and on Catacrom.
- Subtitles are out of sync with dialogue in some cutscenes.
- Not every level reaches 100 FPS yet; Sarathos and the busiest arena fights are the heaviest. Levels after Sarathos are not compiled yet and run partly in the interpreter.
- The ship's engine effects at DreadZone Station look wrong; some textures flicker.
- The DreadZone Station floor sometimes shows Ratchet's wrench texture when the camera angle changes.
- **Rare skeleton twitches**: once in a while Ratchet's pose breaks for a single frame on a sharp camera turn.
- **USA and Japan discs**: only the EU disc (SCES-53285) for now.

## Plans

- **On-screen performance counters**: current and average FPS and game speed in the corner of the screen.
- **More speed**: compile the remaining levels with the new pipeline, the last VU1 jump tables, the EE interpreter.
- **Start screen, HUD in true 16:9, an in-game settings menu** (frame limit, anisotropy, MSAA, draw distance).
- **Modern lighting**: a switchable, more realistic look with reflections and local lights, drawn from the game's own scene data.
- **Many more skins**: the game's multiplayer skins in the story, models from other Ratchet & Clank games, a skin menu.
- **Subtitles where the game has none**: arena hosts, Clank's hints, the side stories.
- **Over-the-shoulder aiming** as an option.
- **PS Vita**: a separate port on the same recompiled code is in development; the first level opens.
- **Android**: the recompiled game is plain Rust and the renderer is wgpu (Vulkan); an APK is planned after the PC version.

Full list: [docs/ROADMAP.md](docs/ROADMAP.md).

## Russian translation

A complete Russian translation added as a sixth language: menus, HUD, subtitles, cutscenes, credits, new Cyrillic fonts in the game's own format. It is literary, not machine: context, jokes, puns and Insomniac's double meanings are carried over; names and terms follow the official Russian localisations from *All 4 One* to *Rift Apart*. More in [docs/RUSSIAN.md](docs/RUSSIAN.md).

## Repository

| Path | What |
|---|---|
| `port/oracle_gl` | runtime: EE CPU, HLE kernel and IOP services, memory card, disc, VU0 (AOT + interpreter), sound driver work |
| `port/dlshot` | `dl-play` (the game window) and `dl-shot` (headless replay and tests); `src/gsfull` VIF/VU1/GS, `src/hw.rs` + `hw.wgsl` GPU renderer, `shadow_rov.*` and `shadow_soft.wgsl` shadows |
| `port/gen_gl` | the recompiled game code (generated by `port/recgen_gl.py`; boot code, DreadZone Station, Catacrom, Sarathos) |
| `port/iop989` | test bench running the game's own 989snd sound driver natively |
| `port/tools` | function mapping, level compilation prep (`level_aot_prep.py`), address tables, HD texture pack tool |
| `launcher` | `Setup.bat`, `Play.bat`, `Play Soft Shadows.bat`, the Russian patcher (no Python needed) |

## Credits

- **[Codex](https://github.com/codex)** (OpenAI coding agent) helped with HD texture replacement, player-one gamepad support, audio and cutscene fixes, campaign testing, and the Windows release.
- **[rac-rs](https://github.com/AsobiCodes/rac-rs)** (AsobiCodes, GPL-3.0): the runtime and recompiler this port grew from.
- **[OpenRAC](https://github.com/OpenRAC/rac4-decomp)**: their Deadlocked decompilation gave us the function list we mapped to PAL, and their level tools give us every level's program.
- **PCSX2**: the reference for PS2 behaviour.
- **The HD texture pack** (`replacements-hd-pack.zip`): made by the PCSX2 community, author unknown so far. Not our work.
- Related: [Project Solana](https://github.com/vetusmagnus/project-solana) (R&C1 static recompilation), [Wrench](https://github.com/chaoticgd/wrench) (asset tools).
- PS4 track of this project: [ratchet-deadlocked-gladiator-ps4](https://github.com/NickPlexus/ratchet-deadlocked-gladiator-ps4).

*Ratchet & Clank* and *Ratchet: Gladiator* are trademarks of Sony Interactive Entertainment and Insomniac Games. Unofficial fan project. License: GPL-3.0 (see `LICENSE`).
