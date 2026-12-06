# Ratchet: Gladiator — native PC port

**Ratchet: Gladiator** (PAL, SCES-53285; *Ratchet: Deadlocked* in North America) running natively on Windows: the game's own code recompiled ahead of time to native code, drawn by our own GPU renderer. Bring your disc image, run `Setup.bat`, play.

[Русская версия](README.ru.md) · [Build from source](docs/BUILD.md) · [Roadmap](docs/ROADMAP.md) · [Russian translation](docs/RUSSIAN.md)

![Arena combat in the port, 1080p, MSAA x4](docs/img/arena_combat.png)

## What one month of work gave

### The game
- **Boots straight from your disc image**: logos, main menu, new game, difficulty, levels. No BIOS, no savestates, no emulator.
- **The whole single-player game is playable**: story levels, arena challenges, vendor, in-engine cutscenes, pause menu.
- **Sound and cutscenes in the Windows release.** The original PAL 989snd and astrm modules are loaded from the disc image. Audio was tested in the menu, during the ship sequence and in the first arena. PAL cutscenes play through the host's MPEG-2 player.
- **Native 60 Hz mode** enabled at boot on the PAL disc. In our recorded-play tests (RX 5700 XT, 2× resolution, MSAA ×4, HD textures) DreadZone Station runs at 87–99 FPS and the heaviest scene we have, Catacrom by the water, at 51–64 FPS (it was 23–30 before the latest VU1 work).
- **Sound works**: the game's own 989snd driver runs in a thread of its own, so it no longer steals time from the game.
- **Native 16:9** (the game's own widescreen mode).
- **Persistent saves**: the memory card is a file in `%APPDATA%\Gladiator\saves`, written atomically with a backup copy.
- **Keyboard and mouse**: mouse camera, mouse released in menus, borderless full screen on the monitor of your choice, sharp on high-DPI screens, Alt+F4.
- **Gamepad input for player one** through SDL2, with both sticks, buttons and triggers. Tested with a DualShock 4.
- **Russian as a sixth language** (see below).

### The code
- **Static recompilation** of the Emotion Engine code: about 17 000 functions in 75 crates. The PAL function table was mapped from the North-American decompilation by masked code signatures and split to a fixpoint; every group checks the hash of the code it was made from.
- **Recompiled groups split** where one mismatching function disabled a whole group: interpreter work on the heaviest field fell from 236 to 46 million steps.
- **Cold-boot rules built into the runtime**: disc streaming, the stream loader, memory card (native libmc), 989snd and pad RPC answered natively.
- **VU1 and VU0 microprograms compiled ahead of time**; a VU1 accumulator bug that sent programs into endless loops was found and fixed.

### The picture
- **Own GPU renderer** (wgpu, Direct3D 12 / Vulkan) that runs the PS2 Graphics Synthesizer stream on the GPU with the GS's own blending, LOD, texture-function and palette maths. Render targets stay on the GPU, effects read textures from targets, destination alpha goes through the stencil.
- **Exact shadows** with rasterizer-ordered views on Direct3D 12: overlapping shadow passes are blended in the same order as on the console.
- **Clean image**: 2–3× internal resolution, MSAA, anisotropic filtering, glow drawn at native scale so lamps keep their look when upscaled, brightness option.
- **Textures right**: floors (PSMT8H/CLUT palettes, target widths), texture switching after VRAM writes, 24-bit uploads, Ratchet's face (XGKICK chains), black arena screens, ripples between lamps, the pause menu's live background (GS → EE readback).
- **HD textures**: the game loads PCSX2-format texture replacement packs (a `replacements` folder next to the game, or `DL_PCSX2_HD_DIR`). Matching is exact (TEX0 and palette), mipmaps are generated on load, alpha is kept from the original. The [optional HD pack](https://github.com/NickPlexus/ratchet-gladiator-native/releases/download/v2026.11.30.1/replacements-hd-pack.zip) contains 415 PNG textures (arena, DreadZone Station, Ghost Station, armors, characters, menus). **The textures are not ours:** it is a community texture pack made for PCSX2, shared publicly; we have not found the author yet and will credit them as soon as they are known.

### Animation and stability
- **Ratchet's skeleton fixed** after tracing the VU0/VU1 maths.
- **No crashes in long sessions**: host stack leak, GPU thread death on large mip chains, stream-loader hang, VU1 endless loops, all fixed; a 9 840-field replay runs without a single GPU error.

### Speed
- **VU1 programs no longer fall back to the interpreter.** The generator (`port/tools/vu1aot`) now knows the EFU unit (ESUM, ESADD, ERLENG, ESQRT, the P register) and jump tables for computed jumps; one missing instruction had been costing about a third of the VU1 thread's time. The interpreter itself learned ERLENG and ESQRT, so some sparks and particles that used to go missing are drawn now. Native code is checked against the interpreter run by run (`VU1AOT=diff`).
- **Catacrom code compiled in more groups** (18 groups, 493 functions) and a barrier that applies GS→EE downloads at a fixed field removed the run-to-run differences the faster code had exposed.
- Automatic quality: integrated graphics start with lighter settings (not yet tested on one); explicit `DL_*` settings always win; anisotropy goes up to 16×.
- Heavy arena scenes brought to 60 FPS through ahead-of-time VU programs, a separate thread for GPU vertex and command preparation, packed GS readbacks, faster GIF parsing and texture decoding, a tuned Direct3D 12 present queue and a texture-cache fix that removed the stutter at arena transitions.

### Tools
- **Every session records its input**; `dl-shot` replays it field by field, bit-identically, renders any moment on the GPU, compares it with a software GS, dumps RAM and GS primitives, profiles any field. A bug a player saw once is reproduced and fixed without them.
- **Sound test bench** (`port/iop989`): the game's own 989snd driver running natively on our IOP interpreter with SPU2 voices, libsd and reverb; a recorded command trace renders to WAV.

## How it is built, and how it differs from OpenRAC

[OpenRAC](https://github.com/OpenRAC/rac4-decomp) decompiles the whole game back to C, function by function. That is the long road to a clean source tree, and their function list helped us a lot. We took a different one, on purpose:

- **The game code is recompiled, not rewritten.** The game runs as the developers shipped it, from day one.
- **We rewrite natively only the parts that matter**, one at a time: the renderer, VU programs, memory card, disc, frame pacing, input. Each one makes the port faster or better looking while the game stays complete and playable. That is why we already have full playability, correct textures, 60 FPS, MSAA and upscaling, and keep adapting.
- **Every change is checked on recorded play.**

This is a separate project with its own code and its own direction. The runtime started from [rac-rs](https://github.com/AsobiCodes/rac-rs) (Ratchet & Clank 1, GPL-3.0) and was adapted to Gladiator's PAL build.

| | |
|---|---|
| ![](docs/img/arena_tutorial.png) | ![](docs/img/host_cutscene.png) |
| ![](docs/img/skins_menu.png) | |

## Play

1. Download the latest [release](../../releases) and unpack it anywhere.
2. Run `Setup.bat`: pick your **Ratchet: Gladiator (Europe, Australia) (En,Fr,De,Es,It)** disc image. It is checked by size and SHA-1. The setup can also make the Russian edition next to the game and put a shortcut on the desktop.
3. Run `Play.bat`.

| Action | Keys |
|---|---|
| Move / camera | WASD / mouse |
| Jump / fire | Space / left mouse |
| Square, Circle | E, C |
| Triangle (weapon select) | right mouse or Q |
| L1, L2, R2, L3, R3 | Shift, Ctrl, F, R, mouse wheel |
| D-pad, Start, Select | arrows, Enter or Esc, Tab |
| Mouse capture on/off, quit | F11, Alt+F4 |

Requirements: Windows 10/11 x64, a Direct3D 12 or Vulkan GPU (tested on an RX 5700 XT), 8 GB RAM.

## Known issues

We’re actively working on the following issues.

- Some cutscenes play audio over a black screen. The cause is still under investigation. You can listen to them or skip them and continue playing.
- Subtitles are out of sync with dialogue in some cutscenes.
- Audio can still stutter when a frame takes longer than 16.7 ms.
- Heavy scenes (Catacrom by the water) run at 51–64 FPS on an RX 5700 XT; weaker or integrated GPUs will be slower.
- Some textures flicker, shadows can render incorrectly, and the ship’s engine effects at DreadZone Station look wrong.
- The DreadZone Station floor sometimes shows Ratchet’s wrench texture when the camera angle changes.
- **Rare skeleton twitches**: once in a while Ratchet's pose breaks for a single frame on a sharp camera turn.
- **Multiplayer, co-op and split-screen** have not been tested yet.
- **USA and Japan discs**: only the EU disc (SCES-53285) for now.

## Plans

- **Full campaign audio validation**, including later cutscenes and level transitions.
- **More speed**: the EE interpreter and the last VU1 jump tables, other levels profiled the same way.
- **Start screen, HUD in true 16:9, an in-game settings menu** (frame limit, anisotropy, MSAA, draw distance).
- **Modern lighting**: a switchable, more realistic look with soft shadows, reflections and local lights, drawn from the game's own scene data.
- **Many more skins**: the game's multiplayer skins in the story, models from other Ratchet & Clank games, a skin menu.
- **Subtitles where the game has none**: arena hosts, Clank's hints, the side stories.
- **Over-the-shoulder aiming** as an option.
- **More HD texture coverage**, graphics settings inside the game's own menu, high refresh rates.
- **PS Vita**: a separate port on the same recompiled code is already in development; the first level opens.
- **Android**: the recompiled game is plain Rust and the renderer is wgpu (Vulkan), both of which run on Android; an APK is planned after the PC version.

Full list: [docs/ROADMAP.md](docs/ROADMAP.md).

## Russian translation

A complete Russian translation added as a sixth language: menus, HUD, subtitles, cutscenes, credits, new Cyrillic fonts in the game's own format. It is literary, not machine: context, jokes, puns and Insomniac's double meanings are carried over; names and terms follow the official Russian localisations from *All 4 One* to *Rift Apart*. More in [docs/RUSSIAN.md](docs/RUSSIAN.md).

## Repository

| Path | What |
|---|---|
| `port/oracle_gl` | runtime: EE CPU, HLE kernel and IOP services, memory card, disc, VU0 (AOT + interpreter), sound driver work |
| `port/dlshot` | `dl-play` (the game window) and `dl-shot` (headless replay and tests); `src/gsfull` VIF/VU1/GS, `src/hw.rs` + `hw.wgsl` GPU renderer |
| `port/gen_gl` | the recompiled game code (generated by `port/recgen_gl.py` from the function table `port/fn_bounds_gl.tsv`) |
| `port/iop989` | test bench running the game's own 989snd sound driver natively |
| `port/tools` | function mapping, address tables, HD texture pack tool |
| `launcher` | `Setup.bat`, `Play.bat`, the Russian patcher (no Python needed) |

## Credits

- **[Codex](https://github.com/codex)** (OpenAI coding agent) helped with HD texture replacement, player-one gamepad support, audio and cutscene fixes, campaign testing, and the Windows release.
- **[rac-rs](https://github.com/AsobiCodes/rac-rs)** (AsobiCodes, GPL-3.0): the runtime and recompiler this port grew from.
- **[OpenRAC](https://github.com/OpenRAC/rac4-decomp)**: their Deadlocked decompilation gave us the function list we mapped to PAL.
- **PCSX2**: the reference for PS2 behaviour.
- **The HD texture pack** (`replacements-hd-pack.zip`): made by the PCSX2 community, author unknown so far. Not our work.
- Related: [Project Solana](https://github.com/vetusmagnus/project-solana) (R&C1 static recompilation), [Wrench](https://github.com/chaoticgd/wrench) (asset tools).
- PS4 track of this project: [ratchet-deadlocked-gladiator-ps4](https://github.com/NickPlexus/ratchet-deadlocked-gladiator-ps4).

*Ratchet & Clank* and *Ratchet: Gladiator* are trademarks of Sony Interactive Entertainment and Insomniac Games. Unofficial fan project. License: GPL-3.0 (see `LICENSE`).
