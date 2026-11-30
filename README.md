# Ratchet: Gladiator — native PC port

**Ratchet: Gladiator** (PAL, SCES-53285; *Ratchet: Deadlocked* in North America) running natively on Windows: the game's own code recompiled ahead of time to native code, drawn by our own GPU renderer. Bring your disc image, run `Setup.bat`, play.

[Русская версия](README.ru.md) · [Build from source](docs/BUILD.md) · [Roadmap](docs/ROADMAP.md) · [Russian translation](docs/RUSSIAN.md)

![In-game combat, drawn by the port's GPU renderer](docs/img/combat_arena.png)

## Where we are after one month

| | |
|---|---|
| **Boots from your disc** | Logos, main menu, new game, difficulty, levels. No BIOS, no savestates, no emulator. |
| **The whole single-player game is playable** | Story levels, arena challenges, vendor, in-engine cutscenes, pause menu. |
| **60 FPS** | The game's own 60 Hz mode from boot, 16:9 widescreen, keyboard and mouse. Heavy arena scenes went from 20 to 60 FPS. |
| **Correct textures** | Floors, palettes (PSMT8H/CLUT), render-target effects, Ratchet's face, glow at native scale, shadows. |
| **Clean picture** | 2–3× internal resolution, MSAA, anisotropic filtering, no jaggies. |
| **Animation** | Ratchet's skeleton was fixed after weeks of tracing VU0/VU1 maths. |
| **Saves** | The memory card is a file in `%APPDATA%\Gladiator\saves`, with a backup copy. Save, quit, come back. |
| **Stable** | No crashes in long sessions: host stack leak, GPU thread death and the stream-loader hang were fixed. |
| **Russian** | A sixth in-game language: a literary Russian translation with new fonts (details below). |

### How it is built — and how it differs from OpenRAC

[OpenRAC](https://github.com/OpenRAC/rac4-decomp) decompiles the whole game back to C, function by function. That is the long road to a clean source tree, and their function list helped us a lot. We took a different one, on purpose:

- **The game code is recompiled, not rewritten.** About 17 000 functions of the Emotion Engine code are translated to Rust by a static recompiler (generator: `port/recgen_gl.py`, output: `port/gen_gl`). The game runs as the developers shipped it, from the first day.
- **We rewrite only the parts that matter.** The PS2 hardware around the code gets native replacements one by one: the GPU renderer instead of the Graphics Synthesizer, ahead-of-time compiled VU0/VU1 microprograms, native memory card, disc reading straight from the ISO, frame pacing, input. Each one makes the port faster or better looking, while the game stays complete and playable.
- **Every change is checked on recorded play.** All input is recorded; a headless runner (`dl-shot`) replays a session field by field, bit-identically, and renders any moment on the GPU. A bug seen once by a player can be reproduced and fixed without them.

This is a separate project with its own code and its own direction. The runtime started from [rac-rs](https://github.com/AsobiCodes/rac-rs) (Ratchet & Clank 1, GPL-3.0) and was adapted to Gladiator's PAL build.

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

## Not done yet

- **Music and sound.** The game's sound driver (989snd) is being brought up natively; the game is silent for now.
- **FMV movies** are skipped.
- **Rare skeleton twitches**: once in a while Ratchet's pose breaks for a single frame on a sharp camera turn.
- **Gamepads**: keyboard and mouse only for now.
- **Multiplayer, co-op and split-screen** have not been tested.
- Only the EU disc (SCES-53285) is supported; USA and Japan later.
- Short frame-time spikes in the heaviest scenes.

## Plans

- **Sound and music**, then FMV movies.
- **Modern lighting**: a switchable, more realistic look with soft shadows, reflections and local lights, drawn from the game's own scene data.
- **Many more skins**: the game's multiplayer skins in the story, models from other Ratchet & Clank games, a skin menu.
- **Subtitles where the game has none**: arena hosts, Clank's hints, the side stories.
- **Over-the-shoulder aiming** as an option.
- **HD texture packs** (the loader is in, packs to come), graphics settings inside the game's own menu, high refresh rates.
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
| `port/iop989` | test bench running the game's own 989snd sound driver natively (sound work in progress) |
| `port/tools` | function mapping, address tables, HD texture pack tool |
| `launcher` | `Setup.bat`, `Play.bat`, the Russian patcher (no Python needed) |

## Credits

- **[rac-rs](https://github.com/AsobiCodes/rac-rs)** (AsobiCodes, GPL-3.0): the runtime and recompiler this port grew from.
- **[OpenRAC](https://github.com/OpenRAC/rac4-decomp)**: their Deadlocked decompilation gave us the function list we mapped to PAL.
- **PCSX2**: the reference for PS2 behaviour.
- Related: [Project Solana](https://github.com/vetusmagnus/project-solana) (R&C1 static recompilation), [Wrench](https://github.com/chaoticgd/wrench) (asset tools).
- PS4 track of this project: [ratchet-deadlocked-gladiator-ps4](https://github.com/NickPlexus/ratchet-deadlocked-gladiator-ps4).

*Ratchet & Clank* and *Ratchet: Gladiator* are trademarks of Sony Interactive Entertainment and Insomniac Games. Unofficial fan project. License: GPL-3.0 (see `LICENSE`).
