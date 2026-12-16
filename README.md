# Ratchet: Gladiator for Windows

An unofficial native PC port of the European PS2 release of *Ratchet: Gladiator*, known as *Ratchet: Deadlocked* in North America. Play through the campaign from your original disc image with mouse and keyboard or a gamepad, widescreen HUD placement, and persistent saves.

## Install and play

1. Download [GladiatorPC-Setup-2026.12.16.3.exe](../../releases/download/v2026.12.16.3/GladiatorPC-Setup-2026.12.16.3.exe) and run it.
2. Select your original PAL ISO of **Ratchet: Gladiator (Europe, Australia) (En,Fr,De,Es,It)**, disc ID **SCES-53285**.
3. Pick a new installation folder and click **Install**. Windows may ask for administrator approval if you use Program Files. Wait for verification and copying to finish.
4. Choose **Close and Play** when setup finishes, or open **Ratchet꞉ Gladiator** from the desktop shortcut. The game uses the verified ISO copy in the installation folder.

You need Windows 10/11 x64 and a Direct3D 12 or Vulkan GPU. Allow at least 6 GB on the destination drive plus temporary space for setup and the download. Supply your own disc image and keep a backup if you plan to use it outside the port.

[Current release and checksums](https://github.com/NickPlexus/ratchet-gladiator-native/releases/latest) · [Gameplay screenshots](#screenshots) · [Инструкция на русском](README.ru.md)

![Ratchet: Gladiator Windows installer with ISO and installation folder selection](docs/img/windows-installer.png)

## What changed in December

The current release brings the PAL build together in a single Windows installer. It supports six installer languages, adds **Close and Play** at the end of setup, and opens a centered logo while the game starts from its desktop shortcut. The December game build widens both Station co-op views, separates player input, and keeps armory and robot-shop layouts steadier during short gaps in frame detection.

The PAL recompiler gained coverage across several later campaign levels, including Orxon, Torval, Stygia and Ghost Station. In a matched Orxon development replay, median guest speed rose from **23.7 to 51.7 fields per second**. Captures, test conditions and remaining rendering issues are documented in the [December 12–17 development notes](docs/CHANGELOG-2026.12.16.md).

## Playable features

| Area | What the preview provides |
| --- | --- |
| Campaign | Cold boot from the PAL disc, story levels, arena challenges, shops, in-engine scenes and prerecorded movies. The campaign has been completed in development builds. |
| Local co-op | DreadZone Station has two full-width views. With one controller, P1 uses keyboard and mouse and P2 uses the controller. With two connected controllers, both are assigned automatically on Station. One wired DualShock 4 was used in development testing. Two physical controllers still need a pass on the packaged preview. |
| Local multiplayer | Development playtests have covered local maps and matches. The packaged build has limited multiplayer test coverage. |
| Display | PAL 60 Hz mode and a 16:9 presentation with widescreen HUD placement. Borderless mode and per-monitor selection are available. |
| Input | Keyboard and mouse, SDL2 controllers, mouse release and recapture, and support for analog sticks and triggers. |
| Saves | The virtual memory card and its backup are under `%APPDATA%\Gladiator\saves`. This folder is separate from the install directory. |
| Diagnostics | `F10` toggles current and average output FPS and game speed. Logs and field-by-field P1 input recordings support comparisons between builds. |

For routine play, the desktop shortcut opens the game with the installed ISO and the game icon. When trying another build, use a fresh install folder and keep the save folder listed above. A full opening, scrolling and closing pass through both shops is still pending on the packaged build.

## Screenshots

Screenshots from Windows development builds cover arena training, the campaign, local co-op and multiplayer.

| | |
| --- | --- |
| ![Arena training](docs/img/arena_training.webp) | ![Magma Cannon in the arena](docs/img/arena_magma_cannon.webp) |
| ![Ratchet and Clank in an in-engine cutscene](docs/img/cutscene_ratchet_clank.webp) | ![Sarathos jetpack troopers](docs/img/sarathos_jetpacks.webp) |
| ![Boss fight on Sarathos](docs/img/sarathos_boss.webp) | ![Local split-screen co-op](docs/img/coop_splitscreen.webp) |
| ![Local multiplayer match](docs/img/multiplayer.webp) | ![B6-Obliterator combat on Sarathos](docs/img/sarathos_combat.webp) |

## How the port works

The runtime grew from [rac-rs](https://github.com/AsobiCodes/rac-rs) and runs the PAL game program using static recompilation with interpreter fallback. It boots from the disc image and implements the disc, virtual memory card, input and sound services needed by the game. Ahead-of-time compiled blocks are checked against the loaded overlay before use. VU programs, GS packets, and frame timing have separate profiling paths, so output FPS and simulation speed can be measured independently.

The GPU renderer uses wgpu with Direct3D 12 or Vulkan. It implements GS blending, palette and texture sampling, render-target reads, depth and destination-alpha tests. The Direct3D 12 shadow path uses rasterizer-ordered views to preserve draw order. The [graphics configuration reference](docs/BUILD.md#3-run) covers internal resolution, MSAA, anisotropic filtering, borderless mode and monitor selection.

The port loads PCSX2-format texture replacements from a `replacements` folder next to the game or from `DL_PCSX2_HD_DIR`. A separate [community texture pack archive](https://github.com/NickPlexus/ratchet-gladiator-native/releases/download/v2026.11.30.1/replacements-hd-pack.zip) is available. The [December 14 mipmap experiment](https://github.com/NickPlexus/ratchet-gladiator-native/releases/tag/v2026.12.14-hd2) is an archived executable for the December 13.1 build.

The original 989snd and astrm components handle sound. Sustained slow fields can still starve the audio queue. The FPS and game-speed counters help distinguish a renderer that delivers fewer frames from a simulation that is running below full speed.

## Related projects

| Project | Focus |
| --- | --- |
| This port | Windows build for the PAL Gladiator disc, Rust runtime, wgpu, and a ready-to-run installer. |
| [OpenRAC](https://github.com/OpenRAC/OpenRAC) and [rac4-decomp](https://github.com/OpenRAC/rac4-decomp) | The upstream tooling and matching decompilation project. We use its function and overlay research to identify PAL code. |
| [Zach's Deadlocked playtest](https://github.com/hdglifezach/openrac-deadlocked) | The NTSC-U playtest hub. Its instructions build locally from the North American disc. The [runtime branch](https://github.com/hdglifezach/OpenRAC/tree/rac4-bootcamp-wip) contains the code changes. |

These are separate projects. Each has its own supported disc, build workflow and issue tracker. For our side-by-side technical review see [External renderer and playtest research](docs/OPENRAC-REVIEW.md).

## Controls

| Action | Key or device |
| --- | --- |
| Move / camera | WASD / mouse |
| Jump / fire | Space / left mouse |
| Square / Circle | E / C |
| Triangle | Q or right mouse |
| L1 / L2 / R2 / L3 / R3 | Shift / Ctrl / F / R / mouse wheel |
| D-pad / Start / Select | Arrow keys / Enter or Esc / Tab |
| Toggle mouse capture / quit | F11 / Alt+F4 |
| Toggle FPS and speed | F10 |

## Known issues and priorities

- **Rendering.** Some in-engine scenes still show colored or grey artifacts, including the arrival on Shaar. Transparent surfaces on Station can disappear with camera angle. Some world objects disappear at the edges of widescreen views.
- **Split-screen.** The lower Station view can lose geometry or HUD between adjacent frames. The vendor prompt may show its frame without text for P2. Co-op layout and automatic routing need validation beyond Station.
- **Performance and audio.** Busy scenes and some quiet camera angles can produce long output gaps and audio dropouts. The current preview does not guarantee steady 60 FPS. Background HD loading and frame reprojection remain experimental.
- **Menus and subtitles.** Shop-layout stabilization still needs verification. Some overlay clipping and subtitle timing issues remain.

Next up are split-screen draw ordering, smoother frame pacing, cutscene and transparency fixes, and more detailed Windows graphics settings. [Roadmap](docs/ROADMAP.md)

## Contribute or report a bug

Include the release, GPU and renderer, level or challenge, and the last action before the issue. For stutters, include the FPS and speed counters or a short recording. For controller issues, include how each pad was connected, player number, and whether reconnecting changed anything. The installed launcher saves `dl-play.log` and `dl-play.err` in `%APPDATA%\Gladiator`. Copy the logs before reopening the game so they capture the affected run.

- [Controller routing and guest pad reports](docs/preview-2026.12.16/CONTROLLERS.md)
- [Rendering issues and reproducible captures](docs/preview-2026.12.16/RENDERING.md)
- [Packaging and verification](docs/preview-2026.12.16/PACKAGING.md)
- [Build from source](docs/BUILD.md) · [Localization notes](docs/RUSSIAN.md)
- [Issue tracker](../../issues)

## Source map and credits

| Path | Role |
| --- | --- |
| `port/oracle_gl` | EE and IOP runtime, guest hooks, disc and memory card services |
| `port/dlshot` | Windows player, input, software and GPU renderers, replay and capture |
| `port/gen_gl` | Generated PAL recompilation code |
| `port/iop989` | Sound driver test bench |
| `port/tools` | Level compilation, mapping and analysis helpers |

Thanks to rac-rs for the runtime foundation, OpenRAC and rac4-decomp for tooling and matching work, PCSX2 for reference behavior, and the community HD texture pack contributors. The [PS4 work](https://github.com/NickPlexus/ratchet-deadlocked-gladiator-ps4) is tracked separately.

Unofficial fan project. Ratchet & Clank and Ratchet: Gladiator belong to their respective rights holders. [GPL-3.0](LICENSE).
