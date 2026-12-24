<p align="center">
  <img src="docs/img/banner_dreadzone.png" alt="Ratchet: Gladiator — native PC port of the PAL release" width="100%">
</p>

<p align="center">
  <b>An unofficial native Windows port of the European PS2 release of <i>Ratchet: Gladiator</i></b><br>
  (known as <i>Ratchet: Deadlocked</i> in North America). Runs from your own disc image.
</p>

<p align="center">
  <a href="../../releases/download/v2026.12.24/GladiatorPC-Setup-2026.12.24.exe"><b>⬇ Download the installer (v2026.12.24)</b></a>
  &nbsp;·&nbsp; <a href="#-system-requirements">Requirements</a>
  &nbsp;·&nbsp; <a href="#-gallery">Gallery</a>
  &nbsp;·&nbsp; <a href="#-known-issues">Known issues</a>
  &nbsp;·&nbsp; <a href="README.ru.md">Русская версия</a>
</p>

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## ⚡ Quick start

> You only need this section to play.

1. **Download** [GladiatorPC-Setup-2026.12.24.exe](../../releases/download/v2026.12.24/GladiatorPC-Setup-2026.12.24.exe) and run it.
2. **Pick your ISO**: *Ratchet: Gladiator (Europe, Australia) (En,Fr,De,Es,It)*, disc ID **SCES-53285**. Other regions are not supported yet.
3. **Pick an empty folder** and press **Install**. Setup checks the image and copies it into the game folder.
4. Press **Close and Play**, or start **Ratchet꞉ Gladiator** from the desktop shortcut later.

**New in v2026.12.24:** a GAME SETTINGS page inside the game's own options menu (window, monitor, anti-aliasing, render scale, brightness, mouse, bindings), and a fix for sound crackling when the frame rate drops.

**Earlier, in v2026.12.23:**

- **Interface fixed on wide screens:** the maps stay whole, and the vendor, equipment screens and subtitles are no longer cut off or stretched, at 16:9 and 21:9.
- **Split screen:** the same HUD for both players, a working big map in each view, and far less flicker of unfinished frames in the lower one.

The game has picked a working graphics mode by itself since v2026.12.22, which also made multiplayer and co-op faster. True widescreen, 60 Hz cutscenes and see-through glass arrived in v2026.12.21: see [docs/WIDESCREEN.md](docs/WIDESCREEN.md).

<p align="center">
  <img src="docs/img/windows-installer.png" alt="Installer: ISO and installation folder selection" width="70%">
</p>

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## 🖥 System requirements

| | **Recommended** (developer's PC, the reference for testing) | **Lowest tested** |
| --- | --- | --- |
| OS | Windows 10 / 11, 64-bit | Windows 11, 64-bit |
| CPU | Intel Core i5-10400F or AMD Ryzen 5 3600 | Intel Pentium Gold 6500Y (laptop) |
| GPU | AMD Radeon RX 5700 XT or NVIDIA GeForce RTX 2070 Super / RTX 3060, Direct3D 12 or Vulkan | Intel UHD Graphics 615 |
| RAM | 16 GB | 16 GB |
| Disk | 6 GB free on the install drive, plus room for the installer | same |
| Result | The whole campaign is playable. Busy scenes can still drop below 60 FPS (see [Known issues](#-known-issues)). | Starts and runs, but at 20–30 FPS and 35–60 % game speed, with long pauses during movies. Not playable, useful only as a floor. |

The game is a PS2 title translated to native code, so a fast CPU core matters more than a powerful GPU. Integrated graphics are fine for menus but not for gameplay.

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## 📸 Gallery

In-game screenshots, December 2026.

Ultrawide, 21:9:

![DreadZone Station hub, 21:9](docs/img/wide_station_219.webp)

![The Valix Belt, 21:9](docs/img/wide_valix_219.webp)

16:9:

| | |
| --- | --- |
| ![DreadZone Station hub, glass walkway](docs/img/station_hub_glass.webp) | ![Ratchet and Clank in a station cutscene](docs/img/station_ambulance.webp) |
| ![Combat bots on Catacrom](docs/img/catacrom_jetpacks.webp) | ![B6-Obliterator combat on Catacrom](docs/img/catacrom_combat.webp) |
| ![Dual Vipers on Sarathos](docs/img/sarathos_boss.webp) | ![Fusion Rifle against a dropship on Kronos](docs/img/kronos_dropship.webp) |
| ![Scorpion Flail on Shaar](docs/img/shaar_flail.webp) | ![Magma Cannon on Orxon](docs/img/orxon_magma_cannon.webp) |
| ![Mini turret against a frozen robot on Valix](docs/img/valix_mini_turret.webp) | ![Arena boss cutscene](docs/img/arena_boss_cutscene.webp) |
| ![Torval](docs/img/torval_overview.webp) | ![Landstalker on Tempus](docs/img/tempus_landstalker.webp) |
| ![Maraxus, planet intro](docs/img/maraxus_intro.webp) | ![Local split-screen co-op](docs/img/coop_splitscreen.webp) |
| ![Local multiplayer, skin and team selection](docs/img/mp_staging.webp) | ![Four-player split screen on Ghost Station](docs/img/mp_four_players.webp) |

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## 🎮 What works

| Area | Status |
| --- | --- |
| **Campaign** | Boots straight from the PAL disc: story levels, arena challenges, shops, in-engine scenes and prerecorded movies. The campaign has been completed start to finish in development builds. |
| **Speed** | Every single-player planet runs as compiled native code: DreadZone Station, Catacrom, Sarathos, Kronos, Shaar, Valix, Orxon, Torval, Stygia, Maraxus, Ghost Station and the final level. The game runs in its 60 Hz mode. |
| **Display** | Hor+ widescreen at any window shape, 4:3 to 32:9 and wider ([details](docs/WIDESCREEN.md)), with the HUD anchored to the screen edges, borderless full screen, monitor selection, internal resolution scaling, MSAA and anisotropic filtering. |
| **Input** | Keyboard and mouse, SDL2 gamepads (tested with a wired DualShock 4), analog sticks and triggers, mouse release and recapture. |
| **Local co-op** | DreadZone Station shows two full-width views. One controller: P1 on keyboard and mouse, P2 on the controller. Two controllers are assigned automatically on Station. |
| **Local multiplayer** | Maps and matches were played in development builds; the packaged build has limited test coverage. |
| **Sound** | The game's own 989snd and astrm drivers: music, effects and voice as on the console. |
| **Saves** | A virtual memory card with a backup in `%APPDATA%\Gladiator\saves`, separate from the install folder, so reinstalling never touches your progress. |
| **Texture packs** | PCSX2-format replacement packs load from a `replacements` folder next to the game. See the [community HD pack](https://github.com/NickPlexus/ratchet-gladiator-native/releases/download/v2026.11.30.1/replacements-hd-pack.zip). |
| **Languages** | All five languages of the PAL disc. A Russian edition is documented in [docs/RUSSIAN.md](docs/RUSSIAN.md). |

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## ⌨ Controls

| Action | Keyboard and mouse | Gamepad |
| --- | --- | --- |
| Move / camera | W A S D / mouse | left stick / right stick |
| Fire (R1) | Left mouse | R1 / RB |
| Jump (✕) | Space | ✕ / A |
| Square (□) | E | □ / X |
| Circle (○) | C | ○ / B |
| Weapon select (△) | Q or right mouse | △ / Y |
| L1 / L2 / R2 | Left Shift / Left Ctrl / F | L1 / L2 / R2 |
| L3 / R3 | R / mouse wheel (scroll) | stick clicks |
| D-pad | Arrow keys | D-pad |
| Start (pause) / Select | Enter or Esc / Tab | Start / Select |
| Show FPS and game speed | F10 | — |
| Release / recapture the mouse | F11 | — |
| Debug menu (experimental; progress is not saved after a change until restart) | F7 | — |
| Quit | Alt+F4 | — |

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## 🛠 Settings, saves and logs

The desktop shortcut works without any setup. Advanced options are environment variables read at start-up:

| Variable | What it does |
| --- | --- |
| `DL_RENDER_SCALE` | Internal resolution multiplier. |
| `DL_MSAA`, `DL_ANISO` | Anti-aliasing samples and anisotropic filtering. On a weak GPU try `DL_MSAA=1`. |
| `DL_BORDERLESS`, `DL_MONITOR` | Borderless full screen and which monitor to use. |
| `DL_DISPLAY_GAIN` | Brightness of dark areas (`1` = original). |
| `DL_MOUSE` | Mouse sensitivity. |
| `DL_NO_MOVIES` | `1` skips prerecorded movies. |
| `DL_PCSX2_HD_DIR` | Folder with a PCSX2-format texture pack. |
| `DL_DATA_DIR` | Where saves and logs go (default `%APPDATA%\Gladiator`). |

The full list is in [docs/BUILD.md](docs/BUILD.md#3-run).

| What | Where |
| --- | --- |
| Saves and their backup | `%APPDATA%\Gladiator\saves` |
| Logs of the last run | `%APPDATA%\Gladiator\dl-play.log` and `dl-play.err` |
| Input recording of the last run (P1) | `%APPDATA%\Gladiator\dl-play.pad` |

To try another build, install it into a fresh folder. Saves stay where they are.

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## 🩺 Troubleshooting

| Problem | What to do |
| --- | --- |
| `VCRUNTIME140.dll` was not found (versions before v2026.12.21) | Update to the current release, or install the [Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe). |
| Setup rejects the ISO | Only the European PAL disc **SCES-53285** is supported. Make a clean 1:1 image of your disc; patched or other-region images will not pass verification. |
| Short freezes the first time a scene or effect appears | The GPU is preparing shaders on the fly. A shader cache is being worked on. |
| The world is black, only the HUD is visible | The game should restart itself in another graphics mode. If it does not help, [open an issue](../../issues) and attach the newest folder from `%APPDATA%\Gladiator\report`. |
| Low FPS or stutter | Press **F10**. If *speed* is below 100 %, the CPU cannot keep up; if only *FPS* is low, lower `DL_RENDER_SCALE` or `DL_MSAA`. |
| Sound crackles or drops out | Happens during long slow stretches; it recovers once the game is back to full speed. |
| The mouse is stuck in the window | Press **F11**. |
| Anything else | Copy `dl-play.log` and `dl-play.err` **before** starting the game again and [open an issue](../../issues). |

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## 🐞 Known issues

- **Split-screen:** the "challenge complete" screen does not show in co-op (you can still continue with the button); the P2 vendor prompt may show without text. Co-op beyond Station needs more testing.
- **Performance:** busy scenes can drop below 60 FPS even on the recommended PC. Shaar is the heaviest place measured so far: the picture can drop to 25–35 FPS there, with brief dips in game speed.
- **Sound:** short dropouts or crackle can be heard now and then.
- **Menus and subtitles:** some overlay clipping and subtitle timing issues remain.

The plan is in the [roadmap](docs/ROADMAP.md); reproducible captures are listed in [rendering notes](docs/preview-2026.12.16/RENDERING.md).

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## 📝 Reporting a bug

Please include:

1. The release (for example `v2026.12.24`), your CPU, GPU and Windows version.
2. The planet or challenge, and what you did right before the problem.
3. For stutter: the F10 counters or a short recording.
4. For controllers: how each pad is connected and which player it is.
5. `dl-play.log` and `dl-play.err` from `%APPDATA%\Gladiator`, copied before you restart the game.

[Open an issue](../../issues) · [Controllers and co-op notes](docs/preview-2026.12.16/CONTROLLERS.md) · [Rendering notes](docs/preview-2026.12.16/RENDERING.md) · [Packaging and verification](docs/preview-2026.12.16/PACKAGING.md)

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## ⚙ How the port works

- **The game program.** The PAL game code (MIPS R5900) is translated ahead of time into Rust, separately for the main program and for every level overlay. Compiled blocks are checked against the overlay actually loaded before they run, with an interpreter as a fallback. The runtime grew from [rac-rs](https://github.com/AsobiCodes/rac-rs).
- **The console around it.** The port boots from the disc image and provides the disc, memory card, controller and sound services the game expects. Small guest hooks switch the game to its 60 Hz mode and adapt the HUD to widescreen.
- **Graphics.** VU1 geometry programs are compiled to native code as well. The GS output goes to a wgpu renderer (Direct3D 12 or Vulkan) that implements PS2 blending, palettes, render-target reads, depth and destination-alpha tests; the Direct3D 12 shadow path uses rasterizer-ordered views to keep draw order. A software GS renderer is kept as a reference for comparisons.
- **Sound.** The disc's own 989snd and astrm drivers run in their own thread, with a small output reserve and speed control.
- **Testing.** Every run records the player's input, so a problem can be replayed field by field and compared between builds, against the software renderer and against PCSX2.

What changed in December: a single Windows installer in six languages with **Close and Play**, wider Station co-op views with separate input, compiled code for the later campaign levels (on Orxon the median game speed in a matched replay rose from **23.7 to 51.7 fields per second**). Details: [December 12–17 notes](docs/CHANGELOG-2026.12.16.md).

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

## 🔗 Related projects

| Project | Focus |
| --- | --- |
| **This port** | Windows build for the PAL Gladiator disc: Rust runtime, wgpu renderer, ready-to-run installer. |
| [OpenRAC](https://github.com/OpenRAC/OpenRAC) and [rac4-decomp](https://github.com/OpenRAC/rac4-decomp) | Tooling and the matching decompilation. Their function and overlay research helps us identify PAL code. |
| [Zach's Deadlocked playtest](https://github.com/hdglifezach/openrac-deadlocked) | A North American (NTSC-U) playtest built on OpenRAC; [runtime branch](https://github.com/hdglifezach/OpenRAC/tree/rac4-bootcamp-wip). |

These are separate projects with their own supported discs, build steps and issue trackers. Our side-by-side review: [docs/OPENRAC-REVIEW.md](docs/OPENRAC-REVIEW.md).

## 🗂 Source map

| Path | Role |
| --- | --- |
| `port/oracle_gl` | EE and IOP runtime, guest hooks, disc and memory card services |
| `port/dlshot` | Windows player, input, GPU and software renderers, replay and capture |
| `port/gen_gl` | Generated PAL recompilation code |
| `port/iop989` | Sound driver test bench |
| `port/tools` | Level compilation, mapping and analysis helpers |
| `launcher` | Installer and launcher |

Build it yourself: [docs/BUILD.md](docs/BUILD.md).

## 🙏 Credits

Thanks to rac-rs for the runtime foundation, OpenRAC and rac4-decomp for tooling and matching work, PCSX2 for reference behaviour, and the HD texture pack contributors. The [PS4 work](https://github.com/NickPlexus/ratchet-deadlocked-gladiator-ps4) is tracked separately.

<img src="docs/img/divider_dreadzone.png" width="100%" alt="">

<p align="center"><sub>Unofficial fan project, not affiliated with Sony Interactive Entertainment or Insomniac Games. Ratchet &amp; Clank and Ratchet: Gladiator belong to their respective rights holders. No game data is included: you need your own disc. Code licensed under <a href="LICENSE">GPL-3.0</a>.</sub></p>
