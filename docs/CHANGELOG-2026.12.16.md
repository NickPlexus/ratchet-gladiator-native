# Development notes, December 12–17, 2026

## What changed this week

The December 16 game build rolls up the work from December 12–16. Its installer revisions share the same game executable. The [current download](https://github.com/NickPlexus/ratchet-gladiator-native/releases/latest) includes the installer and launcher fixes through .3.

### Widescreen, menus and HUD

- Added horizontal field-of-view expansion for supported PAL camera paths. Widescreen shows more of the scene horizontally and preserves the vertical framing on those paths.
- Kept the main menu, language selection, options and pause controls in a centered layout while allowing the background to fill the widescreen view.
- Extended the pause fade across the whole screen. Unused textures now stay cached for roughly 30 seconds at full speed to reduce reload work after a pause.
- Corrected the PAL 60 Hz vertical transform used by map and radar meshes. Adjusted HUD grouping so weapon selection and bot direction controls stay aligned when the full map is displayed. Station tests still found pieces escaping the map mask.
- Added a short hold to the shop and robot-shop layout classifier to reduce width changes when the frame outline is temporarily incomplete. This was compiled into the preview and still needs a complete visual shop walkthrough.

### Boot, cinematics and controls

- Restored the blinking **Press the START button** prompt and added the title-to-demo loop. Held START does not immediately skip a movie, since the skip path waits for a new press.
- Added a PAL scene-timing correction for sequences authored at 50 Hz. The L15 Vox scene reached its ending in a 60 Hz development test. This does not resolve every cutscene artifact.
- Added GPU upscaling for prerecorded movies with optional sharpening. The new path was compared with the old bilinear output on the title movie at 1080p.
- Implemented the game's LoadExec return path to the main menu. Pause → Options → Quit → Yes reached the main menu in a Kronos test. A seamless transition without a visible window restart remains a separate concern.
- Captured short keyboard and mouse taps between fields and tracked SDL controller taps by device. Six out of six 4 ms taps were delivered in an isolated keyboard test. The mouse capture logic now follows the edge of the actual Start report and releases on focus loss.

### Station co-op

- Separated input reports for P1 and P2, including guest port/slot routing and the Station guest-pad assignment that caused both heroes to respond to WASD.
- Supported keyboard and mouse plus one controller, with automatic assignment to two controllers when two are available on Station. One wired DualShock 4 and independent movement were tested in a development build. Two physical pads on the published preview still need a live pass.
- Expanded both Station cameras to full width while retaining widescreen projection and HUD placement. A live test confirmed the removal of the side panels. The lower view can still lose draws, and the P2 vendor prompt can appear without text.

### Runtime, performance and textures

- The PAL AOT coverage added or verified this week includes Kronos L05, Shaar L06, Valix Belt L07, Orxon L08, Torval L10, Stygia L11, Maraxus L13, Ghost Station L14 and the Control Level L15. Shaar and Orxon were already in the December 13.1 public test. Overlay hash checks and interpreter fallback remain in use.
- Recorded development comparisons include Orxon at 23.7 → 51.7 guest fields/s across 39 matched windows, Ghost Station at 38.7 → 59.9 and Control Level at 38.2 → 59.9 in their replay comparisons. On L13 the median EE cost fell from 17.7 to 7.3 ms per field. These are specific replay results, not promises of a fixed frame rate during play.
- Added a PAL scene-grid guard across 12 overlays. Invalid bounds can be rejected and logged rather than used to fill the grid. Shaar arrival corruption and some Kronos transition faults remain under investigation.
- Preserved authored mip levels and palette data in the HD texture path. The HD texture pack v2 test is a separate download linked from the repository. It is not bundled into this installer.
- Removed a repeated debug environment lookup from the GPU primitive loop. In one matched Kronos pair, average renderer build time dropped from about 25.7 to 9.8 ms. Audio dropouts and slow frames persist in some routes.
- Added opt-in audio diagnostics for queue arrivals, consumption, callback lateness and underruns. Diagnostics can change timing and are disabled during ordinary play.

### Experiments kept separate

- Background HD texture loading is available for testing. The measured Kronos pair did not show a net gain and had more audio underruns with it enabled.
- High-refresh presentation and camera reprojection count repeated and synthesized frames separately from new game fields. Tests produced intermediate images, but artifacts and uneven game speed remain. Reprojection is off by default.
- Higher mob draw distance can change gameplay outcomes for identical input. The normal multiplier remains 1×.

### Installation

- Replaced the archive-first workflow with a single EXE and a six-language installer UI. It verifies the original PAL ISO, copies it into the installation directory and creates a desktop shortcut. The game window uses the shipped icon.
- The .1 update fixes a focus-handler crash when opening the setup form. Normal startup and clean close were checked on the packaged EXE. Installation into Program Files through UAC still needs a dedicated pass.
- The .2 update fixes mouse selection in the language picker, centers the window controls and adds **Close** and **Close and Play**. The desktop shortcut starts the game without a console and shows the logo while the game loads.
- The .3 update removes the pink fringe around the logo. The installer EXE passed its self-test. A fixture with a game window and a frame log verified the splash transition.

## Further reading

[Controller handoff](preview-2026.12.16/CONTROLLERS.md) · [Rendering and performance captures](preview-2026.12.16/RENDERING.md) · [Packaging and verification](preview-2026.12.16/PACKAGING.md)
