# Ratchet: Gladiator — Native PC Port (and PS Vita, later)

**A native, non-emulated port of _Ratchet: Gladiator_ (PAL / Europe, SCES-53285 — known as _Ratchet: Deadlocked_ in North America) to Windows PC, with a PS Vita port planned on the same code.**

Status: **work in progress, playable from the disc to in-game combat and cutscenes on PC, now at 60 FPS in the heaviest arena scenes.** No game files are included or distributed — you need your own copy of the game.

[Русская версия ниже ↓](#русский)

![In-game combat, rendered by the port's GPU renderer](docs/img/combat_arena.png)

*In-game combat in the DreadZone arena, drawn by the port's own GPU renderer (internal 3× resolution). Cold boot from the user's ISO, no emulator, no savestate.*

---

## What already works (as of 29 November 2026)

| Area | State |
|---|---|
| **Boot from your own disc image** | ✅ The port starts from the user's ISO: logos → main menu → New Game → difficulty → level 1 (DreadZone Station). No PCSX2 savestate, no BIOS. |
| **Game code** | ✅ The game's MIPS (EE) code is **statically recompiled to native code** (~17 000 functions); the remaining parts run through a runtime with an interpreter fallback. |
| **Gameplay** | ✅ Level 1 plays: movement, camera, weapons, enemies, pickups, HUD, combat challenges, in-engine cutscenes. |
| **Graphics** | ✅ Own **GPU renderer** (wgpu, Direct3D 12 / Vulkan) that executes the PS2 Graphics Synthesizer stream on the GPU: render targets, texture-from-target effects, CLUT/palette formats (incl. PSMT8H), destination alpha test, the exact GS blend/LOD/texture-function maths. Internal 2–3× resolution, **MSAA ×4–×8**, **anisotropic filtering**, **native 16:9** (the game's own widescreen mode, locked on). Effects that redraw a model through the frame now keep the full resolution and anti-aliasing (see below). |
| **Input** | ✅ Keyboard + mouse (mouse camera), gamepad report emulated natively. |
| **Pause menu, memory card** | ✅ Pause menu with its live background (GS → EE readback), memory card through a native libmc path. |
| **Performance** | ✅ The game's own **60 Hz mode**; on an RX 5700 XT the heaviest arena scenes of a recorded session now run at **59–60 FPS** (they were at 20). Single frame-time spikes remain and are being removed. VU1 microprograms compiled ahead of time, faster GS capture, fewer GPU passes. |
| **Testing tools** | ✅ Headless test runner: replays a recorded play session field-by-field **deterministically** (bit-identical instruction counts), renders any field on the GPU and compares it with a software GS reference. |

## Known problems (being fixed)

- Light bloom around lamps is shifted when the picture is upscaled (cause found 29.11.2026: half-pixel offsets of the bloom chain add up at higher resolution; fix: draw the bloom buffers at native scale).
- Some reflective objects look black; some textures go missing under the player in a few places.
- In 60 Hz mode the minimap frame is drawn too high (correct in 50 Hz).
- Skeleton/bone glitches on Ratchet in some animations (still being traced).
- Single frame-time spikes in heavy scenes.
- No sound output yet, FMV movies are skipped.

## Roadmap

1. **Stability of the GPU renderer** — missing textures, crashes, glitches above.
2. **Anti-aliasing** (MSAA ×8) and higher internal resolution; graphics options in the game's own settings menu.
3. **60 FPS** using the game's native 60 Hz mode; later frame interpolation for high-refresh monitors.
4. **Sound** (989snd → native audio), **FMV movies** (IPU decoding), full save support.
5. **All levels**, the whole story, multiplayer-mode maps.
6. **Enhancements**
   - **Many more skins** for Ratchet: the game's own multiplayer skins (recoloured from team colours for the story), then models from other Ratchet & Clank games, with a skin menu in-game.
   - **Updated / HD textures** (texture replacement packs).
   - **Improved lighting** where possible (modern per-pixel lighting on top of the original renderer).
7. **Russian translation** close to the official Russian localisation style of the series (a separate translation track already runs the 6th language "RUSSIAN" in the PAL build).
8. **PS Vita port** — the same recompiled code with a Vita renderer; the disc is unpacked once at install, the ISO is not needed on the device.

## How it works

```
your ISO ──► disc reader / installer ──► game data (WAD, overlays, sound banks)
                                              │
Gladiator EE code (MIPS R5900) ──► static recompiler ──► native code (Rust)
                                              │
                    runtime: HLE kernel / SIF / IOP services (CDVD, 989snd, memory card, pad)
                             VU0 / VU1 (AOT-compiled microprograms + interpreter)
                             GS stream ──► GPU renderer (wgpu) ──► window, 16:9
```

- **Static recompilation** of the Emotion Engine code: function boundaries mapped from the North-American build to PAL by masked signatures, then split to a fixpoint; overlays (per-level code) are guarded by code hashes.
- **VU1/VU0 microprograms** are ahead-of-time compiled where possible, interpreted otherwise.
- **GPU renderer**: the GS command stream is captured each field and drawn on the GPU with the GS's own formulas (render targets kept on the GPU, textures read from targets, palette formats, DATE through the stencil), then scaled to the window.
- **Deterministic replay**: every play session records its input; the headless runner replays it and can render any field on the GPU to find rendering bugs without the player.

## Legal

- This project contains **no game code, no game assets and no Sony SDK**. Game data and the recompiled game code are produced locally from **your own legally obtained disc**.
- _Ratchet & Clank_, _Ratchet: Gladiator_ and _Ratchet: Deadlocked_ are trademarks of Sony Interactive Entertainment / Insomniac Games. This is an unofficial fan project, not affiliated with or endorsed by them.
- Source code of the port's own runtime and renderer will be published here once it is cleaned up (without any game-derived code).

## Credits and related projects

- **[rac-rs](https://github.com/AsobiCodes/rac-rs)** (AsobiCodes, GPL-3.0) — the static-recompilation runtime and generator this port is built on (originally for Ratchet & Clank 1).
- **[OpenRAC](https://github.com/OpenRAC/OpenRAC)** — matching decompilations and PC ports of the series. Their [_Ratchet: Deadlocked_ decomp](https://github.com/OpenRAC/rac4-decomp) gave us the function list we map to PAL; it now covers our PAL release (SCES-53285) too. A related project with the same goal, taking a different route (decompilation). We hope to share findings and help each other.
- **PCSX2** — reference for PS2 behaviour; **ps2-native-recomp** and **RAC-Native** — ideas.
- The **PS4 track** of this project: [ratchet-deadlocked-gladiator-ps4](https://github.com/NickPlexus/ratchet-deadlocked-gladiator-ps4) (configs and Lua patches for the PS2-Classics emulator).

## Timeline

| Date | Milestone |
|---|---|
| 02–03.11.2026 | Gladiator PAL runs natively from a savestate: level 1, GPU renderer, pause menu, memory card. |
| 08.11.2026 | **Cold boot from the ISO** to the main menu and into level 1 — no savestate. Recompiled code on cold boot; dl-play window mode with keyboard and mouse. |
| 13–14.11.2026 | Cold-boot rules built into the runtime (guarded by code hashes); floor-glow (PSMT8H) rendering fixed. |
| 16.11.2026 | Deterministic replay of real play sessions; render-thread crash on cutscenes traced to GPU mip-level limits. |
| 18–20.11.2026 | Ratchet's face in cutscenes fixed (XGKICK timing), black arena screens fixed, MSAA, destination-alpha shadows, 60 Hz mode. |
| 22.11.2026 | FPS drops traced to VU1 microprograms falling back to the interpreter; ahead-of-time VU1 code regenerated. |
| 23.11.2026 | Staircase edges fixed: effects that redraw models through the frame now sample it at full resolution, so upscaling and MSAA survive. Renderer split into its own crate (rebuild in ~25 s instead of hours). |
| 27–29.11.2026 | Anisotropic filtering, stale-texture fix after VRAM writes, experimental ROV shadows (140 → 28 GPU passes), faster GS capture: heavy arena scenes at 60 FPS. |

![Ratchet before (left) and after (right) the full-resolution fix, 2× internal resolution + MSAA ×4](docs/img/ratchet_aa_before_after.png)

---

<a id="русский"></a>
## Русский

**Нативный порт _Ratchet: Gladiator_ (PAL, Европа, SCES-53285; в США — _Ratchet: Deadlocked_) на ПК. Это не эмулятор. Потом будет порт на PS Vita на том же коде.**

Состояние на **29.11.2026**:
- Игра запускается **с твоего ISO**: логотипы → главное меню → новая игра → уровень 1 (станция DreadZone). Сейвстейт и BIOS не нужны.
- Код игры (MIPS EE) **статически рекомпилирован** в нативный код (~17 тыс. функций).
- Свой **GPU-рендер** (wgpu: Direct3D 12 / Vulkan) исполняет поток PS2 GS на видеокарте. Внутреннее разрешение ×2–×3, **сглаживание MSAA**, **анизотропная фильтрация**, **родной 16:9**.
- Режим **60 Гц**; самые тяжёлые сцены арены идут **59–60 FPS** на RX 5700 XT (было 20).
- Уровень 1 играбелен: бой, оружие, враги, HUD, катсцены на движке. Работают пауза и карта памяти. Управление клавиатурой и мышью.
- Есть инструменты: детерминированный повтор записанной игры по полям и сравнение GPU-рендера с эталонным программным GS.

**Известные проблемы:** свечение ламп смещено при увеличении картинки (причина найдена 29.11); некоторые отражающие предметы чёрные; в режиме 60 Гц рамка миникарты стоит слишком высоко; кости Ратчета в некоторых анимациях; одиночные рывки в тяжёлых сценах. Пока нет звука и роликов.

**Планы:** свет и отражения → без рывков → **144 FPS** (дорисовка кадров между тиками) → настройки графики в меню игры → звук, ролики, сохранения → все уровни → **больше скинов** (мультиплеерные, перекрашенные под сюжет, потом модели из других частей) с выбором скина в меню → **обновлённые текстуры** → **улучшенное освещение** → **русский перевод** в духе официальной локализации серии → **порт на PS Vita**.

**Родственный проект:** [OpenRAC](https://github.com/OpenRAC/OpenRAC) (декомпиляция серии). Цель у нас общая, путь разный. Будем рады обмениваться находками.

Файлов игры в репозитории нет и не будет: нужна своя копия игры.
