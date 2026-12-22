# Any-aspect widescreen (Hor+)

Ratchet: Gladiator was built for a 4:3 TV. Its own 16:9 mode stretches a 4:3 view sideways, and the game still decides what to draw as if the screen were 4:3, so enemies, water, fire and buildings pop in and out at the edges of a wide picture.

The PC port now renders a true wide view at **any window shape**:

- **4:3** — the original picture, untouched.
- **16:9, 21:9, 32:9 and wider** — you see more of the world at the sides, the vertical view stays exactly as on the PS2, and round things stay round.
- **Narrower than 4:3 (tall or portrait windows)** — the sides are trimmed, nothing is squashed.
- **The game draws what you see.** The view the game uses to decide what is visible is widened together with the picture, so objects no longer vanish at the edges (Kronos water, enemies and effects at the sides of the arena, distant structures).
- **The HUD follows the screen edges** at every shape.
- **It adapts live.** Resize the window or switch to full screen and the view changes on the next frame. No restart, no setting to pick.

| 21:9 | About 32:9 |
|---|---|
| ![DreadZone Station, 21:9](img/wide_station_219.webp) | ![Arena, about 32:9](img/wide_arena_329.webp) |

![The Valix Belt, 21:9](img/wide_valix_219.webp)

![Kronos, ultra-wide window](img/wide_kronos_ultrawide.webp)

## How it works

Every frame the game builds its camera from a 4:3 field of view. The port catches that one camera function and, while it runs, gives it the horizontal field of view that matches your window (W = window aspect / (4/3)) and keeps the vertical one. The game then both projects and culls with the wide view. The original 4:3 value is kept alongside, so nothing in the game accumulates or drifts.

## Settings

| Variable | Effect |
|---|---|
| `DL_WIDEVIEW=0` | Old behaviour: 4:3 view stretched to the window. |
| `DL_BORDERLESS=0` | A normal window you can resize to any shape (the default is borderless full screen). |
| `DL_WINDOW_ASPECT=21:9` | Pretend the window has this shape (for testing and screenshots). |

## Known issues

- Some 2D screens are not stable yet at wide shapes: the Weapons menu can show stretched for the first seconds before it settles in the centre, and the full map is squashed while the mini-map overflows its frame. These existed before; very wide windows just make them obvious.
- Very wide windows (beyond 32:9) draw far more of the level and run slower.
