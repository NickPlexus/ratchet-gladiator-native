# Rendering and performance handoff

## Station split-screen geometry

The PAL L21 layout selector at 0x54B538 reads widescreen byte 0x171E6B and selects from a table at 0x3B67D0. The widescreen rectangles at 0x3B6780 and 0x3B67A8 use X ranges [0, 0.6875] and [0.3125, 1]. The decorative pass at 0x52A038 uses those boundaries. A full-width test rendered both X ranges as [0,1], used width 1 and center offset 0, and changed the width-to-height coefficient from 1.375 to 2. The Y bounds remain [0,0.5] and [0.5,1]. The widescreen flag and projection path stay enabled. The tester confirmed this removes the side panels on Station with the expected HUD proportions. The launcher writes these table bytes only on PAL L21.

## Known rendering issues and how to reproduce

- Station vendor prompt. In co-op, walk P1 to the vendor, then walk P2 to the same spot. P1 showed the text and button symbol. P2 showed the frame with neither. Capture both views and compare whether the glyph/button packets are emitted, which target they use, and which GS SCISSOR is active when replaying them.
- Station lower view corruption. Near the vendor the lower half alternates between a mostly intact scene, a missing HUD/hero, and missing geometry. In the 22:12 test recording the strongest adjacent changes are 6.167–6.200 s, 9.833–9.867 s, 10.767–10.800 s, 11.400–11.433 s, 12.767–12.800 s and 14.333–14.367 s. The upper half remains nearly stable. Compare source captures from both halves before GPU composition. Then compare GPU and software on the same captured workload, keeping GS target and pass order visible.
- Station glass. Segments disappear inside the central 4:3 region while rotating the camera. Compare the same camera pose in software and GPU and check whether transparent draws exist in the source stream. Treat the side-of-screen culling and transparency discoveries as distinct until the evidence links them.
- Side culling. In the 16:9 extensions beyond the central 4:3 view, some objects reappear only when the camera rotates. Look for an absent draw upstream of the GPU first. Compare scissor, culling and camera projection independently.
- Vendor and robot shop. The full-screen outline sometimes fails detection between consecutive fields. The preview holds a recent full-menu classification for a bounded number of fields. Compare screenshots and outline bounds through opening, scrolling and closing both shops. Also check map right after leaving a shop, status screens, and the split-screen HUD. This change has been built and the code path reviewed. Visual replay acceptance remains open.
- Other HUD. The lower corners of the map can show graphics outside its frame. Weapon-level and challenge-complete overlays have layout problems. Audit anchors and scissor together so a transformed sprite does not retain a clip rect from another coordinate space.
- Shaar and Orxon. Shaar still shows colored artifacts on arrival. At some Orxon passageways a white field disappears as the player approaches. Capture a before/after pair at the same save and compare with a reference renderer and the software path. Grid diagnostics in the logs identify nearby events, and their connection to the artifacts is unconfirmed.

## Read the counters separately

The OSD FPS counts actual output. Guest fields per wall-clock second measure simulation speed relative to a target of approximately 59.94 fields/s. A simultaneous rise in audio underruns is a symptom worth correlating with both. For the DS4 Station session, one window ending at field 6240 ran at 42.0 guest fields/s with output at 4.2 FPS and a maximum output gap of 541.5 ms. The exact mapping of that window to the recording seconds was not established.

Recent RP4/Combined Kronos runs on identical input produced 53.9 fields/s and 62 audio underruns versus 55.7 fields/s and 48 for Combined with diagnostics disabled. These are individual runs, with no established stable gain. With DL_AUDIO_DIAG=1 in another run, the same interval reached 47.1 fields/s and 126 underruns. Do not compare a heavily instrumented run directly to an ordinary playthrough as a performance claim.

The Shaar and Orxon user session included windows of 19.7 and 22.7 fields/s. Send blocking was 0 and average presentation was below 1 ms in those samples. This suggests timing the game work and synchronization within a field before drawing conclusions about renderer throughput. AOT level registration exists for both; registration does not establish that the hot blocks matched or executed.

## Suggested first captures

1. Use the same binary hash, copied memory card, input, and renderer settings on the comparison runs. Keep other builds, recording, and model inference out of timed A/B runs.
2. Collect guest field rate, actual output rate, maximum output gap, audio underrun delta, transfer/fence waits and GS timing for the same interval. Keep hashes, flags, level ID and field numbers in the log.
3. For a graphical fault, save the last good and first bad frames and the corresponding capture data before enabling extra diagnostics. For the text issue preserve both player views and whether the box, icon and text are present.
4. Keep HD asynchronous loading and frame reprojection off in the control run. A frame repeated or reprojected for output is distinct from a new game field.
