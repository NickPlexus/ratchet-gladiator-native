# Co-op input handoff

The preview targets the European PAL disc, SCES-53285. The verified co-op layout and automatic controller routing apply to DreadZone Station, level 21. The viewport and input adaptations are separate changes.

## Start here

- [gamepad.rs](gamepad.rs) opens SDL controllers, tracks the two slots by controller instance ID, maps analog sticks and buttons to DualShock 2 values, and routes short button presses to the device that generated them.
- [play.rs](play.rs) combines keyboard and mouse input, chooses player assignments, packs 18-byte controller reports, and supplies those reports to the guest each field.
- [cpu.rs](cpu.rs) implements the HLE read at PAL scePadRead address 0x13ba20. a0 is the port, a1 is the slot, a2 is the report destination.
- [hw.rs](hw.rs) contains the GPU renderer and HUD layout decisions. See [Rendering and performance](RENDERING.md) for capture targets and observed failures.

These are selected copies from the preview build for review. The source checkout also needs generated overlay crates and shared modules from the matching development tree to reproduce the binary. Avoid replacing the four files in an older checkout and assuming the resulting executable matches the preview.

## Input flow

1. SDL reads device state and queues button taps by instance ID. Slot indexes are stable while the controller is attached. Loss of focus suppresses input.
2. On Station, the automatic assignment uses keyboard and mouse for P1 and the first SDL controller for P2 when only one controller is present. With two connected controllers, the first is P1 and the second is P2. In two-controller mode the gameplay sticks and buttons for P1 come from the first controller. Outside Station, automatic mode uses the existing solo mapping.
3. The host writes cpu.pad and cpu.pad2. Guest read (0,0) returns P1. Reads (0,1) and (1,0) return P2. Other port/slot pairs receive no report. A present report starts with status 0 and mode 0x79. Its button bits are active-low, followed by right X/Y, left X/Y and pressure bytes.
4. The Station launcher supplies a level-scoped adjustment to the guest P2 object. Selection and packet delivery are independent boundaries. SDL detecting a device alone does not establish that the hero consumed its report.

## Why WASD reached both heroes

A RAM capture from PAL level 21 showed pointers at 0x36BE60 and 0x36F050 to objects 0x1EE680 and 0x1EFD80. Both objects held (port, slot) = (0,0). Their port byte is at object +0x54C and slot at +0x558. The report starts at +0x574. The guest PAD_READ callsite at 0x5C2DFC takes these fields through s2 and s3. Changing the host port/slot dispatch by itself could not distinguish two calls that both requested (0,0).

The preview launcher sets 0x1F02CC to 1 only while the level byte 0x21DE98 is 21. A software repeat on a copy of the memory card showed non-neutral P1 reports and a neutral P2 report with P2 disconnected at fields 1920 and 1950. A live test of the Station candidate then confirmed separate movement. The packaged automatic selection adds a distinct behavior that still needs a physical two-controller pass.

## Hardware test matrix

| Run | Check |
| --- | --- |
| Keyboard and one wired DS4 | P1 remains still while P2 moves, aims and interacts. Repeat with controls swapped. |
| Two gamepads | Each stick and button affects only its player. WASD does not move P1 when both controllers are assigned. |
| Unplug/reconnect P2 | P1 retains its device. Check whether P2 resumes input without restarting the game. |
| Different focus states | Alt+Tab releases host mouse capture, returning does not transfer a device between players. |
| Quit co-op and load solo | Keyboard and the first gamepad still control P1. Test the title and pause menu separately. |
| Enter another level | Record the level ID and routing. Level 21 observations do not establish the layout or guest pad addresses on another overlay. |

Capture the controller names, connection order, wired/Bluetooth mode and the title/level where it first reproduces. Copy dl-play.err, dl-play.log and dl-play.pad from %APPDATA%\Gladiator. The PAD log contains only P1, at 18 bytes per field. For an exact P2 replay, capture a separate second track before changing that format. Do not send disc images, account data or personal paths.
