# Building and running from source

You need your own disc image of **Ratchet: Gladiator (Europe, Australia) (En,Fr,De,Es,It)**, SCES-53285, 4 420 075 520 bytes, SHA-1 `092b5cf23f309b8426cdec2b8a871da939c2bbf7`. The repository includes generated PAL code. Cargo and the build tools fetch dependencies for a fresh checkout.

## Just play

For a ready-to-play Windows installation, follow the [EXE installer instructions](../README.md#-quick-start). This guide builds the Windows player and replay tools from the public source tree. See the [release build notes](preview-2026.12.16/PACKAGING.md#source-and-build) for the source coverage of the packaged executable.

## 1. Tools

- Windows 10/11 x64.
- **Visual Studio Build Tools** with "Desktop development with C++" (the MSVC linker and the Windows SDK). Build from its "Developer PowerShell", so that the SDK's `rc.exe` (the program icon) is on `PATH`.
- **Rust** via [rustup](https://rustup.rs): the stable MSVC toolchain. Tested with Rust 1.98.1.
- **CMake** for the bundled SDL2 gamepad library. With CMake 4, set `$env:CMAKE_POLICY_VERSION_MINIMUM = '3.5'` before building.
- About 30 GB free for the build directory.

## 2. Build

```powershell
git clone https://github.com/NickPlexus/ratchet-gladiator-native
cd ratchet-gladiator-native\port\dlshot
$env:CARGO_TARGET_DIR = (Resolve-Path ..\gen_gl).Path + '\target'
cargo build --release --bins
```

The first build compiles about 17 000 recompiled game functions (`port/gen_gl/rec`, 75 crates) and the ahead-of-time VU1 programs. It takes a long time: from about 15 minutes on a fast 8-core CPU to over an hour on older ones. Later builds are incremental and take seconds to minutes.

Output in `port\gen_gl\target\release`:
- `dl-play.exe`: the game in a window;
- `dl-shot.exe`: headless replay, screenshots and tests (below).

## 3. Run

Copy `dl-play.exe` next to the files from `launcher\` together with `port\gladiator_60hz_hooks.txt` and `port\stubs.txt`. Run `Setup.bat` once, then `Play.bat`. This is the source checkout's batch launcher. If you already have the separate `gladiator_ru.dpatch` file, place it next to the scripts to use that launcher's Russian edition workflow.

Or by hand, from the folder with `stubs.txt`:

```powershell
$env:COLD_HOOKS = "$PWD\gladiator_60hz_hooks.txt"
$env:DL_MSAA = 4; $env:DL_ANISO = 4; $env:DL_BORDERLESS = 1
.\dl-play.exe "D:\Games\Ratchet - Gladiator (Europe, Australia) (En,Fr,De,Es,It).iso"
```

| Variable | Meaning |
|---|---|
| `COLD_HOOKS` | boot rules; `gladiator_60hz_hooks.txt` switches the game to its 60 Hz mode at boot |
| `DL_MSAA`, `DL_ANISO` | anti-aliasing samples, anisotropic filtering |
| `DL_RENDER_SCALE` | internal resolution multiplier |
| `DL_BORDERLESS`, `DL_MONITOR` | borderless full screen, which monitor |
| `DL_DISPLAY_GAIN` | brightness of dark areas (1 = original) |
| `DL_MOUSE` | mouse sensitivity |
| `DL_SND_LLE` | use the disc's 989snd and astrm drivers. Enabled for new PAL disc sessions in `dl-play`. Set `0` for the diagnostic sound stub or `1` to replay a recording made with live sound |
| `DL_NO_MOVIES` | set `1` to skip PSS movies |
| `DL_VU1PROF` | set `1` to count VU1 runs the native code does not cover (needs `DL_VU1PROF_WIN=a,b`: fields to report; prints uncovered entries, bails with their time and the JR targets the interpreter ran; feed them to `tools/vu1aot/vu1gen.py` through `profile.txt`) |
| `DL_SAMPLE_VU1` | `a,b`: sampling profile of the `gsfull-vu1` thread over fields a..b (the sampler stops the thread, so the replay timeline shifts; use it for shape, not for timing) |
| `VU1AOT` | `diff` runs native VU1 code and the interpreter on every run and compares them; `DL_VU1_DIFF_FIELD=N` does it for one field and prints `VU1AOT field N: X compared, Y differed` |
| `DL_L2_AOT_GROUPS` | compiled Catacrom groups, `01,02,…` (default: 01–18; `none` turns them off) |
| `DL_ASYNC_DOWNLOADS` | set `1` to apply GS→EE downloads as soon as the GPU finishes (the old, run-to-run unstable behaviour) |
| `DL_MOVIE_TRACK` | override the movie's in-game language selection with a track index from 0 to 4 |
| `DL_DATA_DIR` | where saves go (default `%APPDATA%\Gladiator`) |
| `DL_PCSX2_HD_DIR` | folder with a PCSX2-format texture replacement pack (default: a `replacements` folder next to `dl-play.exe`); the [optional community HD pack](https://github.com/NickPlexus/ratchet-gladiator-native/releases/download/v2026.11.30.1/replacements-hd-pack.zip) can be unpacked next to the game |
| `DL_HD_DIR` | folder with our own PNG-by-id replacements (`port/tools/hd_texture_pack.py`) |

The game writes `dl-play.log` with FPS and per-stage timings every second. The preview records P1 input in `dl-play.pad`. Reproducing a local co-op issue may also require the second player's inputs.

If the graphics renderer reports a fatal error during play, `Play.bat` launches the software renderer once. Resume from your usual save. The failed run writes `dl-play.err` and `dl-play.log`, also copied to `gpu-failures` if possible. The software run writes `dl-play-software.err` and `dl-play-software.log`. Set `DL_GPU=0` to start in software mode. A driver call that never returns can still block recovery.

## 4. Replays and tests (dl-shot)

Use `dl-play.pad` to replay the recorded input headless, field by field. Match the executable, starting save, disc and environment when comparing runs.

```powershell
$env:COLD_HOOKS = "...\gladiator_60hz_hooks.txt"
$env:DL_PADLOG = "...\dl-play.pad"
$env:DL_HW_FROM = 2000; $env:DL_HW_SAVE = 60; $env:DL_HW_SEQSCALE = 2
.\dl-shot.exe "...\gladiator.iso" out 2700 2700
```

This draws fields 2000 to 2700 on the GPU and saves every 60th as `hwseq\fNNNNNN.ppm`. Useful extras: `DL_RAMDUMP=N,M` (EE RAM at those fields), `DL_PRIMDUMP=N` (GS primitives), `DL_HW=N` (GPU against the software GS at field N), `DL_SAMPLE=1` (built-in profiler).

## 5. Regenerating the recompiled code

`port/gen_gl` is the output of the generator and does not need to be regenerated to build. To regenerate it (after changing the generator or the function table):

1. Get the EE RAM of level 1 as a 32 MB file `eeMemory.bin` in a folder, for example with `dl-shot` and `DL_RAMDUMP` at a field inside level 1.
2. Run, in `port`:

```powershell
python -I recgen_gl.py --src state:<folder> --level 1 --bounds fn_bounds_gl.tsv --out gen_gl --oracle oracle_gl --stubs stubs.txt --no-comments --compact
```

3. Check that every `gen_gl/**/Cargo.toml` points at `port/oracle_gl` (`ee-oracle`, `ee-core`) as in the committed files, and build as in step 2.

The function table `fn_bounds_gl.tsv` comes from the North-American decompilation's function list mapped to PAL by masked code signatures (`port/tools/map_fn_eu.py`), then split at cross-function jumps to a fixpoint (`port/tools/split_entries.py`). Each generated group checks a hash of the code it was made from; code that does not match (other levels' overlays) runs in the interpreter.

### Catacrom PAL overlay

The table includes 44 profiled functions for level 2. To add them to a checkout without a compiled level 2 overlay, capture level 2 EE RAM as `eeMemory.bin` and set `$catacromRamFolder` to that folder. From `port`:

```powershell
python -I recgen_gl.py --src "state:$catacromRamFolder" --level 2 --bounds fn_bounds_gl.tsv --out gen_gl --oracle oracle_gl --stubs stubs.txt --keep-boot --no-comments --outline-mem --direct-mem --no-holes --append-overlay --chunk 20000
cargo build --release --manifest-path dlshot/Cargo.toml --bin dl-play
```

### Expanding compiled coverage from a profile

Use the same procedure for any level with a matching PAL function catalogue and an EE RAM dump. Run a build with the `ee-trace` feature, set `DL_EE_TRACE` to the field range of the slow part, and set `DL_EE_TRACE_ALL_PCS=1`. The interpreter writes its sampled PCs to `dl-ee-pcs.txt` in the run directory. Collect FPS separately with tracing disabled.

From `port`, select new ranges and append them as independent groups:

```powershell
python -I tools/profile_overlay.py --catalogue $palCatalogue --level $level --bounds $currentBounds --samples $pcProfile --additional-only --output $newBounds
python -I recgen_gl.py --src "state:$stateFolder" --level $level --bounds $newBounds --out gen_gl --oracle oracle_gl --stubs stubs.txt --keep-boot --no-comments --outline-mem --direct-mem --no-holes --append-overlay --chunk 4000
cargo build --release --manifest-path dlshot/Cargo.toml --bin dl-play
```

`$currentBounds` must include all ranges already compiled for the level. `$stateFolder` must contain `eeMemory.bin` from that level. Pass `--protect <hex-address>` for each PC that needs to keep running through an interpreter hook. The selector leaves out whole functions containing those addresses. The generator rejects ranges that overlap an existing group, preserves the existing registration order, and appends the new groups. Cargo updates the lockfile for the added crates.

Compare both executables with the same input replay, card, disc and graphics settings. Compare the GS capture and rendered image as well as output FPS. For a series of diagnostic captures in one GPU replay, set `DL_GPU_CAPTURE_FIELD` to comma-separated field numbers. Each captured field has its own `window-capture-NNNNNN` directory. Keep the RAM dumps, input recordings and generated experiment output local.

## 6. Russian edition by hand

```powershell
powershell -ExecutionPolicy Bypass -File launcher\apply_ru_patch.ps1 <original.iso> <Gladiator_RU.iso> <gladiator_ru.dpatch>
```

The result is byte-identical to our reference Russian image (SHA-1 `a6eb0ab7533625bc377b71ac2d13c849a4822e6d`). In the game pick the language in the main menu.
