wgpu-core 30.0.1 and wgpu-hal 30.0.1 as shipped on crates.io (MIT OR Apache-2.0, see their LICENSE files), with the changes
below taken from Tools/ratchet3-pc-remaster port/vendor (its README_PORT.txt files describe them in full). Used through
[patch.crates-io] in port/dlshot/Cargo.toml (the workspace root). Compare with `diff -r` against the crates in the cargo registry.

wgpu-core (marked "PORT CHANGE")
  change 5: src/device/resource.rs `Device::maintain`: with the queue empty but the fence value read below the awaited submission
            (another thread polled meanwhile), the fence is read again before the "If the queue is empty" assertion.
  Changes 1, 3, 4 of the source (render bundles) are not taken: this renderer records no bundles. Change 2 (bind group init
  actions once a pass) was tried and dropped (REMASTER-1, 23.12): the same Kronos replay gave encode 6.6 / 7.0 ms a field with
  it against 6.0 / 7.6 ms without (diag "gpu" medians, two pairs), no gain beyond noise.

  change 6 (DRAW-6, diagnostics only): src/lib.rs `port_timing` + src/command/mod.rs `encode_commands`: time spent encoding
            each render pass at encoder finish, by pass label; nothing is timed until `port_timing::enable()` (dl-shot
            DL_DRAW_STATS).

wgpu-hal
  change 1: src/dx12/instance.rs: IDXGIFactoryMedia is not created (`factory_media = None`; #[allow(dead_code)] on
            `create_factory_media` in src/dx12/mod.rs). It serves only composition surface handles, never HWND surfaces, and
            ReShade 6.8.0's CreateDXGIFactory1 hook crashes on it (DX12 start-up with ReShade installed).
  change 2 (DRAW-6): src/dx12/disk_cache.rs (new), src/dx12/device.rs `load_shader`, src/dx12/shader_compilation.rs
            `cache_tag`/DXC tag, src/dx12/mod.rs `disk_cache` field: DL_SHADER_CACHE=1 keeps compiled shader bytecode on disk
            (%APPDATA%\Gladiator\shaders or DL_SHADER_CACHE_DIR, cap DL_SHADER_CACHE_MB=256), key = format version +
            compiler and its DLL + compile settings + stage/model + entry point + HLSL (overrides applied); a file that does
            not match is compiled again; temp file + rename. Off: no change.
  change 3 (DRAW-6, diagnostics only): src/dx12/mod.rs `port_counters` + counts in src/dx12/command.rs (passes, pipelines,
            bind groups, draws, barrier calls/barriers, copies); nothing counted until `port_counters::enable()`.

On a wgpu upgrade: copy the new crates from the registry and apply these again, or drop the folder and the [patch] lines.
