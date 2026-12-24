# Release build of dl-play (static CRT: no VC++ Redistributable needed) and dl-shot in the warm cache.
# +crt-static goes only to the final dl-play crate (cargo rustc): RUSTFLAGS would invalidate every cached crate (hours of
# rebuild), while the CRT is picked at the final link (std's libc links libcmt/msvcrt by the final crate's target feature).
# Usage: powershell -File port/tools/build_release.ps1 [-NoShot]
param([switch]$NoShot)
$ErrorActionPreference = 'Stop'
$root = Resolve-Path "$PSScriptRoot\..\.."
$env:CARGO_TARGET_DIR = "$root\port\gen_gl\target_codex\warm"
$env:CMAKE_POLICY_VERSION_MINIMUM = '3.5'
$kits = 'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64'
if (Test-Path "$kits\rc.exe") { $env:PATH = "$kits;$env:PATH" }
$man = "$root\port\dlshot\Cargo.toml"
cargo rustc -j 2 --offline --locked --release --manifest-path $man --bin dl-play -- -C target-feature=+crt-static
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if (-not $NoShot) {
    cargo build -j 2 --offline --locked --release --manifest-path $man --bin dl-shot
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
