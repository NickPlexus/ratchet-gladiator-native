# Windows preview build and packaging

## Runtime requirements and installation

See the [installation instructions](../../README.md#install-and-play). The installer accepts the original PAL SCES-53285 ISO of 4,420,075,520 bytes with SHA-1 `092b5cf23f309b8426cdec2b8a871da939c2bbf7`. The setup EXE verifies its embedded ZIP, extracts it to a private temporary directory and opens the PowerShell installer UI. The UI can request elevation when writing into Program Files.

The worker validates the disc and the installed copy. Optional Russian patching creates a second image. The desktop shortcut and **Close and Play** run `Launch Gladiator.exe`, which shows the centered logo and invokes `Play.bat` without a console. The shortcut and game window use the game icon. The installed ISO supplies the game data, and writable saves and logs use `%APPDATA%\Gladiator`.

## Source and build

The binary was built from the development workspace with Rust/MSVC, SDL2 and the local generated PAL overlay crates. The existing public checkout build guide is [BUILD.md](../BUILD.md). The files in this directory are the matching review snapshot for controller and rendering work, with the wider build tree needed for exact reproduction.

From the development root in a Visual Studio Developer PowerShell:

~~~powershell
$env:CMAKE_POLICY_VERSION_MINIMUM = '3.5'
$env:CARGO_TARGET_DIR = '<absolute path to the Cargo target>'
cargo build -j 1 --offline --locked --release --manifest-path port/dlshot/Cargo.toml --bin dl-play
~~~

Installers use dl-play.exe, Play.bat, stubs.txt, PAL hooks, optional translation patch and the runtime icon. The bootstrapping compiler is .NET Framework csc.exe. The executable self-test opens the extracted content in an off-screen UI check. It bypasses the real installation, so UAC and desktop creation should be tested separately in a throwaway Windows profile.

## Verification and release policy

- Release compilation succeeded. The controller routing test covered its one- and two-controller slot decisions using synthetic values. SDL separation and disconnect were exercised in virtual-device tests during co-op development.
- Installer EXE self-test passed. The original PAL ISO passed an isolated verify-and-copy test with matching SHA-1. Program Files UAC and the final installation end-to-end need a separate Windows test.
- The Station test validated the wide layout and separate movement with one physical controller before release bundling. Two physical gamepads, shops and the remaining split-screen visual issues still need acceptance on the packaged preview.
- The [current release](https://github.com/NickPlexus/ratchet-gladiator-native/releases/latest) carries the installer and its SHA-256 checksum. The .1, .2 and .3 packaging revisions share the same December 16 game binary. Report the exact release and renderer when filing an issue.
