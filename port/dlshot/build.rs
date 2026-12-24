fn main() {
    println!("cargo:rerun-if-changed=gladiator.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") { return; }
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let rc = out.join("gladiator.rc");
    let res = out.join("gladiator.res");
    let icon = std::fs::canonicalize("gladiator.ico").unwrap();
    std::fs::write(&rc, format!("1 ICON \"{}\"\n", icon.to_string_lossy().trim_start_matches(r"\\?\"))).unwrap();
    let status = std::process::Command::new("rc.exe").arg("/nologo").arg(format!("/fo{}", res.display())).arg(&rc).status().expect("Windows SDK resource compiler");
    assert!(status.success(), "resource compilation failed");
    println!("cargo:rustc-link-arg-bin=dl-play={}", res.display());
}
