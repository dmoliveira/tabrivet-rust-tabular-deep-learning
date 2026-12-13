use std::env;
use std::path::PathBuf;

fn main() {
    if env::var_os("CARGO_FEATURE_TORCH").is_none() {
        return;
    }
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    let Ok(root) = env::var("LIBTORCH") else {
        return;
    };
    let lib = PathBuf::from(root).join("lib");
    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/../lib"),
        Ok("linux") => println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib"),
        _ => return,
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}
