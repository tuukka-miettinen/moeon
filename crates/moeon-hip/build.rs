use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn tool(key: &str, names: &[&str]) -> PathBuf {
    println!("cargo:rerun-if-env-changed={key}");
    if let Some(p) = env::var_os(key) {
        return p.into();
    }
    for name in names {
        if Command::new(name)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return PathBuf::from(name);
        }
    }
    panic!("Install Clang/LLD with AMDGPU support or set {key}");
}

fn run(cmd: &mut Command) {
    let result = cmd
        .output()
        .unwrap_or_else(|e| panic!("could not run {cmd:?}: {e}"));
    if !result.status.success() {
        panic!("{cmd:?}\n{}", String::from_utf8_lossy(&result.stderr));
    }
}

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=MOEON_CPU_ONLY");
    for (name, source) in [
        ("gfx1100", "kernels/moeon.hip"),
        ("qwen4", "kernels/qwen4/qwen4.hip"),
    ] {
        compile(&out, name, source);
    }
}

fn compile(out: &Path, name: &str, source: &str) {
    let image = out.join(format!("{name}.hsaco"));
    if env::var("MOEON_CPU_ONLY").as_deref() == Ok("1") {
        fs::write(image, []).unwrap();
        return;
    }
    let cc = tool("MOEON_CLANG", &["clang-21", "amdclang++", "clang++"]);
    let ld = tool(
        "MOEON_LLD",
        &["ld.lld-21", "ld.lld", "/opt/rocm/llvm/bin/ld.lld"],
    );
    let obj = out.join(format!("{name}.bc"));
    let mut compile = Command::new(cc);
    compile
        .args([
            "-x",
            "hip",
            "--offload-arch=gfx1100",
            "--cuda-device-only",
            "-nogpuinc",
            "-nogpulib",
            "-fgpu-rdc",
            "-O3",
            "-std=c++17",
            "-fno-exceptions",
            "-Werror",
            "-c",
        ])
        .arg(Path::new(source))
        .arg("-o")
        .arg(&obj);
    if name == "qwen4" {
        compile.args(["-std=c++20", "-ffp-contract=fast", "-fno-math-errno"]);
    } else if cfg!(feature = "fp32") {
        compile.arg("-DMOEON_FP32");
    }
    run(&mut compile);
    run(Command::new(ld)
        .args([
            "-m",
            "elf64_amdgpu",
            "-shared",
            "--no-undefined",
            "-plugin-opt=mcpu=gfx1100",
            "-plugin-opt=O3",
            "-plugin-opt=-amdgpu-internalize-symbols",
        ])
        .arg(&obj)
        .arg("-o")
        .arg(&image));
    let binary = fs::read(image).unwrap();
    assert!(
        binary.windows(7).any(|s| s == b"gfx1100"),
        "LLD selected the wrong AMD target"
    );
}
