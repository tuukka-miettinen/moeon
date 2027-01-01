use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn command(path: &Path) -> Command {
    let mut cmd = Command::new(path);
    // Some Windows SDKs only ship the multi-driver LLD executable. The
    // code object is AMDGPU ELF even when the host executable is PE/COFF.
    if path
        .file_stem()
        .is_some_and(|s| s.eq_ignore_ascii_case("lld"))
    {
        cmd.args(["-flavor", "gnu"]);
    }
    cmd
}

fn tool(key: &str, dirs: &[PathBuf], names: &[&str]) -> PathBuf {
    println!("cargo:rerun-if-env-changed={key}");
    if let Some(p) = env::var_os(key) {
        return p.into();
    }
    for dir in dirs {
        for name in names {
            let path = dir.join(name);
            if command(&path)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
            {
                return path;
            }
        }
    }
    panic!("Install Clang/LLD with AMDGPU support or set {key}");
}

fn tools() -> (PathBuf, PathBuf) {
    // Cargo runs the build script on the host. A Linux cross-build still
    // uses Linux Clang and LLD to compile the same two device-only modules.
    if cfg!(windows) {
        println!("cargo:rerun-if-env-changed=HIP_PATH");
        let mut dirs = Vec::new();
        if let Some(root) = env::var_os("HIP_PATH").map(PathBuf::from) {
            dirs.push(root.join("bin"));
            dirs.push(root.join("llvm/bin"));
            dirs.push(root.join("lib/llvm/bin"));
        }
        dirs.push(PathBuf::new()); // PATH
        (
            tool(
                "MOEON_CLANG",
                &dirs,
                &["clang++.exe", "clang.exe", "amdclang++.exe"],
            ),
            tool("MOEON_LLD", &dirs, &["ld.lld.exe", "lld.exe"]),
        )
    } else {
        let path = [PathBuf::new()];
        (
            tool("MOEON_CLANG", &path, &["clang-21", "amdclang++", "clang++"]),
            tool(
                "MOEON_LLD",
                &path,
                &["ld.lld-21", "ld.lld", "/opt/rocm/llvm/bin/ld.lld"],
            ),
        )
    }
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
    let gpu = (env::var("MOEON_CPU_ONLY").as_deref() != Ok("1")).then(tools);
    for (name, source) in [
        ("gfx1100", "kernels/moeon.hip"),
        ("qwen4", "kernels/qwen4/qwen4.hip"),
    ] {
        let image = out.join(format!("{name}.hsaco"));
        if let Some((cc, ld)) = &gpu {
            compile(cc, ld, &image, source, name);
        } else {
            fs::write(image, []).unwrap();
        }
    }
}

fn compile(cc: &Path, ld: &Path, image: &Path, source: &str, name: &str) {
    let obj = image.with_extension("bc");
    let mut compile = command(cc);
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
    run(command(ld)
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
        .arg(image));
    let binary = fs::read(image).unwrap();
    assert!(
        binary.windows(7).any(|s| s == b"gfx1100"),
        "LLD selected the wrong AMD target"
    );
}
