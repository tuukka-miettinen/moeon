//! Load only the pinned Vibe system text. Never interpret the Jinja template.
use anyhow::{Context, Result, ensure};
use std::{
    env,
    fs::{self, File},
    io::{ErrorKind, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const URL: &str = concat!(
    "https://huggingface.co/jackjusko/NemoChonk-Nano-95B-Vibe-Chat-Template/",
    "raw/cdcbe37d0a0f58c1f40d553c8aa1a2d9c45959be/chat_template.jinja"
);
const SHA256: &str = "1c2d66a7bd71502ff0c9edfa2c34a5032fd744546af8a6d8a0200169e420cc04";
const SIZE: usize = 20763;

fn cache_path() -> Result<PathBuf> {
    let dir = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .context("set HOME or XDG_CACHE_HOME for the Vibe cache")?;
    Ok(dir.join("moeon/vibe-cdcbe37d0a0f.jinja"))
}

fn download() -> Result<Vec<u8>> {
    eprintln!("Downloading the pinned NemoChonk Vibe prompt from Hugging Face…");
    let output = Command::new("curl")
        .args([
            "-q",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--max-time",
            "30",
            "--max-filesize",
            &SIZE.to_string(),
            URL,
        ])
        .stderr(Stdio::inherit())
        .output()
        .context("install curl to download the Vibe prompt")?;
    ensure!(output.status.success(), "Vibe download failed");
    Ok(output.stdout)
}

fn block(template: &str) -> Result<&str> {
    template
        .split_once("{% set vibe_block -%}\n")
        .and_then(|(_, tail)| tail.split_once("\n{%- endset %}"))
        .map(|(text, _)| text)
        .filter(|text| !text.trim().is_empty())
        .context("missing Vibe system text")
}

fn verified_text(bytes: &[u8]) -> Result<String> {
    ensure!(bytes.len() == SIZE, "unexpected Vibe template size");
    // Hash the same bytes we will parse, even when reading from the local cache.
    let mut sha = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .context("install sha256sum to check the Vibe prompt")?;
    sha.stdin.take().unwrap().write_all(bytes)?;
    let output = sha.wait_with_output()?;
    ensure!(
        output.status.success() && output.stdout.starts_with(SHA256.as_bytes()),
        "Vibe template SHA-256 mismatch"
    );
    Ok(block(std::str::from_utf8(bytes)?)?.to_owned())
}

fn load_from(path: &Path) -> Result<String> {
    let mut bytes = Vec::new();
    match File::open(path) {
        Ok(file) => {
            file.take(SIZE as u64 + 1).read_to_end(&mut bytes)?;
            return verified_text(&bytes).with_context(|| {
                format!(
                    "invalid Vibe cache, remove {} to download again",
                    path.display()
                )
            });
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    let bytes = download()?;
    let text = verified_text(&bytes)?;
    fs::create_dir_all(path.parent().unwrap())?;
    // Concurrent first launches must never see a partially written template.
    let tmp = path.with_extension(format!("{}.part", std::process::id()));
    let mut file = File::create_new(&tmp)?;
    if let Err(e) = file.write_all(&bytes).and_then(|_| fs::rename(&tmp, path)) {
        let _ = fs::remove_file(tmp);
        return Err(e.into());
    }
    Ok(text)
}

pub fn load() -> Result<String> {
    load_from(&cache_path()?).context("could not load the Vibe coding prompt")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_static_system_text_is_used() {
        let template =
            "header\n{% set vibe_block -%}\nLine 1\nLine 2\n{%- endset %}\n{{ messages }}";
        assert_eq!(block(template).unwrap(), "Line 1\nLine 2");
        assert!(block("unrelated").is_err());
        assert!(block("{% set vibe_block -%}\nincomplete").is_err());
        assert!(block("{% set vibe_block -%}\n \n{%- endset %}").is_err());
    }

    #[test]
    fn corrupt_template_is_rejected_before_rendering() {
        assert!(verified_text(b"truncated").is_err());
        let mut bytes = vec![b' '; SIZE];
        let fake = b"{% set vibe_block -%}\nwrong\n{%- endset %}";
        bytes[..fake.len()].copy_from_slice(fake);
        assert!(
            verified_text(&bytes)
                .unwrap_err()
                .to_string()
                .contains("SHA-256")
        );
    }
}
