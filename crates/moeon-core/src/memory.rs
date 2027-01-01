//! Available physical memory before committing large, page-locked weights.

#[cfg(target_os = "linux")]
pub(crate) fn available_ram() -> Option<usize> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib = info.lines().find_map(|s| s.strip_prefix("MemAvailable:"))?;
    kib.split_ascii_whitespace()
        .next()?
        .parse::<usize>()
        .ok()?
        .checked_mul(1024)
}

#[cfg(windows)]
pub(crate) fn available_ram() -> Option<usize> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: status is writable, correctly sized and lives through the call.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0).then_some(status.ullAvailPhys as usize)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) fn available_ram() -> Option<usize> {
    None
}

#[cfg(all(test, windows))]
#[test]
fn physical_ram_is_reported_in_bytes() {
    assert!(available_ram().is_some_and(|bytes| bytes > 1024 * 1024));
}
