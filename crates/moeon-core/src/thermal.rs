//! Read-only AMD temperature guard. Linux looks up hwmon by HIP PCI address.
//! Windows keeps the prefill fences but has no sensor-based control.
use anyhow::{Context, Result, ensure};
use moeon_hip::Device;
use serde::Serialize;
use std::{
    fs,
    path::PathBuf,
    thread,
    time::{Duration, Instant},
};

/// Total user and system CPU time across this process's threads.
/// Only sampled at benchmark boundaries and on explicit stats requests.
#[cfg(target_os = "linux")]
pub fn process_cpu_seconds() -> Option<f64> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the kernel writes a single timespec into local storage.
    let status = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) };
    (status == 0).then_some(time.tv_sec as f64 + time.tv_nsec as f64 * 1e-9)
}

/// Process CPU accounting is currently available only on Linux.
#[cfg(not(target_os = "linux"))]
pub fn process_cpu_seconds() -> Option<f64> {
    None
}

// Never silently accept a request for thermal protection we can't provide.
// In particular, keep a missing or failed Linux sensor a hard error.
#[cfg(windows)]
fn windows_thermal_settings() -> Result<()> {
    for key in ["MOEON_CPU_PACING", "MOEON_QUIET", "MOEON_ADAPTIVE_PACING"] {
        ensure!(
            std::env::var(key).as_deref() != Ok("1"),
            "{key}=1 requires Linux thermal monitoring. Unset {key} on Windows"
        );
    }
    for key in ["MOEON_CPU_TARGET_C", "MOEON_JUNCTION_C", "MOEON_VRAM_C"] {
        ensure!(
            std::env::var_os(key).is_none(),
            "{key} requires Linux thermal monitoring. Unset {key} on Windows"
        );
    }
    static NOTICE: std::sync::Once = std::sync::Once::new();
    NOTICE.call_once(|| {
        eprintln!("Windows: Moeon thermal monitoring, cooling pauses and temperature stops are unavailable.");
    });
    Ok(())
}

#[derive(Clone, Debug, Serialize)]
pub struct Sensor {
    pub name: String,
    pub current_c: f32,
    pub peak_c: f32,
    #[serde(skip)]
    path: PathBuf,
}

const DEFAULT_JUNCTION_C: u8 = 90;
const DEFAULT_VRAM_C: u8 = 83;

/// Effective hotspot pause thresholds at the last fan reading, and the
/// independent stop temperature for every monitored GPU sensor.
#[derive(Clone, Debug, Serialize)]
pub struct GpuPacing {
    junction_c: f32,
    prefill_junction_c: f32,
    vram_c: f32,
    stop_c: f32,
    /// Extra prefill checkpoints are enabled when the hotspot needs them.
    adaptive: bool,
}

impl GpuPacing {
    fn check(&self, name: &str, c: f32) -> Result<()> {
        ensure!(
            c > 0. && c < self.stop_c,
            "GPU thermal stop at {name} {c} °C"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct CpuPacing {
    target_c: f32,
    resume_below_c: f32,
    stop_c: f32,
}

impl CpuPacing {
    fn new(quiet: bool, setting: Option<&str>) -> Result<Self> {
        let (target_c, resume_below_c) = if quiet {
            (67., 66.)
        } else if let Some(value) = setting {
            let c = value
                .parse::<f32>()
                .context("MOEON_CPU_TARGET_C needs a temperature in Celsius")?;
            ensure!(
                (60.0..=85.0).contains(&c),
                "MOEON_CPU_TARGET_C needs a value from 60 to 85"
            );
            (c, c - 1.)
        } else {
            // Preserve the original pacing for launchers without a target.
            (69.5, 69.)
        };
        Ok(Self {
            target_c,
            resume_below_c,
            stop_c: 90.,
        })
    }

    fn check(&self, c: f32) -> Result<()> {
        ensure!(c > 0. && c < self.stop_c, "CPU thermal stop at {c} °C");
        Ok(())
    }
}

/// CPU inference also runs on hosts with no HIP device. Use the same
/// Ryzen controls and fail closed when monitoring is explicitly required.
pub(crate) struct CpuGuard {
    sensor: Option<Sensor>,
    pacing: CpuPacing,
    last: Option<Instant>,
}

impl CpuGuard {
    pub fn new() -> Result<Self> {
        #[cfg(windows)]
        windows_thermal_settings()?;
        let sensor = Monitor::cpu_sensor();
        let required = std::env::var("MOEON_CPU_PACING").as_deref() == Ok("1");
        ensure!(
            sensor.is_some() || !required,
            "MOEON_CPU_PACING requires the AMD k10temp sensor"
        );
        let quiet = std::env::var("MOEON_QUIET").as_deref() == Ok("1");
        let target = std::env::var("MOEON_CPU_TARGET_C").ok();
        let pacing = CpuPacing::new(
            quiet,
            target.as_deref().or_else(|| (!required).then_some("85")),
        )?;
        Ok(Self {
            sensor,
            pacing,
            last: None,
        })
    }

    pub fn poll(&mut self) -> Result<()> {
        let Some(s) = &self.sensor else { return Ok(()) };
        if self
            .last
            .is_some_and(|t| t.elapsed() < Duration::from_millis(40))
        {
            return Ok(());
        }
        let start = Instant::now();
        let mut limit = self.pacing.target_c;
        loop {
            let temp = fs::read_to_string(&s.path)?.trim().parse::<i32>()? as f32 / 1000.;
            self.pacing.check(temp)?;
            if temp < limit {
                break;
            }
            ensure!(
                start.elapsed() < Duration::from_secs(30),
                "CPU stayed hot during cooling pause"
            );
            limit = self.pacing.resume_below_c;
            thread::sleep(Duration::from_millis(10));
        }
        self.last = Some(Instant::now());
        Ok(())
    }
}

/// Attribute each pause once, to the reading that initiated it. A different
/// sensor can keep the card parked while waiting for the resume thresholds.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PauseSeconds {
    junction: f64,
    mem: f64,
    edge: f64,
    other_gpu: f64,
    cpu: f64,
    multiple: f64,
    quiet: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Trigger {
    Junction,
    Memory,
    Edge,
    OtherGpu,
    Cpu,
    Multiple,
    Quiet,
}

#[derive(Clone)]
pub struct Monitor {
    sensors: Vec<Sensor>,
    pub cpu: Option<Sensor>,
    cpu_pacing: CpuPacing,
    last_read: Instant,
    pub paused: Duration,
    pub pause_seconds: PauseSeconds,
    quiet: bool,
    adaptive: bool,
    junction_c: f32,
    vram_c: f32,
    fan: Option<PathBuf>,
    pub rpm: u32,
    pub peak_rpm: u32,
    resumed: Instant,
}
fn gpu_target(name: &str, setting: Option<&str>, maximum: u8) -> Result<f32> {
    let Some(value) = setting else {
        return Ok(f32::from(maximum));
    };
    let c = value
        .parse::<u8>()
        .with_context(|| format!("{name} needs an integer in Celsius"))?;
    ensure!(
        (65..=maximum).contains(&c),
        "{name} needs a value from 65 to {maximum}"
    );
    Ok(f32::from(c))
}
fn junction_target(setting: Option<&str>) -> Result<f32> {
    gpu_target("MOEON_JUNCTION_C", setting, DEFAULT_JUNCTION_C)
}
fn vram_target(setting: Option<&str>, sensors: &[Sensor]) -> Result<f32> {
    ensure!(
        setting.is_none() || sensors.iter().any(|s| s.name == "mem"),
        "MOEON_VRAM_C requires the GPU memory temperature sensor"
    );
    gpu_target("MOEON_VRAM_C", setting, DEFAULT_VRAM_C)
}
impl Monitor {
    #[cfg(windows)]
    fn gpu_sensors(_pci: &str) -> Result<Vec<Sensor>> {
        windows_thermal_settings()?;
        Ok(Vec::new())
    }
    #[cfg(not(windows))]
    fn gpu_sensors(pci: &str) -> Result<Vec<Sensor>> {
        let dir = PathBuf::from("/sys/bus/pci/devices")
            .join(pci)
            .join("hwmon");
        let mut sensors = vec![];
        for child in
            fs::read_dir(&dir).with_context(|| format!("GPU sensors at {}", dir.display()))?
        {
            let base = child?.path();
            for i in 1..=8 {
                let path = base.join(format!("temp{i}_input"));
                if !path.exists() {
                    continue;
                }
                let name = fs::read_to_string(base.join(format!("temp{i}_label")))
                    .map(|s| s.trim().to_owned())
                    .unwrap_or_else(|_| format!("temp{i}"));
                sensors.push(Sensor {
                    name,
                    path,
                    current_c: 0.,
                    peak_c: 0.,
                });
            }
        }
        ensure!(
            sensors.iter().any(|s| s.name == "junction"),
            "GPU hotspot reading required"
        );
        Ok(sensors)
    }
    pub fn new(pci: &str) -> Result<Self> {
        let sensors = Self::gpu_sensors(pci)?;
        let fan = sensors.first().map(|s| s.path.with_file_name("fan1_input"));
        let quiet = std::env::var("MOEON_QUIET").as_deref() == Ok("1");
        // Ryzen systems normally expose Tctl as k10temp/temp1_input.
        // Leave quiet mode usable on hosts without this driver.
        let cpu = if std::env::var("MOEON_CPU_PACING").as_deref() == Ok("1") {
            Some(Self::cpu_sensor().context("MOEON_CPU_PACING requires the AMD k10temp sensor")?)
        } else if quiet {
            Self::cpu_sensor()
        } else {
            None
        };
        let junction_c = junction_target(std::env::var("MOEON_JUNCTION_C").ok().as_deref())?;
        let vram_c = vram_target(std::env::var("MOEON_VRAM_C").ok().as_deref(), &sensors)?;
        let cpu_pacing =
            CpuPacing::new(quiet, std::env::var("MOEON_CPU_TARGET_C").ok().as_deref())?;
        let mut monitor = Self {
            quiet,
            adaptive: std::env::var("MOEON_ADAPTIVE_PACING").as_deref() == Ok("1"),
            junction_c,
            vram_c,
            cpu,
            cpu_pacing,
            fan,
            rpm: 0,
            peak_rpm: 0,
            resumed: Instant::now(),
            sensors,
            last_read: Instant::now(),
            paused: Duration::ZERO,
            pause_seconds: PauseSeconds::default(),
        };
        monitor.read()?;
        Ok(monitor)
    }
    fn cpu_sensor() -> Option<Sensor> {
        if cfg!(windows) {
            return None;
        }
        let sys = fs::read_dir("/sys/class/hwmon").ok()?;
        sys.flatten().find_map(|dir| {
            let p = dir.path();
            let name = fs::read_to_string(p.join("name")).ok()?;
            let path = p.join("temp1_input");
            (name.trim() == "k10temp" && path.is_file()).then(|| Sensor {
                name: "cpu".into(),
                path,
                current_c: 0.,
                peak_c: 0.,
            })
        })
    }
    pub fn sensors(&self) -> &[Sensor] {
        &self.sensors
    }
    pub fn monitored(&self) -> bool {
        !self.sensors.is_empty()
    }
    pub fn gpu_pacing(&self) -> Option<GpuPacing> {
        self.monitored().then(|| self.limits())
    }
    fn limits(&self) -> GpuPacing {
        // Keep the existing 3 °C margin for lower targets. Longer dispatches
        // need extra headroom at the new 90 °C default.
        let prefill = (self.junction_c - 3.).min(86.);
        let (junction_c, prefill_junction_c) = if self.quiet {
            (69., 69.)
        } else if self.rpm == 0 {
            // Allow automatic fans to start. A missing reading also maps to zero.
            (self.junction_c.min(74.), prefill.min(72.))
        } else {
            (self.junction_c, prefill)
        };
        GpuPacing {
            junction_c,
            prefill_junction_c,
            vram_c: if self.quiet {
                self.vram_c.min(72.)
            } else {
                self.vram_c
            },
            stop_c: 95.,
            adaptive: self.adaptive && !self.quiet && !moeon_hip::FP32,
        }
    }
    /// Long expert and attention dispatches can leave several sample
    /// intervals between fences. Tighten the queue while the fans start
    /// or the last hotspot reading is close to the effective limit.
    pub(crate) fn extra_prefill_checks(&self) -> bool {
        let gpu = self.limits();
        gpu.adaptive
            && (self.rpm == 0
                || self
                    .sensors
                    .iter()
                    .any(|s| s.name == "junction" && s.current_c >= gpu.prefill_junction_c - 6.))
    }
    pub fn cpu_pacing(&self) -> Option<&CpuPacing> {
        self.cpu.as_ref().map(|_| &self.cpu_pacing)
    }
    pub fn is_quiet(&self) -> bool {
        self.quiet
    }
    pub fn read(&mut self) -> Result<f32> {
        let mut high = 0f32;
        let gpu = self.limits();
        for sensor in &mut self.sensors {
            let v = fs::read_to_string(&sensor.path)?.trim().parse::<i32>()? as f32 / 1000.;
            gpu.check(&sensor.name, v)?;
            sensor.current_c = v;
            sensor.peak_c = sensor.peak_c.max(v);
            high = high.max(v);
        }
        if let Some(s) = &mut self.cpu {
            let v = fs::read_to_string(&s.path)?.trim().parse::<i32>()? as f32 / 1000.;
            self.cpu_pacing.check(v)?;
            s.current_c = v;
            s.peak_c = s.peak_c.max(v);
        }
        self.rpm = self
            .fan
            .as_ref()
            .and_then(|path| fs::read_to_string(path).ok())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or_default();
        self.peak_rpm = self.peak_rpm.max(self.rpm);
        self.last_read = Instant::now();
        Ok(high)
    }
    pub fn poll(&mut self, d: &Device) -> Result<()> {
        self.pace(d, false)
    }
    fn should_pause(&self, large: bool, margin: f32) -> bool {
        self.trigger(large, margin).is_some()
    }
    fn trigger(&self, large: bool, margin: f32) -> Option<Trigger> {
        let gpu = self.limits();
        let cpu_limit = if margin > 0. {
            self.cpu_pacing.resume_below_c
        } else {
            self.cpu_pacing.target_c
        };
        let mut cause = self
            .cpu
            .as_ref()
            .filter(|s| s.current_c >= cpu_limit)
            .map(|_| Trigger::Cpu);
        for s in &self.sensors {
            let (threshold, sensor) = match s.name.as_str() {
                "junction" if large => (gpu.prefill_junction_c, Trigger::Junction),
                "junction" => (gpu.junction_c, Trigger::Junction),
                "edge" => (if self.quiet { 57. } else { 76. }, Trigger::Edge),
                "mem" => (gpu.vram_c, Trigger::Memory),
                _ => (76., Trigger::OtherGpu),
            };
            if s.current_c >= threshold - margin {
                if cause.is_some() {
                    return Some(Trigger::Multiple);
                }
                cause = Some(sensor);
            }
        }
        cause
    }

    fn record_pause(&mut self, trigger: Trigger, elapsed: Duration) {
        self.paused += elapsed;
        let s = &mut self.pause_seconds;
        let bucket = match trigger {
            Trigger::Junction => &mut s.junction,
            Trigger::Memory => &mut s.mem,
            Trigger::Edge => &mut s.edge,
            Trigger::OtherGpu => &mut s.other_gpu,
            Trigger::Cpu => &mut s.cpu,
            Trigger::Multiple => &mut s.multiple,
            Trigger::Quiet => &mut s.quiet,
        };
        *bucket += elapsed.as_secs_f64();
    }
    // Increase cooling gradually near any thermal limit. The
    // separate RPM term keeps a warm heatsink from oscillating between
    // short bursts and long rests when the junction cools quickly.
    fn cooling_ratio(&self, large: bool) -> f64 {
        let thermal: f64 = if self.should_pause(large, 1.) {
            1.05
        } else if self.should_pause(large, 2.) {
            0.65
        } else if self.should_pause(large, 3.) {
            0.36
        } else if self.should_pause(large, 4.) {
            0.20
        } else if self.should_pause(large, 5.) {
            0.09
        } else if large {
            0.06
        } else {
            0.02
        };
        let fan = match self.rpm {
            1150.. => 1.8,
            1050.. => 1.0,
            950.. => 0.65,
            850.. => 0.35,
            _ => 0.,
        };
        let cpu = match self.cpu.as_ref().map(|s| s.current_c) {
            Some(t) if t >= 66. => 1.05,
            Some(t) if t >= 65. => 0.65,
            Some(t) if t >= 64. => 0.35,
            _ => 0.,
        };
        thermal.max(fan).max(cpu)
    }

    fn sample_due(&self, large: bool, now: Instant) -> bool {
        let interval_ms = if large || self.rpm == 0 { 5 } else { 15 };
        self.quiet
            || now.duration_since(self.last_read) >= Duration::from_millis(interval_ms)
            || (large && (moeon_hip::FP32 || self.should_pause(true, 0.)))
    }

    fn must_drain_prefill(&self) -> bool {
        self.quiet || moeon_hip::FP32 || (self.monitored() && self.rpm == 0)
    }

    /// The host can enqueue a full layer before a sensor reading expires.
    /// In normal active-fan prefill, pipeline a ping-pong fence so at most
    /// one checkpoint stays queued without draining the GPU or hiding sysfs
    /// reads behind an idle stream. Quiet, FP32 and zero-RPM ramp still park.
    pub fn pace(&mut self, d: &Device, large: bool) -> Result<()> {
        if large {
            if self.must_drain_prefill() {
                d.stream.park()?;
            } else {
                d.stream.pace_fence()?;
            }
        } else if self.quiet {
            d.sync()?;
        }
        if !self.monitored() || !self.sample_due(large, Instant::now()) {
            return Ok(());
        }
        self.read()?;
        if self.quiet {
            // Give cooling time proportional to the last work interval.
            // Idle gaps between user requests must never count as work.
            let active = self.resumed.elapsed().min(Duration::from_millis(80));
            let ratio = self.cooling_ratio(large);
            let before = Instant::now();
            let pause = active.mul_f64(ratio);
            if pause >= Duration::from_micros(150) {
                thread::sleep(pause);
            }
            self.record_pause(Trigger::Quiet, before.elapsed());
            self.resumed = Instant::now();
            if pause >= Duration::from_millis(5) {
                self.read()?;
            }
        }
        let Some(trigger) = self.trigger(large, 0.) else {
            return Ok(());
        };
        d.sync()?;
        let start = Instant::now();
        self.read()?;
        while self.should_pause(large, 1.) {
            ensure!(
                start.elapsed() < Duration::from_secs(30),
                "temperature stayed high during the cooling pause"
            );
            thread::sleep(Duration::from_millis(4));
            self.read()?;
        }
        self.record_pause(trigger, start.elapsed());
        self.resumed = Instant::now();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn process_cpu_time_is_monotonic() {
        let start = process_cpu_seconds().unwrap();
        let end = process_cpu_seconds().unwrap();
        assert!(start.is_finite() && start >= 0.);
        assert!(end.is_finite() && end >= start);
    }

    fn sensor(name: &str, t: f32) -> Sensor {
        Sensor {
            name: name.into(),
            current_c: t,
            peak_c: t,
            path: PathBuf::new(),
        }
    }
    #[test]
    fn pacing_target_has_a_bounded_range() {
        assert_eq!(junction_target(None).unwrap(), 90.);
        for c in 65..=90 {
            assert_eq!(junction_target(Some(&c.to_string())).unwrap(), c as f32);
        }
        for setting in ["64", "91", "95", "90.5", "-1", "bad", "NaN", ""] {
            assert!(junction_target(Some(setting)).is_err());
        }
    }
    fn monitor(quiet: bool, target: Option<&str>) -> Monitor {
        Monitor {
            quiet,
            adaptive: false,
            cpu_pacing: CpuPacing::new(quiet, target).unwrap(),
            junction_c: junction_target(None).unwrap(),
            vram_c: f32::from(DEFAULT_VRAM_C),
            sensors: vec![
                sensor("junction", 59.),
                sensor("mem", 60.),
                sensor("edge", 49.),
            ],
            cpu: None,
            last_read: Instant::now(),
            resumed: Instant::now(),
            fan: None,
            rpm: 0,
            peak_rpm: 0,
            paused: Duration::ZERO,
            pause_seconds: PauseSeconds::default(),
        }
    }

    #[test]
    fn no_sensors_means_no_thermal_limits_or_fan_startup_wait() {
        let mut m = monitor(false, None);
        m.sensors.clear();
        assert!(!m.monitored());
        assert!(m.gpu_pacing().is_none());
        assert!(m.cpu_pacing().is_none());
        assert!(!m.extra_prefill_checks());
        assert_eq!(m.must_drain_prefill(), moeon_hip::FP32);
    }

    #[test]
    fn platform_sensor_policy() {
        let m = Monitor::new("moeon-missing-device");
        if cfg!(windows) {
            assert!(!m.unwrap().monitored());
        } else {
            assert!(m.is_err());
        }
    }

    #[test]
    fn vram_target_can_only_lower_the_memory_limits() {
        let mut m = monitor(false, None);
        assert_eq!(vram_target(None, &[]).unwrap(), 83.);
        assert!(vram_target(Some("80"), &m.sensors[..1]).is_err());
        for bad in ["64", "84", "95", "80.5", "-1", "", "invalid"] {
            assert!(vram_target(Some(bad), &m.sensors).is_err());
        }
        for c in 65_u8..=83 {
            m.vram_c = vram_target(Some(&c.to_string()), &m.sensors).unwrap();
            for quiet in [false, true] {
                m.quiet = quiet;
                let target = f32::from(if quiet { c.min(72) } else { c });
                assert_eq!(m.gpu_pacing().unwrap().vram_c, target);
                assert_eq!(m.gpu_pacing().unwrap().stop_c, 95.);
                for large in [false, true] {
                    m.sensors[1].current_c = target;
                    assert!(m.should_pause(large, 0.));
                    m.sensors[1].current_c = target - 1.;
                    assert!(!m.should_pause(large, 0.));
                    assert!(m.should_pause(large, 1.));
                    m.sensors[1].current_c -= 0.125;
                    assert!(!m.should_pause(large, 1.));
                }
            }
        }
    }

    #[test]
    fn adaptive_checkpoints_follow_fan_and_hotspot_without_changing_limits() {
        let mut m = monitor(false, None);
        assert!(!m.extra_prefill_checks());
        m.adaptive = true;
        assert_eq!(m.extra_prefill_checks(), !moeon_hip::FP32);
        m.rpm = 900;
        for (target, prefill) in [(90., 86.), (84., 81.), (65., 62.)] {
            m.junction_c = target;
            m.sensors[0].current_c = prefill - 6.001;
            assert!(!m.extra_prefill_checks());
            m.sensors[0].current_c = prefill - 6.;
            assert_eq!(m.extra_prefill_checks(), !moeon_hip::FP32);
            assert!(!m.should_pause(true, 0.));
            m.sensors[0].current_c = prefill;
            assert!(m.should_pause(true, 0.));
            assert!(!m.should_pause(false, 0.));
            assert_eq!(m.gpu_pacing().unwrap().stop_c, 95.);
        }
        m.quiet = true;
        m.rpm = 0;
        assert!(!m.gpu_pacing().unwrap().adaptive);
        assert!(!m.extra_prefill_checks());
        assert!(m.must_drain_prefill());
    }

    #[test]
    fn hotspot_pause_and_resume_follow_fan_state_and_batch_size() {
        for (quiet, rpm, setting, small, prefill) in [
            (false, 800, None, 90., 86.),
            (false, 800, Some("90"), 90., 86.),
            (false, 800, Some("89"), 89., 86.),
            (false, 800, Some("84"), 84., 81.),
            (false, 0, None, 74., 72.),
            (false, 0, Some("65"), 65., 62.),
            (true, 800, None, 69., 69.),
            (true, 0, None, 69., 69.),
        ] {
            let mut m = monitor(quiet, None);
            m.rpm = rpm;
            m.junction_c = junction_target(setting).unwrap();
            for (large, pause) in [(false, small), (true, prefill)] {
                for margin in [0., 1.] {
                    m.sensors[0].current_c = pause - margin;
                    assert!(m.should_pause(large, margin));
                    m.sensors[0].current_c -= 0.001;
                    assert!(!m.should_pause(large, margin));
                }
            }
        }
    }

    #[test]
    fn gpu_and_cpu_stops_are_independent_of_pacing() {
        for quiet in [false, true] {
            let mut m = monitor(quiet, Some("85"));
            for rpm in [0, 800] {
                m.rpm = rpm;
                let gpu = m.gpu_pacing().unwrap();
                for sensor in &m.sensors {
                    assert!(gpu.check(&sensor.name, 90.).is_ok());
                    assert!(gpu.check(&sensor.name, 94.999).is_ok());
                    for c in [0., -1., 95., 95.001, f32::NAN] {
                        assert!(gpu.check(&sensor.name, c).is_err());
                    }
                }
                assert!(m.cpu_pacing.check(90.).is_err());
            }
        }
    }

    #[test]
    fn prefill_bounds_the_queue_between_sensor_reads() {
        let mut m = monitor(false, None);
        let now = m.last_read;
        // A stopped fan or a quiet profile always requires a full stream drain.
        assert!(m.must_drain_prefill());
        assert!(m.sample_due(false, now + Duration::from_millis(5)));
        m.rpm = 800;
        if !moeon_hip::FP32 {
            assert!(!m.must_drain_prefill());
            assert!(!m.sample_due(true, now + Duration::from_millis(4)));
        }
        assert!(m.sample_due(true, now + Duration::from_millis(5)));
        assert!(!m.sample_due(false, now + Duration::from_millis(14)));
        assert!(m.sample_due(false, now + Duration::from_millis(15)));
        // A sample taken during decode can already exceed the prefill limit.
        m.sensors[0].current_c = 86.;
        assert!(m.sample_due(true, now));
        assert!(!m.sample_due(false, now));
        m = monitor(true, None);
        m.rpm = 800;
        assert!(m.must_drain_prefill());
        assert!(m.sample_due(false, m.last_read));
    }

    #[test]
    fn cpu_target_is_bounded_and_cannot_change_the_stop() {
        for value in ["59.9", "85.1", "88", "90", "NaN", "inf", "-1", "bad", ""] {
            assert!(CpuPacing::new(false, Some(value)).is_err());
        }
        for value in [None, Some("60"), Some("72.5"), Some("75"), Some("85")] {
            let pacing = CpuPacing::new(false, value).unwrap();
            assert!(pacing.check(89.999).is_ok());
            for c in [0., -1., 90., 90.001, f32::NAN] {
                assert!(pacing.check(c).is_err());
            }
        }
    }

    #[test]
    fn cpu_pause_and_resume_use_separate_boundaries() {
        for (quiet, target, pause, resume) in [
            (false, Some("85"), 85., 84.),
            (false, Some("75"), 75., 74.),
            (false, Some("72.5"), 72.5, 71.5),
            (false, None, 69.5, 69.),
            (true, Some("85"), 67., 66.),
        ] {
            let mut m = monitor(quiet, target);
            assert!(m.cpu_pacing().is_none());
            for large in [false, true] {
                m.cpu = Some(sensor("cpu", pause));
                assert!(m.should_pause(large, 0.));
                m.cpu = Some(sensor("cpu", pause - 0.125));
                assert!(!m.should_pause(large, 0.));
                m.cpu = Some(sensor("cpu", resume));
                assert!(m.should_pause(large, 1.));
                m.cpu = Some(sensor("cpu", resume - 0.125));
                assert!(!m.should_pause(large, 1.));
            }
        }
    }

    #[test]
    fn a_cooling_pause_requires_both_cpu_and_gpu_to_cool() {
        let mut m = monitor(false, Some("85"));
        m.junction_c = 84.;
        m.rpm = 750;
        m.cpu = Some(sensor("cpu", 85.));
        assert!(m.should_pause(false, 0.));
        m.cpu = Some(sensor("cpu", 84.));
        assert!(m.should_pause(false, 1.));
        m.cpu = Some(sensor("cpu", 83.875));
        m.sensors[0].current_c = 83.;
        assert!(m.should_pause(false, 1.));
        m.sensors[0].current_c = 82.;
        assert!(!m.should_pause(false, 1.));
    }

    #[test]
    fn pause_time_is_counted_once_even_when_two_limits_are_reached() {
        let mut m = monitor(false, Some("85"));
        m.rpm = 1000;
        m.sensors[0].current_c = 86.;
        assert_eq!(m.trigger(false, 0.), None);
        assert_eq!(m.trigger(true, 0.), Some(Trigger::Junction));
        m.sensors[1].current_c = 83.;
        assert_eq!(m.trigger(false, 0.), Some(Trigger::Memory));
        assert_eq!(m.trigger(true, 0.), Some(Trigger::Multiple));
        m.record_pause(m.trigger(true, 0.).unwrap(), Duration::from_secs(2));
        m.record_pause(m.trigger(false, 0.).unwrap(), Duration::from_millis(500));
        m.cpu = Some(sensor("cpu", 85.));
        assert_eq!(m.trigger(false, 0.), Some(Trigger::Multiple));
        m.sensors[1].current_c = 81.;
        assert_eq!(m.trigger(false, 0.), Some(Trigger::Cpu));
        m.record_pause(Trigger::Cpu, Duration::from_secs(1));
        m.record_pause(Trigger::Quiet, Duration::from_secs(3));
        assert_eq!(m.paused, Duration::from_millis(6500));
        let s = &m.pause_seconds;
        assert_eq!((s.multiple, s.mem, s.cpu, s.quiet), (2., 0.5, 1., 3.));
        assert_eq!((s.junction, s.edge, s.other_gpu), (0., 0., 0.));
    }

    #[test]
    fn edge_memory_and_unknown_gpu_sensors_keep_their_own_limits() {
        for quiet in [false, true] {
            let mut m = monitor(quiet, None);
            m.sensors.push(sensor("temp4", 55.));
            for (index, threshold, trigger) in [
                (1, if quiet { 72. } else { 83. }, Trigger::Memory),
                (2, if quiet { 57. } else { 76. }, Trigger::Edge),
                (3, 76., Trigger::OtherGpu),
            ] {
                for margin in [0., 1.] {
                    m.sensors[index].current_c = threshold - margin;
                    assert_eq!(m.trigger(false, margin), Some(trigger));
                    m.sensors[index].current_c -= 0.125;
                    assert_eq!(m.trigger(true, margin), None);
                }
                m.sensors[index].current_c = 50.;
            }
        }
    }

    #[test]
    fn cooling_increases_with_heat_or_fan_speed() {
        let mut m = monitor(true, None);
        let mut last = m.cooling_ratio(false);
        for t in 60..=68 {
            m.sensors[0].current_c = t as f32;
            let v = m.cooling_ratio(false);
            assert!(v >= last);
            assert!(!m.should_pause(false, 0.));
            last = v;
        }
        m.sensors[0].current_c = 69.;
        assert!(m.should_pause(false, 0.));
        m.sensors[0].current_c = 60.;
        m.sensors[1].current_c = 70.;
        assert!(m.cooling_ratio(false) >= 0.65);
        m.sensors[1].current_c = 60.;
        m.cpu = Some(sensor("cpu", 66.));
        assert!(m.cooling_ratio(false) >= 1.);
        m = monitor(true, None);
        for rpm in [800, 850, 950, 1050, 1150] {
            let prev = m.cooling_ratio(false);
            m.rpm = rpm;
            assert!(m.cooling_ratio(false) >= prev);
        }
        assert!(m.cooling_ratio(false) >= 1.8);
    }
}
