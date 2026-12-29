//! Read-only AMD Linux temperature guard. Never set fan speed or power limits.
//! Use the PCI address returned by HIP so card enumeration order does not matter.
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

#[derive(Clone, Debug, Serialize)]
pub struct Sensor {
    pub name: String,
    pub current_c: f32,
    pub peak_c: f32,
    #[serde(skip)]
    path: PathBuf,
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

#[derive(Clone)]
pub struct Monitor {
    sensors: Vec<Sensor>,
    pub cpu: Option<Sensor>,
    cpu_pacing: CpuPacing,
    last_read: Instant,
    pending_large: bool,
    pub paused: Duration,
    quiet: bool,
    junction_c: f32,
    fan: PathBuf,
    pub rpm: u32,
    pub peak_rpm: u32,
    resumed: Instant,
}
fn junction_target(setting: Option<&str>) -> Result<f32> {
    let Some(value) = setting else { return Ok(79.) };
    let c = value
        .parse::<u8>()
        .context("MOEON_JUNCTION_C needs an integer in Celsius")?;
    ensure!(
        (65..=85).contains(&c),
        "MOEON_JUNCTION_C needs a value from 65 to 85"
    );
    Ok(f32::from(c))
}
impl Monitor {
    pub fn new(pci: &str) -> Result<Self> {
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
        let fan = sensors[0].path.with_file_name("fan1_input");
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
        // Leave extra margin for long dispatches. The independent 90 °C
        // read limit and the quiet profile do not depend on this setting.
        let junction_c = junction_target(std::env::var("MOEON_JUNCTION_C").ok().as_deref())?;
        let cpu_pacing =
            CpuPacing::new(quiet, std::env::var("MOEON_CPU_TARGET_C").ok().as_deref())?;
        let mut monitor = Self {
            quiet,
            junction_c,
            cpu,
            cpu_pacing,
            fan,
            rpm: 0,
            peak_rpm: 0,
            resumed: Instant::now(),
            sensors,
            last_read: Instant::now(),
            pending_large: false,
            paused: Duration::ZERO,
        };
        monitor.read()?;
        Ok(monitor)
    }
    fn cpu_sensor() -> Option<Sensor> {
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
    pub fn cpu_pacing(&self) -> Option<&CpuPacing> {
        self.cpu.as_ref().map(|_| &self.cpu_pacing)
    }
    pub fn read(&mut self) -> Result<f32> {
        let mut high = 0f32;
        for sensor in &mut self.sensors {
            let v = fs::read_to_string(&sensor.path)?.trim().parse::<i32>()? as f32 / 1000.;
            ensure!(v > 0. && v < 90., "thermal stop at {} {v} °C", sensor.name);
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
        self.rpm = fs::read_to_string(&self.fan)
            .ok()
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
        let cpu_limit = if margin > 0. {
            self.cpu_pacing.resume_below_c
        } else {
            self.cpu_pacing.target_c
        };
        self.cpu.as_ref().is_some_and(|s| s.current_c >= cpu_limit)
            || self.sensors.iter().any(|s| {
                let threshold = match s.name.as_str() {
                    "junction" if self.quiet => 69.,
                    "edge" if self.quiet => 57.,
                    "mem" if self.quiet => 72.,
                    // Automatic fans can be stationary after an idle period.
                    // Ramp up on a lower budget until the tachometer reports
                    // rotation. A missing reading keeps the same margin.
                    "junction" if self.rpm == 0 && large => (self.junction_c - 3.).min(72.),
                    "junction" if self.rpm == 0 => self.junction_c.min(74.),
                    "junction" if large => self.junction_c - 3.,
                    "junction" => self.junction_c,
                    "mem" => 83.,
                    _ => 76.,
                };
                s.current_c >= threshold - margin
            })
    }
    // Increase cooling gradually as we approach any thermal limit. The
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

    fn park_prefill(&mut self, now: Instant) -> bool {
        let park = self.pending_large || self.rpm == 0 || self.sample_due(true, now);
        self.pending_large = !park;
        park
    }

    /// The host can enqueue a full layer before a sensor reading expires.
    /// Wait at least every second large checkpoint so queued work can't
    /// delay a cooling pause. Check the sample age again after the wait.
    pub fn pace(&mut self, d: &Device, large: bool) -> Result<()> {
        if large {
            if !self.park_prefill(Instant::now()) {
                return Ok(());
            }
            d.stream.park()?;
        } else if self.quiet {
            d.sync()?;
        }
        if !self.sample_due(large, Instant::now()) {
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
            self.paused += before.elapsed();
            self.resumed = Instant::now();
            if pause >= Duration::from_millis(5) {
                self.read()?;
            }
        }
        if !self.should_pause(large, 0.) {
            return Ok(());
        }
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
        self.paused += start.elapsed();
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
        assert_eq!(junction_target(None).unwrap(), 79.);
        assert_eq!(junction_target(Some("85")).unwrap(), 85.);
        for setting in ["64", "86", "90", "-1", "bad", "NaN", ""] {
            assert!(junction_target(Some(setting)).is_err());
        }
    }
    fn monitor(quiet: bool, target: Option<&str>) -> Monitor {
        Monitor {
            quiet,
            cpu_pacing: CpuPacing::new(quiet, target).unwrap(),
            junction_c: 79.,
            sensors: vec![
                sensor("junction", 59.),
                sensor("mem", 60.),
                sensor("edge", 49.),
            ],
            cpu: None,
            last_read: Instant::now(),
            pending_large: false,
            resumed: Instant::now(),
            fan: PathBuf::new(),
            rpm: 0,
            peak_rpm: 0,
            paused: Duration::ZERO,
        }
    }

    #[test]
    fn prefill_bounds_the_queue_between_sensor_reads() {
        let mut m = monitor(false, None);
        let now = m.last_read;
        // A stopped fan or a quiet profile always requires a stream wait.
        assert!(m.park_prefill(now));
        assert!(m.park_prefill(now));
        assert!(m.sample_due(false, now + Duration::from_millis(5)));
        m.rpm = 800;
        if !moeon_hip::FP32 {
            assert!(!m.park_prefill(now));
            assert!(m.park_prefill(now));
            assert!(!m.sample_due(true, now + Duration::from_millis(4)));
        }
        assert!(m.park_prefill(now + Duration::from_millis(5)));
        assert!(m.sample_due(true, now + Duration::from_millis(5)));
        assert!(!m.sample_due(false, now + Duration::from_millis(14)));
        assert!(m.sample_due(false, now + Duration::from_millis(15)));
        // A sample taken during decode can already exceed the prefill limit.
        m.sensors[0].current_c = m.junction_c - 3.;
        assert!(m.park_prefill(now));
        assert!(m.sample_due(true, now));
        assert!(!m.sample_due(false, now));
        m = monitor(true, None);
        m.rpm = 800;
        assert!(m.park_prefill(m.last_read));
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
        m = monitor(false, None);
        assert!(!m.should_pause(false, 0.));
        m.junction_c = 85.;
        m.rpm = 0;
        m.sensors[0].current_c = 72.;
        assert!(m.should_pause(true, 0.));
        assert!(!m.should_pause(false, 0.));
        m.sensors[0].current_c = 74.;
        assert!(m.should_pause(false, 0.));
        m.rpm = 450;
        m.sensors[0].current_c = 82.;
        assert!(m.should_pause(true, 0.));
        assert!(!m.should_pause(false, 0.));
        m.sensors[0].current_c = 85.;
        assert!(m.should_pause(false, 0.));
        m = monitor(true, None);
        for rpm in [800, 850, 950, 1050, 1150] {
            let prev = m.cooling_ratio(false);
            m.rpm = rpm;
            assert!(m.cooling_ratio(false) >= prev);
        }
        assert!(m.cooling_ratio(false) >= 1.8);
    }
}
