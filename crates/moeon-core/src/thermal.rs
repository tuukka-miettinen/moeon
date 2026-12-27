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

#[derive(Clone, Debug, Serialize)]
pub struct Sensor {
    pub name: String,
    pub current_c: f32,
    pub peak_c: f32,
    #[serde(skip)]
    path: PathBuf,
}
#[derive(Clone)]
pub struct Monitor {
    sensors: Vec<Sensor>,
    pub cpu: Option<Sensor>,
    deadline: Instant,
    pub paused: Duration,
    quiet: bool,
    fan: PathBuf,
    pub rpm: u32,
    pub peak_rpm: u32,
    resumed: Instant,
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
        let cpu = if quiet { Self::cpu_sensor() } else { None };
        let mut monitor = Self {
            quiet,
            cpu,
            fan,
            rpm: 0,
            peak_rpm: 0,
            resumed: Instant::now(),
            sensors,
            deadline: Instant::now(),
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
            ensure!(v > 0. && v < 80., "CPU thermal stop at {v} °C");
            s.current_c = v;
            s.peak_c = s.peak_c.max(v);
        }
        self.rpm = fs::read_to_string(&self.fan)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or_default();
        self.peak_rpm = self.peak_rpm.max(self.rpm);
        self.deadline = Instant::now() + Duration::from_millis(if self.quiet { 9 } else { 15 });
        Ok(high)
    }
    pub fn poll(&mut self, d: &Device) -> Result<()> {
        self.pace(d, false)
    }
    fn should_pause(&self, large: bool, margin: f32) -> bool {
        self.cpu
            .as_ref()
            .is_some_and(|s| s.current_c >= 67. - margin.min(1.))
            || self.sensors.iter().any(|s| {
                let threshold = match s.name.as_str() {
                    "junction" if self.quiet => 69.,
                    "edge" if self.quiet => 57.,
                    "mem" if self.quiet => 72.,
                    "junction" if large => 76.,
                    "junction" => 79.,
                    "mem" => 83.,
                    _ => 76.,
                };
                s.current_c >= threshold - margin
            })
    }
    /// Long prefill dispatches can last longer than the sampling interval.
    /// Drain pending work between such blocks to bound thermal overshoot.
    pub fn pace(&mut self, d: &Device, large: bool) -> Result<()> {
        if large && self.quiet {
            d.stream.rest()?;
        } else if large {
            d.sync()?;
        } else if Instant::now() < self.deadline {
            return Ok(());
        }
        if self.quiet && !large {
            d.sync()?;
        }
        self.read()?;
        if self.quiet {
            // Give cooling time proportional to the last work interval.
            // Idle gaps between user requests must never count as work.
            let active = self.resumed.elapsed().min(Duration::from_millis(80));
            let ratio = if self.rpm >= 1150 {
                1.8
            } else if self.should_pause(large, 2.) {
                0.95
            } else if self.should_pause(large, 5.) {
                0.45
            } else {
                0.12
            };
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
