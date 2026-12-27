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
pub struct Monitor {
    sensors: Vec<Sensor>,
    deadline: Instant,
    pub paused: Duration,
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
        let mut monitor = Self {
            sensors,
            deadline: Instant::now(),
            paused: Duration::ZERO,
        };
        monitor.read()?;
        Ok(monitor)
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
        self.deadline = Instant::now() + Duration::from_millis(40);
        Ok(high)
    }
    pub fn poll(&mut self, d: &Device) -> Result<()> {
        if Instant::now() < self.deadline || self.read()? < 81. {
            return Ok(());
        }
        d.sync()?;
        let start = Instant::now();
        while self.read()? > 79. {
            ensure!(
                start.elapsed() < Duration::from_secs(30),
                "GPU did not cool down"
            );
            thread::sleep(Duration::from_millis(12));
        }
        self.paused += start.elapsed();
        Ok(())
    }
}
