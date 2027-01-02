//! Single-device HIP backend. Buffers, streams and the module share one
//! runtime handle. Keep them on the thread that selected the device.
use anyhow::{Context, Result, bail, ensure};
use bytemuck::Pod;
use libloading::Library;
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    env,
    ffi::{CStr, CString, OsString, c_char, c_int, c_void},
    fmt,
    path::{Path, PathBuf},
    ptr,
    rc::Rc,
};

/// Keep intermediate activations and attention history in FP32 on the GPU.
/// This is a property of the compiled kernels, including their page layout.
pub const FP32: bool = cfg!(feature = "fp32");
pub const KV_BYTES: usize = if FP32 { 4 } else { 2 };

type Handle = *mut c_void;
type Code = c_int;
type Addr = u64;
static HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gfx1100.hsaco"));

fn runtime_paths(specified: Option<OsString>, sdk: Option<OsString>) -> Vec<PathBuf> {
    if let Some(path) = specified {
        return vec![path.into()];
    }
    if cfg!(windows) {
        let name = "amdhip64_7.dll";
        let mut paths = vec![PathBuf::from(name)];
        if let Some(root) = sdk.map(PathBuf::from).filter(|p| p.is_absolute()) {
            paths.push(root.join("bin").join(name));
        }
        paths
    } else {
        vec!["libamdhip64.so.7".into(), "libamdhip64.so".into()]
    }
}

unsafe fn open_runtime(path: &Path) -> Result<Library, libloading::Error> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{
            self, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
        };
        // Avoid searching the caller's working directory. When given an
        // absolute DLL, also resolve its companion libraries alongside it.
        let mut flags = LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        if path.is_absolute() {
            flags |= LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR;
        }
        unsafe { windows::Library::load_with_flags(path, flags).map(Into::into) }
    }
    #[cfg(not(windows))]
    unsafe {
        Library::new(path)
    }
}

fn load_library() -> Result<(Library, PathBuf)> {
    let mut errors = Vec::new();
    for path in runtime_paths(env::var_os("MOEON_HIP"), env::var_os("HIP_PATH")) {
        // SAFETY: trust the installed HIP runtime or the operator's override.
        match unsafe { open_runtime(&path) } {
            Ok(lib) => return Ok((lib, path)),
            Err(e) => errors.push(format!("{}: {:#}", path.display(), anyhow::Error::from(e))),
        }
    }
    bail!(
        "cannot load HIP (set MOEON_HIP if needed): {}",
        errors.join(", ")
    )
}

macro_rules! runtime {
    ($($name:ident($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Runtime {
            $($name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
            _lib: Library,
        }
        impl Runtime {
            fn load() -> Result<Rc<Self>> {
                let (lib, path) = load_library()?;
                // SAFETY: bind the public C ABI of the system HIP runtime.
                // Keep the library alive until its last resource is freed.
                unsafe {
                    let driver = Self {
                        $($name: *lib.get(concat!(stringify!($name), "\0").as_bytes())
                            .with_context(|| format!("{} missing {}", path.display(), stringify!($name)))?,)*
                        _lib: lib,
                    };
                    driver.check((driver.hipInit)(0), "hipInit")?;
                    Ok(Rc::new(driver))
                }
            }
        }
    }
}

runtime! {
    hipInit(u32)->Code;
    hipGetErrorString(Code)->*const c_char;
    hipGetDeviceCount(*mut c_int)->Code;
    hipDeviceGetName(*mut c_char,c_int,c_int)->Code;
    hipDeviceGetPCIBusId(*mut c_char,c_int,c_int)->Code;
    hipDeviceTotalMem(*mut usize,c_int)->Code;
    hipSetDevice(c_int)->Code;
    hipSetDeviceFlags(u32)->Code;
    hipMemGetInfo(*mut usize,*mut usize)->Code;
    hipMalloc(*mut Handle,usize)->Code;
    hipFree(Handle)->Code;
    hipHostMalloc(*mut Handle,usize,u32)->Code;
    hipHostFree(Handle)->Code;
    hipHostRegister(Handle,usize,u32)->Code;
    hipHostUnregister(Handle)->Code;
    hipHostGetDevicePointer(*mut Handle,Handle,u32)->Code;
    hipMemcpy(Handle,*const c_void,usize,c_int)->Code;
    hipMemcpyAsync(Handle,*const c_void,usize,c_int,Handle)->Code;
    hipMemsetAsync(Handle,c_int,usize,Handle)->Code;
    hipStreamCreateWithFlags(*mut Handle,u32)->Code;
    hipStreamDestroy(Handle)->Code;
    hipStreamSynchronize(Handle)->Code;
    hipStreamQuery(Handle)->Code;
    hipEventCreateWithFlags(*mut Handle,u32)->Code;
    hipEventDestroy(Handle)->Code;
    hipEventRecord(Handle,Handle)->Code;
    hipEventSynchronize(Handle)->Code;
    hipEventQuery(Handle)->Code;
    hipEventElapsedTime(*mut f32,Handle,Handle)->Code;
    hipStreamWaitEvent(Handle,Handle,u32)->Code;
    hipModuleLoadData(*mut Handle,*const c_void)->Code;
    hipModuleGetFunction(*mut Handle,Handle,*const c_char)->Code;
    hipModuleUnload(Handle)->Code;
    hipModuleLaunchKernel(Handle,u32,u32,u32,u32,u32,u32,u32,Handle,*mut Handle,*mut Handle)->Code;
}

impl Runtime {
    fn check(&self, rc: Code, op: &str) -> Result<()> {
        if rc == 0 {
            return Ok(());
        }
        // SAFETY: HIP owns the static error string.
        let reason = unsafe {
            let p = (self.hipGetErrorString)(rc);
            if p.is_null() {
                "unknown error".into()
            } else {
                CStr::from_ptr(p).to_string_lossy()
            }
        };
        bail!("{op} failed ({rc}): {reason}")
    }
    fn poll(
        &self,
        mut delay_us: u64,
        query: impl Fn() -> Code,
        action: &'static str,
    ) -> Result<()> {
        const NOT_READY: Code = 600;
        let limit = 6 * delay_us;
        loop {
            let code = query();
            match code {
                0 => return Ok(()),
                NOT_READY => {
                    std::thread::sleep(std::time::Duration::from_micros(delay_us));
                    delay_us = (delay_us * 2).min(limit);
                }
                _ => return self.check(code, action),
            }
        }
    }
    fn info(&self, i: c_int) -> Result<Info> {
        let mut name = [0i8; 256];
        let mut pci = [0i8; 64];
        let mut bytes = 0;
        // SAFETY: HIP receives valid buffers and their byte lengths.
        unsafe {
            self.check(
                (self.hipDeviceGetName)(name.as_mut_ptr(), 255, i),
                "GPU name",
            )?;
            // Linux needs the address to locate the correct hwmon sensors.
            // On Windows it is only a device-list detail.
            let status = (self.hipDeviceGetPCIBusId)(pci.as_mut_ptr(), 63, i);
            if cfg!(windows) && status != 0 {
                pci.fill(0);
            } else {
                self.check(status, "PCI address")?;
            }
            self.check((self.hipDeviceTotalMem)(&mut bytes, i), "GPU memory")?;
            Ok(Info {
                index: i,
                name: CStr::from_ptr(name.as_ptr()).to_string_lossy().into(),
                pci: CStr::from_ptr(pci.as_ptr())
                    .to_string_lossy()
                    .to_lowercase(),
                bytes,
            })
        }
    }
}

#[derive(Clone, Debug)]
pub struct Info {
    pub index: i32,
    pub name: String,
    pub pci: String,
    pub bytes: usize,
}
impl Info {
    /// Linux reports the currently negotiated link. Power management
    /// can reduce its speed while the GPU is idle.
    pub fn pcie_link(&self) -> Option<(String, u32)> {
        if cfg!(windows) {
            return None;
        }
        let device = std::path::Path::new("/sys/bus/pci/devices").join(&self.pci);
        let speed = std::fs::read_to_string(device.join("current_link_speed")).ok()?;
        let width = std::fs::read_to_string(device.join("current_link_width")).ok()?;
        Some((speed.trim().to_owned(), width.trim().parse().ok()?))
    }
}

impl fmt::Display for Info {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}  {}  {:.1} GiB",
            self.index,
            self.name,
            self.bytes as f64 / 1073741824.,
        )?;
        if !self.pci.is_empty() {
            write!(f, "  {}", self.pci)?;
        }
        Ok(())
    }
}

pub fn devices() -> Result<Vec<Info>> {
    let rt = Runtime::load()?;
    let mut count = 0;
    rt.check(
        unsafe { (rt.hipGetDeviceCount)(&mut count) },
        "device count",
    )?;
    (0..count).map(|i| rt.info(i)).collect()
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Launch {
    pointers: [u64; 12],
    scalars: [u32; 12],
}

impl Launch {
    pub fn args(p: &[u64], n: &[u32]) -> Self {
        let mut a = Self::default();
        a.pointers[..p.len()].copy_from_slice(p);
        a.scalars[..n.len()].copy_from_slice(n);
        a
    }
}
const _: () = assert!(size_of::<Launch>() == 144);

#[derive(Clone, Copy, Default)]
struct KernelSlot {
    name: &'static str,
    handle: Handle,
}

impl KernelSlot {
    #[inline]
    fn lookup(self, name: &str) -> Handle {
        // A prefix like "mqa_sum" can start at the same address as
        // "mqa_sum4". Compare the slice length as well as the address.
        if ptr::eq(self.name, name) {
            self.handle
        } else {
            ptr::null_mut()
        }
    }
}

pub struct Device {
    rt: Rc<Runtime>,
    module: Handle,
    kernels: RefCell<HashMap<&'static str, Handle>>,
    fast_kernels: RefCell<[KernelSlot; 256]>,
    pub info: Info,
    pub stream: Stream,
}
pub struct Stream {
    checkpoint: Fence,
    paces: [Fence; 2],
    pace_slot: Cell<usize>,
    pace_armed: Cell<bool>,
    block_on_checkpoint: bool,
    rt: Rc<Runtime>,
    handle: Handle,
}
// Every view retains the allocation. Only the original hipMalloc
// address is passed to hipFree when the last view disappears.
struct Allocation {
    rt: Rc<Runtime>,
    ptr: Handle,
}
pub struct Buffer {
    allocation: Rc<Allocation>,
    ptr: Handle,
    bytes: usize,
}
pub struct Host {
    rt: Rc<Runtime>,
    cpu: Handle,
    gpu: Handle,
    bytes: usize,
    backing: Option<memmap2::MmapMut>,
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            (self.rt.hipStreamDestroy)(self.handle);
        }
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        let _ = self.sync();
        unsafe {
            (self.rt.hipModuleUnload)(self.module);
        }
    }
}
impl Drop for Allocation {
    fn drop(&mut self) {
        unsafe {
            (self.rt.hipFree)(self.ptr);
        }
    }
}
impl Drop for Host {
    fn drop(&mut self) {
        // SAFETY: the owner keeps the allocation alive through the last
        // command. Registered memory is unmapped only after deregistration.
        unsafe {
            if self.backing.is_some() {
                (self.rt.hipHostUnregister)(self.cpu);
            } else {
                (self.rt.hipHostFree)(self.cpu);
            }
        }
    }
}

impl Device {
    pub fn open() -> Result<Self> {
        Self::open_image(HSACO)
    }

    /// Keep model-specific kernels and their ABI separate. Loading NemoChonk
    /// does not load the Qwen4 code object, or vice versa.
    pub fn qwen4() -> Result<Self> {
        Self::open_image(include_bytes!(concat!(env!("OUT_DIR"), "/qwen4.hsaco")))
    }

    fn open_image(image: &'static [u8]) -> Result<Self> {
        ensure!(!image.is_empty(), "rebuild with MOEON_CPU_ONLY unset");
        let rt = Runtime::load()?;
        let info = rt.info(0)?;
        ensure!(
            info.name.contains("7900 XTX"),
            "this build targets RX 7900 XTX on device 0, found {}",
            info.name
        );
        rt.check(unsafe { (rt.hipSetDevice)(0) }, "select 7900 XTX")?;
        if blocking_wait() {
            // hipDeviceScheduleBlockingSync allows the host thread to
            // yield during long stream waits on ROCm.
            rt.check(
                unsafe { (rt.hipSetDeviceFlags)(4) },
                "request blocking HIP waits",
            )?;
        }
        let stream = Stream::new(&rt)?;
        let mut module = ptr::null_mut();
        rt.check(
            unsafe { (rt.hipModuleLoadData)(&mut module, image.as_ptr().cast()) },
            "load gfx1100 code",
        )?;
        Ok(Self {
            rt,
            module,
            kernels: Default::default(),
            fast_kernels: RefCell::new([KernelSlot::default(); 256]),
            stream,
            info,
        })
    }
    /// Space available to the model. The Windows HIP estimate only accounts
    /// for our process. Leave room for the desktop and driver on a 24 GiB XTX.
    pub fn free(&self) -> Result<usize> {
        let (mut free, mut total) = (0, 0);
        self.rt.check(
            unsafe { (self.rt.hipMemGetInfo)(&mut free, &mut total) },
            "VRAM availability",
        )?;
        Ok(free.saturating_sub(if cfg!(windows) { 2 << 30 } else { 0 }))
    }
    pub fn allocate(&self, bytes: usize) -> Result<Buffer> {
        ensure!(bytes > 0, "empty device allocation");
        let mut p = ptr::null_mut();
        self.rt
            .check(
                unsafe { (self.rt.hipMalloc)(&mut p, bytes) },
                "allocate VRAM",
            )
            .with_context(|| format!("requesting {} bytes", bytes))?;
        Ok(Buffer {
            allocation: Rc::new(Allocation {
                rt: self.rt.clone(),
                ptr: p,
            }),
            ptr: p,
            bytes,
        })
    }
    pub fn upload<T: Pod>(&self, data: &[T]) -> Result<Buffer> {
        let b = self.allocate(size_of_val(data))?;
        b.write(0, data)?;
        Ok(b)
    }
    /// Place related immutable model weights in one device allocation.
    /// Each returned buffer can only read or write its own tensor. Large
    /// individual allocations otherwise round up to 2 MiB on gfx1100.
    pub fn upload_group<const N: usize>(&self, data: [&[u8]; N]) -> Result<[Buffer; N]> {
        let (offsets, total) = group_layout(data.map(<[u8]>::len))?;
        let owner = self.allocate(total)?;
        let buffers = std::array::from_fn(|i| Buffer {
            allocation: owner.allocation.clone(),
            ptr: owner.ptr.wrapping_byte_add(offsets[i]),
            bytes: data[i].len(),
        });
        for (b, src) in buffers.iter().zip(data) {
            // Large synchronous copies directly from a file mapping can
            // stall subsequent transfers on Linux. Bound each HIP call
            // without allocating a second copy of the input.
            let step = if cfg!(target_os = "linux") {
                256 << 10
            } else {
                src.len()
            };
            for (i, piece) in src.chunks(step).enumerate() {
                b.write(i * step, piece)?;
            }
        }
        Ok(buffers)
    }
    pub fn mapped(&self, bytes: usize) -> Result<Host> {
        ensure!(bytes > 0, "empty host allocation");
        let mut cpu = ptr::null_mut();
        self.rt
            .check(
                unsafe { (self.rt.hipHostMalloc)(&mut cpu, bytes, 2) },
                "allocate pinned RAM",
            )
            .with_context(|| format!("requesting {bytes} bytes of pinned RAM"))?;
        let mut h = Host {
            rt: self.rt.clone(),
            cpu,
            gpu: ptr::null_mut(),
            bytes,
            backing: None,
        };
        self.rt.check(
            unsafe { (self.rt.hipHostGetDevicePointer)(&mut h.gpu, cpu, 0) },
            "map pinned RAM",
        )?;
        Ok(h)
    }
    /// Register private, page-aligned RAM for large, optional host stores.
    /// This keeps their backing separate from the driver's shared mappings.
    pub fn registered(&self, bytes: usize) -> Result<Host> {
        self.registered_with(bytes, |_| ()).map(|(host, ())| host)
    }

    /// Initialize private anonymous pages before registering them with HIP.
    /// The caller can fault them in as it writes, in parallel. On failure
    /// the mapping and the initializer's return value are both dropped.
    pub fn registered_with<T>(
        &self,
        bytes: usize,
        initialize: impl FnOnce(&mut [u8]) -> T,
    ) -> Result<(Host, T)> {
        ensure!(bytes > 0, "empty host allocation");
        let mut backing = memmap2::MmapMut::map_anon(bytes)?;
        let value = initialize(&mut backing);
        let cpu = backing.as_mut_ptr().cast();
        // SAFETY: the mapping is exclusively owned by Host through
        // hipHostUnregister, including if mapping the GPU address fails.
        self.rt
            .check(
                unsafe { (self.rt.hipHostRegister)(cpu, bytes, 2) },
                "register host RAM",
            )
            .with_context(|| format!("registering {bytes} bytes of host RAM"))?;
        let mut h = Host {
            rt: self.rt.clone(),
            cpu,
            gpu: ptr::null_mut(),
            bytes,
            backing: Some(backing),
        };
        self.rt.check(
            unsafe { (self.rt.hipHostGetDevicePointer)(&mut h.gpu, cpu, 0) },
            "map registered RAM",
        )?;
        Ok((h, value))
    }
    pub fn extra_stream(&self) -> Result<Stream> {
        Stream::new(&self.rt)
    }
    pub fn sync(&self) -> Result<()> {
        self.stream.sync()
    }

    /// # Safety
    /// Pointers must match the selected kernel's shapes, access rights and
    /// lifetimes through stream completion. Order all conflicting accesses.
    #[inline]
    pub unsafe fn run(
        &self,
        key: &'static str,
        grid: [u32; 3],
        threads: u32,
        a: Launch,
    ) -> Result<()> {
        // SAFETY: the caller checked the Launch ABI and all pointer arguments.
        unsafe { self.run_struct(key, grid, threads, &a) }
    }

    /// Launch a kernel with a single struct argument, copied by HIP on entry.
    ///
    /// # Safety
    /// The kernel must take exactly this C layout by value. Pointers must be
    /// valid for the specified grid through completion, as for [Self::run].
    #[inline]
    pub unsafe fn run_struct<T: Copy>(
        &self,
        key: &'static str,
        grid: [u32; 3],
        threads: u32,
        a: &T,
    ) -> Result<()> {
        let ptr_key = key.as_ptr() as usize;
        let slot = (ptr_key >> 2).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56;
        let cached = self.fast_kernels.borrow()[slot].lookup(key);
        let k = if !cached.is_null() {
            cached
        } else {
            let mut kernels = self.kernels.borrow_mut();
            let f = match kernels.get(key) {
                Some(&f) => f,
                None => {
                    let mut f = ptr::null_mut();
                    let name = CString::new(key)?;
                    self.rt.check(
                        unsafe {
                            (self.rt.hipModuleGetFunction)(&mut f, self.module, name.as_ptr())
                        },
                        key,
                    )?;
                    kernels.insert(key, f);
                    f
                }
            };
            self.fast_kernels.borrow_mut()[slot] = KernelSlot {
                name: key,
                handle: f,
            };
            f
        };
        let mut args = [ptr::from_ref(a).cast_mut().cast()];
        self.rt.check(
            unsafe {
                (self.rt.hipModuleLaunchKernel)(
                    k,
                    grid[0],
                    grid[1],
                    grid[2],
                    threads,
                    1,
                    1,
                    0,
                    self.stream.handle,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            key,
        )
    }

    pub fn check(&self) -> Result<()> {
        let data: Vec<_> = (0..707).map(|n| n as f32 - 210.).collect();
        let x = self.upload(&data)?;
        let y = self.allocate(x.size())?;
        // SAFETY: kernel checks its tail and both buffers hold 707 floats.
        unsafe {
            self.run(
                "smoke",
                [3, 1, 1],
                256,
                Launch::args(&[x.addr(), y.addr()], &[707]),
            )?;
        }
        self.sync()?;
        let mut dst = vec![0f32; 707];
        y.read(0, &mut dst)?;
        ensure!(
            dst.iter().zip(data).all(|(&y, x)| y == x * 2. + 1.),
            "gfx1100 round trip mismatch"
        );
        Ok(())
    }

    /// Exercise both kinds of GPU-visible host storage without a checkpoint.
    /// Model weights use registered pages and prediction buffers use mapped RAM.
    #[cfg(windows)]
    pub fn check_host_memory(&self) -> Result<()> {
        let data: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        let mut input = self.registered(4096)?;
        let mut output = self.mapped(4096)?;
        // SAFETY: private mappings of 1024 floats, initialized before the
        // launch and kept alive without CPU access until the stream drains.
        unsafe {
            input
                .as_bytes_mut()
                .copy_from_slice(bytemuck::cast_slice(&data));
            output.as_bytes_mut().fill(0);
            self.run(
                "smoke",
                [4, 1, 1],
                256,
                Launch::args(&[input.addr(), output.addr()], &[1024]),
            )?;
        }
        self.sync()?;
        // SAFETY: the kernel finished writing this entire buffer.
        let bytes = unsafe { output.as_bytes_mut() };
        ensure!(
            bytes
                .chunks_exact(4)
                .zip(data)
                .all(|(y, x)| y == (x * 2. + 1.).to_ne_bytes()),
            "gfx1100 mapped host memory round trip mismatch"
        );
        Ok(())
    }
}

impl Stream {
    fn new(rt: &Rc<Runtime>) -> Result<Self> {
        let blocking = blocking_wait();
        let flags = 2 | u32::from(blocking);
        let checkpoint = Fence::new(rt, flags)?;
        let paces = [Fence::new(rt, flags)?, Fence::new(rt, flags)?];
        let mut handle = ptr::null_mut();
        rt.check(
            unsafe { (rt.hipStreamCreateWithFlags)(&mut handle, 1) },
            "create stream",
        )?;
        Ok(Self {
            checkpoint,
            paces,
            pace_slot: Cell::new(0),
            pace_armed: Cell::new(false),
            block_on_checkpoint: blocking && env::var("MOEON_QUIET").as_deref() != Ok("1"),
            rt: rt.clone(),
            handle,
        })
    }
    pub fn sync(&self) -> Result<()> {
        self.rt.check(
            unsafe { (self.rt.hipStreamSynchronize)(self.handle) },
            "finish stream",
        )?;
        self.pace_armed.set(false);
        Ok(())
    }
    /// For short transfers the queue is often empty by the first check.
    pub fn rest(&self) -> Result<()> {
        self.rt.poll(
            100,
            || unsafe { (self.rt.hipStreamQuery)(self.handle) },
            "query stream",
        )?;
        self.sync()
    }

    /// Use a single event so prefill can wait without querying the whole
    /// stream. In normal blocking mode let the driver wake us immediately.
    /// Keep the sleep intervals for quiet mode and nonblocking events.
    /// The stream is confined to this thread, and the previous event
    /// has completed before the next record.
    pub fn park(&self) -> Result<()> {
        self.checkpoint.record(self)?;
        if self.block_on_checkpoint {
            self.checkpoint.sync()?;
        } else {
            self.checkpoint.poll(100)?;
        }
        self.pace_armed.set(false);
        Ok(())
    }

    /// Bound queued work to at most one checkpoint interval without draining
    /// the GPU pipeline. Waits on the previous checkpoint fence while newly
    /// submitted work runs, then records the next fence at the stream tail.
    pub fn pace_fence(&self) -> Result<()> {
        let slot = self.pace_slot.get();
        if self.pace_armed.get() {
            let prev = &self.paces[slot ^ 1];
            if self.block_on_checkpoint {
                prev.sync()?;
            } else {
                prev.poll(100)?;
            }
        }
        self.paces[slot].record(self)?;
        self.pace_slot.set(slot ^ 1);
        self.pace_armed.set(true);
        Ok(())
    }
    /// # Safety
    /// Keep both allocations alive and free of races until sync().
    pub unsafe fn copy(&self, dst: Addr, src: Addr, bytes: usize) -> Result<()> {
        self.rt.check(
            unsafe { (self.rt.hipMemcpyAsync)(dst as Handle, src as _, bytes, 4, self.handle) },
            "queue copy",
        )
    }
    /// # Safety
    /// The destination must be writable and large enough through sync().
    pub unsafe fn zero(&self, dst: Addr, bytes: usize) -> Result<()> {
        self.rt.check(
            unsafe { (self.rt.hipMemsetAsync)(dst as Handle, 0, bytes, self.handle) },
            "clear device memory",
        )
    }
}
impl Buffer {
    #[inline]
    pub fn addr(&self) -> Addr {
        self.ptr as _
    }
    pub fn size(&self) -> usize {
        self.bytes
    }
    pub fn write<T: Pod>(&self, offset: usize, data: &[T]) -> Result<()> {
        let len = size_of_val(data);
        ensure!(
            offset <= self.bytes && len <= self.bytes - offset,
            "device write out of range"
        );
        let rt = &self.allocation.rt;
        rt.check(
            unsafe { (rt.hipMemcpy)(self.ptr.byte_add(offset), data.as_ptr().cast(), len, 1) },
            "upload",
        )
    }
    pub fn read<T: Pod>(&self, offset: usize, data: &mut [T]) -> Result<()> {
        let len = size_of_val(data);
        ensure!(
            offset <= self.bytes && len <= self.bytes - offset,
            "device read out of range"
        );
        let rt = &self.allocation.rt;
        rt.check(
            unsafe { (rt.hipMemcpy)(data.as_mut_ptr().cast(), self.ptr.byte_add(offset), len, 2) },
            "download",
        )
    }
}
impl Host {
    pub fn addr(&self) -> Addr {
        self.gpu as _
    }
    pub fn size(&self) -> usize {
        self.bytes
    }
    pub fn cpu(&self) -> *mut u8 {
        self.cpu.cast()
    }
    /// # Safety
    /// No in-flight HIP operations may touch this allocation while borrowed.
    /// Only read bytes previously initialized by a writer.
    pub unsafe fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.cpu.cast(), self.bytes) }
    }
}

fn blocking_wait() -> bool {
    std::env::var("MOEON_QUIET").as_deref() == Ok("1")
        || std::env::var("MOEON_BLOCKING_SYNC").as_deref() == Ok("1")
}

/// Reusable same-device stream dependency. Timing is opt-in.
pub struct Fence {
    rt: Rc<Runtime>,
    handle: Handle,
}
impl Device {
    pub fn fence(&self) -> Result<Fence> {
        // hipEventDisableTiming | optional hipEventBlockingSync.
        Fence::new(&self.rt, 2 | u32::from(blocking_wait()))
    }
    pub fn timestamp(&self) -> Result<Fence> {
        Fence::new(&self.rt, 0)
    }
}
impl Fence {
    fn new(rt: &Rc<Runtime>, flags: u32) -> Result<Self> {
        let mut handle = ptr::null_mut();
        rt.check(
            unsafe { (rt.hipEventCreateWithFlags)(&mut handle, flags) },
            "create fence",
        )?;
        Ok(Self {
            rt: rt.clone(),
            handle,
        })
    }
    /// Both timestamps must have been recorded and have completed.
    pub fn micros_since(&self, start: &Fence) -> Result<f32> {
        let mut ms = 0.;
        self.rt.check(
            unsafe { (self.rt.hipEventElapsedTime)(&mut ms, start.handle, self.handle) },
            "timing event",
        )?;
        Ok(ms * 1000.)
    }
    pub fn record(&self, on: &Stream) -> Result<()> {
        self.rt.check(
            unsafe { (self.rt.hipEventRecord)(self.handle, on.handle) },
            "record fence",
        )
    }
    pub fn sync(&self) -> Result<()> {
        self.rt.check(
            unsafe { (self.rt.hipEventSynchronize)(self.handle) },
            "wait for fence",
        )
    }
    /// Wait on an already recorded event without submitting a dependency
    /// on another stream. Back off from 50 to 300 microseconds.
    pub fn rest(&self) -> Result<()> {
        self.poll(50)
    }
    fn poll(&self, delay_us: u64) -> Result<()> {
        self.rt.poll(
            delay_us,
            || unsafe { (self.rt.hipEventQuery)(self.handle) },
            "query fence",
        )?;
        self.sync()
    }
    pub fn wait_on(&self, on: &Stream) -> Result<()> {
        self.rt.check(
            unsafe { (self.rt.hipStreamWaitEvent)(on.handle, self.handle, 0) },
            "stream dependency",
        )
    }
}
impl Drop for Fence {
    fn drop(&mut self) {
        unsafe {
            (self.rt.hipEventDestroy)(self.handle);
        }
    }
}

/// Keep each tensor aligned even for a group of mixed element sizes.
fn group_layout<const N: usize>(sizes: [usize; N]) -> Result<([usize; N], usize)> {
    let mut offsets = [0; N];
    let mut end = 0usize;
    for (offset, bytes) in offsets.iter_mut().zip(sizes) {
        ensure!(bytes != 0, "empty weight tensor");
        *offset = end
            .checked_next_multiple_of(256)
            .context("weight offset overflow")?;
        end = offset.checked_add(bytes).context("weight size overflow")?;
    }
    ensure!(end != 0, "empty weight group");
    Ok((offsets, end))
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_override_takes_priority_over_platform_defaults() {
        let path = PathBuf::from("custom HIP").join("local-runtime");
        assert_eq!(
            runtime_paths(Some(path.clone().into_os_string()), Some("other".into())),
            [path]
        );
        let paths = runtime_paths(None, None);
        if cfg!(windows) {
            assert_eq!(paths, [PathBuf::from("amdhip64_7.dll")]);
            let sdk = PathBuf::from(r"C:\Program Files\AMD\ROCm\7.2");
            let paths = runtime_paths(None, Some(sdk.clone().into_os_string()));
            assert_eq!(paths[1], sdk.join("bin").join("amdhip64_7.dll"));
        } else {
            assert_eq!(
                paths,
                [
                    PathBuf::from("libamdhip64.so.7"),
                    PathBuf::from("libamdhip64.so")
                ]
            );
        }
    }

    #[test]
    fn grouped_weights_are_aligned_disjoint_and_bounded() {
        let (offsets, total) = group_layout([257, 512, 3]).unwrap();
        assert_eq!(offsets, [0, 512, 1024]);
        assert_eq!(total, 1027);
        assert!(group_layout([]).is_err());
        assert!(group_layout([1, 0]).is_err());
        assert!(group_layout([usize::MAX, 1]).is_err());
        assert!(group_layout([256, usize::MAX]).is_err());
    }

    #[test]
    #[ignore = "requires an idle HIP device"]
    fn grouped_weights_keep_the_allocation_until_the_last_view() -> Result<()> {
        let d = Device::open()?;
        let [first, middle, last] = d.upload_group([&[3u8; 257], &[7u8; 512], &[9u8; 4]])?;
        assert_eq!(middle.addr() - first.addr(), 512);
        assert_eq!(last.addr() - middle.addr(), 512);
        assert!(first.write(257, &[0u8]).is_err());
        assert!(middle.read(511, &mut [0u8; 2]).is_err());
        drop(first);
        let mut words = [0u8; 2];
        middle.read(510, &mut words)?;
        assert_eq!(words, [7, 7]);
        middle.write(511, &[1u8])?;
        drop(middle);
        last.read(0, &mut words)?;
        assert_eq!(words, [9, 9]);
        Ok(())
    }

    #[test]
    fn kernel_name_cannot_hit_a_cached_prefix() {
        let name = "mqa_sum4";
        let prefix = &name[..name.len() - 1];
        assert_eq!(name.as_ptr(), prefix.as_ptr());
        let slot = KernelSlot {
            name: prefix,
            handle: ptr::dangling_mut(),
        };
        assert_eq!(slot.lookup(prefix), slot.handle);
        assert!(slot.lookup(name).is_null());
        assert!(KernelSlot { name, ..slot }.lookup(prefix).is_null());
    }
}
