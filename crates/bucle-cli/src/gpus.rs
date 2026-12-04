#[cfg(feature = "cuda")]
use std::{
    ffi::{CString, c_char, c_int, c_void},
    sync::OnceLock,
};

use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::{CudaContext, sys::CUdevice_attribute};
#[cfg(feature = "cuda")]
use libloading::Library;

#[cfg(feature = "cuda")]
use crate::startup::memory_bandwidth;

#[cfg(feature = "cuda")]
const GIB: f64 = (1u64 << 30) as f64;

pub(crate) const NO_DRIVER_MESSAGE: &str = "could not find the CUDA driver library: Bucle needs an \
     NVIDIA GPU (Pascal or newer) and its driver; AMD GPUs are not supported";

pub(crate) const NO_DEVICES_MESSAGE: &str = "no CUDA devices are visible; check \
     CUDA_VISIBLE_DEVICES and that the NVIDIA driver is installed and new enough for this GPU";

pub(crate) fn ensure_devices(count: usize) -> Result<()> {
    ensure!(count > 0, "{}", NO_DEVICES_MESSAGE);
    Ok(())
}

#[cfg(all(feature = "cuda", target_os = "windows"))]
const NVML_LIBRARY: &str = "nvml.dll";
#[cfg(all(feature = "cuda", not(target_os = "windows")))]
const NVML_LIBRARY: &str = "libnvidia-ml.so.1";

#[cfg(feature = "cuda")]
const NVML_SUCCESS: c_int = 0;
#[cfg(feature = "cuda")]
const NVML_FEATURE_ENABLED: c_int = 1;

#[cfg(feature = "cuda")]
type NvmlReturn = c_int;
#[cfg(feature = "cuda")]
type NvmlDevice = *mut c_void;
#[cfg(feature = "cuda")]
type NvmlInit = unsafe extern "C" fn() -> NvmlReturn;
#[cfg(feature = "cuda")]
type NvmlShutdown = unsafe extern "C" fn() -> NvmlReturn;
#[cfg(feature = "cuda")]
type NvmlGetHandleByPciBusId = unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> NvmlReturn;
#[cfg(feature = "cuda")]
type NvmlGetDisplayActive = unsafe extern "C" fn(NvmlDevice, *mut c_int) -> NvmlReturn;

#[cfg(feature = "cuda")]
struct Nvml {
    _library: Library,
    shutdown: NvmlShutdown,
    get_handle: NvmlGetHandleByPciBusId,
    get_display_active: NvmlGetDisplayActive,
}

#[cfg(feature = "cuda")]
impl Nvml {
    fn load() -> Result<Self> {
        let library = unsafe { Library::new(NVML_LIBRARY) }
            .with_context(|| format!("load {NVML_LIBRARY}"))?;
        let init =
            *(unsafe { library.get::<NvmlInit>(b"nvmlInit_v2\0") }).context("find nvmlInit_v2")?;
        let shutdown = *(unsafe { library.get::<NvmlShutdown>(b"nvmlShutdown\0") })
            .context("find nvmlShutdown")?;
        let get_handle = *(unsafe {
            library.get::<NvmlGetHandleByPciBusId>(b"nvmlDeviceGetHandleByPciBusId_v2\0")
        })
        .context("find nvmlDeviceGetHandleByPciBusId_v2")?;
        let get_display_active =
            *(unsafe { library.get::<NvmlGetDisplayActive>(b"nvmlDeviceGetDisplayActive\0") })
                .context("find nvmlDeviceGetDisplayActive")?;
        let status = unsafe { init() };
        ensure!(status == NVML_SUCCESS, "nvmlInit_v2 returned {status}");
        Ok(Self {
            _library: library,
            shutdown,
            get_handle,
            get_display_active,
        })
    }

    fn display_active(&self, pci_bus_id: &str) -> Result<bool> {
        let pci_bus_id = CString::new(pci_bus_id).context("invalid PCI bus id")?;
        let mut device = std::ptr::null_mut();
        let status = unsafe { (self.get_handle)(pci_bus_id.as_ptr(), &mut device) };
        ensure!(
            status == NVML_SUCCESS,
            "nvmlDeviceGetHandleByPciBusId_v2 returned {status}"
        );
        ensure!(!device.is_null(), "NVML returned a null device");
        let mut active = 0;
        let status = unsafe { (self.get_display_active)(device, &mut active) };
        ensure!(
            status == NVML_SUCCESS,
            "nvmlDeviceGetDisplayActive returned {status}"
        );
        Ok(active == NVML_FEATURE_ENABLED)
    }
}

#[cfg(feature = "cuda")]
impl Drop for Nvml {
    fn drop(&mut self) {
        let status = unsafe { (self.shutdown)() };
        if status != NVML_SUCCESS {
            eprintln!("NVML shutdown returned {status}");
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelPath {
    Native,
    Ptx,
}

impl KernelPath {
    #[cfg(feature = "cuda")]
    fn label(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Ptx => "ptx (untested)",
        }
    }
}

#[cfg(feature = "cuda")]
#[derive(Debug)]
pub(crate) struct GpuProbe {
    pub(crate) ordinal: usize,
    pub(crate) name: String,
    pub(crate) major: i32,
    pub(crate) minor: i32,
    pub(crate) total_bytes: u64,
    pub(crate) sm_count: u64,
    pub(crate) bandwidth: Option<u64>,
    pub(crate) display: bool,
    pub(crate) path: KernelPath,
}

pub(crate) fn classify(name: &str, major: i32, minor: i32) -> Result<KernelPath> {
    ensure!(
        major >= 6,
        "{name} has compute capability {major}.{minor}; Bucle needs Pascal (6.0) or newer. Hide this \
         card from Bucle by listing only the other GPUs in CUDA_VISIBLE_DEVICES"
    );
    Ok(match (major, minor) {
        (6, 0..=2) => KernelPath::Native,
        _ => KernelPath::Ptx,
    })
}

fn format_pci_bus_id(domain: i32, bus: i32, device: i32) -> Result<String> {
    let domain = u32::try_from(domain).context("invalid PCI domain id")?;
    let bus = u32::try_from(bus).context("invalid PCI bus id")?;
    let device = u32::try_from(device).context("invalid PCI device id")?;
    Ok(format!("{domain:08x}:{bus:02x}:{device:02x}.0"))
}

#[cfg(feature = "cuda")]
fn pci_bus_id(device: &CudaContext) -> Result<String> {
    let ordinal = device.ordinal();
    let domain = device
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)
        .with_context(|| format!("read CUDA device {ordinal} PCI domain"))?;
    let bus = device
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)
        .with_context(|| format!("read CUDA device {ordinal} PCI bus"))?;
    let slot = device
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)
        .with_context(|| format!("read CUDA device {ordinal} PCI device"))?;
    format_pci_bus_id(domain, bus, slot)
}

#[cfg(feature = "cuda")]
fn nvml_display(nvml: Option<&Nvml>, device: &CudaContext) -> Option<bool> {
    let nvml = nvml?;
    let pci_bus_id = pci_bus_id(device).ok()?;
    nvml.display_active(&pci_bus_id).ok()
}

#[cfg(feature = "cuda")]
pub(crate) fn probe(device: &CudaContext) -> Result<GpuProbe> {
    let ordinal = device.ordinal();
    let name = device
        .name()
        .with_context(|| format!("read CUDA device {ordinal} name"))?;
    let major = device
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .with_context(|| format!("read CUDA device {ordinal} compute capability"))?;
    let minor = device
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .with_context(|| format!("read CUDA device {ordinal} compute capability"))?;
    let path = classify(&name, major, minor).with_context(|| format!("GPU {ordinal}"))?;
    let total_bytes = u64::try_from(
        device
            .total_mem()
            .with_context(|| format!("read CUDA device {ordinal} memory"))?,
    )
    .context("invalid CUDA device memory size")?;
    let sm_count = u64::try_from(
        device
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .with_context(|| format!("read CUDA device {ordinal} SM count"))?,
    )
    .context("invalid CUDA device SM count")?;
    let display = device
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT)
        .with_context(|| format!("read CUDA device {ordinal} display state"))?
        > 0;
    Ok(GpuProbe {
        ordinal,
        name,
        major,
        minor,
        total_bytes,
        sm_count,
        bandwidth: memory_bandwidth(device),
        display,
        path,
    })
}

#[cfg(feature = "cuda")]
static PROBES: OnceLock<Vec<GpuProbe>> = OnceLock::new();

#[cfg(feature = "cuda")]
pub(crate) fn probe_all() -> Result<&'static [GpuProbe]> {
    if let Some(probes) = PROBES.get() {
        return Ok(probes);
    }
    let probes = probe_devices()?;
    Ok(PROBES.get_or_init(|| probes))
}

#[cfg(feature = "cuda")]
fn probe_devices() -> Result<Vec<GpuProbe>> {
    ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        "{}",
        NO_DRIVER_MESSAGE
    );
    let count = match CudaContext::device_count() {
        Ok(count) => count,
        Err(error) if error.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_NO_DEVICE => 0,
        Err(error) => return Err(error).context("enumerate CUDA devices"),
    };
    let count = usize::try_from(count).context("invalid CUDA device count")?;
    let nvml = Nvml::load().ok();
    (0..count)
        .map(|ordinal| {
            let device =
                CudaContext::new(ordinal).with_context(|| format!("open CUDA device {ordinal}"))?;
            let mut probe = probe(&device)?;
            probe.display =
                nvml_display(nvml.as_ref(), &device).unwrap_or(probe.display || ordinal == 0);
            Ok(probe)
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn format_vram(bytes: u64) -> String {
    let tenths = (bytes as f64 * 10.0 / GIB).round() as u64;
    if tenths.is_multiple_of(10) {
        format!("{} GB", tenths / 10)
    } else {
        format!("{}.{} GB", tenths / 10, tenths % 10)
    }
}

#[cfg(feature = "cuda")]
fn format_bandwidth(bytes: u64) -> String {
    format!("{:.0} GB/s", bytes as f64 / 1e9)
}

#[cfg(feature = "cuda")]
fn kernel_notice(probes: &[GpuProbe]) -> Option<String> {
    let gpu = probes.iter().find(|gpu| gpu.path == KernelPath::Ptx)?;
    Some(format!(
        "Compiling CUDA kernels for sm_{}{} (first start only; the driver caches them)",
        gpu.major, gpu.minor
    ))
}

#[cfg(feature = "cuda")]
pub(crate) fn announce_kernels(probes: &[GpuProbe]) {
    let Some(notice) = kernel_notice(probes) else {
        return;
    };
    if ANNOUNCED.set(()).is_ok() {
        eprintln!("{notice}");
    }
}

#[cfg(feature = "cuda")]
static ANNOUNCED: OnceLock<()> = OnceLock::new();

#[cfg(feature = "cuda")]
pub(crate) fn report(probes: &[GpuProbe]) {
    for gpu in probes {
        let bandwidth = gpu
            .bandwidth
            .map_or_else(|| "unknown".to_owned(), format_bandwidth);
        eprintln!(
            "GPU {}: {}, sm_{}{}, {}, {} SMs, {bandwidth}, display: {}, {}",
            gpu.ordinal,
            gpu.name,
            gpu.major,
            gpu.minor,
            format_vram(gpu.total_bytes),
            gpu.sm_count,
            if gpu.display { "yes" } else { "no" },
            gpu.path.label(),
        );
    }
}

#[cfg(feature = "cuda")]
pub fn report_startup() -> Result<()> {
    let probes = probe_all()?;
    ensure_devices(probes.len())?;
    report(probes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_supported_capabilities() {
        assert_eq!(classify("GTX 1080", 6, 0).unwrap(), KernelPath::Native);
        assert_eq!(classify("GTX 1080", 6, 1).unwrap(), KernelPath::Native);
        assert_eq!(classify("GTX 1080", 6, 2).unwrap(), KernelPath::Native);
        for (major, minor) in [(7, 5), (8, 6), (12, 0)] {
            assert_eq!(
                classify("newer card", major, minor).unwrap(),
                KernelPath::Ptx
            );
        }
    }

    #[test]
    fn refuses_capabilities_below_pascal() {
        let message = classify("Tesla K80", 5, 2).unwrap_err().to_string();
        assert!(message.contains("Tesla K80"));
        assert!(message.contains("compute capability 5.2"));
        assert!(message.contains("Bucle needs Pascal (6.0) or newer"));
    }

    #[test]
    fn formats_pci_bus_id() {
        assert_eq!(format_pci_bus_id(0, 1, 0).unwrap(), "00000000:01:00.0");
        assert_eq!(
            format_pci_bus_id(1, 0x41, 0x1f).unwrap(),
            "00000001:41:1f.0"
        );
        assert!(format_pci_bus_id(-1, 0, 0).is_err());
        assert!(format_pci_bus_id(0, -1, 0).is_err());
        assert!(format_pci_bus_id(0, 0, -1).is_err());
    }

    #[test]
    fn names_the_nvidia_requirement_and_amd_exclusion() {
        assert!(NO_DRIVER_MESSAGE.contains("NVIDIA GPU"));
        assert!(NO_DRIVER_MESSAGE.contains("Pascal or newer"));
        assert!(NO_DRIVER_MESSAGE.contains("driver"));
        assert!(NO_DRIVER_MESSAGE.contains("AMD GPUs are not supported"));
    }

    #[test]
    fn empty_device_check_names_visibility_and_driver() {
        let message = ensure_devices(0).unwrap_err().to_string();
        assert_eq!(message, NO_DEVICES_MESSAGE);
        assert!(message.contains("CUDA_VISIBLE_DEVICES"));
        assert!(message.contains("driver"));
        assert!(ensure_devices(1).is_ok());
    }

    #[cfg(feature = "cuda")]
    fn probe(path: KernelPath, major: i32, minor: i32) -> GpuProbe {
        GpuProbe {
            ordinal: 0,
            name: "test card".to_owned(),
            major,
            minor,
            total_bytes: 8 << 30,
            sm_count: 20,
            bandwidth: None,
            display: false,
            path,
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn ptx_devices_get_one_compile_notice_with_their_capability() {
        let native = probe(KernelPath::Native, 6, 1);
        assert!(kernel_notice(std::slice::from_ref(&native)).is_none());
        let ptx = probe(KernelPath::Ptx, 8, 9);
        assert_eq!(
            kernel_notice(&[native, ptx]).as_deref(),
            Some("Compiling CUDA kernels for sm_89 (first start only; the driver caches them)")
        );
    }
}
