//! Device/queue acquisition and small buffer helpers shared by every backend.

use anyhow::{Context, Result, bail};
use std::borrow::Cow;

pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: String,
    /// Whether genome storage can be f16 (halves pool size and brain bandwidth).
    pub use_f16: bool,
    /// Subgroup ops with every subgroup at least 32 lanes wide (a 32-lane workgroup is one subgroup).
    pub subgroup32: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Vulkan,
    Dx12,
}

impl Backend {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "auto" => Backend::Auto,
            "vulkan" | "vk" | "amd" => Backend::Vulkan,
            "dx12" | "d3d12" => Backend::Dx12,
            other => bail!("unknown backend `{other}` (expected auto|vulkan|dx12)"),
        })
    }

    fn flags(self) -> wgpu::Backends {
        match self {
            // Vulkan is the strongest compute path on RDNA and on the T4 boxes.
            Backend::Auto | Backend::Vulkan => wgpu::Backends::VULKAN,
            Backend::Dx12 => wgpu::Backends::DX12,
        }
    }
}

impl Gpu {
    /// Request an adapter with headroom for the big storage buffers this sim
    /// throws around (>= 1 GiB binding size when the driver allows it).
    pub fn new(backend: Backend) -> Result<Self> {
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        instance_desc.backends = backend.flags();
        let instance = wgpu::Instance::new(instance_desc);

        let adapter = match std::env::var("ALIFE_ADAPTER") {
            // Opt-in device choice for multi-GPU boxes (e.g. two identical
            // T4s): an adapter index, or a case-insensitive substring of the
            // adapter name or PCI bus id (`04:00`). Unset = old behaviour.
            Ok(sel) if !sel.trim().is_empty() => Self::pick_adapter(&instance, backend, sel.trim())?,
            _ => pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .context("no suitable GPU adapter found")?,
        };

        let info = adapter.get_info();
        let pci = if info.device_pci_bus_id.is_empty() {
            String::new()
        } else {
            format!(" pci {}", info.device_pci_bus_id)
        };
        let desc = format!(
            "{} [{:?}, {:?}] driver {}{pci}",
            info.name, info.backend, info.device_type, info.driver
        );
        log::info!("adapter: {desc}");

        let limits = adapter.limits();
        let available = adapter.features();

        // f16 storage halves the genome pool and halves the cold read that
        // dominates the brain pass. Every GPU we target (RDNA, Turing) supports
        // it, but it is still a feature, so ask for it only when it is there and
        // fall back to f32 otherwise.
        let use_f16 = available.contains(wgpu::Features::SHADER_F16);
        let mut features = wgpu::Features::empty();
        if use_f16 {
            features |= wgpu::Features::SHADER_F16;
        }
        log::info!("shader-f16: {use_f16}");
        let subgroup32 = available.contains(wgpu::Features::SUBGROUP) && info.subgroup_min_size >= 32;
        if subgroup32 {
            features |= wgpu::Features::SUBGROUP;
        }
        log::info!("subgroups: {} (sizes {}-{})", subgroup32, info.subgroup_min_size, info.subgroup_max_size);
        // GPU timestamps, for profiling kernels (alife neural --profile).
        if available.contains(wgpu::Features::TIMESTAMP_QUERY) {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("alife-device"),
            required_features: features,
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .context("failed to create device")?;

        device.on_uncaptured_error(std::sync::Arc::new(|err: wgpu::Error| {
            log::error!("wgpu error: {err}");
            // Out of GPU memory leaves invalid buffers behind: the run would go on with
            // pop 0 and exit 0, which looks like a finished run. Fail loudly instead.
            if matches!(err, wgpu::Error::OutOfMemory { .. }) {
                eprintln!("fatal: GPU out of memory (try fewer --particles)");
                std::process::exit(3);
            }
        }));

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            info: desc,
            use_f16,
            subgroup32,
        })
    }

    /// `ALIFE_ADAPTER` selection: logs every adapter, then picks by index or
    /// by substring of name / PCI bus id. Ambiguous or empty matches fail.
    fn pick_adapter(instance: &wgpu::Instance, backend: Backend, sel: &str) -> Result<wgpu::Adapter> {
        let adapters = pollster::block_on(instance.enumerate_adapters(backend.flags()));
        for (i, a) in adapters.iter().enumerate() {
            let info = a.get_info();
            log::info!(
                "adapter[{i}]: {} [{:?}, {:?}] pci {}",
                info.name,
                info.backend,
                info.device_type,
                if info.device_pci_bus_id.is_empty() { "?" } else { &info.device_pci_bus_id }
            );
        }
        if let Ok(i) = sel.parse::<usize>() {
            let n = adapters.len();
            return adapters
                .into_iter()
                .nth(i)
                .with_context(|| format!("ALIFE_ADAPTER={i} but only {n} adapters"));
        }
        let needle = sel.to_ascii_lowercase();
        let mut hits: Vec<wgpu::Adapter> = adapters
            .into_iter()
            .filter(|a| {
                let info = a.get_info();
                info.name.to_ascii_lowercase().contains(&needle)
                    || info.device_pci_bus_id.to_ascii_lowercase().contains(&needle)
            })
            .collect();
        match hits.len() {
            1 => Ok(hits.pop().unwrap()),
            0 => bail!("ALIFE_ADAPTER=`{sel}` matches no adapter"),
            n => bail!("ALIFE_ADAPTER=`{sel}` matches {n} adapters; use an index or PCI bus id"),
        }
    }

    pub fn shader(&self, label: &str, source: &str) -> wgpu::ShaderModule {
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(source.to_string())),
            })
    }
}

/// Create a storage buffer, uploading initial contents into a larger
/// allocation when the caller's data is shorter than `min_size`.
///
/// Getting this wrong is subtle: a zeroed free-list makes every allocation
/// return slot 0, which looks like "the population is stuck at exactly N".
pub fn storage_init(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
    min_size: u64,
) -> wgpu::Buffer {
    let size = (bytes.len() as u64).max(min_size).max(16).next_multiple_of(4);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buf, 0, bytes);
    }
    buf
}

/// Convenience: `[u32; N]` description of a storage binding.
pub fn storage_entry(binding: u32, read_only: bool, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
