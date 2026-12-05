use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PinnedHostSlice,
    ValidAsZeroBits,
};

use super::{
    PrefillActivations,
    profile::{DeviceProfile, Tuning},
};

pub(super) static KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inference.fatbin"));

pub(super) const THREADS: u32 = 128;

pub(super) fn grid(x: u32, y: u32, shared_mem_bytes: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x, y, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes,
    }
}

macro_rules! launch {
    ($device:expr, $kernel:ident, $grid:expr, $($arg:expr),+ $(,)?) => {{
        let mut args = $device.stream.launch_builder(&$device.$kernel);
        $(args.arg($arg);)+
        // SAFETY: Each call matches the CUDA signature and supplies live,
        // correctly sized buffers. Cudarc tracks reads and writes across streams.
        unsafe { args.launch($grid) }.context(stringify!($kernel))?;
    }};
}
pub(super) use launch;

macro_rules! kernels {
    ($($name:ident),+ $(,)?) => {
        /// Cloning shares the CUDA context, compute stream and loaded kernels.
        #[derive(Clone)]
        pub(super) struct Device {
            pub(super) stream: Arc<CudaStream>,
            pub(super) prefill_activations: PrefillActivations,
            pub(super) profile: DeviceProfile,
            pub(super) tuning: Tuning,
            $(pub(super) $name: CudaFunction,)+
        }

        impl Device {
            pub(super) fn new(ordinal: usize) -> Result<Self> {
                // SAFETY: This only probes for a loadable system CUDA driver.
                ensure!(unsafe { cudarc::driver::sys::is_culib_present() },
                    "could not find the CUDA driver library: Bucle needs an NVIDIA GPU (Pascal or \
                     newer) and its driver; AMD GPUs are not supported");
                let context = CudaContext::new(ordinal)
                    .with_context(|| format!("could not open CUDA device {ordinal}"))?;
                // Automatic event tracking recorded and awaited events on every buffer
                // argument, about 17,000 driver calls per decode token. Work runs on one
                // compute stream for each kind of work. Expert uploads and peer attention
                // use separate streams ordered with explicit events, including the pinned
                // staging transfers, since cudarc will not track those buffers either.
                // SAFETY: No buffer has been allocated yet, so every buffer is untracked,
                // the cache synchronizes every cross-stream use of its slots, and every
                // pinned buffer access waits on an explicit event as described above.
                unsafe { context.disable_event_tracking() };
                let profile = DeviceProfile::read(&context)?;
                let tuning = Tuning::derive(&profile);
                let module = super::load_kernels(&context)?;
                Ok(Self {
                    stream: context.new_stream()?,
                    prefill_activations: PrefillActivations::default(),
                    profile,
                    tuning,
                    $($name: module.load_function(stringify!($name))?,)+
                })
            }
        }
    };
}

kernels!(
    embedding,
    matvec,
    matbatch,
    matvec_q8r,
    matbatch_q8r,
    matvec_q5r,
    matbatch_q5r,
    matvec_q4k,
    matbatch_q4k,
    matvec_q5k,
    matbatch_q5k,
    matvec_q6k,
    matbatch_q6k,
    matvec_multi_q8r,
    matbatch_multi_q8r,
    matvec_multi_q5r,
    matbatch_multi_q5r,
    matvec_nv4r,
    matbatch_nv4r,
    matvec_nl4r,
    matbatch_nl4r,
    matvec_iq2xxs,
    matbatch_iq2xxs,
    matvec_iq2xs,
    matbatch_iq2xs,
    matvec_iq2s,
    matbatch_iq2s,
    matvec_iq3xxs,
    matbatch_iq3xxs,
    matvec_mx8r,
    matbatch_mx8r,
    experts_q8r,
    experts_batch_q8r,
    experts_nv4r,
    experts_batch_nv4r,
    experts_nl4r,
    experts_batch_nl4r,
    experts_iq2xxs,
    experts_batch_iq2xxs,
    experts_iq2xs,
    experts_batch_iq2xs,
    experts_iq2s,
    experts_batch_iq2s,
    experts_iq3xxs,
    experts_batch_iq3xxs,
    experts_q5k,
    experts_batch_q5k,
    experts_mx8r,
    experts_batch_mx8r,
    experts_shared_q8r,
    experts_shared_nv4r,
    experts_shared_nl4r,
    experts_shared_iq2xxs,
    experts_shared_iq2xs,
    experts_shared_iq2s,
    experts_shared_iq3xxs,
    experts_shared_q5k,
    experts_shared_mx8r,
    tiled_q8r,
    tiled_q5r,
    tiled_q4k,
    tiled_q5k,
    tiled_q6k,
    tiled_nv4r,
    tiled_nl4r,
    tiled_iq2xxs,
    tiled_iq2xs,
    tiled_iq2s,
    tiled_iq3xxs,
    tiled_mx8r,
    tiled_multi_q8r,
    tiled_multi_q5r,
    experts_tiled_q8r,
    experts_tiled_nv4r,
    experts_tiled_nl4r,
    experts_tiled_iq2xxs,
    experts_tiled_iq2xs,
    experts_tiled_iq2s,
    experts_tiled_iq3xxs,
    experts_tiled_q5k,
    experts_tiled_mx8r,
    quantize_prefill_q8,
    tiled_q8r_dp4a,
    tiled_q4k_dp4a,
    tiled_q5k_dp4a,
    tiled_q6k_dp4a,
    tiled_multi_q8r_dp4a,
    experts_tiled_q8r_dp4a,
    experts_tiled_nv4r_dp4a,
    experts_tiled_iq2xxs_dp4a,
    experts_tiled_iq2xs_dp4a,
    experts_tiled_iq2s_dp4a,
    experts_tiled_iq3xxs_dp4a,
    experts_tiled_q5k_dp4a,
    matvec_wide,
    matbatch_wide_tiles,
    matvec_columns,
    matbatch_columns,
    normalize,
    mix_scores,
    mix_blend,
    controller_pair,
    blend,
    convolve,
    conv_commit,
    feature_mix,
    rope,
    draft_attend,
    swiglu,
    append_kv,
    append_kv_f16,
    append_kv_q8,
    attend,
    attend_f16,
    attend_q8,
    attend_split,
    attend_split_f16,
    attend_split_q8,
    attend_tiled,
    attend_tiled_f16,
    attend_tiled_q8,
    attend_page,
    attend_merge,
    attend_combine,
    gate,
    add,
    route,
    expert_gather,
    expert_situ,
    expert_scatter,
    loop_contrast,
    expert_subtotal,
    decode_plan,
    decode_merge,
    decode_signal,
    chunk_merge,
    greedy_argmax,
    vision_gemm,
    vision_init,
    vision_layer_norm,
    vision_rope,
    vision_attention,
    vision_residual,
    vision_merge,
);

impl Device {
    pub(super) fn on_new_stream(&self) -> Result<Self> {
        Ok(Self {
            stream: self.stream.context().new_stream()?,
            ..self.clone()
        })
    }

    pub(super) fn buffer<T: DeviceRepr>(&self, len: usize) -> Result<CudaSlice<T>> {
        // SAFETY: Private scratch buffers are initialized by a kernel or a
        // copy before any kernel or host transfer reads them.
        Ok(unsafe { self.stream.alloc(len)? })
    }

    pub(super) fn pinned<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<PinnedHostSlice<T>> {
        // SAFETY: Use cacheable host memory for CPU reads and initialize it
        // before exposing typed slices.
        let mut buffer = unsafe {
            self.stream
                .context()
                .alloc_pinned_with_flags::<T>(len, cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE)?
        };
        unsafe { buffer.as_mut_ptr()?.write_bytes(0, len) };
        Ok(buffer)
    }
}
