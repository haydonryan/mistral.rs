//! Unified MoE experts layer supporting multiple backends and weight formats.
//!
//! `MoEExperts` does NOT carry the gate (router); the caller computes routing.
//! Three orthogonal axes, each in one place: [`config`] (which backend to run),
//! [`checkpoint`] (what's on disk -> canonical ENK), and [`backends`] (materialize + forward).
//! [`forward`] holds the per-call shapes.
//!
//! # Per-expert device support
//!
//! When `expert_cpu_indices` is provided, the forward pass splits routing between a GPU backend
//! (Fused/Cutlass/Cutile) and a CPU gather-based backend (`FastExpertsWeights` on CPU). This
//! enables CPU expert inference where a subset of experts reside on CPU, with async overlap.

mod backends;
mod checkpoint;
pub(crate) use checkpoint::{expert_stack_available, rebuild_expert_stack};
mod config;
mod forward;

use candle_core::{Device, Result, Tensor};
use mistralrs_quant::{IsqType, QuantizedConfig, ShardedVarBuilder, SumAllReduce};
use rayon::ThreadPool;
use std::collections::HashSet;
use std::sync::mpsc;
use std::sync::Arc;
use std::sync::LazyLock;

use crate::layers::Activation;

use super::router_statistics::SharedRouterStatistics;

pub use config::{prelog_moe_backend, ExpertProj, ExpertProjNames, MoEExpertsConfig};

#[cfg(feature = "cutile")]
use backends::CutileExpertsWeights;
#[cfg(feature = "cuda")]
use backends::CutlassExpertsWeights;
use backends::{
    experts_are_prequantized, FastExpertsWeights, FusedExpertsWeights, StackedExpertWeights,
};
use checkpoint::ExpertCheckpoint;
use config::{BackendChoice, MoEExpertsBackend};
use forward::{MoEForward, MoEForwardConfig, MoEForwardShape};

/// Global Rayon thread pool for CPU expert computation, enabling async overlap with GPU.
static CPU_EXPERT_POOL: LazyLock<ThreadPool> = LazyLock::new(|| {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .max(2);
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|idx| format!("moe-cpu-{idx}"))
        .build()
        .expect("Failed to build CPU expert thread pool")
});

/// MoE experts layer without the gate; the caller computes routing weights + topk indices.
///
/// # Per-expert device placement
///
/// When `expert_cpu_indices` is non-empty, the layer maintains a separate CPU-based
/// `FastExpertsWeights` backend. The forward pass then:
/// 1. Computes GPU expert contributions on the GPU backend (with CPU expert weights zeroed)
/// 2. Spawns CPU expert computation on a dedicated thread pool
/// 3. Sums the results
pub struct MoEExperts {
    backend: MoEExpertsBackendImpl,
    /// Separate CPU backend for experts placed on CPU. Present only when
    /// `expert_cpu_indices` is non-empty and the layer device is GPU.
    cpu_backend: Option<(FastExpertsWeights, HashSet<usize>)>,
    #[allow(dead_code)]
    layer_device: Device,
    act: Activation,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    num_experts: usize,
    num_experts_per_tok: usize,
    all_reduce: SumAllReduce,
    world_size: usize,
    router_stats: Option<SharedRouterStatistics>,
    /// Indices of experts placed on CPU device.
    expert_cpu_set: HashSet<usize>,
}

enum MoEExpertsBackendImpl {
    Fused(FusedExpertsWeights),
    #[cfg(feature = "cutile")]
    Cutile(CutileExpertsWeights),
    #[cfg(feature = "cuda")]
    Cutlass(CutlassExpertsWeights),
    Fast(FastExpertsWeights),
}

impl MoEExpertsBackendImpl {
    fn forward(&self, forward: &MoEForward, config: MoEForwardConfig) -> Result<Tensor> {
        match self {
            Self::Fused(w) => w.forward_impl(forward, config),
            #[cfg(feature = "cutile")]
            Self::Cutile(w) => w
                .forward_impl(forward, config)
                .map_err(|err| err.context("moe experts cutile")),
            #[cfg(feature = "cuda")]
            Self::Cutlass(w) => w
                .forward_impl(forward, config)
                .map_err(|err| err.context("moe experts cutlass")),
            Self::Fast(w) => w.forward_impl(forward, config),
        }
    }
}

// The gather-based forward requires `gather_forward` support from the quantized layer.
fn check_isq_gather_support() -> Result<()> {
    let Some(params) = mistralrs_quant::get_immediate_isq() else {
        return Ok(());
    };
    if let Some(ty) = params.ty {
        if matches!(
            ty,
            IsqType::HQQ4 | IsqType::HQQ8 | IsqType::F8E4M3 | IsqType::F8Q8
        ) {
            candle_core::bail!("ISQ type {ty} is not supported for MoE experts.");
        }
    }
    Ok(())
}

impl MoEExperts {
    /// Create MoEExperts for a standard model: experts live under `vb.pp("experts")`.
    ///
    /// When `expert_cpu_indices` is provided with CPU-expert indices and the layer device is
    /// GPU, a separate CPU gather-based backend is created. Otherwise, the single-backend
    /// path is used (no CPU expert offload).
    ///
    /// # Arguments
    /// * `expert_cpu_indices` - Indices of experts that should be placed on CPU. Empty or None
    ///   means all experts on the layer device.
    pub fn new_with_cpu_experts(
        cfg: &MoEExpertsConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        comm: &Arc<mistralrs_quant::Comm>,
        loading_isq: bool,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
        expert_cpu_indices: Option<&[usize]>,
    ) -> Result<Self> {
        let cpu_indices: Vec<usize> = expert_cpu_indices.map(|s| s.to_vec()).unwrap_or_default();
        let cpu_set: HashSet<usize> = cpu_indices.iter().copied().collect();

        // Build the primary backend (GPU or CPU-gather)
        let mut experts = Self::new(
            cfg,
            vb.clone(),
            layer_device.clone(),
            comm,
            loading_isq,
            quantization_config,
            act,
            None,
        )?;
        if !cpu_indices.is_empty() && layer_device.is_cuda() {
            experts.cpu_backend =
                Self::build_cpu_backend(cfg, vb, comm, quantization_config, &cpu_set);
        }
        experts.expert_cpu_set = cpu_set;

        Ok(experts)
    }

    /// Create MoEExperts for a standard model: experts live under `vb.pp("experts")`.
    ///
    /// When `expert_devices` is provided and contains CPU-resident experts, this also
    /// creates a CPU gather backend and configures the async overlap forward path.
    pub fn new(
        cfg: &MoEExpertsConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        comm: &Arc<mistralrs_quant::Comm>,
        loading_isq: bool,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
        expert_devices: Option<Vec<Device>>,
    ) -> Result<Self> {
        // Derive CPU expert indices from expert_devices if provided.
        let cpu_indices: Vec<usize> = expert_devices
            .as_ref()
            .map(|devs| {
                devs.iter()
                    .enumerate()
                    .filter(|(_, d)| d.is_cpu())
                    .map(|(i, _)| i)
                    .collect()
            })
            .unwrap_or_default();
        let cpu_set: HashSet<usize> = cpu_indices.iter().copied().collect();

        let experts_vb = vb.pp("experts").set_device(layer_device.clone());
        if let Some(fast) = FastExpertsWeights::from_uqff(cfg, &experts_vb, comm)? {
            let mut experts = Self::from_backend(
                MoEExpertsBackendImpl::Fast(fast),
                cfg,
                layer_device.clone(),
                comm,
                quantization_config,
                act,
                None,
            );
            if !cpu_indices.is_empty() && layer_device.is_cuda() {
                experts.cpu_backend =
                    Self::build_cpu_backend(cfg, vb, comm, quantization_config, &cpu_set);
            }
            experts.expert_cpu_set = cpu_set;
            return Ok(experts);
        }
        check_isq_gather_support()?;
        let choice = BackendChoice::new(
            layer_device.clone(),
            experts_vb.dtype(),
            loading_isq,
            quantization_config,
            act,
        );
        // only the stacked backends need a readable checkpoint; Fast detects with a dummy fallback
        let backend_impl =
            match MoEExpertsBackend::resolve(&choice) {
                MoEExpertsBackend::Fused => {
                    let mut stacked = StackedExpertWeights::from_checkpoint(
                        &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                    )?;
                    if let Some(ref devs) = expert_devices {
                        stacked = stacked.with_expert_devices(Some(devs.as_slice()))?;
                    }
                    MoEExpertsBackendImpl::Fused(FusedExpertsWeights { w: stacked })
                }
                #[cfg(feature = "cutile")]
                MoEExpertsBackend::Cutile => {
                    MoEExpertsBackendImpl::Cutile(CutileExpertsWeights::from_checkpoint(
                        &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                        expert_devices.as_deref(),
                    )?)
                }
                #[cfg(feature = "cuda")]
                MoEExpertsBackend::Cutlass => {
                    MoEExpertsBackendImpl::Cutlass(CutlassExpertsWeights::from_checkpoint(
                        &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                        expert_devices.as_deref(),
                    )?)
                }
                MoEExpertsBackend::Fast => {
                    if experts_are_prequantized(quantization_config, &experts_vb) {
                        MoEExpertsBackendImpl::Fast(FastExpertsWeights::load_prequantized(
                            cfg,
                            vb.clone(),
                            quantization_config,
                        )?)
                    } else {
                        MoEExpertsBackendImpl::Fast(FastExpertsWeights::load_unquantized(
                            cfg,
                            experts_vb,
                            comm,
                            expert_devices.as_deref(),
                        )?)
                    }
                }
            };

        let mut experts = Self::from_backend(
            backend_impl,
            cfg,
            layer_device.clone(),
            comm,
            quantization_config,
            act,
            None,
        );
        if !cpu_indices.is_empty() && layer_device.is_cuda() {
            experts.cpu_backend =
                Self::build_cpu_backend(cfg, vb, comm, quantization_config, &cpu_set);
        }
        experts.expert_cpu_set = cpu_set;
        Ok(experts)
    }

    /// Build a CPU gather backend for the given set of CPU expert indices.
    fn build_cpu_backend(
        cfg: &MoEExpertsConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<mistralrs_quant::Comm>,
        quantization_config: &Option<QuantizedConfig>,
        cpu_set: &HashSet<usize>,
    ) -> Option<(FastExpertsWeights, HashSet<usize>)> {
        if cpu_set.is_empty() {
            return None;
        }
        let cpu_vb = vb.clone().pp("experts").set_device(Device::Cpu);
        let cpu_backend =
            if let Some(fast) = FastExpertsWeights::from_uqff(cfg, &cpu_vb, comm).ok()? {
                fast
            } else if experts_are_prequantized(quantization_config, &cpu_vb) {
                FastExpertsWeights::load_prequantized(
                    cfg,
                    vb.clone().set_device(Device::Cpu),
                    quantization_config,
                )
                .ok()?
            } else {
                FastExpertsWeights::load_unquantized(cfg, cpu_vb, comm, None).ok()?
            };
        Some((cpu_backend, cpu_set.clone()))
    }

    /// Re-configure the CPU expert set after construction. Used when topology provides
    /// per-layer expert CPU indices after model creation.
    pub fn set_cpu_experts(&mut self, cpu_indices: Option<&[usize]>) {
        let set: HashSet<usize> = cpu_indices
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        self.expert_cpu_set = set;
        if self.expert_cpu_set.is_empty() {
            self.cpu_backend = None;
        }
        if let Some((_, ref mut s)) = self.cpu_backend {
            *s = self.expert_cpu_set.clone();
        }
    }

    /// Create MoEExperts from a VB already at the experts level (gemma4's flat `moe.*`, no
    /// `experts.*` sublevel).
    pub fn new_direct(
        cfg: &MoEExpertsConfig,
        experts_vb: ShardedVarBuilder,
        comm: &Arc<mistralrs_quant::Comm>,
        loading_isq: bool,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
    ) -> Result<Self> {
        if let Some(fast) = FastExpertsWeights::from_uqff(cfg, &experts_vb, comm)? {
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::Fast(fast),
                cfg,
                experts_vb.device().clone(),
                comm,
                quantization_config,
                act,
                None,
            ));
        }
        check_isq_gather_support()?;
        let device = experts_vb.device().clone();
        let choice = BackendChoice::new(
            device.clone(),
            experts_vb.dtype(),
            loading_isq,
            quantization_config,
            act,
        );
        // only the stacked backends need a readable checkpoint; Fast detects with a dummy fallback
        let backend_impl = match MoEExpertsBackend::resolve(&choice) {
            MoEExpertsBackend::Fused => MoEExpertsBackendImpl::Fused(FusedExpertsWeights {
                w: StackedExpertWeights::from_checkpoint(&ExpertCheckpoint::new(
                    cfg,
                    experts_vb.clone(),
                    comm,
                )?)?,
            }),
            #[cfg(feature = "cutile")]
            MoEExpertsBackend::Cutile => {
                MoEExpertsBackendImpl::Cutile(CutileExpertsWeights::from_checkpoint(
                    &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                    None,
                )?)
            }
            #[cfg(feature = "cuda")]
            MoEExpertsBackend::Cutlass => {
                MoEExpertsBackendImpl::Cutlass(CutlassExpertsWeights::from_checkpoint(
                    &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                    None,
                )?)
            }
            MoEExpertsBackend::Fast => {
                if experts_are_prequantized(quantization_config, &experts_vb) {
                    candle_core::bail!(
                        "Pre-quantized experts are not supported for flat expert trees."
                    );
                }
                MoEExpertsBackendImpl::Fast(FastExpertsWeights::load_unquantized(
                    cfg, experts_vb, comm, None,
                )?)
            }
        };

        Ok(Self::from_backend(
            backend_impl,
            cfg,
            device,
            comm,
            quantization_config,
            act,
            None,
        ))
    }

    /// Create MoEExperts from a VB already at the experts level, with CPU expert support.
    pub fn new_direct_with_cpu_experts(
        cfg: &MoEExpertsConfig,
        experts_vb: ShardedVarBuilder,
        comm: &Arc<mistralrs_quant::Comm>,
        loading_isq: bool,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
        expert_cpu_indices: Option<&[usize]>,
    ) -> Result<Self> {
        let cpu_indices: Vec<usize> = expert_cpu_indices.map(|s| s.to_vec()).unwrap_or_default();
        let cpu_set: HashSet<usize> = cpu_indices.iter().copied().collect();
        let device = experts_vb.device().clone();

        let mut experts = Self::new_direct(
            cfg,
            experts_vb.clone(),
            comm,
            loading_isq,
            quantization_config,
            act,
        )?;
        experts.expert_cpu_set = cpu_set;

        if !cpu_indices.is_empty() && device.is_cuda() {
            let cpu_vb = experts_vb.clone().set_device(Device::Cpu);
            let cpu_backend = if let Some(fast) = FastExpertsWeights::from_uqff(cfg, &cpu_vb, comm)?
            {
                fast
            } else {
                FastExpertsWeights::load_unquantized(cfg, cpu_vb, comm, None)?
            };
            experts.cpu_backend = Some((cpu_backend, experts.expert_cpu_set.clone()));
        }

        Ok(experts)
    }

    /// Check whether a specific expert index is on CPU.
    pub fn is_cpu_expert(&self, expert_idx: usize) -> bool {
        self.expert_cpu_set.contains(&expert_idx)
    }

    /// Returns the number of CPU-resident experts.
    pub fn num_cpu_experts(&self) -> usize {
        self.expert_cpu_set.len()
    }

    /// Returns the number of GPU-resident experts.
    pub fn num_gpu_experts(&self) -> usize {
        self.num_experts.saturating_sub(self.expert_cpu_set.len())
    }

    fn from_backend(
        backend: MoEExpertsBackendImpl,
        cfg: &MoEExpertsConfig,
        layer_device: Device,
        comm: &Arc<mistralrs_quant::Comm>,
        _quantization_config: &Option<QuantizedConfig>,
        act: Activation,
        router_stats: Option<SharedRouterStatistics>,
    ) -> Self {
        Self {
            backend,
            cpu_backend: None,
            layer_device,
            act,
            num_experts: cfg.num_experts,
            num_experts_per_tok: cfg.num_experts_per_tok,
            all_reduce: SumAllReduce::new(comm),
            world_size: comm.world_size(),
            router_stats,
            expert_cpu_set: HashSet::new(),
        }
    }

    /// Internal helper: build a per-assignment mask tensor that flags CPU-expert positions.
    /// Returns a [num_tokens, num_experts_per_tok] f32 tensor: 1.0 for CPU expert, 0.0 for GPU expert.
    fn build_cpu_mask(&self, topk_ids: &Tensor) -> Result<Tensor> {
        if self.expert_cpu_set.is_empty() {
            return Tensor::zeros(topk_ids.shape(), candle_core::DType::F32, topk_ids.device());
        }
        let ids_flat: Vec<u32> = topk_ids.flatten_all()?.to_vec1()?;
        let mask_data: Vec<f32> = ids_flat
            .iter()
            .map(|&id| {
                if self.expert_cpu_set.contains(&(id as usize)) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        Tensor::from_slice(&mask_data, topk_ids.shape(), topk_ids.device())
    }

    /// Attach a shared statistics collector to record routing decisions.
    ///
    /// When set, every call to [`forward`] will record the top-k expert
    /// IDs and their routing weights into the collector.
    pub fn attach_router_statistics(&mut self, stats: SharedRouterStatistics) {
        self.router_stats = Some(stats);
    }

    /// Forward pass through experts
    ///
    /// # Arguments
    /// * `xs` - Input tensor of shape [batch, seq_len, hidden_dim]
    /// * `topk_weights` - Top-k routing weights of shape [num_tokens, num_experts_per_tok]
    /// * `topk_ids` - Top-k expert indices of shape [num_tokens, num_experts_per_tok]
    ///
    /// # Returns
    /// Output tensor of shape [batch, seq_len, hidden_dim]
    pub fn forward(&self, xs: &Tensor, topk_weights: Tensor, topk_ids: &Tensor) -> Result<Tensor> {
        if let Some(ref stats) = self.router_stats {
            let ids: Vec<u32> = topk_ids.flatten_all()?.to_vec1()?;
            let weights: Vec<f32> = topk_weights.flatten_all()?.to_vec1()?;
            stats
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record(&ids, &weights);
        }

        let (batch_size, seq_len, hidden_dim) = xs.dims3()?;
        let shape = MoEForwardShape::new(batch_size, seq_len, hidden_dim);

        // If no CPU backend or no CPU experts, use the single-backend path
        if self.cpu_backend.is_none() || self.expert_cpu_set.is_empty() {
            let xs_flat = xs.reshape(shape.flat())?;
            let forward = MoEForward {
                xs,
                xs_flat: &xs_flat,
                topk_weights: &topk_weights,
                topk_ids,
                original_dtype: xs.dtype(),
                shape,
            };
            let config = self.forward_config();
            let mut ys = self
                .backend
                .forward(&forward, config)
                .map_err(|err| err.context("moe experts forward"))?;

            let sharded = match &self.backend {
                MoEExpertsBackendImpl::Fast(w) => w.sharded,
                _ => true,
            };
            if self.world_size > 1 && sharded {
                ys = self.all_reduce.sum_all_reduce(&ys)?;
            }

            return ys.reshape(shape.output());
        }

        // ---- Per-expert device split path with async CPU overlap ----
        let cpu_backend = &self
            .cpu_backend
            .as_ref()
            .ok_or_else(|| {
                candle_core::Error::Msg(
                    "cpu_backend unexpectedly absent in per-expert CPU/GPU split forward path"
                        .to_string(),
                )
            })?
            .0;

        // 1. Build CPU mask (1.0 = CPU expert assignment, 0.0 = GPU expert assignment)
        let cpu_mask = self.build_cpu_mask(topk_ids)?;
        let gpu_mask = {
            let ones = Tensor::ones(topk_ids.shape(), candle_core::DType::F32, topk_ids.device())?;
            (ones - cpu_mask.clone())?
        };

        // 2. Create weight tensors with opposite contributions zeroed
        let gpu_weights = (topk_weights.to_dtype(candle_core::DType::F32)? * gpu_mask)?;
        let cpu_weights = (topk_weights.to_dtype(candle_core::DType::F32)? * cpu_mask)?;

        // 3. Kick off CPU expert computation on separate thread pool (overlap with GPU)
        let cpu_weights_cpu = cpu_weights.to_device(&Device::Cpu)?;
        let cpu_ids_cpu = topk_ids.to_device(&Device::Cpu)?;
        let xs_cpu = xs.to_device(&Device::Cpu)?;
        let cpu_shape = MoEForwardShape::new(batch_size, seq_len, hidden_dim);
        let cpu_original_dtype = xs.dtype();
        let config = self.forward_config();
        let cpu_backend_clone = cpu_backend.clone();

        let (cpu_tx, cpu_rx) = mpsc::channel();
        CPU_EXPERT_POOL.spawn(move || {
            let result = (|| -> Result<Tensor> {
                let cpu_forward = MoEForward {
                    xs: &xs_cpu,
                    xs_flat: &xs_cpu.reshape(cpu_shape.flat())?,
                    topk_weights: &cpu_weights_cpu,
                    topk_ids: &cpu_ids_cpu,
                    original_dtype: cpu_original_dtype,
                    shape: cpu_shape,
                };
                cpu_backend_clone
                    .forward_gather(&cpu_forward, config)
                    .map_err(|err| err.context("moe experts cpu gather forward"))
            })();
            let _ = cpu_tx.send(result);
        });

        // 4. Compute GPU expert contributions on the primary backend (overlaps with CPU)
        let xs_flat = xs.reshape(shape.flat())?;
        let gpu_forward = MoEForward {
            xs,
            xs_flat: &xs_flat,
            topk_weights: &gpu_weights,
            topk_ids,
            original_dtype: xs.dtype(),
            shape,
        };
        let mut ys_gpu = self
            .backend
            .forward(&gpu_forward, config)
            .map_err(|err| err.context("moe experts gpu forward"))?;

        let sharded = match &self.backend {
            MoEExpertsBackendImpl::Fast(w) => w.sharded,
            _ => true,
        };
        if self.world_size > 1 && sharded {
            ys_gpu = self.all_reduce.sum_all_reduce(&ys_gpu)?;
        }

        // 5. Wait for CPU expert results and sum with GPU output
        let ys_cpu = cpu_rx
            .recv()
            .map_err(|_| candle_core::Error::Msg("CPU expert channel closed".into()))?
            .map_err(|err| err.context("moe experts cpu gather forward"))?;

        let ys_cpu = ys_cpu.to_device(xs.device())?;
        let ys = (ys_gpu + ys_cpu)?;
        ys.reshape(shape.output())
    }

    fn forward_config(&self) -> MoEForwardConfig {
        MoEForwardConfig {
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            act: self.act,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_cpu_expert_set_empty() {
        let experts = MoEExperts {
            backend: MoEExpertsBackendImpl::Fast(backends::FastExpertsWeights {
                fused_gate_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                fused_up_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                fused_down_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                sharded: false,
            }),
            cpu_backend: None,
            layer_device: Device::Cpu,
            act: crate::layers::Activation::Silu,
            num_experts: 4,
            num_experts_per_tok: 2,
            all_reduce: SumAllReduce::new(&Arc::new(
                mistralrs_quant::Comm::from_device(mistralrs_quant::Id::new(), &Device::Cpu, 0, 1)
                    .unwrap(),
            )),
            world_size: 1,
            router_stats: None,
            expert_cpu_set: HashSet::new(),
        };

        assert_eq!(experts.num_cpu_experts(), 0);
        assert_eq!(experts.num_gpu_experts(), 4);
        assert!(!experts.is_cpu_expert(0));
        assert!(!experts.is_cpu_expert(3));
    }

    #[test]
    fn test_cpu_expert_set_with_indices() {
        let experts = MoEExperts {
            backend: MoEExpertsBackendImpl::Fast(backends::FastExpertsWeights {
                fused_gate_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                fused_up_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                fused_down_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                sharded: false,
            }),
            cpu_backend: None,
            layer_device: Device::Cpu,
            act: crate::layers::Activation::Silu,
            num_experts: 8,
            num_experts_per_tok: 3,
            all_reduce: SumAllReduce::new(&Arc::new(
                mistralrs_quant::Comm::from_device(mistralrs_quant::Id::new(), &Device::Cpu, 0, 1)
                    .unwrap(),
            )),
            world_size: 1,
            router_stats: None,
            expert_cpu_set: [2, 5, 7].iter().copied().collect(),
        };

        assert!(experts.is_cpu_expert(2));
        assert!(experts.is_cpu_expert(5));
        assert!(experts.is_cpu_expert(7));
        assert!(!experts.is_cpu_expert(0));
        assert!(!experts.is_cpu_expert(3));
        assert!(!experts.is_cpu_expert(6));

        assert_eq!(experts.num_cpu_experts(), 3);
        assert_eq!(experts.num_gpu_experts(), 5);
    }

    #[test]
    fn test_build_cpu_mask_empty() -> Result<()> {
        let experts = MoEExperts {
            backend: MoEExpertsBackendImpl::Fast(backends::FastExpertsWeights {
                fused_gate_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                fused_up_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                fused_down_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                sharded: false,
            }),
            cpu_backend: None,
            layer_device: Device::Cpu,
            act: crate::layers::Activation::Silu,
            num_experts: 4,
            num_experts_per_tok: 2,
            all_reduce: SumAllReduce::new(&Arc::new(
                mistralrs_quant::Comm::from_device(mistralrs_quant::Id::new(), &Device::Cpu, 0, 1)
                    .unwrap(),
            )),
            world_size: 1,
            router_stats: None,
            expert_cpu_set: HashSet::new(),
        };

        let topk_ids = Tensor::new(&[[0u32, 1], [2, 3]], &Device::Cpu)?;
        let mask = experts.build_cpu_mask(&topk_ids)?;
        let mask_vec: Vec<f32> = mask.flatten_all()?.to_vec1()?;
        assert_eq!(mask_vec, vec![0.0; 4]);
        Ok(())
    }

    #[test]
    fn test_build_cpu_mask_with_cpu_experts() -> Result<()> {
        let experts = MoEExperts {
            backend: MoEExpertsBackendImpl::Fast(backends::FastExpertsWeights {
                fused_gate_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                fused_up_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                fused_down_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                sharded: false,
            }),
            cpu_backend: None,
            layer_device: Device::Cpu,
            act: crate::layers::Activation::Silu,
            num_experts: 4,
            num_experts_per_tok: 2,
            all_reduce: SumAllReduce::new(&Arc::new(
                mistralrs_quant::Comm::from_device(mistralrs_quant::Id::new(), &Device::Cpu, 0, 1)
                    .unwrap(),
            )),
            world_size: 1,
            router_stats: None,
            expert_cpu_set: [1, 3].iter().copied().collect(),
        };

        let topk_ids = Tensor::new(&[[0u32, 1], [2, 3]], &Device::Cpu)?;
        let mask = experts.build_cpu_mask(&topk_ids)?;
        let mask_vec: Vec<f32> = mask.flatten_all()?.to_vec1()?;
        assert_eq!(mask_vec, vec![0.0, 1.0, 0.0, 1.0]);
        Ok(())
    }

    #[test]
    fn test_set_cpu_experts_updates_set() {
        let mut experts = MoEExperts {
            backend: MoEExpertsBackendImpl::Fast(backends::FastExpertsWeights {
                fused_gate_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                fused_up_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                fused_down_proj: Arc::new(mistralrs_quant::DummyLayer::placeholder(
                    mistralrs_quant::DummyLayerInfo::unknown(),
                )),
                sharded: false,
            }),
            cpu_backend: None,
            layer_device: Device::Cpu,
            act: crate::layers::Activation::Silu,
            num_experts: 8,
            num_experts_per_tok: 2,
            all_reduce: SumAllReduce::new(&Arc::new(
                mistralrs_quant::Comm::from_device(mistralrs_quant::Id::new(), &Device::Cpu, 0, 1)
                    .unwrap(),
            )),
            world_size: 1,
            router_stats: None,
            expert_cpu_set: HashSet::new(),
        };

        assert_eq!(experts.num_cpu_experts(), 0);

        experts.set_cpu_experts(Some(&[0, 2, 4]));
        assert_eq!(experts.num_cpu_experts(), 3);
        assert!(experts.is_cpu_expert(0));
        assert!(experts.is_cpu_expert(2));
        assert!(experts.is_cpu_expert(4));
        assert!(!experts.is_cpu_expert(1));

        experts.set_cpu_experts(None);
        assert_eq!(experts.num_cpu_experts(), 0);
    }
}
