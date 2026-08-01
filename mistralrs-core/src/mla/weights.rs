//! MLA weight caching for efficient decode operations.

#[cfg(all(feature = "cuda", target_family = "unix"))]
use std::sync::Mutex;

#[cfg(all(feature = "cuda", target_family = "unix"))]
use candle_core::{Device, Result, Tensor, D};

#[cfg(all(feature = "cuda", target_family = "unix"))]
use mistralrs_quant::QuantMethod;

/// Cached MLA weight matrices for efficient decode operations.
///
/// Stores the precomputed w_uk and w_uv_t matrices extracted from kv_b_proj.
/// These are computed lazily on first use and cached for subsequent calls.
pub struct MlaWeights {
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    weights: Option<Mutex<Option<(Tensor, Tensor)>>>,
    #[cfg(not(all(feature = "cuda", target_family = "unix")))]
    _phantom: std::marker::PhantomData<()>,
}

impl MlaWeights {
    /// Create a new MlaWeights instance.
    ///
    /// If `paged_attn_enabled` is true and we're on CUDA, allocates the mutex for caching.
    /// Otherwise, the weights are not cached (MLA decode won't be used).
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    pub fn new(paged_attn_enabled: bool, device: Option<&Device>) -> Self {
        let weights = if paged_attn_enabled {
            if let Some(device) = device {
                if matches!(device, Device::Cuda(_)) {
                    Some(Mutex::new(None))
                } else {
                    None
                }
            } else {
                // If no device is provided, assume we may need it
                Some(Mutex::new(None))
            }
        } else {
            None
        };
        Self { weights }
    }

    #[cfg(not(all(feature = "cuda", target_family = "unix")))]
    pub fn new(_paged_attn_enabled: bool, _device: Option<&candle_core::Device>) -> Self {
        Self {
            _phantom: std::marker::PhantomData,
        }
    }

    /// Compute MLA weights from the kv_b_proj layer.
    ///
    /// Extracts w_uk (for K nope projection) and w_uv_t (transposed V projection)
    /// from the kv_b_proj weight matrix.
    ///
    /// # Arguments
    /// * `kv_b_proj` - The kv_b_proj quantized layer
    /// * `device` - Target device for the weights
    /// * `num_attention_heads` - Number of attention heads
    /// * `kv_lora_rank` - KV latent dimension
    /// * `qk_nope_head_dim` - Non-positional head dimension
    /// * `v_head_dim` - Value head dimension
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    pub fn compute_weights(
        kv_b_proj: &dyn QuantMethod,
        device: &Device,
        num_attention_heads: usize,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        v_head_dim: usize,
    ) -> Result<(Tensor, Tensor)> {
        let mut w = kv_b_proj.dequantize_w()?;
        if !w.device().same_device(device) {
            w = w.to_device(device)?;
        }
        let (out_dim, in_dim) = w.dims2()?;
        if in_dim != kv_lora_rank {
            candle_core::bail!(
                "kv_b_proj weight in_dim mismatch: expected {}, got {}",
                kv_lora_rank,
                in_dim
            );
        }
        let per_head_dim = qk_nope_head_dim + v_head_dim;
        if out_dim != num_attention_heads * per_head_dim {
            candle_core::bail!(
                "kv_b_proj weight out_dim mismatch: expected {}, got {}",
                num_attention_heads * per_head_dim,
                out_dim
            );
        }
        let w = w.reshape((num_attention_heads, per_head_dim, kv_lora_rank))?;
        let w_uk = w.narrow(D::Minus2, 0, qk_nope_head_dim)?.contiguous()?;
        let w_uv = w
            .narrow(D::Minus2, qk_nope_head_dim, v_head_dim)?
            .contiguous()?;
        let w_uv_t = w_uv.transpose(1, 2)?.contiguous()?;
        Ok((w_uk, w_uv_t))
    }

    /// Get or compute the MLA weights.
    ///
    /// Returns cached weights if available, otherwise computes and caches them.
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    pub fn get_or_compute(
        &self,
        kv_b_proj: &dyn QuantMethod,
        device: &Device,
        num_attention_heads: usize,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        v_head_dim: usize,
    ) -> Result<(Tensor, Tensor)> {
        let Some(mla_weights) = &self.weights else {
            candle_core::bail!("MLA weights are not initialized on this device");
        };
        // A poisoned lock is recoverable via into_inner() instead of panicking.
        let mut guard = mla_weights.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((w_uk, w_uv_t)) = guard.as_ref() {
            return Ok((w_uk.clone(), w_uv_t.clone()));
        }
        let (w_uk, w_uv_t) = Self::compute_weights(
            kv_b_proj,
            device,
            num_attention_heads,
            kv_lora_rank,
            qk_nope_head_dim,
            v_head_dim,
        )?;
        *guard = Some((w_uk.clone(), w_uv_t.clone()));
        Ok((w_uk, w_uv_t))
    }

    #[cfg(not(all(feature = "cuda", target_family = "unix")))]
    #[allow(dead_code)]
    pub fn get_or_compute(
        &self,
        _kv_b_proj: &dyn mistralrs_quant::QuantMethod,
        _device: &candle_core::Device,
        _num_attention_heads: usize,
        _kv_lora_rank: usize,
        _qk_nope_head_dim: usize,
        _v_head_dim: usize,
    ) -> candle_core::Result<(candle_core::Tensor, candle_core::Tensor)> {
        candle_core::bail!("MLA weights require CUDA support")
    }
}

#[cfg(all(test, feature = "cuda", target_family = "unix"))]
mod tests {
    use candle_core::{Device, Result, Tensor};
    use candle_nn::Linear;
    use mistralrs_quant::{QuantMethod, QuantMethodConfig, UnquantLinear};

    use super::MlaWeights;

    /// Build a plain (unquantized) kv_b_proj so the test can run on CPU.
    ///
    /// Shape is (num_attention_heads * per_head_dim, kv_lora_rank) = (2 * 6, 3),
    /// with values laid out as `row * 3 + col` for 0-based row/col.
    fn test_kv_b_proj() -> Result<UnquantLinear> {
        let weight = Tensor::from_vec((0..36).map(|i| i as f32).collect(), (12, 3), &Device::Cpu)?;
        <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(Linear::new(
            weight, None,
        )))
    }

    #[test]
    fn get_or_compute_recovers_from_poisoned_mutex_and_caches() -> Result<()> {
        // Device None still creates the caching mutex, so we can poison it here.
        let weights = MlaWeights::new(true, None);
        let kv_b_proj = test_kv_b_proj()?;

        // Poison the mutex by panicking while its guard is held.
        let poison_result = std::panic::catch_unwind(|| {
            let _guard = weights.weights.as_ref().unwrap().lock().unwrap();
            panic!("simulated panic while holding MLA weights mutex");
        });
        assert!(poison_result.is_err(), "mutex should be poisoned");

        // get_or_compute must recover via into_inner() instead of panicking,
        // and compute + cache the MLA weights.
        let (w_uk, w_uv_t) = weights.get_or_compute(&kv_b_proj, &Device::Cpu, 2, 3, 2, 4)?;

        assert_eq!(
            w_uk.to_vec3::<f32>()?,
            vec![
                vec![vec![0.0, 1.0, 2.0], vec![3.0, 4.0, 5.0]],
                vec![vec![18.0, 19.0, 20.0], vec![21.0, 22.0, 23.0]],
            ]
        );
        assert_eq!(
            w_uv_t.to_vec3::<f32>()?,
            vec![
                vec![
                    vec![6.0, 9.0, 12.0, 15.0],
                    vec![7.0, 10.0, 13.0, 16.0],
                    vec![8.0, 11.0, 14.0, 17.0],
                ],
                vec![
                    vec![24.0, 27.0, 30.0, 33.0],
                    vec![25.0, 28.0, 31.0, 34.0],
                    vec![26.0, 29.0, 32.0, 35.0],
                ],
            ]
        );

        // The recovered guard stored the computed weights for later calls.
        {
            // The mutex stays poisoned after recovery, so subsequent locks must also
            // use into_inner() to keep the cache usable.
            let guard = weights
                .weights
                .as_ref()
                .unwrap()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let (cached_uk, cached_uv_t) = guard.as_ref().expect("weights should be cached");
            assert_eq!(cached_uk.to_vec3::<f32>()?, w_uk.to_vec3::<f32>()?);
            assert_eq!(cached_uv_t.to_vec3::<f32>()?, w_uv_t.to_vec3::<f32>()?);
        }

        // A second call hits the cache after recovery (continued caching).
        let (cached_uk, cached_uv_t) =
            weights.get_or_compute(&kv_b_proj, &Device::Cpu, 2, 3, 2, 4)?;
        assert_eq!(cached_uk.to_vec3::<f32>()?, w_uk.to_vec3::<f32>()?);
        assert_eq!(cached_uv_t.to_vec3::<f32>()?, w_uv_t.to_vec3::<f32>()?);

        Ok(())
    }
}
