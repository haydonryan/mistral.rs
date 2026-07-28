//! Profile-experts command for MoE expert placement optimization
//!
//! Runs inference on a dataset, collects per-expert invocation statistics,
//! ranks experts by frequency, and generates a topology YAML that places
//! hot experts on GPU and cold experts on CPU based on a VRAM budget.

use std::path::PathBuf;

use anyhow::{Context, Result};
use mistralrs_core::{
    initialize_logging, Constraint, NormalRequest, Request, RequestMessage, Response,
    SamplingParams,
};
use mistralrs_server_core::mistralrs_for_server_builder::MistralRsForServerBuilder;
use tracing::info;

use crate::args::{GlobalOptions, ModelType};

use super::serve::{
    apply_quant_resolution, convert_to_model_selected, extract_device_settings,
    extract_isq_setting, extract_paged_attn_settings, model_quantization_mut,
};

/// Configuration for the profile-experts command.
pub struct ProfileConfig {
    /// Path to write the router statistics CSV.
    pub stats_output: Option<PathBuf>,
    /// Path to write the generated topology YAML.
    pub topology_output: Option<PathBuf>,
    /// VRAM budget in GB for GPU expert placement.
    pub vram_gb: f64,
    /// KV cache reserve as a fraction of VRAM (0.0 - 1.0).
    pub kv_cache_reserve: f64,
    /// Number of tokens to generate for profiling.
    pub profile_tokens: usize,
    /// Number of experts per MoE layer (auto-detected if not specified).
    pub num_experts: Option<usize>,
    /// Number of MoE layers (auto-detected if not specified).
    pub num_moe_layers: Option<usize>,
}

impl Default for ProfileConfig {
    fn default() -> Self {
        Self {
            stats_output: None,
            topology_output: None,
            vram_gb: 96.0,
            kv_cache_reserve: 0.1,
            profile_tokens: 512,
            num_experts: None,
            num_moe_layers: None,
        }
    }
}

/// Run the profile-experts command.
///
/// Flow:
/// 1. Load the model with router statistics collection enabled
/// 2. Run inference on a synthetic prompt to collect expert invocation data
/// 3. Save the raw statistics to CSV
/// 4. Read CSV, rank experts by invocation frequency
/// 5. Fit hot experts to GPU based on VRAM budget
/// 6. Generate a topology YAML with expert_cpu_indices per layer
pub async fn run_profile_experts(
    mut model_type: ModelType,
    global: GlobalOptions,
    config: ProfileConfig,
) -> Result<()> {
    initialize_logging();

    let model_id = extract_model_id(&model_type);
    println!("\n🔬 Profiling experts for model: {}", model_id);
    println!("    VRAM budget: {:.1} GB", config.vram_gb);
    println!(
        "    KV cache reserve: {:.0}%",
        config.kv_cache_reserve * 100.0
    );
    println!("    Profile tokens: {}", config.profile_tokens);
    println!();

    // Set collect_statistics on the quantization options so it flows through
    // to ModelSelected and then to the pipeline's NormalSpecificConfig.
    let stats_path = config
        .stats_output
        .clone()
        .unwrap_or_else(|| PathBuf::from("expert_stats.csv"));

    if let Some(quant) = model_quantization_mut(&mut model_type) {
        quant.collect_statistics = Some(stats_path.clone());
    }

    // Convert args and prepare model loading
    let matformer = Default::default();
    apply_quant_resolution(&mut model_type, &global.token_source, &matformer).await?;
    let model_selected = convert_to_model_selected(&model_type, &matformer)?;

    let (
        paged_attn,
        paged_attn_gpu_mem,
        paged_attn_gpu_mem_usage,
        paged_ctxt_len,
        paged_attn_block_size,
        paged_cache_type,
    ) = extract_paged_attn_settings(&model_type);
    let (cpu, device_layers) = extract_device_settings(&model_type);
    let isq = extract_isq_setting(&model_type);

    println!(
        "📊 Collecting router statistics to: {}",
        stats_path.display()
    );

    // Build using the server builder
    let builder = MistralRsForServerBuilder::new()
        .with_model(model_selected)
        .with_max_seqs(1)
        .with_no_kv_cache(false)
        .with_token_source(global.token_source)
        .with_interactive_mode(false)
        .with_prefix_cache_n(0)
        .with_disable_eos_stop(true)
        .set_paged_attn(paged_attn)
        .with_cpu(cpu)
        .with_seed_optional(global.seed)
        .with_num_device_layers_optional(device_layers)
        .with_in_situ_quant_optional(isq)
        .with_paged_attn_gpu_mem_optional(paged_attn_gpu_mem)
        .with_paged_attn_gpu_mem_usage_optional(paged_attn_gpu_mem_usage)
        .with_paged_ctxt_len_optional(paged_ctxt_len)
        .with_paged_attn_block_size_optional(paged_attn_block_size)
        .with_paged_attn_cache_type(paged_cache_type);

    let mistralrs = builder.build().await?;

    println!(
        "✅ Model loaded. Profiling with {} tokens...",
        config.profile_tokens
    );

    // Run inference to collect router statistics
    let mut sampling_params = SamplingParams::deterministic();
    sampling_params.max_len = Some(config.profile_tokens);

    let sender = mistralrs.get_sender(None).context("Failed to get sender")?;
    let (tx, mut rx) = tokio::sync::mpsc::channel(100);

    // Use a simple token prompt for profiling
    let prompt_tokens: Vec<u32> = (1..=64).collect();

    let req = Request::Normal(Box::new(NormalRequest {
        id: mistralrs.next_request_id(),
        messages: RequestMessage::CompletionTokens(prompt_tokens),
        sampling_params,
        response: tx,
        return_logprobs: false,
        is_streaming: false,
        constraint: Constraint::None,
        suffix: None,
        tools: None,
        tool_choice: None,
        logits_processors: None,
        return_raw_logits: false,
        web_search_options: None,
        enable_code_execution: false,
        enable_shell: false,
        shell_options: None,
        code_execution_permission: None,
        code_execution_approval_notifier: None,
        agent_permission: None,
        agent_approval_handler: None,
        agent_approval_notifier: None,
        session_id: None,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        model_id: None,
        truncate_sequence: false,
        files: None,
        input_files: Vec::new(),
    }));

    sender.send(req).await?;

    // Wait for completion
    loop {
        match rx.recv().await {
            Some(Response::Done(response)) => {
                info!(
                    "Profile inference complete ({} prompt tokens, {} completion tokens)",
                    response.usage.avg_prompt_tok_per_sec as usize,
                    response.usage.avg_compl_tok_per_sec as usize
                );
                break;
            }
            Some(Response::CompletionDone(response)) => {
                info!(
                    "Profile inference complete ({} prompt tokens, {} completion tokens)",
                    response.usage.avg_prompt_tok_per_sec as usize,
                    response.usage.avg_compl_tok_per_sec as usize
                );
                break;
            }
            Some(Response::InternalError(e)) => anyhow::bail!("Internal error: {e:?}"),
            Some(Response::ModelError(e, _)) => anyhow::bail!("Model error: {e}"),
            Some(Response::ValidationError(e)) => anyhow::bail!("Validation error: {e:?}"),
            Some(Response::AgenticToolCallProgress { .. }) => continue,
            Some(Response::BlockDenoisingProgress(_)) => continue,
            Some(Response::File(_)) => continue,
            Some(_) => anyhow::bail!("Unexpected response type"),
            None => anyhow::bail!("No response received"),
        }
    }

    // Drop the mistralrs instance to trigger statistics save via Drop on NormalPipeline.
    // The statistics are saved when the pipeline is dropped, which happens after
    // the engine thread terminates. We wait for the file to appear with a retry loop.
    println!("⏳ Waiting for statistics to be saved...");
    drop(mistralrs);

    // Retry loop: the pipeline save happens on the engine thread asynchronously
    let stats_csv = {
        let stats_path = &stats_path;
        let mut retries = 0u32;
        let max_retries = 20u32;
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            match std::fs::read_to_string(stats_path) {
                Ok(content) if !content.trim().is_empty() => break content,
                _ => {
                    retries += 1;
                    if retries >= max_retries {
                        anyhow::bail!(
                            "Statistics file at {} was not written after {} retries. \
                             The model may not have MoE layers or profiling produced no routing data.",
                            stats_path.display(),
                            max_retries
                        );
                    }
                }
            }
        }
    };

    println!("✅ Router statistics saved to: {}", stats_path.display());

    println!("\n📈 Analyzing expert invocation statistics...");
    let topology_yaml = generate_topology_from_stats(
        &stats_csv,
        config.vram_gb,
        config.kv_cache_reserve,
        config.num_experts,
        config.num_moe_layers,
    )?;

    // Write topology YAML
    let topology_path = config
        .topology_output
        .clone()
        .unwrap_or_else(|| PathBuf::from("expert_topology.yml"));

    std::fs::write(&topology_path, &topology_yaml).context("Failed to write topology YAML")?;

    println!("✅ Expert topology written to: {}", topology_path.display());
    println!();
    println!("{}", topology_yaml);

    Ok(())
}

/// Extract model ID from ModelType.
fn extract_model_id(model_type: &ModelType) -> String {
    match model_type {
        ModelType::Auto { model, .. }
        | ModelType::Text { model, .. }
        | ModelType::Multimodal { model, .. }
        | ModelType::Diffusion { model, .. }
        | ModelType::Speech { model, .. }
        | ModelType::Embedding { model, .. } => model.model_id.clone(),
    }
}

/// Parse the router statistics CSV and extract per-expert invocation counts.
///
/// The CSV format from RouterStatistics::save_to_file is:
///   expert,selection_count,frequency,accumulated_weight,average_weight
fn parse_expert_stats(csv: &str) -> Result<Vec<(usize, u64, f64)>> {
    let mut experts: Vec<(usize, u64, f64)> = Vec::new();

    for line in csv.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }

        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() < 2 {
            continue;
        }

        let expert_idx: usize = parts[0]
            .trim()
            .parse()
            .map_err(|e| anyhow::anyhow!("Failed to parse expert index '{}': {e}", parts[0]))?;
        let count: u64 = parts[1]
            .trim()
            .parse()
            .map_err(|e| anyhow::anyhow!("Failed to parse selection count '{}': {e}", parts[1]))?;
        let frequency: f64 = if parts.len() > 2 {
            parts[2].trim().parse().unwrap_or(0.0)
        } else {
            0.0
        };

        experts.push((expert_idx, count, frequency));
    }

    Ok(experts)
}

/// Generate a topology YAML from expert statistics.
///
/// The algorithm:
/// 1. Sort experts by invocation count (descending)
/// 2. Determine how many experts can fit in GPU VRAM (after KV cache reserve)
/// 3. Assign the top N hottest experts to GPU, the rest to CPU
/// 4. Generate a topology YAML with expert_cpu_indices for each layer range
fn generate_topology_from_stats(
    stats_csv: &str,
    vram_gb: f64,
    kv_cache_reserve: f64,
    num_experts_per_layer: Option<usize>,
    num_moe_layers: Option<usize>,
) -> Result<String> {
    let mut experts = parse_expert_stats(stats_csv)?;

    if experts.is_empty() {
        anyhow::bail!(
            "No expert statistics found — the model may not have MoE layers \
             or profiling produced no routing data"
        );
    }

    // Sort by selection count descending
    experts.sort_by(|a, b| b.1.cmp(&a.1));

    let n_experts = num_experts_per_layer.unwrap_or(experts.len());
    let total_invocations: u64 = experts.iter().map(|(_, count, _)| *count).sum();

    println!("    Total experts tracked: {}", experts.len());
    println!("    Total invocations: {}", total_invocations);

    if total_invocations == 0 {
        anyhow::bail!(
            "No expert invocations recorded — the dataset may be too short \
             or the model may not have MoE layers"
        );
    }

    // Calculate how many experts can fit on GPU
    // VRAM budget after KV cache reserve
    let usable_vram = vram_gb * (1.0 - kv_cache_reserve);

    // Per-expert memory estimate in GB
    // A typical MoE expert has 3 weight matrices (gate, up, down)
    // For ~120B MoE model with 256 experts: intermediate_size ~ 4096, hidden_size ~ 7168
    // Each expert ≈ 3 * 4096 * 7168 * 2 bytes ≈ 176 MB at BF16
    // We use 0.18 GB as a reasonable default
    let per_expert_gb = 0.18;

    let max_gpu_experts = (usable_vram / per_expert_gb) as usize;
    let gpu_experts = max_gpu_experts.min(n_experts).max(1);

    // Top `gpu_experts` most-frequent experts go to GPU
    let cpu_expert_indices: Vec<usize> = experts
        .iter()
        .skip(gpu_experts)
        .map(|(idx, _, _)| *idx)
        .collect();

    let hot_invocations: u64 = experts
        .iter()
        .take(gpu_experts)
        .map(|(_, count, _)| *count)
        .sum();
    let hot_pct = if total_invocations > 0 {
        hot_invocations as f64 / total_invocations as f64 * 100.0
    } else {
        0.0
    };

    println!(
        "    Experts on GPU (hottest {}): {:.1}% of invocations",
        gpu_experts, hot_pct
    );
    println!(
        "    Experts on CPU (coldest {}): {:.1}% of invocations",
        cpu_expert_indices.len(),
        100.0 - hot_pct
    );

    // Format the YAML
    let n_layers = num_moe_layers.unwrap_or(48);

    let yaml = if cpu_expert_indices.is_empty() {
        // All experts fit on GPU
        format!(
            "# Expert topology generated by mistralrs profile-experts\n\
             # Model: {n_experts} experts per MoE layer, {n_layers} MoE layers\n\
             # VRAM budget: {vram_gb} GB (KV cache reserve: {kv_reserve}%)\n\
             # All {n_experts} experts fit on GPU — no CPU offloading needed.\n\
             #\n\
             # Generated from profiling with {total_invocations} expert invocations.\n\
             0-{n_layers}:\n\
               expert_cpu_indices: []\n",
            kv_reserve = (kv_cache_reserve * 100.0) as usize,
        )
    } else {
        let mut sorted_cpu: Vec<usize> = cpu_expert_indices.clone();
        sorted_cpu.sort();
        let cpu_list = sorted_cpu
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ");

        format!(
            "# Expert topology generated by mistralrs profile-experts\n\
             # Model: {n_experts} experts per MoE layer, {n_layers} MoE layers\n\
             # VRAM budget: {vram_gb} GB (KV cache reserve: {kv_reserve}%)\n\
             # GPU experts (hottest {gpu_experts}): {hot_pct:.1}% of invocations\n\
             # CPU experts (coldest {cpu_cnt}): {cpu_pct:.1}% of invocations\n\
             #\n\
             # Generated from profiling with {total_invocations} expert invocations.\n\
             # Usage: Add '--topology expert_topology.yml' to your mistralrs command.\n\
             0-{n_layers}:\n\
               expert_cpu_indices: [{cpu_list}]\n",
            kv_reserve = (kv_cache_reserve * 100.0) as usize,
            gpu_experts = gpu_experts,
            cpu_cnt = cpu_expert_indices.len(),
            cpu_pct = 100.0 - hot_pct,
        )
    };

    Ok(yaml)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_expert_stats_basic() {
        let csv = "expert,selection_count,frequency,accumulated_weight,average_weight\n\
                    0,100,0.5,50.0,0.5\n\
                    1,50,0.25,25.0,0.5\n\
                    2,50,0.25,25.0,0.5\n";
        let experts = parse_expert_stats(csv).unwrap();
        assert_eq!(experts.len(), 3);
        assert_eq!(experts[0], (0, 100, 0.5));
        assert_eq!(experts[1], (1, 50, 0.25));
        assert_eq!(experts[2], (2, 50, 0.25));
    }

    #[test]
    fn test_parse_expert_stats_empty() {
        let csv = "expert,selection_count,frequency,accumulated_weight,average_weight\n";
        let experts = parse_expert_stats(csv).unwrap();
        assert!(experts.is_empty());
    }

    #[test]
    fn test_generate_topology_all_gpu() {
        // 5 experts fit in 2 GB VRAM
        let mut csv =
            String::from("expert,selection_count,frequency,accumulated_weight,average_weight\n");
        for i in 0..5 {
            csv.push_str(&format!("{i},100,{}\n", 0.2));
        }
        let yaml = generate_topology_from_stats(&csv, 2.0, 0.1, Some(5), Some(4)).unwrap();
        assert!(yaml.contains("expert_cpu_indices: []") || yaml.contains("no CPU offloading"));
    }

    #[test]
    fn test_generate_topology_some_cpu() {
        // 20 experts, tight VRAM
        let mut csv =
            String::from("expert,selection_count,frequency,accumulated_weight,average_weight\n");
        for i in 0..20 {
            csv.push_str(&format!("{i},50,{}\n", 1.0 / 20.0));
        }
        let yaml = generate_topology_from_stats(&csv, 1.0, 0.1, Some(20), Some(4)).unwrap();
        assert!(yaml.contains("expert_cpu_indices: ["));
        assert!(yaml.contains("0-4:"));
    }

    #[test]
    fn test_generate_topology_no_stats_errors() {
        let csv = "expert,selection_count,frequency,accumulated_weight,average_weight\n";
        let result = generate_topology_from_stats(csv, 96.0, 0.1, Some(256), Some(48));
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("No expert statistics"));
    }

    #[test]
    fn test_ranking_puts_hottest_first() {
        let mut csv =
            String::from("expert,selection_count,frequency,accumulated_weight,average_weight\n");
        csv.push_str("0,10,0.1,5.0,0.5\n");
        csv.push_str("1,100,0.5,50.0,0.5\n");
        csv.push_str("2,50,0.25,25.0,0.5\n");

        let mut experts = parse_expert_stats(&csv).unwrap();
        experts.sort_by(|a, b| b.1.cmp(&a.1));
        assert_eq!(experts[0].0, 1); // Expert 1 is hottest
        assert_eq!(experts[0].1, 100);
        assert_eq!(experts[1].0, 2);
        assert_eq!(experts[2].0, 0); // Expert 0 is coldest
    }
}
