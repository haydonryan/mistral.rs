mod experts;
mod router_statistics;

use mistralrs_quant::Shard;

pub(crate) use experts::{expert_stack_available, rebuild_expert_stack};
pub use experts::{prelog_moe_backend, ExpertProj, ExpertProjNames, MoEExperts, MoEExpertsConfig};
#[allow(unused_imports)]
pub use router_statistics::{RouterStatistics, SharedRouterStatistics};

pub fn shard(dim: usize, rank: usize, world_size: usize) -> Shard {
    Shard::Simple {
        dim,
        rank,
        world_size,
    }
}
