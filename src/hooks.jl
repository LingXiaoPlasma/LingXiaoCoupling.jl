# ==============================================================================
# Pure-Julia Polymorphic Extension Hooks for LingXiaoCoupling.jl
#
# All grid-backend, solver-lifecycle, cell-translation, and dynamic-region hooks
# are declared here so extensions can extend `LingXiaoCoupling.<hook>` cleanly
# without cross-extension coupling or hard dependencies on AMReX / Fluid / PIC.
# ==============================================================================

# ------------------------------------------------------------------------------
# Grid-Backend Hooks (pure-Julia defaults; overridden by AMReXExt / future grids)
# ------------------------------------------------------------------------------

"""
    verify_shared_grid(g1, g2) -> Bool

Verify that `g1` and `g2` share the identical underlying grid hierarchy (`g1 === g2`
by default for pure-Julia grids; `amr_core(g1) === amr_core(g2)` for `AbstractAMReXGrid`).
"""
function verify_shared_grid(g1::AbstractPlasmaGrid, g2::AbstractPlasmaGrid)::Bool
    g1 === g2 || throw(
        ArgumentError(
            "Shared-grid coupling requires identical grid instances (got distinct $(typeof(g1)) and $(typeof(g2)))."
        )
    )
    return true
end

"""
    shared_amr(sim::AbstractSharedGridCoupling)

Return the shared AMR hierarchy backing `sim` (implemented by `LingXiaoCouplingAMReXExt`).
"""
function shared_amr end

"""
    active_coupling_levels(g, cfg::CouplingConfig) -> UnitRange{Int}

Return the 0-based AMR level range coupled under `cfg.coupling_levels` (`0:0` by default
for non-AMReX single-level grids).
"""
@inline active_coupling_levels(::AbstractPlasmaGrid, ::CouplingConfig)::UnitRange{Int} = 0:0

"""
    mark_coupling_region!(primary_cs, [secondary_cs,] g, region::CouplingRegion; kwargs...)

Mark active and buffer coupling bits on cell-status masks for `region`.
Implemented by `LingXiaoCouplingAMReXExt` for `AbstractAMReXGrid`.
"""
function mark_coupling_region! end

"""
    compute_sdf_weights!(weights_mfs, g, region::CouplingRegion)

Populate smooth \$C^1\$ cosine SDF weights across `region.blend_width`.
Implemented by `LingXiaoCouplingAMReXExt` for `AbstractAMReXGrid`.
"""
function compute_sdf_weights! end

@inline _empty_sdf_weights(::Any) = Any[]
@inline _empty_region_mask(::Any) = Any[]
@inline _ensure_sdf_weights!(sdf_weights, ::Any, ::Any) = sdf_weights
function _allocate_owned_region_mask end

"""
    _matches_grid_layout(mf, g, lev; nodal = false) -> Bool
    _matches_grid_layout(mfs::AbstractVector, g; nodal = false) -> Bool

Whether cached grid data still lives on the current boxes *and* rank assignment of `g`
(on every level, for a per-level vector). The answer is identical on all MPI ranks, so it
can guard collective reallocation.
"""
function _matches_grid_layout end

@inline function _default_region_mask(primary)
    pg = grid(primary)
    if hasfield(typeof(pg), :cell_status)
        return getfield(pg, :cell_status)
    end
    return _empty_region_mask(pg)
end

@inline _is_gpu_grid(::Any)::Bool = false
@inline _is_gpu_mf(::Any)::Bool = false

# For couplings that loop over cells on the host and have no KernelAbstractions path: on a
# GPU grid those loops would dereference device pointers.
function _require_host_grid(g, label::AbstractString)
    _is_gpu_grid(g) && throw(
        ArgumentError("$label coupling is not yet supported on GPU grids; run it with a CPU AMReX build.")
    )
    return nothing
end

@inline _parallel_ioprocessor(::Any)::Bool = true
@inline _parallel_barrier(::Any) = nothing
@inline _parallel_reduce_max_bool(::Any, val::Bool)::Bool = val

function _rebuild_multiregion_masks!(msim)
    return msim
end

@inline _mr_snapshot_overlap_cells(::Any, ::Any) = nothing
@inline _mr_restore_non_owned_cells!(::Any, ::Any, ::Any, ::Any, ::Any) = nothing

const _DYN_NEW_CELL_BIT = Bit.iDynNewCell_

function _snapshot_kinetic_occupancy end
function _tag_new_cells_bit! end
function _clear_new_cells_bit! end
function _fill_sdf_weights_fab! end
function interp_state end

# ------------------------------------------------------------------------------
# Solver & Snapshot Lifecycle Hooks
# ------------------------------------------------------------------------------

@inline is_moment_maxwell_physics(::Any)::Bool = false

function advance_primary! end
function post_advance_primary! end
function snapshot_primary_state! end
function set_snapshot_t1! end
function invalidate_snapshot! end
function reset_snapshot_buffers! end
function primary_regrid! end
function snapshot_fluid_state! end
function _ensure_snapshot_mfs! end
function _new_primary_snapshot end

function _save_primary_checkpoint! end
function _load_primary_checkpoint! end
function _save_secondary_checkpoint! end
function _load_secondary_checkpoint! end
function _reset_adapter_buffers_after_load! end
function _prepare_regrid_secondary_snapshot! end
function _rebuild_coupled_buffers_after_load! end

function _snapshot_primary_for_dmap end
function _migrate_fluid_after_dmap! end
function _update_pic_dynamic_delta! end
function _mark_pic_node_region! end

"""
    sync_fluid_to_pic!(coupled::CoupledMhdPicSimulation; overwrite_all = false)

Copy MHD magnetic field and bulk moments onto the embedded Hybrid-PIC grid.
"""
function sync_fluid_to_pic! end

"""
    sync_pic_to_fluid!(coupled::CoupledMhdPicSimulation; alpha = coupled.feedback_alpha)

Inject kinetic Hybrid-PIC magnetic field and fluid moment feedback into active MHD cells.
"""
function sync_pic_to_fluid! end

# ------------------------------------------------------------------------------
# Shared Internal Fluid / PIC Cell-Translation & Dynamic-Region Hooks
# ------------------------------------------------------------------------------

function _fluid_eq_type end
function _mhd_val end
function _mhd_bulk_state end
function _mhd_pe_value end
function _mhd_pi_value end
function _multifluid_EM_cell end
function _multifluid_nf end
function _multifluid_species_prim end
function _write_fluid_feedback_cell! end
function _write_multifluid_species! end
function _pic_cell_moments_single end
function _fluid_cell_pressure end
function _detect_cell end
function _find_dynamic_shape end
function _box_bounds end
function _make_box_shape end

"""
    detect_kinetic_boxes(fluid, detector::AbstractRegionDetector;
                         pad_cells = 1, merge_distance = 0.0, max_boxes = 32,
                         level = nothing) -> Vector{BoxShape{Float64}}

Evaluate `detector` across active leaf cells of `fluid`, group flagged cells into
axis-aligned `BoxShape{Float64}` patches, merge nearby boxes, and synchronize across
MPI ranks. Implemented by `LingXiaoCouplingFluidExt`.
"""
function detect_kinetic_boxes end

"""
    update_dynamic_region!(sim::AbstractSharedGridCoupling, source;
                           pad_cells = 1, merge_distance = 0.0, max_boxes = 32,
                           reseed_new_cells = true, prune_deactivated = true) -> Vector{BoxShape{Float64}}

Update the `DynamicRegionShape` inside `coupling_region(sim)` using either an
`AbstractRegionDetector` or an explicit vector of `BoxShape`s.
Implemented by `LingXiaoCouplingAMReXExt`.
"""
function update_dynamic_region! end

"""
    compute_box_costs(sim::AbstractSharedGridCoupling, lev::Integer,
                      weights::LoadBalanceWeights = LoadBalanceWeights()) -> Vector{Float64}

Compute MPI-global computational cost weights per box at AMR level `lev`.
Implemented by `LingXiaoCouplingAMReXExt`.
"""
function compute_box_costs end

"""
    compute_load_imbalance(sim::AbstractSharedGridCoupling,
                           weights::LoadBalanceWeights = LoadBalanceWeights())

Compute per-rank load and global imbalance ratio `max_load / mean_load`.
Implemented by `LingXiaoCouplingAMReXExt`.
"""
function compute_load_imbalance end

"""
    rebalance_coupled!(sim::AbstractSharedGridCoupling;
                       weights::LoadBalanceWeights = LoadBalanceWeights(),
                       method::Symbol = :knapsack,
                       threshold::Real = 1.1) -> Bool

Repartition the shared `AMReX.AmrCore` `DistributionMapping` using kinetic-weighted box costs.
Implemented by `LingXiaoCouplingAMReXExt`.
"""
function rebalance_coupled! end

# ------------------------------------------------------------------------------
# Public Extension Constructor Stubs
# ------------------------------------------------------------------------------

"""
    CoupledFluidSimulation(primary, secondary; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> FluidSolver` simulation.
Implemented by `LingXiaoCouplingFluidExt` when `AMReX` and `LingXiaoFluid` are loaded.
"""
function CoupledFluidSimulation end

"""
    CoupledMhdImplicitPicSimulation(fluid, species_cfgs; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> ImplicitPICSimulation` simulation.
Implemented by `LingXiaoCouplingFluidPICExt` when `AMReX`, `LingXiaoFluid`, and `LingXiaoPIC` are loaded.
"""
function CoupledMhdImplicitPicSimulation end

"""
    CoupledMhdExplicitPicSimulation(fluid, species_cfgs; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> ExplicitPICSimulation` simulation.
Implemented by `LingXiaoCouplingFluidPICExt` when `AMReX`, `LingXiaoFluid`, and `LingXiaoPIC` are loaded.
"""
function CoupledMhdExplicitPicSimulation end

"""
    CoupledMhdBoltzXSimulation(fluid; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> LingXiaoBoltzX.Simulation` simulation.
Implemented by `LingXiaoCouplingFluidBoltzXExt` when `AMReX`, `LingXiaoFluid`, and `LingXiaoBoltzX` are loaded.
"""
function CoupledMhdBoltzXSimulation end

"""
    CoupledMhdHermiteSimulation(fluid; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> LingXiaoHermite.HermiteSimulation` simulation.
Implemented by `LingXiaoCouplingFluidHermiteExt` when `AMReX`, `LingXiaoFluid`, and `LingXiaoHermite` are loaded.
"""
function CoupledMhdHermiteSimulation end
