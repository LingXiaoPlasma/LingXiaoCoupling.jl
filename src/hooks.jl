# ==============================================================================
# Hooks Implemented by the Solver Extensions
#
# Declared here so that one extension can call what another implements without
# depending on it.
# ==============================================================================

@inline _mr_snapshot_overlap_cells(::Any, ::Any) = nothing
@inline _mr_restore_non_owned_cells!(::Any, ::Any, ::Any, ::Any, ::Any) = nothing

const _DYN_NEW_CELL_BIT = Bit.iDynNewCell_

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
function _mark_pic_node_region! end

"""
    sync_fluid_to_pic!(sim; overwrite_all = false, t_frac = 1.0)

Hybrid-PIC name for [`sync_fluid_to_kinetic_fields!`](@ref).
"""
function sync_fluid_to_pic! end

"""
    sync_pic_to_fluid!(sim; alpha = sim.feedback_alpha)

Hybrid-PIC name for [`sync_kinetic_to_fluid!`](@ref).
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

"""
    detect_kinetic_boxes(fluid, detector::AbstractRegionDetector;
                         pad_cells = 1, merge_distance = 0.0, max_boxes = 32,
                         level = nothing) -> Vector{BoxShape{Float64}}

Evaluate `detector` across active leaf cells of `fluid`, group flagged cells into
axis-aligned `BoxShape{Float64}` patches, merge nearby boxes, and synchronize across
MPI ranks. Implemented by `LingXiaoCouplingFluidExt`.
"""
function detect_kinetic_boxes end

# ------------------------------------------------------------------------------
# Public Extension Constructor Stubs
# ------------------------------------------------------------------------------

"""
    CoupledFluidSimulation(primary, secondary; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> FluidSolver` simulation.
Implemented by `LingXiaoCouplingFluidExt` when `LingXiaoFluid` is loaded.
"""
function CoupledFluidSimulation end

"""
    CoupledMhdPicSimulation(fluid, species_cfgs; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> HybridSimulation` simulation.
Implemented by `LingXiaoCouplingFluidPICExt` when `LingXiaoFluid` and `LingXiaoPIC` are loaded.
"""
function CoupledMhdPicSimulation end

"""
    CoupledMhdImplicitPicSimulation(fluid, species_cfgs; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> ImplicitPICSimulation` simulation.
Implemented by `LingXiaoCouplingFluidPICExt` when `LingXiaoFluid` and `LingXiaoPIC` are loaded.
"""
function CoupledMhdImplicitPicSimulation end

"""
    CoupledMhdExplicitPicSimulation(fluid, species_cfgs; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> ExplicitPICSimulation` simulation.
Implemented by `LingXiaoCouplingFluidPICExt` when `LingXiaoFluid` and `LingXiaoPIC` are loaded.
"""
function CoupledMhdExplicitPicSimulation end

"""
    CoupledMhdBoltzXSimulation(fluid; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> LingXiaoBoltzX.Simulation` simulation.
Implemented by `LingXiaoCouplingFluidBoltzXExt` when `LingXiaoFluid` and `LingXiaoBoltzX` are loaded.
"""
function CoupledMhdBoltzXSimulation end

"""
    CoupledMhdHermiteSimulation(fluid; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> LingXiaoHermite.HermiteSimulation` simulation.
Implemented by `LingXiaoCouplingFluidHermiteExt` when `LingXiaoFluid` and `LingXiaoHermite` are loaded.
"""
function CoupledMhdHermiteSimulation end
