module LingXiaoCouplingFluidHermiteExt

using AMReX: AMReX, cell_center, n_levels
using LingXiaoBase: AbstractGeoShape, AbstractUnitSystem, Bit, reallocate_fields!, step!
using LingXiaoCoupling: CouplingConfig, CouplingRegion,
    MhdTimeSnapshot, UnitBridge, _clear_new_cells_bit!, _ensure_sdf_weights!,
    _gpu_auto_hermite_vth_max, _gpu_copy_species_C_overlap!,
    _gpu_fill_hermite_em_ghosts_from_fluid!, _gpu_fill_hermite_uncovered_traces!,
    _gpu_mask_hermite_rhs!, _gpu_sync_fluid_to_hermite_state!,
    _gpu_sync_hermite_to_fluid_lev!, _gpu_write_hermite_exterior_em_from_fluid!,
    _is_gpu_grid, _matches_grid_layout, _mhd_bulk_state, _mhd_pe_value, _mhd_pi_value, _mhd_val,
    _tag_new_cells_bit!, active_coupling_levels, build_unit_bridge,
    coupling_region_mask, dg_gll_to_fv, mark_coupling_region!,
    validate_coupling_config, verify_shared_grid
import LingXiaoCoupling: CoupledMhdHermiteSimulation, CoupledSimulation,
    _prepare_regrid_secondary_snapshot!, _reset_adapter_buffers_after_load!,
    _update_pic_dynamic_delta!, advance_kinetic_substep!, compute_kinetic_dt,
    regrid_secondary!, sync_fluid_to_kinetic_fields!, sync_fluid_to_kinetic_state!,
    sync_kinetic_to_fluid!
using LingXiaoFluid: AbstractSingleFluidMhd, FiveMomentEq, FluidSolver,
    MhdMultiSpeciesEq, MultiIonEq, SixMomentEq, TenMomentEq, average_down!, eval_b0,
    fill_ghost_cells!, has_b0, iBx, iBy, iBz, iEx, iEy, iEz, iFluidMx, iFluidMy,
    iFluidMz, iFluidP, iFluidPpar, iFluidPxx, iFluidPxy, iFluidPxz, iFluidPyy, iFluidPyz,
    iFluidPzz, iFluidRho, iP, iPe, iPpar, iRho, iRhoUx, iRhoUy, iRhoUz, iSp0, nfluid,
    nspecies, use_aniso, use_pe
using LingXiaoHermite: LingXiaoHermite, CubicCollisions, HermiteGrid,
    HermiteSimulation, HermiteSpecies, NoCollisions, compute_cfl_dt, compute_moments!,
    extract_hermite_moments!, fill_em_ghosts!, fill_maxwellian_1d_coeffs!,
    init_background_B!
using TimerOutputs: TimerOutput, @timeit

const _HermiteMultiFluidEMEq = Union{FiveMomentEq, SixMomentEq, TenMomentEq}
const _HermitePrimaryEq = Union{AbstractSingleFluidMhd, MultiIonEq, _HermiteMultiFluidEMEq}

include("fluid_hermite.jl")

end # module LingXiaoCouplingFluidHermiteExt
