module LingXiaoCouplingFluidBoltzXExt

using AMReX: AMReX, cell_center, n_levels
using LingXiaoBase: AbstractGeoShape, Bit, LingXiaoBase, reallocate_fields!, step!
using LingXiaoBoltzX: LingXiaoBoltzX, DGGrid, DGHybridFields, Simulation as BoltzXSimulation,
    average_down_dg_fields!, average_down_dg_vlasov!, compute_moments!,
    compute_multispecies_moments!, compute_ohm_electric_field!, compute_pressure_moments!,
    compute_vlasov_dt, copy_vlasov_overlap!, fill_field_ghosts!, prolongate_dg_fields!,
    prolongate_vlasov_from_coarse!, set_cells_maxwellian!
using LingXiaoCoupling: CouplingConfig, CouplingRegion,
    MhdTimeSnapshot, UnitBridge, _clear_new_cells_bit!, _ensure_sdf_weights!,
    _gpu_fill_boltzx_B_from_fluid_lev!, _gpu_fill_boltzx_moments_from_fluid_lev!,
    _gpu_fill_boltzx_seed_arrays!, _gpu_fill_boltzx_species_seed_arrays!,
    _gpu_pin_boltzx_E_from_fluid_lev!, _gpu_sync_boltzx_to_fluid_lev!, _is_gpu_grid,
    _matches_grid_layout, _mhd_bulk_state, _mhd_pe_value, _mhd_pi_value, _tag_new_cells_bit!,
    active_coupling_levels, build_unit_bridge, coupling_region_mask, dg_gll_to_fv,
    mark_coupling_region!, validate_coupling_config, verify_shared_grid
import LingXiaoCoupling: CoupledMhdBoltzXSimulation, CoupledSimulation,
    _prepare_regrid_secondary_snapshot!, _reset_adapter_buffers_after_load!,
    _update_pic_dynamic_delta!, advance_kinetic_substep!, compute_kinetic_dt,
    regrid_secondary!, sync_fluid_to_kinetic_fields!, sync_fluid_to_kinetic_state!,
    sync_kinetic_to_fluid!
using LingXiaoFluid: AbstractSingleFluidMhd, FluidSolver, MhdMultiSpeciesEq, MultiIonEq,
    average_down!, eval_b0, fill_ghost_cells!, has_b0, iBx, iBy, iBz, iFluidMx,
    iFluidMy, iFluidMz, iFluidP, iFluidRho, iP, iPe, iPpar, iRho, iRhoUx, iRhoUy,
    iRhoUz, iSp0, nfluid, nspecies, use_aniso, use_pe
using TimerOutputs: TimerOutput, @timeit

include("fluid_boltzx.jl")

end # module LingXiaoCouplingFluidBoltzXExt
