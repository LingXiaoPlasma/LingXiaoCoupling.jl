module LingXiaoCouplingFluidPICExt

using AMReX: AMReX, cell_center, n_levels
using LingXiaoBase: AbstractGeoShape, AbstractUnitSystem, Bit, LingXiaoBase, MhdUnits,
    grid, reallocate_fields!, rebuild_status_masks!
import LingXiaoBase: couple!, extract_pic_coupling_state!, inject_pic_feedback!,
    mark_pic_region!, regrid_coupled!, step!
using LingXiaoCoupling: CouplingConfig,
    CouplingRegion, MhdFullPicAdapterState, MhdPicAdapterState, MhdTimeSnapshot,
    ScaledMagneticField, UnitBridge, _DYN_NEW_CELL_BIT, _default_pic_physical_units,
    _ensure_sdf_weights!,
    _gpu_copy_fluid_B_Pe_to_hybrid!, _gpu_copy_fluid_B_to_fullpic!,
    _gpu_copy_fluid_E_to_node_mf!, _gpu_fill_fullpic_mhd_seed!,
    _gpu_fill_fullpic_multifluid_seed!, _gpu_fill_hybrid_seed_arrays!,
    _gpu_inject_fullpic_mhd_to_fluid!, _gpu_inject_fullpic_multifluid_to_fluid!,
    _gpu_inject_hybrid_to_fluid!, _gpu_pin_hybrid_exterior_moments!,
    _gpu_pin_hybrid_stage_E!, _gpu_sync_newly_activated_hybrid_fields!,
    _is_gpu_grid, _mark_pic_node_region!, _matches_grid_layout, _mhd_bulk_state, _mhd_pe_value, _mhd_pi_value,
    _mhd_val, _multifluid_EM_cell, _multifluid_nf, _multifluid_species_prim,
    _pic_cell_moments_single, _tag_new_cells_bit!, _clear_new_cells_bit!,
    _write_fluid_feedback_cell!, _write_multifluid_species!,
    active_coupling_levels, build_unit_bridge, coupling_config, coupling_region_mask,
    invalidate_snapshot!,
    mark_coupling_region!, primary_solver, secondary_solver, snapshot_fluid_state!,
    unit_bridge, validate_coupling_config, verify_shared_grid
import LingXiaoCoupling: CoupledMhdExplicitPicSimulation,
    CoupledMhdImplicitPicSimulation, CoupledMhdPicSimulation, CoupledSimulation, _rebuild_coupled_buffers_after_load!,
    _reset_adapter_buffers_after_load!, _update_pic_dynamic_delta!,
    advance_kinetic_substep!, compute_kinetic_dt, regrid_secondary!,
    sync_fluid_to_kinetic_fields!, sync_fluid_to_kinetic_state!, sync_fluid_to_pic!,
    sync_kinetic_to_fluid!, sync_pic_to_fluid!
using LingXiaoFluid: LingXiaoFluid, AbstractEquation, AbstractSingleFluidMhd, BCConfig,
    BC_FIXED, BC_FLOAT, BC_INFLOW, BC_PERIODIC, BC_REFLECT, BC_VARY, FiveMomentEq,
    FluidGrid, FluidSolver, MultiIonEq, OuterBCType, SixMomentEq,
    TenMomentEq, advance!, average_down!, eval_b0, fill_ghost_cells!, has_b0, iBx, iBy,
    iBz, iEx, iEy, iEz, iFluidMx, iFluidMy, iFluidMz, iFluidP, iFluidRho, iPe,
    nfluid, regrid!, use_aniso, use_pe
using LingXiaoPIC: LingXiaoPIC, BC_CONDUCTING, BC_FIXED as PIC_BC_FIXED,
    BC_INFLOW as PIC_BC_INFLOW, BC_OUTFLOW, BC_PERIODIC as PIC_BC_PERIODIC,
    BODY_IONOSPHERE, BODY_LINETIED, BODY_NONE, DipoleB0, ExplicitPICSimulation,
    ExplicitSolverConfig, FieldBCConfig, FieldBCType, GridConfig, HybridSimulation,
    HybridSolverConfig, ImplicitPICSimulation, ImplicitSolverConfig, IntrinsicBField,
    PBC_OPEN, PBC_PERIODIC, PBC_REFLECT, PICGrid, ParticleBCConfig, ParticleBCType,
    SpeciesConfig, allocate_cell_mf, allocate_node_mf, apply_center_B_bc!,
    apply_fake2d_k_clamp!, apply_node_B_bc!, apply_node_E_bc!,
    apply_pe_zero_gradient_bc!, assemble_ohm_E!, average_center_to_node!,
    calc_hybrid_dt_and_subcycle, calc_implicit_dt, compute_ambipolar_E!,
    eval_b0 as eval_pic_b0, explicit_cfl_dt, iMx_, iMy_, iMz_, iPxx_, iPxy_, iPxz_,
    iPyy_, iPyz_, iPzz_, iRho_, init_electron_pressure!, init_particles_maxwellian!,
    polytropic_closure, populate_cells_from_arrays!,
    prune_and_refresh_buffer_particles!, save_current_moments_to_prev!,
    step_explicit_pic!, step_hybrid!, step_implicit_pic!, sum_all_species_moments!,
    sum_explicit_species_moments!, sum_implicit_species_moments!
using TimerOutputs: TimerOutput, @timeit

const FullPICSimulation = Union{ImplicitPICSimulation, ExplicitPICSimulation}
const MultiFluidEMEq = Union{FiveMomentEq, SixMomentEq, TenMomentEq}
const FullPICPrimaryEq = Union{AbstractSingleFluidMhd, MultiIonEq, MultiFluidEMEq}

include("mhd_pic.jl")
include("mhd_fullpic.jl")
include("fluid_pic_dynamic.jl")

end # module LingXiaoCouplingFluidPICExt
