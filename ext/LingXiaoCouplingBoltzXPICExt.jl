module LingXiaoCouplingBoltzXPICExt

using AMReX: AMReX, n_levels
using LingXiaoBase: AbstractGeoShape, Bit, reallocate_fields!
using LingXiaoBoltzX: Simulation as BoltzXSimulation, compute_pressure_moments!,
    fill_field_ghosts!
using LingXiaoCoupling: BoltzXTimeSnapshot, CouplingConfig,
    CouplingRegion, UnitBridge, _allocate_owned_region_mask, _ensure_sdf_weights!,
    _mark_pic_node_region!, _matches_grid_layout, _depwarn_kinetic_pair, _require_host_grid,
    active_coupling_levels, build_unit_bridge,
    coupling_region_mask, dg_gll_to_fv, mark_coupling_region!,
    validate_coupling_config, verify_shared_grid
import LingXiaoCoupling: CoupledSimulation, _reset_adapter_buffers_after_load!, advance_kinetic_substep!,
    compute_kinetic_dt, regrid_secondary!, sync_fluid_to_kinetic_fields!,
    sync_fluid_to_kinetic_state!, sync_kinetic_to_fluid!
using LingXiaoPIC: ExplicitPICSimulation, ImplicitPICSimulation, PICGrid,
    allocate_cell_mf, allocate_node_mf, apply_node_B_bc!, average_center_to_node!,
    calc_implicit_dt, explicit_cfl_dt, iMx_, iMy_, iMz_, iPxx_, iPyy_, iPzz_, iRho_,
    populate_cells_from_arrays!, prune_and_refresh_buffer_particles!,
    step_explicit_pic!, step_implicit_pic!
using TimerOutputs: TimerOutput

const FullPICSimulation = Union{ImplicitPICSimulation, ExplicitPICSimulation}

include("boltzx_pic.jl")

end # module LingXiaoCouplingBoltzXPICExt
