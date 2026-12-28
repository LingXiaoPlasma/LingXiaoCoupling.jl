"""
    LingXiaoCoupling

Multi-solver coupling orchestrator uniting the LingXiao plasma solver suite
(`LingXiaoFluid`, `LingXiaoPIC`, `LingXiaoBoltzX`, `LingXiaoHermite`) on one shared
`AMReX.AmrCore`. Each solver pair lives in a package extension.
"""
module LingXiaoCoupling

using AMReX: AMReX, cell_center, n_levels
using LingXiaoBase: AbstractAMReXGrid, AbstractCoupledSimulation, AbstractGeoShape,
    AbstractPlasmaUnits, AbstractRegionDetector, Bit, BoxShape, DynamicRegionShape,
    LingXiaoBase, NormalizedUnits, amr_core, grid, mark_region_bits!, ndim_spatial,
    parallel_for_cells!, set_boxes!, signed_distance, simulation_step, simulation_time,
    sync_region_bits!
import LingXiaoBase: couple!, extract_pic_coupling_state!, inject_pic_feedback!,
    mark_pic_region!, primary_solver, regrid_coupled!, secondary_solver, step!
using LingXiaoIO: LingXiaoIO
using PrecompileTools: @compile_workload, @setup_workload
using TimerOutputs: TimerOutput, @timeit
import TimerOutputs: get_timer, print_timer, reset_timer!

include("config.jl")
include("hooks.jl")
include("units_bridge.jl")
include("interface.jl")
include("types.jl")
include("fv_dg_ops.jl")
include("multi_region.jl")
include("amrex_backend.jl")
include("space_weather.jl")
include("io.jl")
include("gpu_hooks.jl")

export AbstractSharedGridCoupling, CouplingRegion, CouplingConfig, UnitBridge, CoupledSimulation
export identity_unit_bridge, build_unit_bridge
export primary_solver, secondary_solver, coupling_region, coupling_region_mask, unit_bridge, coupling_config
export shared_amr, verify_shared_grid, active_coupling_levels
export mark_coupling_region!, compute_sdf_weights!, couple!, regrid_coupled!
export sync_fluid_to_kinetic_fields!, sync_fluid_to_kinetic_state!, compute_kinetic_dt
export advance_kinetic_substep!, sync_kinetic_to_fluid!, regrid_secondary!
export fv_to_dg_gll!, dg_gll_to_fv
export CoupledMhdPicSimulation, MhdFullPicAdapterState, CoupledMhdImplicitPicSimulation,
    CoupledMhdExplicitPicSimulation, CoupledMhdBoltzXSimulation, CoupledMhdHermiteSimulation,
    FluidFluidAdapterState, CoupledFluidSimulation,
    HybridTimeSnapshot, HybridFullPicAdapterState,
    FullPICTimeSnapshot, FullPICFullPICAdapterState, HybridHybridAdapterState,
    CouplingEdge, MultiRegionCoupledSimulation
export mark_pic_region!, extract_pic_coupling_state!, inject_pic_feedback!
export sync_fluid_to_pic!, sync_pic_to_fluid!
export CoupledIonosphereManager, attach_coupled_ionosphere!, extract_coupled_fac!,
    update_coupled_ionosphere!, configure_coupled_exosphere!, step_coupled_exosphere!
export CurrentDensityDetector, MagneticShearDetector, PressureGradientDetector,
    CompositeDetector, FunctionDetector, detect_kinetic_boxes, update_dynamic_region!,
    LoadBalanceWeights, compute_box_costs, compute_load_imbalance, rebalance_coupled!
export step!, save_checkpoint!, load_checkpoint!, coupled_checkpoint_callback,
    get_timer, reset_timer!, print_timer

@setup_workload begin
    @compile_workload begin
        _ = UnitBridge()
        _ = CouplingConfig()
        _ = CouplingRegion()
        _ = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); secondary_kind = :pic)
        _ = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); primary_kind = :fluid, secondary_kind = :fluid)
        _ = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); primary_kind = :pic, secondary_kind = :pic)
    end
end

end # module LingXiaoCoupling
