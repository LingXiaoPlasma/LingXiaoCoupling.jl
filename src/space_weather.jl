# Space-Weather Integration for Coupled MHD-PIC Simulations (Stubs)
# Implemented in:
# - `ext/LingXiaoCouplingIonosphereExt.jl` (when `IonosphereElectrodynamics` is loaded)
# - `ext/LingXiaoCouplingExosphereExt.jl` (when `Exosphere` is loaded)

function _iono_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoCoupling.$fn` requires `IonosphereElectrodynamics` (`using IonosphereElectrodynamics`) " *
                "to load `LingXiaoCouplingIonosphereExt`.",
        ),
    )
end

function _exo_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoCoupling.$fn` requires `Exosphere` (`using Exosphere`) " *
                "to load `LingXiaoCouplingExosphereExt`.",
        ),
    )
end

"""
    CoupledIonosphereManager(solver::IonosphereSolver; r_fac, field_model = DipoleFieldModel(solver.frame),
                             cadence_steps = 1, cadence_dt = 0.0,
                             fluid_fac_scale = 1.0, pic_fac_scale = 1.0,
                             fluid_u_scale = 1.0, pic_e_scale = 1.0,
                             u_max = solver.config.u_max, active = true)

Manages a single shared `IonosphereElectrodynamics.IonosphereSolver` across a coupled
`LingXiaoFluid` + `LingXiaoPIC` simulation.

Requires `using IonosphereElectrodynamics` to load `LingXiaoCouplingIonosphereExt`.
"""
mutable struct CoupledIonosphereManager{FT <: AbstractFloat, FM, S, FC, PC}
    solver::S
    field_model::FM
    fluid_coupler::FC
    pic_coupler::PC
    r_fac::Float64
    cadence_steps::Int
    cadence_dt::Float64
    last_solve_step::Int
    last_solve_time::Float64
    fluid_fac_scale::Float64
    pic_fac_scale::Float64
    active::Bool
    jr_buf::Matrix{FT}
    flat_buf::Vector{Float64}
    found_mask::BitVector
    sample_pts::Vector{NTuple{3, Float64}}
    br_over_b::Vector{Float64}
    b_iono_mag::Vector{Float64}
    pt_valid::BitVector
end

CoupledIonosphereManager(args...; kwargs...) = _iono_ext_missing("CoupledIonosphereManager")

"""
    attach_coupled_ionosphere!(coupled, mgr::CoupledIonosphereManager)

Attach `mgr`'s shared-solver `fluid_coupler` and `pic_coupler` onto `coupled.fluid` and
`coupled.pic` (holding the identical `IonosphereSolver`). Requires `coupled.pic.field_bc.body_mode`
(or `coupled.pic.grid.config.body_field_bc`) to be `BODY_IONOSPHERE` for PIC inner-boundary
application.

Requires `using IonosphereElectrodynamics` to load `LingXiaoCouplingIonosphereExt`.
"""
attach_coupled_ionosphere!(args...; kwargs...) = _iono_ext_missing("attach_coupled_ionosphere!")

"""
    extract_coupled_fac!(mgr::CoupledIonosphereManager, coupled) -> Matrix

Extract composite field-aligned current `Jr` onto `mgr.jr_buf` from a coupled Fluid+PIC
simulation: sample footpoints inside `Bit.is_kinetic_active` cells use PIC's `center_B` (with
PIC intrinsic `B0`), while exterior points use Fluid's `state_new` (with Fluid `eval_b0`).

Requires `using IonosphereElectrodynamics` to load `LingXiaoCouplingIonosphereExt`.
"""
extract_coupled_fac!(args...; kwargs...) = _iono_ext_missing("extract_coupled_fac!")

"""
    update_coupled_ionosphere!(mgr::CoupledIonosphereManager, coupled; force = false) -> Bool

Extract composite Fluid+PIC FACs and solve the single shared `mgr.solver` when due according
to `cadence_steps` / `cadence_dt` (or `force = true`). Both Fluid and PIC inner boundaries
automatically read the updated potential `mgr.solver.phi_pot`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoCouplingIonosphereExt`.
"""
update_coupled_ionosphere!(args...; kwargs...) = _iono_ext_missing("update_coupled_ionosphere!")

"""
    configure_coupled_exosphere!(coupled, fluid_src::FluidExosphereSource, pic_reactions::ReactionSet)

Validate and configure mutually exclusive cell ownership for Exosphere charge-neutral
interactions across a coupled Fluid+PIC simulation: sets `fluid_src.skip_kinetic_active = true`
and asserts `pic_reactions.active_only == true` so active kinetic cells are updated exclusively
by PIC while exterior fluid cells are updated exclusively by Fluid, preventing double-counting
of source terms and two-way neutral feedback.

Requires `using Exosphere` to load `LingXiaoCouplingExosphereExt`.
"""
configure_coupled_exosphere!(args...; kwargs...) = _exo_ext_missing("configure_coupled_exosphere!")

"""
    step_coupled_exosphere!(coupled, fluid_src::FluidExosphereSource,
                            pic_reactions::ReactionSet, dt_fluid::Real;
                            reset_neutral_sources::Bool = false)

Execute one non-double-counted operator-split Exosphere interaction step over Fluid interval
`dt_fluid`: optionally resets any shared `Exosphere.NeutralSourceBuffer`, applies
`apply_exosphere_sources!` on non-kinetic Fluid cells, and applies `apply_reactions!` on
`Bit.is_kinetic_active` PIC cells (with time bridged by `coupled.unit_bridge.s_t`).

Requires `using Exosphere` to load `LingXiaoCouplingExosphereExt`.
"""
step_coupled_exosphere!(args...; kwargs...) = _exo_ext_missing("step_coupled_exosphere!")
