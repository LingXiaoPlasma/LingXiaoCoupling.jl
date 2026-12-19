module LingXiaoCouplingExosphereExt

using Exosphere: Exosphere
using LingXiaoCoupling: LingXiaoCoupling, primary_solver, secondary_solver
using LingXiaoFluid: FluidExosphereSource, apply_exosphere_sources!
using LingXiaoPIC: ReactionSet, apply_reactions!

import LingXiaoCoupling: configure_coupled_exosphere!, step_coupled_exosphere!

"""
    configure_coupled_exosphere!(coupled, fluid_src::FluidExosphereSource, pic_reactions::ReactionSet)

Validate and configure mutually exclusive cell ownership for Exosphere charge-neutral
interactions across a coupled Fluid+PIC simulation: sets `fluid_src.skip_kinetic_active = true`
and asserts `pic_reactions.active_only == true` so active kinetic cells are updated exclusively
by PIC while exterior fluid cells are updated exclusively by Fluid, preventing double-counting
of source terms and two-way neutral feedback.
"""
function configure_coupled_exosphere!(
        coupled, fluid_src::FluidExosphereSource, pic_reactions::ReactionSet,
    )
    pic_reactions.active_only || throw(
        ArgumentError(
            "configure_coupled_exosphere!: pic_reactions must be constructed with active_only = true to prevent double-counting active cells",
        ),
    )
    fluid_src.skip_kinetic_active = true
    _ = coupled
    return (fluid_src, pic_reactions)
end

"""
    step_coupled_exosphere!(coupled, fluid_src::FluidExosphereSource,
                            pic_reactions::ReactionSet, dt_fluid::Real;
                            reset_neutral_sources::Bool = false)

Execute one non-double-counted operator-split Exosphere interaction step over Fluid interval
`dt_fluid`: optionally resets any shared `Exosphere.NeutralSourceBuffer`, applies
`apply_exosphere_sources!` on non-kinetic Fluid cells, and applies `apply_reactions!` on
`Bit.is_kinetic_active` PIC cells (with time bridged by `coupled.unit_bridge.s_t`).
"""
function step_coupled_exosphere!(
        coupled, fluid_src::FluidExosphereSource, pic_reactions::ReactionSet, dt_fluid::Real;
        reset_neutral_sources::Bool = false,
    )
    configure_coupled_exosphere!(coupled, fluid_src, pic_reactions)
    if reset_neutral_sources &&
            Exosphere.coupling_mode(fluid_src.model) === Exosphere.TwoWayCoupling() &&
            hasproperty(fluid_src.model, :sources) && fluid_src.model.sources !== nothing
        Exosphere.reset_sources!(fluid_src.model.sources)
    end
    dt_f = Float64(dt_fluid)
    dt_p = dt_f * coupled.unit_bridge.s_t
    apply_exosphere_sources!(primary_solver(coupled), fluid_src, dt_f)
    apply_reactions!(secondary_solver(coupled), pic_reactions, dt_p)
    return nothing
end

end # module LingXiaoCouplingExosphereExt
