# ==============================================================================
# Pure-Julia Shared-Grid Coupling Protocol & CoupledSimulation Container
# ==============================================================================

"""
    AbstractSharedGridCoupling <: AbstractCoupledSimulation

Abstract supertype for multi-solver plasma simulations sharing a single grid hierarchy
(either an `AMReX.AmrCore` mesh or a pure-Julia `AbstractPlasmaGrid`).

Concrete subtypes should expose a `region::CouplingRegion` field (or specialize
[`coupling_region`](@ref)) and a `timer::TimerOutput` field, and implement
`LingXiaoBase.primary_solver` and `LingXiaoBase.secondary_solver`.
"""
abstract type AbstractSharedGridCoupling <: AbstractCoupledSimulation end

"""
    CouplingRegion(shapes = (); buffer_width::Real = 0.0, blend_width::Real = 0.0)

Concrete-typed geometric specification of an embedded solver region, its surrounding
transition buffer shell of width `buffer_width`, and an optional interior \$C^1\$ cosine SDF
blending shell of width `blend_width` (`0.0` = sharp active indicator).

Heterogeneous shape collections are normalized into a concrete `Tuple` of
`AbstractGeoShape`s so cell-marking kernels specialize statically at compile time with
zero heap allocations.
"""
struct CouplingRegion{S <: Tuple{Vararg{AbstractGeoShape}}}
    shapes::S
    buffer_width::Float64
    blend_width::Float64
end

function CouplingRegion(; buffer_width::Real = 0.0, blend_width::Real = 0.0)
    return CouplingRegion{Tuple{}}((), Float64(buffer_width), Float64(blend_width))
end

function CouplingRegion(
        shapes::Tuple{Vararg{AbstractGeoShape}};
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
    )
    return CouplingRegion{typeof(shapes)}(shapes, Float64(buffer_width), Float64(blend_width))
end

function CouplingRegion(
        shapes::AbstractVector{<:AbstractGeoShape};
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
    )
    tup = Tuple(shapes)
    return CouplingRegion{typeof(tup)}(tup, Float64(buffer_width), Float64(blend_width))
end

function CouplingRegion(
        shape::AbstractGeoShape;
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
    )
    tup = (shape,)
    return CouplingRegion{typeof(tup)}(tup, Float64(buffer_width), Float64(blend_width))
end

"""
    coupling_region(sim::AbstractSharedGridCoupling) -> CouplingRegion

Return the [`CouplingRegion`](@ref) describing the active/buffer coupling geometry of `sim`.
"""
@inline coupling_region(sim::AbstractSharedGridCoupling) = sim.region

@inline _union_sdf(::Tuple{}, x::Float64, y::Float64, z::Float64, ::Int)::Float64 = Inf
@inline function _union_sdf(shapes::Tuple, x::Float64, y::Float64, z::Float64, ndim::Int)::Float64
    d1 = Float64(signed_distance(shapes[1], x, y, z, ndim))
    return min(d1, _union_sdf(Base.tail(shapes), x, y, z, ndim))
end

# ------------------------------------------------------------------------------
# Generic 6-Hook Shared-Grid Coupling Protocol
# ------------------------------------------------------------------------------

"""
    sync_fluid_to_kinetic_fields!(sim, t_frac = 1.0; overwrite_all = false)

Push primary solver fields (at normalized substep time `t_frac ∈ [0, 1]` between `t^n` and
`t^{n+1}`) onto the secondary solver's exterior/buffer cells (or everywhere when
`overwrite_all = true`), applying `unit_bridge(sim)`.
"""
function sync_fluid_to_kinetic_fields! end

"""
    sync_fluid_to_kinetic_state!(sim, t_frac = 1.0; mode = :buffer)

Seed (`mode === :init`) or replenish (`mode === :buffer`) secondary solver state
(particles, Vlasov `f`, or Hermite modes) from primary solver moments.
"""
function sync_fluid_to_kinetic_state! end

"""
    compute_kinetic_dt(sim) -> Float64

Return the global maximum stable secondary timestep expressed in **primary** time units
(converted via `unit_bridge(sim).inv_t`).
"""
function compute_kinetic_dt end

"""
    advance_kinetic_substep!(sim, dt_kin, t_frac = 1.0)

Advance the secondary solver by `dt_kin` (in secondary code units), pinning
exterior/buffer boundaries to the time-interpolated primary state at `t_frac`.
"""
function advance_kinetic_substep! end

"""
    sync_kinetic_to_fluid!(sim; alpha = coupling_config(sim).feedback_alpha)

Extract secondary moments and electromagnetic fields, convert via `inv(unit_bridge(sim))`,
and blend into the primary solver on active cells weighted by `alpha * w_sdf`.
"""
function sync_kinetic_to_fluid! end

"""
    regrid_secondary!(sim, time = simulation_time(sim))

Synchronize the secondary solver's storage after the primary solver has regridded the
shared grid hierarchy.
"""
function regrid_secondary! end

# ------------------------------------------------------------------------------
# CoupledSimulation Generic Container
# ------------------------------------------------------------------------------

"""
    CoupledSimulation{Primary, Secondary, S, A, SnapT, W, M} <: AbstractSharedGridCoupling

Generic shared-grid coupled plasma simulation container uniting any `primary` background
solver with any `secondary` embedded solver on either an `AMReX.AmrCore` mesh or a
pure-Julia `AbstractPlasmaGrid`.
"""
mutable struct CoupledSimulation{
        Primary,
        Secondary,
        S <: Tuple{Vararg{AbstractGeoShape}},
        A,
        SnapT,
        W,
        M,
    } <: AbstractSharedGridCoupling
    const primary::Primary
    const secondary::Secondary
    const region::CouplingRegion{S}
    const config::CouplingConfig
    const unit_bridge::UnitBridge
    sdf_weights::W
    const snapshot::SnapT
    adapter_state::A
    time::Float64
    step::Int
    const timer::TimerOutput
    region_mask::M
end

# Backwards-compatible 4-parameter constructor (derives SnapT, W, M)
function CoupledSimulation{Primary, Secondary, S, A}(
        primary::Primary,
        secondary::Secondary,
        region::CouplingRegion{S},
        config::CouplingConfig,
        unit_bridge::UnitBridge,
        sdf_weights::W,
        snapshot::SnapT,
        adapter_state::A,
        time::Float64,
        step::Int,
        timer::TimerOutput,
        region_mask::M = _default_region_mask(primary),
    ) where {Primary, Secondary, S <: Tuple{Vararg{AbstractGeoShape}}, A, SnapT, W, M}
    return CoupledSimulation{Primary, Secondary, S, A, SnapT, W, M}(
        primary, secondary, region, config, unit_bridge,
        sdf_weights, snapshot, adapter_state, time, step, timer, region_mask,
    )
end

# Backwards-compatible 5-parameter constructor (derives W, M)
function CoupledSimulation{Primary, Secondary, S, A, SnapT}(
        primary::Primary,
        secondary::Secondary,
        region::CouplingRegion{S},
        config::CouplingConfig,
        unit_bridge::UnitBridge,
        sdf_weights::W,
        snapshot::SnapT,
        adapter_state::A,
        time::Float64,
        step::Int,
        timer::TimerOutput,
        region_mask::M = _default_region_mask(primary),
    ) where {Primary, Secondary, S <: Tuple{Vararg{AbstractGeoShape}}, A, SnapT, W, M}
    return CoupledSimulation{Primary, Secondary, S, A, SnapT, W, M}(
        primary, secondary, region, config, unit_bridge,
        sdf_weights, snapshot, adapter_state, time, step, timer, region_mask,
    )
end

"""
    coupling_region_mask(sim::CoupledSimulation)

Return the per-level region mask carrying `Bit.iKineticActive_` / `Bit.iKineticBuffer_`
flags for `sim` (aliased to `primary.grid.cell_status` in single-edge fluid-primary mode,
or a coupling-owned mask when the primary solver has no `cell_status` or inside a
[`MultiRegionCoupledSimulation`](@ref)).
"""
@inline function coupling_region_mask(sim::CoupledSimulation)
    if !isempty(sim.region_mask)
        return sim.region_mask
    end
    return _default_region_mask(sim.primary)
end

"""
    primary_solver(sim::CoupledSimulation)

Return the primary (background) sub-solver of `sim`.
"""
@inline primary_solver(sim::CoupledSimulation) = sim.primary

"""
    secondary_solver(sim::CoupledSimulation)

Return the secondary (embedded) sub-solver of `sim`.
"""
@inline secondary_solver(sim::CoupledSimulation) = sim.secondary

"""
    unit_bridge(sim::AbstractSharedGridCoupling) -> UnitBridge

Return the [`UnitBridge`](@ref) converting quantities between `primary_solver(sim)` and
`secondary_solver(sim)`.
"""
@inline unit_bridge(sim::CoupledSimulation) = sim.unit_bridge

"""
    coupling_config(sim::AbstractSharedGridCoupling) -> CouplingConfig

Return the [`CouplingConfig`](@ref) controlling stepping, subcycling, and feedback on `sim`.
"""
@inline coupling_config(sim::CoupledSimulation) = sim.config

function Base.getproperty(sim::CoupledSimulation, sym::Symbol)
    if sym === :fluid
        return getfield(sim, :primary)
    elseif sym === :pic
        return getfield(sim, :secondary)
    elseif sym === :pic_shapes
        return getfield(sim, :region).shapes
    elseif sym === :buffer_width
        return getfield(sim, :region).buffer_width
    elseif sym === :feedback_alpha
        return getfield(sim, :config).feedback_alpha
    end
    return getfield(sim, sym)
end

function Base.propertynames(::CoupledSimulation)
    return (
        :primary, :secondary, :fluid, :pic, :region, :pic_shapes, :buffer_width,
        :config, :feedback_alpha, :unit_bridge, :sdf_weights, :snapshot,
        :adapter_state, :time, :step, :timer, :region_mask,
    )
end

function couple!(
        sim::CoupledSimulation,
        direction::Symbol = :both;
        overwrite_all::Bool = false,
        alpha::Real = sim.config.feedback_alpha,
    )
    if direction === :fluid_to_kinetic || direction === :fluid_to_pic
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = overwrite_all)
        return sim
    elseif direction === :kinetic_to_fluid || direction === :pic_to_fluid
        sync_kinetic_to_fluid!(sim; alpha = Float64(alpha))
        return sim
    elseif direction === :both
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = overwrite_all)
        sync_kinetic_to_fluid!(sim; alpha = Float64(alpha))
        return sim
    end
    throw(
        ArgumentError(
            "Unknown coupling direction $(repr(direction)); expected :fluid_to_kinetic, :kinetic_to_fluid, or :both."
        )
    )
end

function _prepare_regrid_secondary_snapshot!(sim::AbstractSharedGridCoupling)
    _ = sim
    return nothing
end

function _empty_sdf_weights_and_refresh!(sim::CoupledSimulation)
    empty!(sim.sdf_weights)
    _ensure_sdf_weights!(sim.sdf_weights, grid(sim.primary), sim.region)
    return nothing
end

function regrid_coupled!(sim::CoupledSimulation, time::Real = sim.time)
    @timeit sim.timer "regrid_coupled!" begin
        t = Float64(time)
        _prepare_regrid_secondary_snapshot!(sim)
        primary_regrid!(sim.primary, t)
        invalidate_snapshot!(sim.snapshot)
        regrid_secondary!(sim, t)
        _empty_sdf_weights_and_refresh!(sim)
    end
    return sim
end

function _advance_kinetic_subcycles!(sim::CoupledSimulation, dt_f::Float64)
    cfg = sim.config
    n_sub = cfg.n_subcycles
    if cfg.subcycle_mode === :auto
        dt_kin_prim = compute_kinetic_dt(sim)
        if isfinite(dt_kin_prim) && dt_kin_prim > 0.0
            n_auto = ceil(Int, dt_f / dt_kin_prim)
            n_sub = max(n_sub, n_auto)
        end
    end
    n_sub = max(1, n_sub)

    sub_dt_kin = (dt_f / n_sub) * sim.unit_bridge.s_t
    for sub in 1:n_sub
        t_frac = sub / n_sub
        sync_fluid_to_kinetic_fields!(sim, t_frac; overwrite_all = false)
        advance_kinetic_substep!(sim, sub_dt_kin, t_frac)
    end

    if cfg.buffer_refresh_interval > 0 && ((sim.step + 1) % cfg.buffer_refresh_interval == 0)
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :buffer)
    end

    if cfg.feedback_alpha > 0.0
        sync_kinetic_to_fluid!(sim; alpha = cfg.feedback_alpha)
    end
    return nothing
end

function step!(sim::CoupledSimulation, dt::Real)
    dt_f = Float64(dt)
    @timeit sim.timer "step!" begin
        cfg = sim.config
        if cfg.splitting === :strang
            dt_half = 0.5 * dt_f
            advance_primary!(sim.primary, dt_half)
            post_advance_primary!(sim.primary, simulation_time(sim.primary))
            if cfg.time_interp_mhd
                snapshot_primary_state!(sim.snapshot, sim.primary)
                set_snapshot_t1!(sim.snapshot, simulation_time(sim.primary))
            end

            _advance_kinetic_subcycles!(sim, dt_f)

            advance_primary!(sim.primary, dt_half)
            post_advance_primary!(sim.primary, simulation_time(sim.primary))
            invalidate_snapshot!(sim.snapshot)
        else
            if cfg.time_interp_mhd
                snapshot_primary_state!(sim.snapshot, sim.primary)
            end
            advance_primary!(sim.primary, dt_f)
            post_advance_primary!(sim.primary, simulation_time(sim.primary))
            if cfg.time_interp_mhd
                set_snapshot_t1!(sim.snapshot, simulation_time(sim.primary))
            end

            _advance_kinetic_subcycles!(sim, dt_f)
        end

        sim.time = simulation_time(sim.primary)
        sim.step += 1
    end
    return dt_f
end

@inline get_timer(sim::AbstractSharedGridCoupling)::TimerOutput = sim.timer
@inline reset_timer!(sim::AbstractSharedGridCoupling) = (reset_timer!(sim.timer); sim)
@inline print_timer(sim::AbstractSharedGridCoupling; kwargs...) =
    print_timer(sim.timer; kwargs...)
@inline print_timer(io::IO, sim::AbstractSharedGridCoupling; kwargs...) =
    print_timer(io, sim.timer; kwargs...)
