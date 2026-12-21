# ==============================================================================
# Pure-Julia Parameterized Snapshot, Adapter, Detector & Coupling Container Types
# ==============================================================================

"""
    ScaledMagneticField(field, scale::Real) <: AbstractMagneticField

Lightweight wrapper multiplying an underlying `AbstractMagneticField` by scalar `scale`
(used to bridge magnetic field unit systems across coupled solvers).
"""
struct ScaledMagneticField{F <: AbstractMagneticField} <: AbstractMagneticField
    field::F
    scale::Float64
end

@inline function (s::ScaledMagneticField)(x::Real, y::Real, z::Real)
    b = s.field(Float64(x), Float64(y), Float64(z))
    return (Float64(b[1]) * s.scale, Float64(b[2]) * s.scale, Float64(b[3]) * s.scale)
end

# ------------------------------------------------------------------------------
# Temporal Interpolation Snapshots
# ------------------------------------------------------------------------------

"""
    NullTimeSnapshot

No-op temporal snapshot placeholder for pure-Julia or stateless primary solvers.
"""
mutable struct NullTimeSnapshot
    t0::Float64
    t1::Float64
    valid::Bool
end

NullTimeSnapshot() = NullTimeSnapshot(0.0, 0.0, false)

@inline function invalidate_snapshot!(snap::NullTimeSnapshot)
    snap.valid = false
    return snap
end

@inline reset_snapshot_buffers!(snap::NullTimeSnapshot) = invalidate_snapshot!(snap)
@inline snapshot_primary_state!(snap::NullTimeSnapshot, ::Any) = (snap.valid = false; snap)
@inline set_snapshot_t1!(snap::NullTimeSnapshot, t1::Float64) = (snap.t1 = t1; snap)
@inline _new_primary_snapshot(::Any) = NullTimeSnapshot()

"""
    MhdTimeSnapshot{MF}

Preallocated pre-advance fluid state snapshot (including filled ghost cells) on coupled
AMR levels, enabling linear temporal interpolation `(1 - θ) * U(t^n) + θ * U(t^{n+1})`.
"""
mutable struct MhdTimeSnapshot{MF}
    state_t0::Vector{MF}
    t0::Float64
    t1::Float64
    valid::Bool
end

MhdTimeSnapshot{MF}() where {MF} = MhdTimeSnapshot{MF}(MF[], 0.0, 0.0, false)
MhdTimeSnapshot() = MhdTimeSnapshot{Any}()

@inline function invalidate_snapshot!(snap::MhdTimeSnapshot)
    snap.valid = false
    return snap
end

function reset_snapshot_buffers!(snap::MhdTimeSnapshot)
    invalidate_snapshot!(snap)
    empty!(snap.state_t0)
    return snap
end

"""
    HybridTimeSnapshot{MF}

Temporal interpolation snapshot holding `center_B`, `center_Pe`, and total ion
`node_plasma` from a primary `HybridSimulation` at `t0`.
"""
mutable struct HybridTimeSnapshot{MF}
    center_B_t0::Vector{MF}
    center_Pe_t0::Vector{MF}
    node_plasma_t0::Vector{MF}
    t0::Float64
    t1::Float64
    valid::Bool
end

HybridTimeSnapshot{MF}() where {MF} = HybridTimeSnapshot{MF}(MF[], MF[], MF[], 0.0, 0.0, false)
HybridTimeSnapshot() = HybridTimeSnapshot{Any}()

@inline function invalidate_snapshot!(snap::HybridTimeSnapshot)
    snap.valid = false
    return snap
end

function reset_snapshot_buffers!(snap::HybridTimeSnapshot)
    invalidate_snapshot!(snap)
    empty!(snap.center_B_t0)
    empty!(snap.center_Pe_t0)
    empty!(snap.node_plasma_t0)
    return snap
end

"""
    FullPICTimeSnapshot{MF}

Temporal interpolation snapshot holding `center_B`, `node_E`, and per-species
`node_plasma` from a primary `ImplicitPICSimulation` or `ExplicitPICSimulation` at `t0`.
"""
mutable struct FullPICTimeSnapshot{MF}
    center_B_t0::Vector{MF}
    node_E_t0::Vector{MF}
    node_plasma_t0::Vector{Vector{MF}}
    t0::Float64
    t1::Float64
    valid::Bool
end

FullPICTimeSnapshot{MF}() where {MF} =
    FullPICTimeSnapshot{MF}(MF[], MF[], Vector{MF}[], 0.0, 0.0, false)
FullPICTimeSnapshot() = FullPICTimeSnapshot{Any}()

@inline function invalidate_snapshot!(snap::FullPICTimeSnapshot)
    snap.valid = false
    return snap
end

function reset_snapshot_buffers!(snap::FullPICTimeSnapshot)
    invalidate_snapshot!(snap)
    empty!(snap.center_B_t0)
    empty!(snap.node_E_t0)
    empty!(snap.node_plasma_t0)
    return snap
end

"""
    BoltzXTimeSnapshot{MF}

Temporal interpolation snapshot holding DG electric and magnetic fields
(`Bx`, `By`, `Bz`, `Ex`, `Ey`, `Ez`) from a primary `LingXiaoBoltzX.Simulation` at `t0`.
"""
mutable struct BoltzXTimeSnapshot{MF}
    Bx_t0::Vector{MF}
    By_t0::Vector{MF}
    Bz_t0::Vector{MF}
    Ex_t0::Vector{MF}
    Ey_t0::Vector{MF}
    Ez_t0::Vector{MF}
    t0::Float64
    t1::Float64
    valid::Bool
end

BoltzXTimeSnapshot{MF}() where {MF} =
    BoltzXTimeSnapshot{MF}(MF[], MF[], MF[], MF[], MF[], MF[], 0.0, 0.0, false)
BoltzXTimeSnapshot() = BoltzXTimeSnapshot{Any}()

@inline function invalidate_snapshot!(snap::BoltzXTimeSnapshot)
    snap.valid = false
    return snap
end

function reset_snapshot_buffers!(snap::BoltzXTimeSnapshot)
    invalidate_snapshot!(snap)
    empty!(snap.Bx_t0)
    empty!(snap.By_t0)
    empty!(snap.Bz_t0)
    empty!(snap.Ex_t0)
    empty!(snap.Ey_t0)
    empty!(snap.Ez_t0)
    return snap
end

# ------------------------------------------------------------------------------
# Adapter Scratch State Containers
# ------------------------------------------------------------------------------

"""
    MhdPicAdapterState{MF}

Preallocated per-level scratch field buffers used by the MHD ↔ Hybrid-PIC coupling
adapter for coupling buffers (`coupling_B`, `coupling_moments`) and buffer particle
replenishment (`seed_rho`, `seed_u`, `seed_uth`).
"""
mutable struct MhdPicAdapterState{MF}
    coupling_B::Vector{MF}
    coupling_moments::Vector{MF}
    seed_rho::Vector{MF}
    seed_u::Vector{MF}
    seed_uth::Vector{MF}
    species_to_fluid::Vector{Int}
end

MhdPicAdapterState{MF}() where {MF} =
    MhdPicAdapterState{MF}(MF[], MF[], MF[], MF[], MF[], Int[])
MhdPicAdapterState() = MhdPicAdapterState{Any}()

function MhdPicAdapterState(
        cb::Vector{MF},
        cm::Vector{MF},
        sr::Vector{MF},
        su::Vector{MF},
        suth::Vector{MF},
    ) where {MF}
    return MhdPicAdapterState{MF}(cb, cm, sr, su, suth, Int[])
end

"""
    MhdFullPicAdapterState{MF}

Preallocated per-level scratch buffers and species-mapping metadata for shared-`AmrCore`
coupling between `LingXiaoFluid` (`FluidSolver`) and full-PIC (`ImplicitPICSimulation`
or `ExplicitPICSimulation`).
"""
mutable struct MhdFullPicAdapterState{MF}
    seed_rho::Vector{MF}
    seed_u::Vector{MF}
    seed_uth::Vector{MF}
    boundary_E_theta::Vector{MF}
    species_to_fluid::Vector{Int}
    species_mass_frac::Vector{Float64}
    ion_frac::Float64
    elec_frac::Float64
    qm_ion::Float64
end

"""
    FluidFluidAdapterState

Adapter scratch state for shared-`AMReX.AmrCore` `FluidSolver <-> FluidSolver` coupling.
"""
mutable struct FluidFluidAdapterState
    active_mask_only::Bool
    species_to_fluid::Vector{Int}
    regrid_snap::Any
end

FluidFluidAdapterState(; active_mask_only::Bool = false, species_to_fluid::Vector{Int} = Int[]) =
    FluidFluidAdapterState(active_mask_only, copy(species_to_fluid), nothing)

"""
    HybridFullPicAdapterState{MF}

Adapter scratch state for shared-`AMReX.AmrCore` `HybridSimulation <-> FullPIC` coupling.
"""
mutable struct HybridFullPicAdapterState{MF}
    seed_rho::Vector{MF}
    seed_u::Vector{MF}
    seed_uth::Vector{MF}
    boundary_E_theta::Vector{MF}
    ion_frac::Float64
    elec_frac::Float64
end

"""
    FullPICFullPICAdapterState{MF}

Adapter scratch state for shared-`AMReX.AmrCore` `FullPIC <-> FullPIC` coupling
(`ImplicitPICSimulation <-> ExplicitPICSimulation`, or homogeneous Full-PIC pairs).
"""
mutable struct FullPICFullPICAdapterState{MF}
    seed_rho::Vector{MF}
    seed_u::Vector{MF}
    seed_uth::Vector{MF}
    boundary_E_theta::Vector{MF}
    species_map::Vector{Int}
    reseed_primary_particles::Bool
end

"""
    HybridHybridAdapterState{MF}

Adapter scratch state for shared-`AMReX.AmrCore` homogeneous `HybridSimulation <-> HybridSimulation` coupling.
"""
mutable struct HybridHybridAdapterState{MF}
    seed_rho::Vector{MF}
    seed_u::Vector{MF}
    seed_uth::Vector{MF}
    species_map::Vector{Int}
    reseed_primary_particles::Bool
end

# ------------------------------------------------------------------------------
# CoupledMhdPicSimulation Container
# ------------------------------------------------------------------------------

"""
    CoupledMhdPicSimulation{Eq, FS, PS, S, W, SnapT, AS} <: AbstractSharedGridCoupling

Shared-`AMReX.AmrCore` coupled fluid + Hybrid-PIC simulation holding a `FluidSolver`
and a `HybridSimulation` on the identical underlying C++ `AMReX.AmrCore` mesh hierarchy.
"""
mutable struct CoupledMhdPicSimulation{
        Eq,
        FS,
        PS,
        S <: Tuple{Vararg{AbstractGeoShape}},
        W,
        SnapT,
        AS,
    } <: AbstractSharedGridCoupling
    const fluid::FS
    const pic::PS
    const region::CouplingRegion{S}
    const config::CouplingConfig
    const unit_bridge::UnitBridge
    sdf_weights::W
    const snapshot::SnapT
    const adapter_state::AS
    time::Float64
    step::Int
    const timer::TimerOutput
end

Base.@constprop :aggressive @inline function Base.getproperty(
        sim::CoupledMhdPicSimulation, sym::Symbol,
    )
    if sym === :pic_shapes
        return getfield(sim, :region).shapes
    elseif sym === :buffer_width
        return getfield(sim, :region).buffer_width
    elseif sym === :coupling_B
        return getfield(sim, :adapter_state).coupling_B
    elseif sym === :coupling_moments
        return getfield(sim, :adapter_state).coupling_moments
    elseif sym === :feedback_alpha
        return getfield(sim, :config).feedback_alpha
    elseif sym === :primary
        return getfield(sim, :fluid)
    elseif sym === :secondary
        return getfield(sim, :pic)
    end
    return getfield(sim, sym)
end

Base.propertynames(::CoupledMhdPicSimulation) = (
    :fluid, :pic, :primary, :secondary, :region, :pic_shapes, :buffer_width,
    :config, :unit_bridge, :sdf_weights, :snapshot, :adapter_state,
    :coupling_B, :coupling_moments, :feedback_alpha, :time, :step, :timer,
)

@inline primary_solver(sim::CoupledMhdPicSimulation) = sim.fluid
@inline secondary_solver(sim::CoupledMhdPicSimulation) = sim.pic
@inline unit_bridge(sim::CoupledMhdPicSimulation) = sim.unit_bridge
@inline coupling_config(sim::CoupledMhdPicSimulation) = sim.config

# ------------------------------------------------------------------------------
# Physics Detectors (<: AbstractRegionDetector) & LoadBalanceWeights
# ------------------------------------------------------------------------------

"""
    CurrentDensityDetector(; threshold, b_floor = 1e-12, relative = true, level = nothing)

Region detector flagging cells where discrete current density `|∇×B₁|` meets or exceeds
`threshold`. When `relative = true`, normalizes by `|B_tot| + b_floor` (comparing
`|∇×B₁| / (|B_tot| + b_floor) >= threshold`). Supports single-fluid MHD, multi-ion MHD,
and multi-fluid moment equations exposing magnetic field components.
"""
struct CurrentDensityDetector <: AbstractRegionDetector
    threshold::Float64
    b_floor::Float64
    relative::Bool
    level_idx::Int
end

Base.@constprop :aggressive @inline function Base.getproperty(d::CurrentDensityDetector, sym::Symbol)
    sym === :level && return (getfield(d, :level_idx) < 0 ? nothing : getfield(d, :level_idx))
    return getfield(d, sym)
end
Base.propertynames(::CurrentDensityDetector) = (:threshold, :b_floor, :relative, :level)

function CurrentDensityDetector(;
        threshold::Real,
        b_floor::Real = 1.0e-12,
        relative::Bool = true,
        level::Union{Nothing, Integer} = nothing,
    )
    th = Float64(threshold)
    bf = Float64(b_floor)
    th >= 0.0 || throw(ArgumentError("CurrentDensityDetector: threshold must be >= 0, got $th"))
    bf >= 0.0 || throw(ArgumentError("CurrentDensityDetector: b_floor must be >= 0, got $bf"))
    lev = level === nothing ? -1 : Int(level)
    return CurrentDensityDetector(th, bf, relative, lev)
end

"""
    MagneticShearDetector(; threshold, b_floor = 1e-12, level = nothing)

Region detector flagging magnetic shear / reconnection X-line cells where adjacent cells
along any active spatial axis exhibit strong directional reversal of `B`:
`max_d (1 - dot(B_{i-1}, B_{i+1}) / (|B_{i-1}| |B_{i+1}| + b_floor^2)) >= threshold`.
Values range from `0` in uniform fields to `2` across a 180-degree current sheet reversal.
"""
struct MagneticShearDetector <: AbstractRegionDetector
    threshold::Float64
    b_floor::Float64
    level_idx::Int
end

Base.@constprop :aggressive @inline function Base.getproperty(d::MagneticShearDetector, sym::Symbol)
    sym === :level && return (getfield(d, :level_idx) < 0 ? nothing : getfield(d, :level_idx))
    return getfield(d, sym)
end
Base.propertynames(::MagneticShearDetector) = (:threshold, :b_floor, :level)

function MagneticShearDetector(;
        threshold::Real,
        b_floor::Real = 1.0e-12,
        level::Union{Nothing, Integer} = nothing,
    )
    th = Float64(threshold)
    bf = Float64(b_floor)
    th >= 0.0 || throw(ArgumentError("MagneticShearDetector: threshold must be >= 0, got $th"))
    bf >= 0.0 || throw(ArgumentError("MagneticShearDetector: b_floor must be >= 0, got $bf"))
    lev = level === nothing ? -1 : Int(level)
    return MagneticShearDetector(th, bf, lev)
end

"""
    PressureGradientDetector(; threshold, p_floor = 1e-12, relative = true, level = nothing)

Region detector flagging shocks and steep pressure discontinuities using central-difference
`|∇P|`. When `relative = true`, compares `|∇P| * min_d(dx_d) / (|P| + p_floor) >= threshold`;
otherwise compares `|∇P| >= threshold`.
"""
struct PressureGradientDetector <: AbstractRegionDetector
    threshold::Float64
    p_floor::Float64
    relative::Bool
    level_idx::Int
end

Base.@constprop :aggressive @inline function Base.getproperty(d::PressureGradientDetector, sym::Symbol)
    sym === :level && return (getfield(d, :level_idx) < 0 ? nothing : getfield(d, :level_idx))
    return getfield(d, sym)
end
Base.propertynames(::PressureGradientDetector) = (:threshold, :p_floor, :relative, :level)

function PressureGradientDetector(;
        threshold::Real,
        p_floor::Real = 1.0e-12,
        relative::Bool = true,
        level::Union{Nothing, Integer} = nothing,
    )
    th = Float64(threshold)
    pf = Float64(p_floor)
    th >= 0.0 || throw(ArgumentError("PressureGradientDetector: threshold must be >= 0, got $th"))
    pf >= 0.0 || throw(ArgumentError("PressureGradientDetector: p_floor must be >= 0, got $pf"))
    lev = level === nothing ? -1 : Int(level)
    return PressureGradientDetector(th, pf, relative, lev)
end

"""
    CompositeDetector(detectors; mode = :any)

Combine multiple [`AbstractRegionDetector`](@ref) instances using logical `:any` (union) or
`:all` (intersection).
"""
struct CompositeDetector{T <: Tuple{Vararg{AbstractRegionDetector}}} <: AbstractRegionDetector
    detectors::T
    is_all::Bool
end

Base.@constprop :aggressive @inline function Base.getproperty(d::CompositeDetector, sym::Symbol)
    sym === :mode && return (getfield(d, :is_all) ? :all : :any)
    return getfield(d, sym)
end

Base.propertynames(::CompositeDetector) = (:detectors, :is_all, :mode)

function CompositeDetector(detectors::AbstractVector{<:AbstractRegionDetector}; mode::Symbol = :any)
    isempty(detectors) && throw(ArgumentError("CompositeDetector requires at least one detector."))
    mode in (:any, :all) || throw(ArgumentError("CompositeDetector: mode must be :any or :all, got $(repr(mode))"))
    tup = Tuple(detectors)
    return CompositeDetector{typeof(tup)}(tup, mode === :all)
end

function CompositeDetector(detectors::Tuple{Vararg{AbstractRegionDetector}}; mode::Symbol = :any)
    isempty(detectors) && throw(ArgumentError("CompositeDetector requires at least one detector."))
    mode in (:any, :all) || throw(ArgumentError("CompositeDetector: mode must be :any or :all, got $(repr(mode))"))
    return CompositeDetector{typeof(detectors)}(detectors, mode === :all)
end

"""
    FunctionDetector(fn; level = nothing)

Region detector wrapping a user predicate `fn(fluid, lev, i, j, k)::Bool`.
"""
struct FunctionDetector{F} <: AbstractRegionDetector
    fn::F
    level::Union{Nothing, Int}
end

FunctionDetector(fn; level::Union{Nothing, Integer} = nothing) =
    FunctionDetector{typeof(fn)}(fn, level === nothing ? nothing : Int(level))

"""
    LoadBalanceWeights(; fluid_cell = 1.0, kinetic_active_cell = 10.0,
                       kinetic_buffer_cell = 4.0, particle = 0.5)

Per-cell and per-particle cost weights used by [`compute_box_costs`](@ref),
[`compute_load_imbalance`](@ref), and [`rebalance_coupled!`](@ref).
"""
Base.@kwdef struct LoadBalanceWeights
    fluid_cell::Float64 = 1.0
    kinetic_active_cell::Float64 = 10.0
    kinetic_buffer_cell::Float64 = 4.0
    particle::Float64 = 0.5
end
