# ==============================================================================
# Fluid <-> Fluid Shared-AmrCore Coupling (Milestone 3B)
# Supports:
#   - Homogeneous pairs (Eq1 === Eq2, including MhdEq <-> MhdEq with UnitBridge)
#   - Single-fluid MHD <-> Five/Six/TenMomentEq (multi-fluid Maxwell)
#   - Single-fluid MHD <-> MultiIonEq
#   - Two boundary enforcement modes:
#       * active_mask_only = false (default): pin all non-active cells from primary
#       * active_mask_only = true:  pin ONLY buffer cells + opt-in active-cell mask
#                                   (requires secondary.solver_cfg.use_active_cell_mask == true)
# ==============================================================================

const _FluidMomentMaxwellEq = Union{FiveMomentEq, SixMomentEq, TenMomentEq}
const _FluidHeteroTargetEq = Union{_FluidMomentMaxwellEq, MultiIonEq}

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

function _reset_adapter_buffers_after_load!(sim::CoupledSimulation{<:FluidSolver, <:FluidSolver})
    sim.adapter_state.regrid_snap = nothing
    return nothing
end

function _default_fluid_s2f(eq2::Type, nf::Int, species_to_fluid::Vector{Int})::Vector{Int}
    if !isempty(species_to_fluid)
        length(species_to_fluid) == nf || throw(
            ArgumentError("species_to_fluid length ($(length(species_to_fluid))) must equal number of secondary fluids ($nf).")
        )
        return copy(species_to_fluid)
    end
    return collect(1:nf)
end

function _find_electron_fluid(phys2, nf::Int)::Int
    for f in nf:-1:1
        if phys2.q_over_m[f] < 0.0
            return f
        end
    end
    return nf
end

function _check_fluid_pair_supported(::Type{Eq1}, ::Type{Eq2}) where {Eq1, Eq2}
    if Eq1 === Eq2
        return true
    elseif Eq1 <: AbstractSingleFluidMhd && Eq2 <: _FluidHeteroTargetEq
        return true
    end
    throw(
        ArgumentError(
            "Unsupported Fluid <-> Fluid coupling pair ($Eq1 <-> $Eq2). Supported: homogeneous Eq1 === Eq2, or AbstractSingleFluidMhd <-> Five/Six/TenMomentEq / MultiIonEq."
        )
    )
end

"""
    CoupledFluidSimulation(primary::FluidSolver, secondary::FluidSolver; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled `FluidSolver <-> FluidSolver` simulation.
Alias for `CoupledSimulation(primary, secondary; kwargs...)`.
"""
function CoupledFluidSimulation(
        primary::FluidSolver{Eq1},
        secondary::FluidSolver{Eq2};
        kwargs...,
    ) where {Eq1, Eq2}
    return CoupledSimulation(primary, secondary; kwargs...)
end

function CoupledSimulation(
        primary::FluidSolver{Eq1},
        secondary::FluidSolver{Eq2};
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(; blend_width = Float64(blend_width)),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        init_fields::Bool = true,
        active_mask_only::Bool = false,
        species_to_fluid::Vector{Int} = Int[],
    ) where {Eq1, Eq2}
    verify_shared_grid(primary.grid, secondary.grid)
    primary.grid.ndim == secondary.grid.ndim || throw(
        ArgumentError(
            "Spatial dimension mismatch: primary FluidSolver has ND=$(primary.grid.ndim), secondary has ND=$(secondary.grid.ndim)."
        )
    )
    _check_fluid_pair_supported(Eq1, Eq2)
    validate_coupling_config(config)

    if active_mask_only && !secondary.solver_cfg.use_active_cell_mask
        throw(
            ArgumentError(
                "active_mask_only = true requires secondary.solver_cfg.use_active_cell_mask = true."
            )
        )
    end

    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = config.blend_width) :
        region
    bridge = unit_bridge === nothing ?
        build_unit_bridge(
            primary.units, secondary.units;
            primary_kind = :fluid,
            secondary_kind = :fluid,
            primary_phys = primary.phys,
            secondary_phys = secondary.phys,
        ) :
        unit_bridge

    nf2 = Eq2 <: _FluidHeteroTargetEq ? nfluid(Eq2) : 0
    s2f = nf2 > 0 ? _default_fluid_s2f(Eq2, nf2, species_to_fluid) : Int[]
    state = FluidFluidAdapterState(; active_mask_only = active_mask_only, species_to_fluid = s2f)

    sim = CoupledSimulation{typeof(primary), typeof(secondary), typeof(reg.shapes), FluidFluidAdapterState}(
        primary, secondary, reg, config, bridge,
        AMReX.JlMultiFabAllocated[], MhdTimeSnapshot(), state,
        primary.time, primary.step, TimerOutput("LingXiaoCoupling"),
    )
    levs = active_coupling_levels(primary.grid, config)
    mark_coupling_region!(
        coupling_region_mask(sim), secondary.grid.cell_status, primary.grid, reg;
        levels = levs,
    )
    _ensure_sdf_weights!(sim.sdf_weights, primary.grid, reg)
    if init_fields
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
        fill_ghost_cells!(secondary, secondary.time)
    end
    return sim
end

# ------------------------------------------------------------------------------
# Cell-Level Field Conversions (Primary <-> Secondary)
# ------------------------------------------------------------------------------

@inline function _ff_scale_factor(::Type{Eq}, c::Int, b::UnitBridge)::Float64 where {Eq}
    if Eq <: AbstractSingleFluidMhd
        if c == iRho(Eq)
            return b.s_rho
        elseif c == iRhoUx(Eq) || c == iRhoUy(Eq) || c == iRhoUz(Eq)
            return b.s_rho * b.s_v
        elseif c == iBx(Eq) || c == iBy(Eq) || c == iBz(Eq)
            return b.s_B
        elseif Eq <: MhdMultiSpeciesEq && c >= iSp0(Eq) && c < iSp0(Eq) + nspecies(Eq)
            return b.s_rho
        else
            return b.s_P
        end
    elseif Eq <: _FluidMomentMaxwellEq
        nf = nfluid(Eq)
        for f in 1:nf
            c == iFluidRho(Eq, f) && return b.s_rho
            (c == iFluidMx(Eq, f) || c == iFluidMy(Eq, f) || c == iFluidMz(Eq, f)) && return b.s_rho * b.s_v
        end
        (c == iBx(Eq) || c == iBy(Eq) || c == iBz(Eq)) && return b.s_B
        (c == iEx(Eq) || c == iEy(Eq) || c == iEz(Eq)) && return b.s_E
        return b.s_P
    elseif Eq <: MultiIonEq
        nf = nfluid(Eq)
        for f in 1:nf
            c == iFluidRho(Eq, f) && return b.s_rho
            (c == iFluidMx(Eq, f) || c == iFluidMy(Eq, f) || c == iFluidMz(Eq, f)) && return b.s_rho * b.s_v
            c == iFluidP(Eq, f) && return b.s_P
        end
        (c == iBx(Eq) || c == iBy(Eq) || c == iBz(Eq)) && return b.s_B
        return b.s_P
    end
    return 1.0
end

@inline function _ff_has_b_idx(::Type{Eq})::Bool where {Eq}
    return (Eq <: AbstractSingleFluidMhd) || (Eq <: _FluidMomentMaxwellEq) || (Eq <: MultiIonEq)
end

@inline function _ff_b_delta(
        phys1, phys2, x::Float64, y::Float64, z::Float64, s_B::Float64,
    )::NTuple{3, Float64}
    b01 = has_b0(phys1) ? eval_b0(phys1, x, y, z) : (0.0, 0.0, 0.0)
    b02 = has_b0(phys2) ? eval_b0(phys2, x, y, z) : (0.0, 0.0, 0.0)
    return (b01[1] * s_B - b02[1], b01[2] * s_B - b02[2], b01[3] * s_B - b02[3])
end

@inline function _ff_primary_to_secondary_homo!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        phys1, phys2, bridge::UnitBridge, ::Type{Eq},
    ) where {Eq}
    nv = LingXiaoFluid.nvar(Eq)
    has_b = _ff_has_b_idx(Eq)
    db = has_b ? _ff_b_delta(phys1, phys2, x, y, z, bridge.s_B) : (0.0, 0.0, 0.0)
    ibx = has_b ? iBx(Eq) : -1
    iby = has_b ? iBy(Eq) : -1
    ibz = has_b ? iBz(Eq) : -1
    @inbounds for c in 1:nv
        val = _mhd_val(u0_a, u1_a, i, j, k, c, t_frac, has_snap) * _ff_scale_factor(Eq, c, bridge)
        if c == ibx
            val += db[1]
        elseif c == iby
            val += db[2]
        elseif c == ibz
            val += db[3]
        end
        dst_a[i, j, k, c] = val
    end
    return nothing
end

@inline function _ff_blend_secondary_to_primary_homo!(
        u_a, i::Int, j::Int, k::Int,
        src_a, eff_alpha::Float64,
        x::Float64, y::Float64, z::Float64,
        phys1, phys2, bridge::UnitBridge, ::Type{Eq},
    ) where {Eq}
    nv = LingXiaoFluid.nvar(Eq)
    om = 1.0 - eff_alpha
    inv_b = inv(bridge)
    has_b = _ff_has_b_idx(Eq)
    db = has_b ? _ff_b_delta(phys2, phys1, x, y, z, inv_b.s_B) : (0.0, 0.0, 0.0)
    ibx = has_b ? iBx(Eq) : -1
    iby = has_b ? iBy(Eq) : -1
    ibz = has_b ? iBz(Eq) : -1
    @inbounds for c in 1:nv
        val = src_a[i, j, k, c] * _ff_scale_factor(Eq, c, inv_b)
        if c == ibx
            val += db[1]
        elseif c == iby
            val += db[2]
        elseif c == ibz
            val += db[3]
        end
        u_a[i, j, k, c] = om * u_a[i, j, k, c] + eff_alpha * val
    end
    return nothing
end

@inline function _ff_mhd_to_moment!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        inv_2dx::NTuple{3, Float64},
        phys1, phys2, bridge::UnitBridge,
        te_ti::Float64, ::Val{ND}, ::Type{Eq1}, ::Type{Eq2},
    ) where {ND, Eq1 <: AbstractSingleFluidMhd, Eq2 <: _FluidMomentMaxwellEq}
    nf = nfluid(Eq2)
    f_e = _find_electron_fluid(phys2, nf)
    n_ions = max(1, nf - 1)
    q_e = phys2.q_over_m[f_e] # negative
    q_i = nf >= 2 ? phys2.q_over_m[f_e == 1 ? 2 : 1] : 1.0
    m_ratio = max(1.0e-6, abs(q_e / max(abs(q_i), 1.0e-30)))
    # Quasineutral mass split: rho_tot = rho_i + rho_e = rho_i * (1 + 1/m_ratio)
    frac_e = 1.0 / (m_ratio + 1.0)
    frac_i = 1.0 - frac_e

    rho_tot, ux, uy, uz, bx_p, by_p, bz_p, p_tot, pe_raw = _mhd_bulk_state(u0_a, u1_a, i, j, k, t_frac, has_snap, Eq1)
    b01 = has_b0(phys1) ? eval_b0(phys1, x, y, z) : (0.0, 0.0, 0.0)
    b02 = has_b0(phys2) ? eval_b0(phys2, x, y, z) : (0.0, 0.0, 0.0)
    bx_tot = bx_p + b01[1]
    by_tot = by_p + b01[2]
    bz_tot = bz_p + b01[3]

    pe_mhd = _mhd_pe_value(p_tot, pe_raw, Eq1, te_ti)
    pi_mhd = _mhd_pi_value(p_tot, Eq1, te_ti)

    # Ideal Ohm's law E = -u x B (with unit scaling into secondary)
    s_rho = bridge.s_rho
    s_v = bridge.s_v
    s_m = s_rho * s_v
    s_P = bridge.s_P
    s_B = bridge.s_B
    s_E = bridge.s_E
    ex_m = -(uy * bz_tot - uz * by_tot)
    ey_m = -(uz * bx_tot - ux * bz_tot)
    ez_m = -(ux * by_tot - uy * bx_tot)

    p_par_mhd = use_aniso(Eq1) ? max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iPpar(Eq1), t_frac, has_snap)) : p_tot
    b2 = bx_tot * bx_tot + by_tot * by_tot + bz_tot * bz_tot
    bhx, bhy, bhz = b2 > 1.0e-24 ? (bx_tot / sqrt(b2), by_tot / sqrt(b2), bz_tot / sqrt(b2)) : (0.0, 0.0, 1.0)

    # Scale EM fields
    @inbounds begin
        dst_a[i, j, k, iBx(Eq2)] = bx_tot * s_B - b02[1]
        dst_a[i, j, k, iBy(Eq2)] = by_tot * s_B - b02[2]
        dst_a[i, j, k, iBz(Eq2)] = bz_tot * s_B - b02[3]
        dst_a[i, j, k, iEx(Eq2)] = ex_m * s_E
        dst_a[i, j, k, iEy(Eq2)] = ey_m * s_E
        dst_a[i, j, k, iEz(Eq2)] = ez_m * s_E
        dst_a[i, j, k, LingXiaoFluid.iHypB(Eq2)] = 0.0
        dst_a[i, j, k, LingXiaoFluid.iHypE(Eq2)] = 0.0
    end

    # Silence unused warning while keeping signature ready for Hall curl-B extension
    _ = inv_2dx
    _ = ND

    # Populate each fluid
    @inbounds for f in 1:nf
        is_e = (f == f_e)
        rho_f = is_e ? (rho_tot * frac_e) : (rho_tot * frac_i / n_ions)
        p_iso_f = is_e ? pe_mhd : (pi_mhd / n_ions)
        p_par_f = if use_aniso(Eq1) && !is_e
            max(1.0e-12, p_par_mhd * (pi_mhd / max(p_tot, 1.0e-30)) / n_ions)
        else
            p_iso_f
        end
        p_perp_f = max(1.0e-12, 0.5 * (3.0 * p_iso_f - p_par_f))
        dp = p_par_f - p_perp_f

        dst_a[i, j, k, iFluidRho(Eq2, f)] = max(1.0e-12, rho_f * s_rho)
        dst_a[i, j, k, iFluidMx(Eq2, f)] = rho_f * ux * s_m
        dst_a[i, j, k, iFluidMy(Eq2, f)] = rho_f * uy * s_m
        dst_a[i, j, k, iFluidMz(Eq2, f)] = rho_f * uz * s_m
        if Eq2 <: FiveMomentEq
            dst_a[i, j, k, iFluidP(Eq2, f)] = max(1.0e-12, p_iso_f * s_P)
        elseif Eq2 <: SixMomentEq
            dst_a[i, j, k, iFluidPpar(Eq2, f)] = max(1.0e-12, p_par_f * s_P)
            dst_a[i, j, k, iFluidP(Eq2, f)] = max(1.0e-12, p_iso_f * s_P)
        else
            dst_a[i, j, k, iFluidPxx(Eq2, f)] = max(1.0e-12, (p_perp_f + dp * bhx * bhx) * s_P)
            dst_a[i, j, k, iFluidPyy(Eq2, f)] = max(1.0e-12, (p_perp_f + dp * bhy * bhy) * s_P)
            dst_a[i, j, k, iFluidPzz(Eq2, f)] = max(1.0e-12, (p_perp_f + dp * bhz * bhz) * s_P)
            dst_a[i, j, k, iFluidPxy(Eq2, f)] = dp * bhx * bhy * s_P
            dst_a[i, j, k, iFluidPxz(Eq2, f)] = dp * bhx * bhz * s_P
            dst_a[i, j, k, iFluidPyz(Eq2, f)] = dp * bhy * bhz * s_P
        end
    end
    return nothing
end

@inline function _ff_blend_moment_to_mhd!(
        u_a, i::Int, j::Int, k::Int,
        src_a, eff_alpha::Float64,
        x::Float64, y::Float64, z::Float64,
        phys1, phys2, bridge::UnitBridge,
        ::Type{Eq1}, ::Type{Eq2},
    ) where {Eq1 <: AbstractSingleFluidMhd, Eq2 <: _FluidMomentMaxwellEq}
    nf = nfluid(Eq2)
    f_e = _find_electron_fluid(phys2, nf)
    inv_rho = bridge.inv_rho
    inv_m = bridge.inv_rho * bridge.inv_v
    inv_P = bridge.inv_P
    inv_B = bridge.inv_B
    om = 1.0 - eff_alpha

    rho_tot = 0.0
    mx_tot = 0.0
    my_tot = 0.0
    mz_tot = 0.0
    @inbounds for f in 1:nf
        rf = max(0.0, src_a[i, j, k, iFluidRho(Eq2, f)] * inv_rho)
        rho_tot += rf
        mx_tot += src_a[i, j, k, iFluidMx(Eq2, f)] * inv_m
        my_tot += src_a[i, j, k, iFluidMy(Eq2, f)] * inv_m
        mz_tot += src_a[i, j, k, iFluidMz(Eq2, f)] * inv_m
    end
    rho_tot > 1.0e-20 || return nothing
    inv_rt = inv(rho_tot)
    ux_b = mx_tot * inv_rt
    uy_b = my_tot * inv_rt
    uz_b = mz_tot * inv_rt

    b01 = has_b0(phys1) ? eval_b0(phys1, x, y, z) : (0.0, 0.0, 0.0)
    b02 = has_b0(phys2) ? eval_b0(phys2, x, y, z) : (0.0, 0.0, 0.0)
    @inbounds begin
        bx_t = (src_a[i, j, k, iBx(Eq2)] + b02[1]) * inv_B
        by_t = (src_a[i, j, k, iBy(Eq2)] + b02[2]) * inv_B
        bz_t = (src_a[i, j, k, iBz(Eq2)] + b02[3]) * inv_B
    end
    b2 = bx_t * bx_t + by_t * by_t + bz_t * bz_t
    bhx, bhy, bhz = b2 > 1.0e-24 ? (bx_t / sqrt(b2), by_t / sqrt(b2), bz_t / sqrt(b2)) : (0.0, 0.0, 1.0)

    p_tot = 0.0
    p_par_tot = 0.0
    pe_val = 0.0
    @inbounds for f in 1:nf
        rf = max(1.0e-30, src_a[i, j, k, iFluidRho(Eq2, f)] * inv_rho)
        dvx = src_a[i, j, k, iFluidMx(Eq2, f)] * inv_m / rf - ux_b
        dvy = src_a[i, j, k, iFluidMy(Eq2, f)] * inv_m / rf - uy_b
        dvz = src_a[i, j, k, iFluidMz(Eq2, f)] * inv_m / rf - uz_b
        dv_par = dvx * bhx + dvy * bhy + dvz * bhz
        dv2 = dvx * dvx + dvy * dvy + dvz * dvz
        if Eq2 <: FiveMomentEq
            pf = max(0.0, src_a[i, j, k, iFluidP(Eq2, f)] * inv_P)
            p_tot += pf + rf * dv2 / 3.0
            p_par_tot += pf + rf * dv_par * dv_par
            f == f_e && (pe_val = pf)
        elseif Eq2 <: SixMomentEq
            pf = max(0.0, src_a[i, j, k, iFluidP(Eq2, f)] * inv_P)
            ppf = max(0.0, src_a[i, j, k, iFluidPpar(Eq2, f)] * inv_P)
            p_tot += pf + rf * dv2 / 3.0
            p_par_tot += ppf + rf * dv_par * dv_par
            f == f_e && (pe_val = pf)
        else
            pxx = max(0.0, src_a[i, j, k, iFluidPxx(Eq2, f)] * inv_P)
            pyy = max(0.0, src_a[i, j, k, iFluidPyy(Eq2, f)] * inv_P)
            pzz = max(0.0, src_a[i, j, k, iFluidPzz(Eq2, f)] * inv_P)
            pxy = src_a[i, j, k, iFluidPxy(Eq2, f)] * inv_P
            pxz = src_a[i, j, k, iFluidPxz(Eq2, f)] * inv_P
            pyz = src_a[i, j, k, iFluidPyz(Eq2, f)] * inv_P
            pf = (pxx + pyy + pzz) / 3.0
            p_tot += pf + rf * dv2 / 3.0
            ppf = bhx * bhx * pxx + bhy * bhy * pyy + bhz * bhz * pzz +
                2.0 * (bhx * bhy * pxy + bhx * bhz * pxz + bhy * bhz * pyz)
            p_par_tot += max(0.0, ppf) + rf * dv_par * dv_par
            f == f_e && (pe_val = pf)
        end
    end

    @inbounds begin
        rho_old = u_a[i, j, k, iRho(Eq1)]
        rho_new = om * rho_old + eff_alpha * rho_tot
        if Eq1 <: MhdMultiSpeciesEq && rho_old > 1.0e-30
            s_ratio = rho_new / rho_old
            sp0 = iSp0(Eq1)
            for s in 0:(nspecies(Eq1) - 1)
                u_a[i, j, k, sp0 + s] *= s_ratio
            end
        end
        u_a[i, j, k, iRho(Eq1)] = rho_new
        u_a[i, j, k, iRhoUx(Eq1)] = om * u_a[i, j, k, iRhoUx(Eq1)] + eff_alpha * mx_tot
        u_a[i, j, k, iRhoUy(Eq1)] = om * u_a[i, j, k, iRhoUy(Eq1)] + eff_alpha * my_tot
        u_a[i, j, k, iRhoUz(Eq1)] = om * u_a[i, j, k, iRhoUz(Eq1)] + eff_alpha * mz_tot
        u_a[i, j, k, iBx(Eq1)] = om * u_a[i, j, k, iBx(Eq1)] + eff_alpha * (bx_t - b01[1])
        u_a[i, j, k, iBy(Eq1)] = om * u_a[i, j, k, iBy(Eq1)] + eff_alpha * (by_t - b01[2])
        u_a[i, j, k, iBz(Eq1)] = om * u_a[i, j, k, iBz(Eq1)] + eff_alpha * (bz_t - b01[3])
        u_a[i, j, k, iP(Eq1)] = om * u_a[i, j, k, iP(Eq1)] + eff_alpha * max(1.0e-12, p_tot)
        use_pe(Eq1) && (u_a[i, j, k, iPe(Eq1)] = om * u_a[i, j, k, iPe(Eq1)] + eff_alpha * max(1.0e-12, pe_val))
        use_aniso(Eq1) && (u_a[i, j, k, iPpar(Eq1)] = om * u_a[i, j, k, iPpar(Eq1)] + eff_alpha * max(1.0e-12, p_par_tot))
    end
    return nothing
end

@inline function _ff_mhd_to_multiion!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        phys1, phys2, bridge::UnitBridge,
        te_ti::Float64, ::Type{Eq1}, ::Type{Eq2},
    ) where {Eq1 <: AbstractSingleFluidMhd, Eq2 <: MultiIonEq}
    nf = nfluid(Eq2)
    rho_tot, ux, uy, uz, bx_p, by_p, bz_p, p_tot, pe_raw = _mhd_bulk_state(u0_a, u1_a, i, j, k, t_frac, has_snap, Eq1)
    b01 = has_b0(phys1) ? eval_b0(phys1, x, y, z) : (0.0, 0.0, 0.0)
    b02 = has_b0(phys2) ? eval_b0(phys2, x, y, z) : (0.0, 0.0, 0.0)
    pe_mhd = _mhd_pe_value(p_tot, pe_raw, Eq1, te_ti)
    pi_mhd = _mhd_pi_value(p_tot, Eq1, te_ti)
    inv_nf = inv(Float64(nf))
    s_rho = bridge.s_rho
    s_m = bridge.s_rho * bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B
    @inbounds begin
        for f in 1:nf
            rf = rho_tot * inv_nf
            dst_a[i, j, k, iFluidRho(Eq2, f)] = max(1.0e-12, rf * s_rho)
            dst_a[i, j, k, iFluidMx(Eq2, f)] = rf * ux * s_m
            dst_a[i, j, k, iFluidMy(Eq2, f)] = rf * uy * s_m
            dst_a[i, j, k, iFluidMz(Eq2, f)] = rf * uz * s_m
            dst_a[i, j, k, iFluidP(Eq2, f)] = max(1.0e-12, (use_pe(Eq2) ? pi_mhd : p_tot) * inv_nf * s_P)
        end
        dst_a[i, j, k, iBx(Eq2)] = (bx_p + b01[1]) * s_B - b02[1]
        dst_a[i, j, k, iBy(Eq2)] = (by_p + b01[2]) * s_B - b02[2]
        dst_a[i, j, k, iBz(Eq2)] = (bz_p + b01[3]) * s_B - b02[3]
        use_pe(Eq2) && (dst_a[i, j, k, iPe(Eq2)] = max(1.0e-12, pe_mhd * s_P))
    end
    return nothing
end

@inline function _ff_blend_multiion_to_mhd!(
        u_a, i::Int, j::Int, k::Int,
        src_a, eff_alpha::Float64,
        x::Float64, y::Float64, z::Float64,
        phys1, phys2, bridge::UnitBridge,
        ::Type{Eq1}, ::Type{Eq2},
    ) where {Eq1 <: AbstractSingleFluidMhd, Eq2 <: MultiIonEq}
    nf = nfluid(Eq2)
    inv_rho = bridge.inv_rho
    inv_m = bridge.inv_rho * bridge.inv_v
    inv_P = bridge.inv_P
    inv_B = bridge.inv_B
    om = 1.0 - eff_alpha

    rho_tot = 0.0
    mx_tot = 0.0
    my_tot = 0.0
    mz_tot = 0.0
    @inbounds for f in 1:nf
        rf = max(0.0, src_a[i, j, k, iFluidRho(Eq2, f)] * inv_rho)
        rho_tot += rf
        mx_tot += src_a[i, j, k, iFluidMx(Eq2, f)] * inv_m
        my_tot += src_a[i, j, k, iFluidMy(Eq2, f)] * inv_m
        mz_tot += src_a[i, j, k, iFluidMz(Eq2, f)] * inv_m
    end
    rho_tot > 1.0e-20 || return nothing
    inv_rt = inv(rho_tot)
    ux_b = mx_tot * inv_rt
    uy_b = my_tot * inv_rt
    uz_b = mz_tot * inv_rt

    pi_tot = 0.0
    @inbounds for f in 1:nf
        rf = max(1.0e-30, src_a[i, j, k, iFluidRho(Eq2, f)] * inv_rho)
        dvx = src_a[i, j, k, iFluidMx(Eq2, f)] * inv_m / rf - ux_b
        dvy = src_a[i, j, k, iFluidMy(Eq2, f)] * inv_m / rf - uy_b
        dvz = src_a[i, j, k, iFluidMz(Eq2, f)] * inv_m / rf - uz_b
        pi_tot += max(0.0, src_a[i, j, k, iFluidP(Eq2, f)] * inv_P) + rf * (dvx * dvx + dvy * dvy + dvz * dvz) / 3.0
    end
    pe_val = use_pe(Eq2) ? max(0.0, src_a[i, j, k, iPe(Eq2)] * inv_P) : 0.0
    p_tot = use_pe(Eq1) ? pi_tot : (pi_tot + pe_val)

    b01 = has_b0(phys1) ? eval_b0(phys1, x, y, z) : (0.0, 0.0, 0.0)
    b02 = has_b0(phys2) ? eval_b0(phys2, x, y, z) : (0.0, 0.0, 0.0)
    @inbounds begin
        bx_t = (src_a[i, j, k, iBx(Eq2)] + b02[1]) * inv_B
        by_t = (src_a[i, j, k, iBy(Eq2)] + b02[2]) * inv_B
        bz_t = (src_a[i, j, k, iBz(Eq2)] + b02[3]) * inv_B
        rho_old = u_a[i, j, k, iRho(Eq1)]
        rho_new = om * rho_old + eff_alpha * rho_tot
        if Eq1 <: MhdMultiSpeciesEq && rho_old > 1.0e-30
            s_ratio = rho_new / rho_old
            sp0 = iSp0(Eq1)
            for s in 0:(nspecies(Eq1) - 1)
                u_a[i, j, k, sp0 + s] *= s_ratio
            end
        end
        u_a[i, j, k, iRho(Eq1)] = rho_new
        u_a[i, j, k, iRhoUx(Eq1)] = om * u_a[i, j, k, iRhoUx(Eq1)] + eff_alpha * mx_tot
        u_a[i, j, k, iRhoUy(Eq1)] = om * u_a[i, j, k, iRhoUy(Eq1)] + eff_alpha * my_tot
        u_a[i, j, k, iRhoUz(Eq1)] = om * u_a[i, j, k, iRhoUz(Eq1)] + eff_alpha * mz_tot
        u_a[i, j, k, iBx(Eq1)] = om * u_a[i, j, k, iBx(Eq1)] + eff_alpha * (bx_t - b01[1])
        u_a[i, j, k, iBy(Eq1)] = om * u_a[i, j, k, iBy(Eq1)] + eff_alpha * (by_t - b01[2])
        u_a[i, j, k, iBz(Eq1)] = om * u_a[i, j, k, iBz(Eq1)] + eff_alpha * (bz_t - b01[3])
        u_a[i, j, k, iP(Eq1)] = om * u_a[i, j, k, iP(Eq1)] + eff_alpha * max(1.0e-12, p_tot)
        use_pe(Eq1) && (u_a[i, j, k, iPe(Eq1)] = om * u_a[i, j, k, iPe(Eq1)] + eff_alpha * max(1.0e-12, pe_val))
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 6-Hook Shared-Grid Coupling Protocol
# ------------------------------------------------------------------------------

function sync_fluid_to_kinetic_fields!(
        sim::CoupledSimulation{<:FluidSolver{Eq1}, <:FluidSolver{Eq2}},
        t_frac::Real = 1.0;
        overwrite_all::Bool = false,
    ) where {Eq1, Eq2}
    @timeit sim.timer "sync_fluid_to_kinetic_fields!" begin
        primary = sim.primary
        secondary = sim.secondary
        pgrid = primary.grid
        nlev = n_levels(pgrid)
        tf = Float64(t_frac)
        has_snap = sim.snapshot.valid && sim.config.time_interp_mhd && length(sim.snapshot.state_t0) == nlev
        mask_only = sim.adapter_state.active_mask_only
        te_ti = sim.config.Te_Ti_ratio
        ND = pgrid.ndim
        cs_levels = coupling_region_mask(sim)
        phys1 = primary.phys
        phys2 = secondary.phys
        bridge = sim.unit_bridge

        for lev in active_coupling_levels(pgrid, sim.config)
            L = lev + 1
            src_u1 = primary.state_new[L]
            src_u0 = has_snap ? sim.snapshot.state_t0[L] : src_u1
            dst_mf = secondary.state_new[L]
            cs_mf = cs_levels[L]
            plo = AMReX.prob_lo(pgrid, lev)
            dx = AMReX.cell_size(pgrid, lev)
            inv_2dx = (0.5 / dx[1], 0.5 / dx[2], 0.5 / dx[3])

            AMReX.each_fab(dst_mf) do mfi, vbx, dst_a
                u1_a = AMReX.array4(src_u1, mfi)
                u0_a = has_snap ? AMReX.array4(src_u0, mfi) : u1_a
                cs_a = AMReX.iarray4(cs_mf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st_b = cs_a[i, j, k, 1]
                    do_write = if overwrite_all
                        true
                    elseif mask_only
                        Bit.is_kinetic_buffer(st_b)
                    else
                        !Bit.is_kinetic_active(st_b)
                    end
                    do_write || continue
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    if Eq1 === Eq2
                        _ff_primary_to_secondary_homo!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, phys1, phys2, bridge, Eq1,
                        )
                    elseif Eq2 <: _FluidMomentMaxwellEq
                        _ff_mhd_to_moment!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, inv_2dx, phys1, phys2, bridge, te_ti, Val(ND), Eq1, Eq2,
                        )
                    else
                        _ff_mhd_to_multiion!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, phys1, phys2, bridge, te_ti, Eq1, Eq2,
                        )
                    end
                end
            end
        end
    end
    return sim
end

function sync_fluid_to_kinetic_state!(
        sim::CoupledSimulation{<:FluidSolver, <:FluidSolver},
        t_frac::Real = 1.0;
        mode::Symbol = :buffer,
    )
    return sync_fluid_to_kinetic_fields!(sim, t_frac; overwrite_all = (mode === :init))
end

function compute_kinetic_dt(sim::CoupledSimulation{<:FluidSolver, <:FluidSolver})::Float64
    return LingXiaoFluid.compute_dt(sim.secondary) * sim.unit_bridge.inv_t
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{<:FluidSolver, <:FluidSolver},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    @timeit sim.timer "advance_kinetic_substep!" begin
        sec = sim.secondary
        fill_ghost_cells!(sec, sec.time)
        advance!(sec, Float64(dt_kin))
        sync_fluid_to_kinetic_fields!(sim, t_frac; overwrite_all = false)
        fill_ghost_cells!(sec, sec.time)
    end
    return sim
end

function sync_kinetic_to_fluid!(
        sim::CoupledSimulation{<:FluidSolver{Eq1}, <:FluidSolver{Eq2}};
        alpha::Real = sim.config.feedback_alpha,
    ) where {Eq1, Eq2}
    alpha_f = Float64(alpha)
    alpha_f <= 0.0 && return sim
    @timeit sim.timer "sync_kinetic_to_fluid!" begin
        primary = sim.primary
        secondary = sim.secondary
        pgrid = primary.grid
        cs_levels = coupling_region_mask(sim)
        phys1 = primary.phys
        phys2 = secondary.phys
        bridge = sim.unit_bridge

        for lev in active_coupling_levels(pgrid, sim.config)
            L = lev + 1
            u_mf = primary.state_new[L]
            src_mf = secondary.state_new[L]
            cs_mf = cs_levels[L]
            has_blend = sim.region.blend_width > 0.0 && length(sim.sdf_weights) >= L
            sdf_mf = has_blend ? sim.sdf_weights[L] : u_mf
            plo = AMReX.prob_lo(pgrid, lev)
            dx = AMReX.cell_size(pgrid, lev)

            AMReX.each_fab(u_mf) do mfi, vbx, u_a
                src_a = AMReX.array4(src_mf, mfi)
                cs_a = AMReX.iarray4(cs_mf, mfi)
                w_a = has_blend ? AMReX.array4(sdf_mf, mfi) : u_a
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st_b = cs_a[i, j, k, 1]
                    (Bit.is_true_leaf(st_b) && Bit.is_kinetic_active(st_b)) || continue
                    eff_alpha = has_blend ? alpha_f * w_a[i, j, k, 1] : alpha_f
                    eff_alpha > 0.0 || continue
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    if Eq1 === Eq2
                        _ff_blend_secondary_to_primary_homo!(
                            u_a, i, j, k, src_a, eff_alpha,
                            xc, yc, zc, phys1, phys2, bridge, Eq1,
                        )
                    elseif Eq2 <: _FluidMomentMaxwellEq
                        _ff_blend_moment_to_mhd!(
                            u_a, i, j, k, src_a, eff_alpha,
                            xc, yc, zc, phys1, phys2, bridge, Eq1, Eq2,
                        )
                    else
                        _ff_blend_multiion_to_mhd!(
                            u_a, i, j, k, src_a, eff_alpha,
                            xc, yc, zc, phys1, phys2, bridge, Eq1, Eq2,
                        )
                    end
                end
            end
        end
        average_down!(primary)
        fill_ghost_cells!(primary, primary.time)
    end
    return sim
end

# ------------------------------------------------------------------------------
# Regrid & Checkpoint Hooks
# ------------------------------------------------------------------------------

function _prepare_regrid_secondary_snapshot!(sim::CoupledSimulation{<:FluidSolver, <:FluidSolver})
    sim.adapter_state.regrid_snap = LingXiaoFluid.snapshot_for_regrid(sim.secondary)
    return nothing
end

function regrid_secondary!(sim::CoupledSimulation{<:FluidSolver, <:FluidSolver}, time::Real = sim.time)
    sec = sim.secondary
    snap = sim.adapter_state.regrid_snap
    t = Float64(time)
    if snap !== nothing
        LingXiaoFluid.reallocate_and_restore_after_regrid!(sec, snap, t)
        sim.adapter_state.regrid_snap = nothing
    else
        LingXiaoBase.reallocate_fields!(sec)
        rebuild_status_masks!(sec.grid)
    end
    levs = active_coupling_levels(sim.primary.grid, sim.config)
    mark_coupling_region!(
        coupling_region_mask(sim), sec.grid.cell_status, sim.primary.grid, sim.region;
        levels = levs,
    )
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = (snap === nothing))
    fill_ghost_cells!(sec, sec.time)
    return sim
end

function _save_secondary_checkpoint!(secondary::FluidSolver, dir::AbstractString)
    return LingXiaoFluid.save_checkpoint!(secondary, dir)
end

function _load_secondary_checkpoint!(secondary::FluidSolver, dir::AbstractString)
    empty!(secondary.grid.geoms)
    append!(secondary.grid.geoms, AMReX.cache_level_geometries(secondary.grid.amr))
    rebuild_status_masks!(secondary.grid)
    return LingXiaoFluid.load_checkpoint!(secondary, dir; restore_hierarchy = false)
end
