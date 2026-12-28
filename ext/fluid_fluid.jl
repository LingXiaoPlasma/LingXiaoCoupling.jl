# ==============================================================================
# Fluid <-> Fluid Shared-AmrCore Coupling (Milestones 3B & B)
# Canonical per-cell fluid/moment translation layer supporting:
#   - Class 1: Homogeneous pairs (Eq1 === Eq2, incl. ScalarEq <-> ScalarEq)
#   - Class 2: Heterogeneous AbstractSingleFluidMhd <-> AbstractSingleFluidMhd
#              (MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq, MhdMultiSpeciesEq)
#   - Class 3: Moment-Maxwell hierarchy (Five <-> Six <-> TenMomentEq, both ways,
#              with exact gyrotropic tensor projection/rotation & c_light UnitBridge)
#   - Class 4: MultiIonEq{NF, UsePe1} <-> MultiIonEq{NF, UsePe2}
#   - Class 5: MultiIonEq{NF1, UsePe} <-> Five/Six/TenMomentEq{NF2} (both ways,
#              quasineutral electron reconstruction + E = -u_e x B_tot)
#   - Class 6: Reversed-fidelity MultiIon / Moment-Maxwell -> AbstractSingleFluidMhd
#   - Two boundary enforcement modes:
#       * active_mask_only = false (default): pin all non-active cells from primary
#       * active_mask_only = true:  pin ONLY buffer cells + opt-in active-cell mask
#                                   (requires secondary.solver_cfg.use_active_cell_mask == true)
# ==============================================================================

const _FluidMomentMaxwellEq = Union{FiveMomentEq, SixMomentEq, TenMomentEq}
const _FluidHeteroTargetEq = Union{_FluidMomentMaxwellEq, MultiIonEq}
const _FluidMagnetizedEq = Union{AbstractSingleFluidMhd, MultiIonEq, _FluidMomentMaxwellEq}

function _reset_adapter_buffers_after_load!(sim::CoupledSimulation{<:FluidSolver, <:FluidSolver})
    sim.adapter_state.regrid_snap = nothing
    return nothing
end

function _find_electron_fluid(phys, nf::Int)::Int
    for f in nf:-1:1
        if phys.q_over_m[f] < 0.0
            return f
        end
    end
    return nf
end

function _build_fluid_s2f(
        ::Type{Eq1}, ::Type{Eq2}, phys1, phys2, species_to_fluid::Vector{Int},
    )::Vector{Int} where {Eq1, Eq2}
    if Eq1 === Eq2
        return isempty(species_to_fluid) ? Int[] : copy(species_to_fluid)
    elseif Eq1 <: _FluidMomentMaxwellEq && Eq2 <: _FluidMomentMaxwellEq
        nf1 = nfluid(Eq1)
        nf2 = nfluid(Eq2)
        if !isempty(species_to_fluid)
            length(species_to_fluid) == nf2 || throw(
                ArgumentError("species_to_fluid length ($(length(species_to_fluid))) must equal secondary nfluid ($nf2).")
            )
            for (f2, f1) in enumerate(species_to_fluid)
                (1 <= f1 <= nf1) || throw(
                    ArgumentError("species_to_fluid[$f2] = $f1 out of 1:$nf1.")
                )
            end
            return copy(species_to_fluid)
        end
        nf1 == nf2 || throw(
            ArgumentError("Moment-Maxwell pair $Eq1 <-> $Eq2 requires equal nfluid or explicit species_to_fluid.")
        )
        return collect(1:nf2)
    elseif Eq1 <: MultiIonEq && Eq2 <: MultiIonEq
        nf1 = nfluid(Eq1)
        nf2 = nfluid(Eq2)
        if !isempty(species_to_fluid)
            length(species_to_fluid) == nf2 || throw(
                ArgumentError("species_to_fluid length ($(length(species_to_fluid))) must equal secondary nfluid ($nf2).")
            )
            for (f2, f1) in enumerate(species_to_fluid)
                (1 <= f1 <= nf1) || throw(
                    ArgumentError("species_to_fluid[$f2] = $f1 out of 1:$nf1.")
                )
            end
            return copy(species_to_fluid)
        end
        nf1 == nf2 || throw(
            ArgumentError("MultiIon pair $Eq1 <-> $Eq2 requires equal nfluid or explicit species_to_fluid.")
        )
        return collect(1:nf2)
    elseif Eq1 <: MultiIonEq && Eq2 <: _FluidMomentMaxwellEq
        nf_mi = nfluid(Eq1)
        nf_mm = nfluid(Eq2)
        f_e = _find_electron_fluid(phys2, nf_mm)
        if !isempty(species_to_fluid)
            length(species_to_fluid) == nf_mm || throw(
                ArgumentError("species_to_fluid length ($(length(species_to_fluid))) must equal secondary nfluid ($nf_mm).")
            )
            for (fm, fi) in enumerate(species_to_fluid)
                (0 <= fi <= nf_mi) || throw(
                    ArgumentError("species_to_fluid[$fm] = $fi out of 0:$nf_mi (0 = electron fluid).")
                )
            end
            return copy(species_to_fluid)
        end
        nf_mm == nf_mi + 1 || throw(
            ArgumentError("MultiIon($nf_mi) -> MomentMaxwell($nf_mm) requires nfluid(Eq2) == nfluid(Eq1) + 1 or explicit species_to_fluid.")
        )
        s2f = zeros(Int, nf_mm)
        next_i = 1
        for fm in 1:nf_mm
            if fm == f_e
                s2f[fm] = 0
            else
                s2f[fm] = next_i
                next_i += 1
            end
        end
        return s2f
    elseif Eq1 <: _FluidMomentMaxwellEq && Eq2 <: MultiIonEq
        nf_mm = nfluid(Eq1)
        nf_mi = nfluid(Eq2)
        f_e = _find_electron_fluid(phys1, nf_mm)
        if !isempty(species_to_fluid)
            length(species_to_fluid) == nf_mi || throw(
                ArgumentError("species_to_fluid length ($(length(species_to_fluid))) must equal secondary nfluid ($nf_mi).")
            )
            for (fi, fm) in enumerate(species_to_fluid)
                (1 <= fm <= nf_mm) || throw(
                    ArgumentError("species_to_fluid[$fi] = $fm out of 1:$nf_mm.")
                )
            end
            return copy(species_to_fluid)
        end
        nf_mm == nf_mi + 1 || throw(
            ArgumentError("MomentMaxwell($nf_mm) -> MultiIon($nf_mi) requires nfluid(Eq1) == nfluid(Eq2) + 1 or explicit species_to_fluid.")
        )
        s2f = Int[]
        for fm in 1:nf_mm
            fm == f_e && continue
            push!(s2f, fm)
        end
        return s2f
    end
    if !isempty(species_to_fluid)
        return copy(species_to_fluid)
    end
    return Eq2 <: _FluidHeteroTargetEq ? collect(1:nfluid(Eq2)) : Int[]
end

function _check_fluid_pair_supported(::Type{Eq1}, ::Type{Eq2}) where {Eq1, Eq2}
    if Eq1 === Eq2
        return true
    elseif Eq1 <: _FluidMagnetizedEq && Eq2 <: _FluidMagnetizedEq
        return true
    end
    throw(
        ArgumentError(
            "Unsupported Fluid <-> Fluid coupling pair ($Eq1 <-> $Eq2). Supported: homogeneous Eq1 === Eq2, or any pair of magnetized equations (AbstractSingleFluidMhd, MultiIonEq, Five/Six/TenMomentEq)."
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
    _require_host_grid(primary.grid, "Fluid ↔ Fluid")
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

    s2f = _build_fluid_s2f(Eq1, Eq2, primary.phys, secondary.phys, species_to_fluid)
    state = FluidFluidAdapterState(; active_mask_only = active_mask_only, species_to_fluid = s2f)

    sim = CoupledSimulation{typeof(primary), typeof(secondary), typeof(reg.shapes), FluidFluidAdapterState}(
        primary, secondary, reg, config, bridge,
        AMReX.JlMultiFabAllocated[], MhdTimeSnapshot{AMReX.JlMultiFabAllocated}(), state,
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
# Shared Helper Utilities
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

@inline _ff_has_b_idx(::Type{Eq}) where {Eq} =
    (Eq <: AbstractSingleFluidMhd) || (Eq <: _FluidMomentMaxwellEq) || (Eq <: MultiIonEq)

@inline function _ff_b_delta(
        phys1, phys2, x::Float64, y::Float64, z::Float64, s_B::Float64,
    )::NTuple{3, Float64}
    b01 = has_b0(phys1) ? eval_b0(phys1, x, y, z) : (0.0, 0.0, 0.0)
    b02 = has_b0(phys2) ? eval_b0(phys2, x, y, z) : (0.0, 0.0, 0.0)
    return (b01[1] * s_B - b02[1], b01[2] * s_B - b02[2], b01[3] * s_B - b02[3])
end

@inline function _ff_bhat(bx::Float64, by::Float64, bz::Float64)::Tuple{Bool, Float64, Float64, Float64}
    b2 = bx * bx + by * by + bz * bz
    if b2 > 1.0e-24
        inv_b = inv(sqrt(b2))
        return (true, bx * inv_b, by * inv_b, bz * inv_b)
    end
    return (false, 0.0, 0.0, 1.0)
end

# ------------------------------------------------------------------------------
# Class 1: Homogeneous (Eq1 === Eq2)
# ------------------------------------------------------------------------------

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

# ------------------------------------------------------------------------------
# Class 2: Heterogeneous Single-Fluid MHD <-> Single-Fluid MHD
# ------------------------------------------------------------------------------

@inline function _ff_write_single_mhd_cell!(
        dst_a, i::Int, j::Int, k::Int,
        rho_in::Float64, mx_in::Float64, my_in::Float64, mz_in::Float64,
        bx_in::Float64, by_in::Float64, bz_in::Float64,
        p_ion_in::Float64, p_par_in::Float64, pe_in::Float64, hyp_in::Float64,
        eff_alpha::Float64, ::Type{EqDst},
    ) where {EqDst <: AbstractSingleFluidMhd}
    om = 1.0 - eff_alpha
    pmin = 1.0e-12
    @inbounds begin
        rho_old = dst_a[i, j, k, iRho(EqDst)]
        rho_new = max(1.0e-12, om * rho_old + eff_alpha * rho_in)
        dst_a[i, j, k, iRho(EqDst)] = rho_new
        if EqDst <: MhdMultiSpeciesEq
            ns = nspecies(EqDst)
            sp0 = iSp0(EqDst)
            if rho_old > 1.0e-30
                fac = rho_new / rho_old
                for s in 0:(ns - 1)
                    dst_a[i, j, k, sp0 + s] = max(0.0, dst_a[i, j, k, sp0 + s] * fac)
                end
            else
                share = rho_new * inv(Float64(ns))
                for s in 0:(ns - 1)
                    dst_a[i, j, k, sp0 + s] = share
                end
            end
        end
        dst_a[i, j, k, iRhoUx(EqDst)] = om * dst_a[i, j, k, iRhoUx(EqDst)] + eff_alpha * mx_in
        dst_a[i, j, k, iRhoUy(EqDst)] = om * dst_a[i, j, k, iRhoUy(EqDst)] + eff_alpha * my_in
        dst_a[i, j, k, iRhoUz(EqDst)] = om * dst_a[i, j, k, iRhoUz(EqDst)] + eff_alpha * mz_in
        dst_a[i, j, k, iBx(EqDst)] = om * dst_a[i, j, k, iBx(EqDst)] + eff_alpha * bx_in
        dst_a[i, j, k, iBy(EqDst)] = om * dst_a[i, j, k, iBy(EqDst)] + eff_alpha * by_in
        dst_a[i, j, k, iBz(EqDst)] = om * dst_a[i, j, k, iBz(EqDst)] + eff_alpha * bz_in
        if use_pe(EqDst)
            dst_a[i, j, k, iP(EqDst)] = om * dst_a[i, j, k, iP(EqDst)] + eff_alpha * max(pmin, p_ion_in)
            dst_a[i, j, k, iPe(EqDst)] = om * dst_a[i, j, k, iPe(EqDst)] + eff_alpha * max(pmin, pe_in)
        else
            dst_a[i, j, k, iP(EqDst)] = om * dst_a[i, j, k, iP(EqDst)] + eff_alpha * max(pmin, p_ion_in + pe_in)
        end
        if use_aniso(EqDst)
            dst_a[i, j, k, iPpar(EqDst)] = om * dst_a[i, j, k, iPpar(EqDst)] + eff_alpha * max(pmin, p_par_in)
        end
        if use_hyp(EqDst)
            dst_a[i, j, k, iHyp(EqDst)] = om * dst_a[i, j, k, iHyp(EqDst)] + eff_alpha * hyp_in
        end
    end
    return nothing
end

@inline function _ff_transfer_mhd_to_mhd!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        phys_src, phys_dst, bridge::UnitBridge,
        te_ti::Float64, eff_alpha::Float64,
        ::Type{EqSrc}, ::Type{EqDst},
    ) where {EqSrc <: AbstractSingleFluidMhd, EqDst <: AbstractSingleFluidMhd}
    rho, ux, uy, uz, bx_p, by_p, bz_p, p_raw, pe_raw =
        _mhd_bulk_state(u0_a, u1_a, i, j, k, t_frac, has_snap, EqSrc)
    b0s = has_b0(phys_src) ? eval_b0(phys_src, x, y, z) : (0.0, 0.0, 0.0)
    b0d = has_b0(phys_dst) ? eval_b0(phys_dst, x, y, z) : (0.0, 0.0, 0.0)

    s_rho = bridge.s_rho
    s_m = s_rho * bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B

    if use_pe(EqSrc)
        p_ion = p_raw
        pe = pe_raw
    elseif use_pe(EqDst)
        p_ion = _mhd_pi_value(p_raw, EqSrc, te_ti)
        pe = _mhd_pe_value(p_raw, 0.0, EqSrc, te_ti)
    else
        p_ion = p_raw
        pe = 0.0
    end
    p_par = use_aniso(EqSrc) ? _mhd_val(u0_a, u1_a, i, j, k, iPpar(EqSrc), t_frac, has_snap) : p_ion
    hyp_v = use_hyp(EqSrc) ? _mhd_val(u0_a, u1_a, i, j, k, iHyp(EqSrc), t_frac, has_snap) * s_B : 0.0

    _ff_write_single_mhd_cell!(
        dst_a, i, j, k,
        rho * s_rho,
        rho * ux * s_m, rho * uy * s_m, rho * uz * s_m,
        (bx_p + b0s[1]) * s_B - b0d[1],
        (by_p + b0s[2]) * s_B - b0d[2],
        (bz_p + b0s[3]) * s_B - b0d[3],
        p_ion * s_P, p_par * s_P, pe * s_P, hyp_v,
        eff_alpha, EqDst,
    )
    # Direct species copy if both are MhdMultiSpeciesEq with identical species count
    if EqSrc <: MhdMultiSpeciesEq && EqDst <: MhdMultiSpeciesEq && nspecies(EqSrc) == nspecies(EqDst)
        ns = nspecies(EqSrc)
        sp0_s = iSp0(EqSrc)
        sp0_d = iSp0(EqDst)
        om = 1.0 - eff_alpha
        @inbounds for s in 0:(ns - 1)
            vs = _mhd_val(u0_a, u1_a, i, j, k, sp0_s + s, t_frac, has_snap) * s_rho
            dst_a[i, j, k, sp0_d + s] = max(0.0, om * dst_a[i, j, k, sp0_d + s] + eff_alpha * vs)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Class 3: Canonical Moment-Maxwell Tensor Layer (Five <-> Six <-> TenMomentEq)
# ------------------------------------------------------------------------------

@inline function _extract_moment_fluid_tensor(
        u0_a, u1_a, i::Int, j::Int, k::Int, t_frac::Float64, has_snap::Bool,
        ::Type{Eq}, f::Int, has_b::Bool, bhx::Float64, bhy::Float64, bhz::Float64,
    ) where {Eq <: _FluidMomentMaxwellEq}
    rho = max(1.0e-30, _mhd_val(u0_a, u1_a, i, j, k, iFluidRho(Eq, f), t_frac, has_snap))
    mx = _mhd_val(u0_a, u1_a, i, j, k, iFluidMx(Eq, f), t_frac, has_snap)
    my = _mhd_val(u0_a, u1_a, i, j, k, iFluidMy(Eq, f), t_frac, has_snap)
    mz = _mhd_val(u0_a, u1_a, i, j, k, iFluidMz(Eq, f), t_frac, has_snap)
    if Eq <: FiveMomentEq
        p = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidP(Eq, f), t_frac, has_snap))
        return (rho, mx, my, mz, p, 0.0, 0.0, p, 0.0, p)
    elseif Eq <: SixMomentEq
        p = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidP(Eq, f), t_frac, has_snap))
        if has_b
            ppar = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidPpar(Eq, f), t_frac, has_snap))
            pperp = max(1.0e-12, 0.5 * (3.0 * p - ppar))
            dp = ppar - pperp
            return (
                rho, mx, my, mz,
                pperp + dp * bhx * bhx,
                dp * bhx * bhy,
                dp * bhx * bhz,
                pperp + dp * bhy * bhy,
                dp * bhy * bhz,
                pperp + dp * bhz * bhz,
            )
        end
        return (rho, mx, my, mz, p, 0.0, 0.0, p, 0.0, p)
    else
        pxx = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidPxx(Eq, f), t_frac, has_snap))
        pxy = _mhd_val(u0_a, u1_a, i, j, k, iFluidPxy(Eq, f), t_frac, has_snap)
        pxz = _mhd_val(u0_a, u1_a, i, j, k, iFluidPxz(Eq, f), t_frac, has_snap)
        pyy = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidPyy(Eq, f), t_frac, has_snap))
        pyz = _mhd_val(u0_a, u1_a, i, j, k, iFluidPyz(Eq, f), t_frac, has_snap)
        pzz = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidPzz(Eq, f), t_frac, has_snap))
        return (rho, mx, my, mz, pxx, pxy, pxz, pyy, pyz, pzz)
    end
end

@inline function _write_or_blend_moment_fluid_tensor!(
        dst_a, i::Int, j::Int, k::Int, ::Type{Eq}, f::Int,
        rho::Float64, mx::Float64, my::Float64, mz::Float64,
        pxx::Float64, pxy::Float64, pxz::Float64, pyy::Float64, pyz::Float64, pzz::Float64,
        has_b::Bool, bhx::Float64, bhy::Float64, bhz::Float64,
        eff_alpha::Float64,
    ) where {Eq <: _FluidMomentMaxwellEq}
    om = 1.0 - eff_alpha
    pmin = 1.0e-12
    @inbounds begin
        dst_a[i, j, k, iFluidRho(Eq, f)] = max(pmin, om * dst_a[i, j, k, iFluidRho(Eq, f)] + eff_alpha * rho)
        dst_a[i, j, k, iFluidMx(Eq, f)] = om * dst_a[i, j, k, iFluidMx(Eq, f)] + eff_alpha * mx
        dst_a[i, j, k, iFluidMy(Eq, f)] = om * dst_a[i, j, k, iFluidMy(Eq, f)] + eff_alpha * my
        dst_a[i, j, k, iFluidMz(Eq, f)] = om * dst_a[i, j, k, iFluidMz(Eq, f)] + eff_alpha * mz
        if Eq <: FiveMomentEq
            p_iso = max(pmin, (pxx + pyy + pzz) / 3.0)
            dst_a[i, j, k, iFluidP(Eq, f)] = om * dst_a[i, j, k, iFluidP(Eq, f)] + eff_alpha * p_iso
        elseif Eq <: SixMomentEq
            p_iso = max(pmin, (pxx + pyy + pzz) / 3.0)
            p_par = if has_b
                raw_par = bhx * bhx * pxx + bhy * bhy * pyy + bhz * bhz * pzz +
                    2.0 * (bhx * bhy * pxy + bhx * bhz * pxz + bhy * bhz * pyz)
                clamp(raw_par, pmin, max(pmin, 3.0 * p_iso - 2.0 * pmin))
            else
                p_iso
            end
            dst_a[i, j, k, iFluidP(Eq, f)] = om * dst_a[i, j, k, iFluidP(Eq, f)] + eff_alpha * p_iso
            dst_a[i, j, k, iFluidPpar(Eq, f)] = om * dst_a[i, j, k, iFluidPpar(Eq, f)] + eff_alpha * p_par
        else
            dst_a[i, j, k, iFluidPxx(Eq, f)] = om * dst_a[i, j, k, iFluidPxx(Eq, f)] + eff_alpha * max(pmin, pxx)
            dst_a[i, j, k, iFluidPxy(Eq, f)] = om * dst_a[i, j, k, iFluidPxy(Eq, f)] + eff_alpha * pxy
            dst_a[i, j, k, iFluidPxz(Eq, f)] = om * dst_a[i, j, k, iFluidPxz(Eq, f)] + eff_alpha * pxz
            dst_a[i, j, k, iFluidPyy(Eq, f)] = om * dst_a[i, j, k, iFluidPyy(Eq, f)] + eff_alpha * max(pmin, pyy)
            dst_a[i, j, k, iFluidPyz(Eq, f)] = om * dst_a[i, j, k, iFluidPyz(Eq, f)] + eff_alpha * pyz
            dst_a[i, j, k, iFluidPzz(Eq, f)] = om * dst_a[i, j, k, iFluidPzz(Eq, f)] + eff_alpha * max(pmin, pzz)
        end
    end
    return nothing
end

@inline function _ff_transfer_moment_to_moment!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        phys_src, phys_dst, bridge::UnitBridge,
        s2f::Vector{Int}, eff_alpha::Float64,
        ::Type{EqSrc}, ::Type{EqDst};
        invert_s2f::Bool = false,
    ) where {EqSrc <: _FluidMomentMaxwellEq, EqDst <: _FluidMomentMaxwellEq}
    b0s = has_b0(phys_src) ? eval_b0(phys_src, x, y, z) : (0.0, 0.0, 0.0)
    b0d = has_b0(phys_dst) ? eval_b0(phys_dst, x, y, z) : (0.0, 0.0, 0.0)
    s_rho = bridge.s_rho
    s_m = s_rho * bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B
    s_E = bridge.s_E
    om = 1.0 - eff_alpha

    @inbounds begin
        bx_t = _mhd_val(u0_a, u1_a, i, j, k, iBx(EqSrc), t_frac, has_snap) + b0s[1]
        by_t = _mhd_val(u0_a, u1_a, i, j, k, iBy(EqSrc), t_frac, has_snap) + b0s[2]
        bz_t = _mhd_val(u0_a, u1_a, i, j, k, iBz(EqSrc), t_frac, has_snap) + b0s[3]
        ex_v = _mhd_val(u0_a, u1_a, i, j, k, iEx(EqSrc), t_frac, has_snap)
        ey_v = _mhd_val(u0_a, u1_a, i, j, k, iEy(EqSrc), t_frac, has_snap)
        ez_v = _mhd_val(u0_a, u1_a, i, j, k, iEz(EqSrc), t_frac, has_snap)
        hb_v = _mhd_val(u0_a, u1_a, i, j, k, iHypB(EqSrc), t_frac, has_snap)
        he_v = _mhd_val(u0_a, u1_a, i, j, k, iHypE(EqSrc), t_frac, has_snap)

        dst_a[i, j, k, iBx(EqDst)] = om * dst_a[i, j, k, iBx(EqDst)] + eff_alpha * (bx_t * s_B - b0d[1])
        dst_a[i, j, k, iBy(EqDst)] = om * dst_a[i, j, k, iBy(EqDst)] + eff_alpha * (by_t * s_B - b0d[2])
        dst_a[i, j, k, iBz(EqDst)] = om * dst_a[i, j, k, iBz(EqDst)] + eff_alpha * (bz_t * s_B - b0d[3])
        dst_a[i, j, k, iEx(EqDst)] = om * dst_a[i, j, k, iEx(EqDst)] + eff_alpha * (ex_v * s_E)
        dst_a[i, j, k, iEy(EqDst)] = om * dst_a[i, j, k, iEy(EqDst)] + eff_alpha * (ey_v * s_E)
        dst_a[i, j, k, iEz(EqDst)] = om * dst_a[i, j, k, iEz(EqDst)] + eff_alpha * (ez_v * s_E)
        dst_a[i, j, k, iHypB(EqDst)] = om * dst_a[i, j, k, iHypB(EqDst)] + eff_alpha * (hb_v * s_B)
        dst_a[i, j, k, iHypE(EqDst)] = om * dst_a[i, j, k, iHypE(EqDst)] + eff_alpha * (he_v * s_E)
    end

    has_b, bhx, bhy, bhz = _ff_bhat(bx_t, by_t, bz_t)
    if !invert_s2f
        nf2 = nfluid(EqDst)
        @inbounds for f2 in 1:nf2
            f1 = isempty(s2f) ? f2 : s2f[f2]
            rho, mx, my, mz, pxx, pxy, pxz, pyy, pyz, pzz =
                _extract_moment_fluid_tensor(u0_a, u1_a, i, j, k, t_frac, has_snap, EqSrc, f1, has_b, bhx, bhy, bhz)
            _write_or_blend_moment_fluid_tensor!(
                dst_a, i, j, k, EqDst, f2,
                rho * s_rho, mx * s_m, my * s_m, mz * s_m,
                pxx * s_P, pxy * s_P, pxz * s_P, pyy * s_P, pyz * s_P, pzz * s_P,
                has_b, bhx, bhy, bhz, eff_alpha,
            )
        end
    else
        # Feedback direction: s2f maps secondary index -> primary index
        for (f_sec, f_pri) in enumerate(s2f)
            rho, mx, my, mz, pxx, pxy, pxz, pyy, pyz, pzz =
                _extract_moment_fluid_tensor(u0_a, u1_a, i, j, k, t_frac, has_snap, EqSrc, f_sec, has_b, bhx, bhy, bhz)
            _write_or_blend_moment_fluid_tensor!(
                dst_a, i, j, k, EqDst, f_pri,
                rho * s_rho, mx * s_m, my * s_m, mz * s_m,
                pxx * s_P, pxy * s_P, pxz * s_P, pyy * s_P, pyz * s_P, pzz * s_P,
                has_b, bhx, bhy, bhz, eff_alpha,
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Class 4: MultiIonEq{NF, UsePe1} <-> MultiIonEq{NF, UsePe2}
# ------------------------------------------------------------------------------

@inline function _ff_transfer_multiion_to_multiion!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        phys_src, phys_dst, bridge::UnitBridge,
        te_ti::Float64, s2f::Vector{Int}, eff_alpha::Float64,
        ::Type{EqSrc}, ::Type{EqDst};
        invert_s2f::Bool = false,
    ) where {EqSrc <: MultiIonEq, EqDst <: MultiIonEq}
    b0s = has_b0(phys_src) ? eval_b0(phys_src, x, y, z) : (0.0, 0.0, 0.0)
    b0d = has_b0(phys_dst) ? eval_b0(phys_dst, x, y, z) : (0.0, 0.0, 0.0)
    s_rho = bridge.s_rho
    s_m = s_rho * bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B
    om = 1.0 - eff_alpha

    nf_dst = nfluid(EqDst)
    p_ion_sum = 0.0
    if !invert_s2f
        @inbounds for fd in 1:nf_dst
            fs = isempty(s2f) ? fd : s2f[fd]
            p_ion_sum += max(0.0, _mhd_val(u0_a, u1_a, i, j, k, iFluidP(EqSrc, fs), t_frac, has_snap))
        end
    else
        @inbounds for (f_sec, _) in enumerate(s2f)
            p_ion_sum += max(0.0, _mhd_val(u0_a, u1_a, i, j, k, iFluidP(EqSrc, f_sec), t_frac, has_snap))
        end
    end
    pe_src = use_pe(EqSrc) ? max(0.0, _mhd_val(u0_a, u1_a, i, j, k, iPe(EqSrc), t_frac, has_snap)) : 0.0
    p_scale_ion = if use_pe(EqSrc) && !use_pe(EqDst)
        p_ion_sum > 1.0e-30 ? (p_ion_sum + pe_src) / p_ion_sum : 1.0
    elseif !use_pe(EqSrc) && use_pe(EqDst)
        1.0 / (1.0 + te_ti)
    else
        1.0
    end
    pe_dst = if use_pe(EqSrc) && use_pe(EqDst)
        pe_src
    elseif !use_pe(EqSrc) && use_pe(EqDst)
        p_ion_sum * (te_ti / (1.0 + te_ti))
    else
        0.0
    end

    @inbounds begin
        bx_t = _mhd_val(u0_a, u1_a, i, j, k, iBx(EqSrc), t_frac, has_snap) + b0s[1]
        by_t = _mhd_val(u0_a, u1_a, i, j, k, iBy(EqSrc), t_frac, has_snap) + b0s[2]
        bz_t = _mhd_val(u0_a, u1_a, i, j, k, iBz(EqSrc), t_frac, has_snap) + b0s[3]
        dst_a[i, j, k, iBx(EqDst)] = om * dst_a[i, j, k, iBx(EqDst)] + eff_alpha * (bx_t * s_B - b0d[1])
        dst_a[i, j, k, iBy(EqDst)] = om * dst_a[i, j, k, iBy(EqDst)] + eff_alpha * (by_t * s_B - b0d[2])
        dst_a[i, j, k, iBz(EqDst)] = om * dst_a[i, j, k, iBz(EqDst)] + eff_alpha * (bz_t * s_B - b0d[3])
        if use_pe(EqDst)
            dst_a[i, j, k, iPe(EqDst)] = om * dst_a[i, j, k, iPe(EqDst)] + eff_alpha * max(1.0e-12, pe_dst * s_P)
        end
        if !invert_s2f
            for fd in 1:nf_dst
                fs = isempty(s2f) ? fd : s2f[fd]
                rf = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidRho(EqSrc, fs), t_frac, has_snap) * s_rho)
                mxf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMx(EqSrc, fs), t_frac, has_snap) * s_m
                myf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMy(EqSrc, fs), t_frac, has_snap) * s_m
                mzf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMz(EqSrc, fs), t_frac, has_snap) * s_m
                pf = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidP(EqSrc, fs), t_frac, has_snap) * p_scale_ion * s_P)
                dst_a[i, j, k, iFluidRho(EqDst, fd)] = om * dst_a[i, j, k, iFluidRho(EqDst, fd)] + eff_alpha * rf
                dst_a[i, j, k, iFluidMx(EqDst, fd)] = om * dst_a[i, j, k, iFluidMx(EqDst, fd)] + eff_alpha * mxf
                dst_a[i, j, k, iFluidMy(EqDst, fd)] = om * dst_a[i, j, k, iFluidMy(EqDst, fd)] + eff_alpha * myf
                dst_a[i, j, k, iFluidMz(EqDst, fd)] = om * dst_a[i, j, k, iFluidMz(EqDst, fd)] + eff_alpha * mzf
                dst_a[i, j, k, iFluidP(EqDst, fd)] = om * dst_a[i, j, k, iFluidP(EqDst, fd)] + eff_alpha * pf
            end
        else
            for (f_sec, f_pri) in enumerate(s2f)
                rf = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidRho(EqSrc, f_sec), t_frac, has_snap) * s_rho)
                mxf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMx(EqSrc, f_sec), t_frac, has_snap) * s_m
                myf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMy(EqSrc, f_sec), t_frac, has_snap) * s_m
                mzf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMz(EqSrc, f_sec), t_frac, has_snap) * s_m
                pf = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidP(EqSrc, f_sec), t_frac, has_snap) * p_scale_ion * s_P)
                dst_a[i, j, k, iFluidRho(EqDst, f_pri)] = om * dst_a[i, j, k, iFluidRho(EqDst, f_pri)] + eff_alpha * rf
                dst_a[i, j, k, iFluidMx(EqDst, f_pri)] = om * dst_a[i, j, k, iFluidMx(EqDst, f_pri)] + eff_alpha * mxf
                dst_a[i, j, k, iFluidMy(EqDst, f_pri)] = om * dst_a[i, j, k, iFluidMy(EqDst, f_pri)] + eff_alpha * myf
                dst_a[i, j, k, iFluidMz(EqDst, f_pri)] = om * dst_a[i, j, k, iFluidMz(EqDst, f_pri)] + eff_alpha * mzf
                dst_a[i, j, k, iFluidP(EqDst, f_pri)] = om * dst_a[i, j, k, iFluidP(EqDst, f_pri)] + eff_alpha * pf
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Class 5: MultiIonEq{NF1, UsePe} <-> Five/Six/TenMomentEq{NF2}
# ------------------------------------------------------------------------------

@inline function _ff_multiion_to_moment!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        phys_mi, phys_mm, bridge::UnitBridge,
        te_ti::Float64, s2f::Vector{Int}, eff_alpha::Float64,
        ::Type{EqMI}, ::Type{EqMM};
        s2f_is_mi_indexed::Bool = false,
    ) where {EqMI <: MultiIonEq, EqMM <: _FluidMomentMaxwellEq}
    nf_mi = nfluid(EqMI)
    nf_mm = nfluid(EqMM)
    b0s = has_b0(phys_mi) ? eval_b0(phys_mi, x, y, z) : (0.0, 0.0, 0.0)
    b0d = has_b0(phys_mm) ? eval_b0(phys_mm, x, y, z) : (0.0, 0.0, 0.0)
    s_rho = bridge.s_rho
    s_m = s_rho * bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B
    s_E = bridge.s_E
    om = 1.0 - eff_alpha

    @inbounds begin
        bx_t = _mhd_val(u0_a, u1_a, i, j, k, iBx(EqMI), t_frac, has_snap) + b0s[1]
        by_t = _mhd_val(u0_a, u1_a, i, j, k, iBy(EqMI), t_frac, has_snap) + b0s[2]
        bz_t = _mhd_val(u0_a, u1_a, i, j, k, iBz(EqMI), t_frac, has_snap) + b0s[3]
    end
    has_b, bhx, bhy, bhz = _ff_bhat(bx_t, by_t, bz_t)

    # Accumulate ion charge density and charge-weighted current for quasineutral electrons
    charge_sum = 0.0
    jx_sum = 0.0
    jy_sum = 0.0
    jz_sum = 0.0
    p_ion_tot = 0.0
    @inbounds for fi in 1:nf_mi
        qm_i = Float64(phys_mi.q_over_m[fi])
        rf = max(0.0, _mhd_val(u0_a, u1_a, i, j, k, iFluidRho(EqMI, fi), t_frac, has_snap))
        mxf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMx(EqMI, fi), t_frac, has_snap)
        myf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMy(EqMI, fi), t_frac, has_snap)
        mzf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMz(EqMI, fi), t_frac, has_snap)
        pf = max(0.0, _mhd_val(u0_a, u1_a, i, j, k, iFluidP(EqMI, fi), t_frac, has_snap))
        charge_sum += qm_i * rf
        jx_sum += qm_i * mxf
        jy_sum += qm_i * myf
        jz_sum += qm_i * mzf
        p_ion_tot += pf
    end
    if charge_sum > 1.0e-30
        inv_q = inv(charge_sum)
        ue_x = jx_sum * inv_q
        ue_y = jy_sum * inv_q
        ue_z = jz_sum * inv_q
    else
        ue_x = 0.0
        ue_y = 0.0
        ue_z = 0.0
    end
    pe_val = use_pe(EqMI) ?
        max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iPe(EqMI), t_frac, has_snap)) :
        max(1.0e-12, p_ion_tot * (te_ti / (1.0 + te_ti)))
    p_ion_scale = use_pe(EqMI) ? 1.0 : inv(1.0 + te_ti)

    ex_m = -(ue_y * bz_t - ue_z * by_t)
    ey_m = -(ue_z * bx_t - ue_x * bz_t)
    ez_m = -(ue_x * by_t - ue_y * bx_t)

    @inbounds begin
        dst_a[i, j, k, iBx(EqMM)] = om * dst_a[i, j, k, iBx(EqMM)] + eff_alpha * (bx_t * s_B - b0d[1])
        dst_a[i, j, k, iBy(EqMM)] = om * dst_a[i, j, k, iBy(EqMM)] + eff_alpha * (by_t * s_B - b0d[2])
        dst_a[i, j, k, iBz(EqMM)] = om * dst_a[i, j, k, iBz(EqMM)] + eff_alpha * (bz_t * s_B - b0d[3])
        dst_a[i, j, k, iEx(EqMM)] = om * dst_a[i, j, k, iEx(EqMM)] + eff_alpha * (ex_m * s_E)
        dst_a[i, j, k, iEy(EqMM)] = om * dst_a[i, j, k, iEy(EqMM)] + eff_alpha * (ey_m * s_E)
        dst_a[i, j, k, iEz(EqMM)] = om * dst_a[i, j, k, iEz(EqMM)] + eff_alpha * (ez_m * s_E)
        dst_a[i, j, k, iHypB(EqMM)] = om * dst_a[i, j, k, iHypB(EqMM)]
        dst_a[i, j, k, iHypE(EqMM)] = om * dst_a[i, j, k, iHypE(EqMM)]
    end

    f_e = _find_electron_fluid(phys_mm, nf_mm)
    @inbounds if s2f_is_mi_indexed
        # Feedback from MultiIon secondary -> MomentMaxwell primary: s2f[fi] = fm
        abs_qme = max(1.0e-30, abs(Float64(phys_mm.q_over_m[f_e])))
        rho_e = max(1.0e-12, charge_sum / abs_qme)
        pe_s = pe_val * s_P
        _write_or_blend_moment_fluid_tensor!(
            dst_a, i, j, k, EqMM, f_e,
            rho_e * s_rho, rho_e * ue_x * s_m, rho_e * ue_y * s_m, rho_e * ue_z * s_m,
            pe_s, 0.0, 0.0, pe_s, 0.0, pe_s,
            has_b, bhx, bhy, bhz, eff_alpha,
        )
        for (fi, fm) in enumerate(s2f)
            rf = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidRho(EqMI, fi), t_frac, has_snap))
            mxf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMx(EqMI, fi), t_frac, has_snap)
            myf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMy(EqMI, fi), t_frac, has_snap)
            mzf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMz(EqMI, fi), t_frac, has_snap)
            pf = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidP(EqMI, fi), t_frac, has_snap) * p_ion_scale)
            pf_s = pf * s_P
            _write_or_blend_moment_fluid_tensor!(
                dst_a, i, j, k, EqMM, fm,
                rf * s_rho, mxf * s_m, myf * s_m, mzf * s_m,
                pf_s, 0.0, 0.0, pf_s, 0.0, pf_s,
                has_b, bhx, bhy, bhz, eff_alpha,
            )
        end
    else
        for fm in 1:nf_mm
            fi = s2f[fm]
            if fi == 0
                abs_qme = max(1.0e-30, abs(Float64(phys_mm.q_over_m[fm])))
                rho_e = max(1.0e-12, charge_sum / abs_qme)
                pe_s = pe_val * s_P
                _write_or_blend_moment_fluid_tensor!(
                    dst_a, i, j, k, EqMM, fm,
                    rho_e * s_rho, rho_e * ue_x * s_m, rho_e * ue_y * s_m, rho_e * ue_z * s_m,
                    pe_s, 0.0, 0.0, pe_s, 0.0, pe_s,
                    has_b, bhx, bhy, bhz, eff_alpha,
                )
            else
                rf = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidRho(EqMI, fi), t_frac, has_snap))
                mxf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMx(EqMI, fi), t_frac, has_snap)
                myf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMy(EqMI, fi), t_frac, has_snap)
                mzf = _mhd_val(u0_a, u1_a, i, j, k, iFluidMz(EqMI, fi), t_frac, has_snap)
                pf = max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iFluidP(EqMI, fi), t_frac, has_snap) * p_ion_scale)
                pf_s = pf * s_P
                _write_or_blend_moment_fluid_tensor!(
                    dst_a, i, j, k, EqMM, fm,
                    rf * s_rho, mxf * s_m, myf * s_m, mzf * s_m,
                    pf_s, 0.0, 0.0, pf_s, 0.0, pf_s,
                    has_b, bhx, bhy, bhz, eff_alpha,
                )
            end
        end
    end
    return nothing
end

@inline function _ff_moment_to_multiion!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        phys_mm, phys_mi, bridge::UnitBridge,
        s2f::Vector{Int}, eff_alpha::Float64,
        ::Type{EqMM}, ::Type{EqMI};
        s2f_is_mm_indexed::Bool = false,
    ) where {EqMM <: _FluidMomentMaxwellEq, EqMI <: MultiIonEq}
    nf_mm = nfluid(EqMM)
    nf_mi = nfluid(EqMI)
    f_e = _find_electron_fluid(phys_mm, nf_mm)
    b0s = has_b0(phys_mm) ? eval_b0(phys_mm, x, y, z) : (0.0, 0.0, 0.0)
    b0d = has_b0(phys_mi) ? eval_b0(phys_mi, x, y, z) : (0.0, 0.0, 0.0)
    s_rho = bridge.s_rho
    s_m = s_rho * bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B
    om = 1.0 - eff_alpha

    @inbounds begin
        bx_t = _mhd_val(u0_a, u1_a, i, j, k, iBx(EqMM), t_frac, has_snap) + b0s[1]
        by_t = _mhd_val(u0_a, u1_a, i, j, k, iBy(EqMM), t_frac, has_snap) + b0s[2]
        bz_t = _mhd_val(u0_a, u1_a, i, j, k, iBz(EqMM), t_frac, has_snap) + b0s[3]
        dst_a[i, j, k, iBx(EqMI)] = om * dst_a[i, j, k, iBx(EqMI)] + eff_alpha * (bx_t * s_B - b0d[1])
        dst_a[i, j, k, iBy(EqMI)] = om * dst_a[i, j, k, iBy(EqMI)] + eff_alpha * (by_t * s_B - b0d[2])
        dst_a[i, j, k, iBz(EqMI)] = om * dst_a[i, j, k, iBz(EqMI)] + eff_alpha * (bz_t * s_B - b0d[3])
    end
    has_b, bhx, bhy, bhz = _ff_bhat(bx_t, by_t, bz_t)

    # Electron pressure (when EqMI carries Pe)
    _, _, _, _, pxx_e, _, _, pyy_e, _, pzz_e =
        _extract_moment_fluid_tensor(u0_a, u1_a, i, j, k, t_frac, has_snap, EqMM, f_e, has_b, bhx, bhy, bhz)
    pe_iso = max(1.0e-12, ((pxx_e + pyy_e + pzz_e) / 3.0) * s_P)
    @inbounds if use_pe(EqMI)
        dst_a[i, j, k, iPe(EqMI)] = om * dst_a[i, j, k, iPe(EqMI)] + eff_alpha * pe_iso
    end

    if s2f_is_mm_indexed
        # Feedback from MomentMaxwell secondary -> MultiIon primary: s2f[fm] = fi (0 = electron)
        @inbounds for fm in 1:nf_mm
            fi = s2f[fm]
            fi == 0 && continue
            rho, mx, my, mz, pxx, _, _, pyy, _, pzz =
                _extract_moment_fluid_tensor(u0_a, u1_a, i, j, k, t_frac, has_snap, EqMM, fm, has_b, bhx, bhy, bhz)
            p_iso = max(1.0e-12, ((pxx + pyy + pzz) / 3.0) * s_P)
            p_add = use_pe(EqMI) ? p_iso : (p_iso + pe_iso / nf_mi)
            dst_a[i, j, k, iFluidRho(EqMI, fi)] = om * dst_a[i, j, k, iFluidRho(EqMI, fi)] + eff_alpha * max(1.0e-12, rho * s_rho)
            dst_a[i, j, k, iFluidMx(EqMI, fi)] = om * dst_a[i, j, k, iFluidMx(EqMI, fi)] + eff_alpha * (mx * s_m)
            dst_a[i, j, k, iFluidMy(EqMI, fi)] = om * dst_a[i, j, k, iFluidMy(EqMI, fi)] + eff_alpha * (my * s_m)
            dst_a[i, j, k, iFluidMz(EqMI, fi)] = om * dst_a[i, j, k, iFluidMz(EqMI, fi)] + eff_alpha * (mz * s_m)
            dst_a[i, j, k, iFluidP(EqMI, fi)] = om * dst_a[i, j, k, iFluidP(EqMI, fi)] + eff_alpha * p_add
        end
    else
        # Forward MomentMaxwell primary -> MultiIon secondary: s2f[fi] = fm
        @inbounds for fi in 1:nf_mi
            fm = s2f[fi]
            rho, mx, my, mz, pxx, _, _, pyy, _, pzz =
                _extract_moment_fluid_tensor(u0_a, u1_a, i, j, k, t_frac, has_snap, EqMM, fm, has_b, bhx, bhy, bhz)
            p_iso = max(1.0e-12, ((pxx + pyy + pzz) / 3.0) * s_P)
            p_add = use_pe(EqMI) ? p_iso : (p_iso + pe_iso / nf_mi)
            dst_a[i, j, k, iFluidRho(EqMI, fi)] = om * dst_a[i, j, k, iFluidRho(EqMI, fi)] + eff_alpha * max(1.0e-12, rho * s_rho)
            dst_a[i, j, k, iFluidMx(EqMI, fi)] = om * dst_a[i, j, k, iFluidMx(EqMI, fi)] + eff_alpha * (mx * s_m)
            dst_a[i, j, k, iFluidMy(EqMI, fi)] = om * dst_a[i, j, k, iFluidMy(EqMI, fi)] + eff_alpha * (my * s_m)
            dst_a[i, j, k, iFluidMz(EqMI, fi)] = om * dst_a[i, j, k, iFluidMz(EqMI, fi)] + eff_alpha * (mz * s_m)
            dst_a[i, j, k, iFluidP(EqMI, fi)] = om * dst_a[i, j, k, iFluidP(EqMI, fi)] + eff_alpha * p_add
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Class 2B/6: Single-Fluid MHD <-> Moment-Maxwell & MultiIon (Both Directions)
# ------------------------------------------------------------------------------

@inline function _ff_mhd_to_moment!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        inv_2dx::NTuple{3, Float64},
        phys1, phys2, bridge::UnitBridge,
        te_ti::Float64, eff_alpha::Float64, ::Val{ND},
        ::Type{Eq1}, ::Type{Eq2},
    ) where {ND, Eq1 <: AbstractSingleFluidMhd, Eq2 <: _FluidMomentMaxwellEq}
    nf = nfluid(Eq2)
    f_e = _find_electron_fluid(phys2, nf)
    n_ions = max(1, nf - 1)
    q_e = phys2.q_over_m[f_e]
    q_i = nf >= 2 ? phys2.q_over_m[f_e == 1 ? 2 : 1] : 1.0
    m_ratio = max(1.0e-6, abs(q_e / max(abs(q_i), 1.0e-30)))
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

    s_rho = bridge.s_rho
    s_m = s_rho * bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B
    s_E = bridge.s_E
    om = 1.0 - eff_alpha
    ex_m = -(uy * bz_tot - uz * by_tot)
    ey_m = -(uz * bx_tot - ux * bz_tot)
    ez_m = -(ux * by_tot - uy * bx_tot)

    p_par_mhd = use_aniso(Eq1) ? max(1.0e-12, _mhd_val(u0_a, u1_a, i, j, k, iPpar(Eq1), t_frac, has_snap)) : p_tot
    has_b, bhx, bhy, bhz = _ff_bhat(bx_tot, by_tot, bz_tot)

    @inbounds begin
        dst_a[i, j, k, iBx(Eq2)] = om * dst_a[i, j, k, iBx(Eq2)] + eff_alpha * (bx_tot * s_B - b02[1])
        dst_a[i, j, k, iBy(Eq2)] = om * dst_a[i, j, k, iBy(Eq2)] + eff_alpha * (by_tot * s_B - b02[2])
        dst_a[i, j, k, iBz(Eq2)] = om * dst_a[i, j, k, iBz(Eq2)] + eff_alpha * (bz_tot * s_B - b02[3])
        dst_a[i, j, k, iEx(Eq2)] = om * dst_a[i, j, k, iEx(Eq2)] + eff_alpha * (ex_m * s_E)
        dst_a[i, j, k, iEy(Eq2)] = om * dst_a[i, j, k, iEy(Eq2)] + eff_alpha * (ey_m * s_E)
        dst_a[i, j, k, iEz(Eq2)] = om * dst_a[i, j, k, iEz(Eq2)] + eff_alpha * (ez_m * s_E)
        dst_a[i, j, k, iHypB(Eq2)] = om * dst_a[i, j, k, iHypB(Eq2)]
        dst_a[i, j, k, iHypE(Eq2)] = om * dst_a[i, j, k, iHypE(Eq2)]
    end
    _ = inv_2dx, ND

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
        pxx = (p_perp_f + dp * bhx * bhx) * s_P
        pyy = (p_perp_f + dp * bhy * bhy) * s_P
        pzz = (p_perp_f + dp * bhz * bhz) * s_P
        pxy = dp * bhx * bhy * s_P
        pxz = dp * bhx * bhz * s_P
        pyz = dp * bhy * bhz * s_P
        _write_or_blend_moment_fluid_tensor!(
            dst_a, i, j, k, Eq2, f,
            rho_f * s_rho, rho_f * ux * s_m, rho_f * uy * s_m, rho_f * uz * s_m,
            pxx, pxy, pxz, pyy, pyz, pzz,
            has_b, bhx, bhy, bhz, eff_alpha,
        )
    end
    return nothing
end

@inline function _ff_moment_to_mhd!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        phys_mm, phys_mhd, bridge::UnitBridge,
        eff_alpha::Float64, ::Type{EqMM}, ::Type{EqMhd},
    ) where {EqMM <: _FluidMomentMaxwellEq, EqMhd <: AbstractSingleFluidMhd}
    nf = nfluid(EqMM)
    f_e = _find_electron_fluid(phys_mm, nf)
    s_rho = bridge.s_rho
    s_m = s_rho * bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B

    rho_tot = 0.0
    mx_tot = 0.0
    my_tot = 0.0
    mz_tot = 0.0
    @inbounds for f in 1:nf
        rho_tot += max(0.0, _mhd_val(u0_a, u1_a, i, j, k, iFluidRho(EqMM, f), t_frac, has_snap) * s_rho)
        mx_tot += _mhd_val(u0_a, u1_a, i, j, k, iFluidMx(EqMM, f), t_frac, has_snap) * s_m
        my_tot += _mhd_val(u0_a, u1_a, i, j, k, iFluidMy(EqMM, f), t_frac, has_snap) * s_m
        mz_tot += _mhd_val(u0_a, u1_a, i, j, k, iFluidMz(EqMM, f), t_frac, has_snap) * s_m
    end
    rho_tot > 1.0e-20 || return nothing
    inv_rt = inv(rho_tot)
    ux_b = mx_tot * inv_rt
    uy_b = my_tot * inv_rt
    uz_b = mz_tot * inv_rt

    b0s = has_b0(phys_mm) ? eval_b0(phys_mm, x, y, z) : (0.0, 0.0, 0.0)
    b0d = has_b0(phys_mhd) ? eval_b0(phys_mhd, x, y, z) : (0.0, 0.0, 0.0)
    @inbounds begin
        bx_t = (_mhd_val(u0_a, u1_a, i, j, k, iBx(EqMM), t_frac, has_snap) + b0s[1]) * s_B
        by_t = (_mhd_val(u0_a, u1_a, i, j, k, iBy(EqMM), t_frac, has_snap) + b0s[2]) * s_B
        bz_t = (_mhd_val(u0_a, u1_a, i, j, k, iBz(EqMM), t_frac, has_snap) + b0s[3]) * s_B
    end
    has_b, bhx, bhy, bhz = _ff_bhat(bx_t, by_t, bz_t)

    p_ion_tot = 0.0
    p_par_tot = 0.0
    pe_val = 0.0
    @inbounds for f in 1:nf
        rf_r, mxf_r, myf_r, mzf_r, pxx_r, pxy_r, pxz_r, pyy_r, pyz_r, pzz_r =
            _extract_moment_fluid_tensor(u0_a, u1_a, i, j, k, t_frac, has_snap, EqMM, f, has_b, bhx, bhy, bhz)
        rf = max(1.0e-30, rf_r * s_rho)
        dvx = (mxf_r * s_m) / rf - ux_b
        dvy = (myf_r * s_m) / rf - uy_b
        dvz = (mzf_r * s_m) / rf - uz_b
        dv_par = dvx * bhx + dvy * bhy + dvz * bhz
        dv2 = dvx * dvx + dvy * dvy + dvz * dvz
        pf = ((pxx_r + pyy_r + pzz_r) / 3.0) * s_P
        ppf = (bhx * bhx * pxx_r + bhy * bhy * pyy_r + bhz * bhz * pzz_r +
            2.0 * (bhx * bhy * pxy_r + bhx * bhz * pxz_r + bhy * bhz * pyz_r)) * s_P
        if f == f_e
            pe_val = pf
            p_par_tot += max(0.0, ppf) + rf * dv_par * dv_par
        else
            p_ion_tot += pf + rf * dv2 / 3.0
            p_par_tot += max(0.0, ppf) + rf * dv_par * dv_par
        end
    end

    _ff_write_single_mhd_cell!(
        dst_a, i, j, k,
        rho_tot, mx_tot, my_tot, mz_tot,
        bx_t - b0d[1], by_t - b0d[2], bz_t - b0d[3],
        p_ion_tot, p_par_tot, pe_val, 0.0,
        eff_alpha, EqMhd,
    )
    return nothing
end

@inline function _ff_mhd_to_multiion!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        phys1, phys2, bridge::UnitBridge,
        te_ti::Float64, eff_alpha::Float64,
        ::Type{Eq1}, ::Type{Eq2},
    ) where {Eq1 <: AbstractSingleFluidMhd, Eq2 <: MultiIonEq}
    nf = nfluid(Eq2)
    rho_tot, ux, uy, uz, bx_p, by_p, bz_p, p_tot, pe_raw = _mhd_bulk_state(u0_a, u1_a, i, j, k, t_frac, has_snap, Eq1)
    b01 = has_b0(phys1) ? eval_b0(phys1, x, y, z) : (0.0, 0.0, 0.0)
    b02 = has_b0(phys2) ? eval_b0(phys2, x, y, z) : (0.0, 0.0, 0.0)
    pe_mhd = _mhd_pe_value(p_tot, pe_raw, Eq1, te_ti)
    pi_mhd = _mhd_pi_value(p_tot, Eq1, te_ti)
    inv_nf = inv(Float64(nf))
    s_rho = bridge.s_rho
    s_m = s_rho * bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B
    om = 1.0 - eff_alpha
    @inbounds begin
        for f in 1:nf
            rf = rho_tot * inv_nf
            dst_a[i, j, k, iFluidRho(Eq2, f)] = om * dst_a[i, j, k, iFluidRho(Eq2, f)] + eff_alpha * max(1.0e-12, rf * s_rho)
            dst_a[i, j, k, iFluidMx(Eq2, f)] = om * dst_a[i, j, k, iFluidMx(Eq2, f)] + eff_alpha * (rf * ux * s_m)
            dst_a[i, j, k, iFluidMy(Eq2, f)] = om * dst_a[i, j, k, iFluidMy(Eq2, f)] + eff_alpha * (rf * uy * s_m)
            dst_a[i, j, k, iFluidMz(Eq2, f)] = om * dst_a[i, j, k, iFluidMz(Eq2, f)] + eff_alpha * (rf * uz * s_m)
            pf_t = (use_pe(Eq2) ? pi_mhd : (use_pe(Eq1) ? p_tot + pe_raw : p_tot)) * inv_nf * s_P
            dst_a[i, j, k, iFluidP(Eq2, f)] = om * dst_a[i, j, k, iFluidP(Eq2, f)] + eff_alpha * max(1.0e-12, pf_t)
        end
        dst_a[i, j, k, iBx(Eq2)] = om * dst_a[i, j, k, iBx(Eq2)] + eff_alpha * ((bx_p + b01[1]) * s_B - b02[1])
        dst_a[i, j, k, iBy(Eq2)] = om * dst_a[i, j, k, iBy(Eq2)] + eff_alpha * ((by_p + b01[2]) * s_B - b02[2])
        dst_a[i, j, k, iBz(Eq2)] = om * dst_a[i, j, k, iBz(Eq2)] + eff_alpha * ((bz_p + b01[3]) * s_B - b02[3])
        use_pe(Eq2) && (dst_a[i, j, k, iPe(Eq2)] = om * dst_a[i, j, k, iPe(Eq2)] + eff_alpha * max(1.0e-12, pe_mhd * s_P))
    end
    return nothing
end

@inline function _ff_multiion_to_mhd!(
        dst_a, i::Int, j::Int, k::Int,
        u0_a, u1_a, t_frac::Float64, has_snap::Bool,
        x::Float64, y::Float64, z::Float64,
        phys_mi, phys_mhd, bridge::UnitBridge,
        eff_alpha::Float64, ::Type{EqMI}, ::Type{EqMhd},
    ) where {EqMI <: MultiIonEq, EqMhd <: AbstractSingleFluidMhd}
    nf = nfluid(EqMI)
    s_rho = bridge.s_rho
    s_m = s_rho * bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B

    rho_tot = 0.0
    mx_tot = 0.0
    my_tot = 0.0
    mz_tot = 0.0
    @inbounds for f in 1:nf
        rho_tot += max(0.0, _mhd_val(u0_a, u1_a, i, j, k, iFluidRho(EqMI, f), t_frac, has_snap) * s_rho)
        mx_tot += _mhd_val(u0_a, u1_a, i, j, k, iFluidMx(EqMI, f), t_frac, has_snap) * s_m
        my_tot += _mhd_val(u0_a, u1_a, i, j, k, iFluidMy(EqMI, f), t_frac, has_snap) * s_m
        mz_tot += _mhd_val(u0_a, u1_a, i, j, k, iFluidMz(EqMI, f), t_frac, has_snap) * s_m
    end
    rho_tot > 1.0e-20 || return nothing
    inv_rt = inv(rho_tot)
    ux_b = mx_tot * inv_rt
    uy_b = my_tot * inv_rt
    uz_b = mz_tot * inv_rt

    pi_tot = 0.0
    @inbounds for f in 1:nf
        rf = max(1.0e-30, _mhd_val(u0_a, u1_a, i, j, k, iFluidRho(EqMI, f), t_frac, has_snap) * s_rho)
        dvx = (_mhd_val(u0_a, u1_a, i, j, k, iFluidMx(EqMI, f), t_frac, has_snap) * s_m) / rf - ux_b
        dvy = (_mhd_val(u0_a, u1_a, i, j, k, iFluidMy(EqMI, f), t_frac, has_snap) * s_m) / rf - uy_b
        dvz = (_mhd_val(u0_a, u1_a, i, j, k, iFluidMz(EqMI, f), t_frac, has_snap) * s_m) / rf - uz_b
        pi_tot += max(0.0, _mhd_val(u0_a, u1_a, i, j, k, iFluidP(EqMI, f), t_frac, has_snap) * s_P) +
            rf * (dvx * dvx + dvy * dvy + dvz * dvz) / 3.0
    end
    pe_val = use_pe(EqMI) ? max(0.0, _mhd_val(u0_a, u1_a, i, j, k, iPe(EqMI), t_frac, has_snap) * s_P) : 0.0

    b0s = has_b0(phys_mi) ? eval_b0(phys_mi, x, y, z) : (0.0, 0.0, 0.0)
    b0d = has_b0(phys_mhd) ? eval_b0(phys_mhd, x, y, z) : (0.0, 0.0, 0.0)
    @inbounds begin
        bx_t = (_mhd_val(u0_a, u1_a, i, j, k, iBx(EqMI), t_frac, has_snap) + b0s[1]) * s_B
        by_t = (_mhd_val(u0_a, u1_a, i, j, k, iBy(EqMI), t_frac, has_snap) + b0s[2]) * s_B
        bz_t = (_mhd_val(u0_a, u1_a, i, j, k, iBz(EqMI), t_frac, has_snap) + b0s[3]) * s_B
    end
    _ff_write_single_mhd_cell!(
        dst_a, i, j, k,
        rho_tot, mx_tot, my_tot, mz_tot,
        bx_t - b0d[1], by_t - b0d[2], bz_t - b0d[3],
        pi_tot, pi_tot, pe_val, 0.0,
        eff_alpha, EqMhd,
    )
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
        s2f = sim.adapter_state.species_to_fluid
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
                    elseif Eq1 <: AbstractSingleFluidMhd && Eq2 <: AbstractSingleFluidMhd
                        _ff_transfer_mhd_to_mhd!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, phys1, phys2, bridge, te_ti, 1.0, Eq1, Eq2,
                        )
                    elseif Eq1 <: _FluidMomentMaxwellEq && Eq2 <: _FluidMomentMaxwellEq
                        _ff_transfer_moment_to_moment!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, phys1, phys2, bridge, s2f, 1.0, Eq1, Eq2,
                        )
                    elseif Eq1 <: MultiIonEq && Eq2 <: MultiIonEq
                        _ff_transfer_multiion_to_multiion!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, phys1, phys2, bridge, te_ti, s2f, 1.0, Eq1, Eq2,
                        )
                    elseif Eq1 <: MultiIonEq && Eq2 <: _FluidMomentMaxwellEq
                        _ff_multiion_to_moment!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, phys1, phys2, bridge, te_ti, s2f, 1.0, Eq1, Eq2,
                        )
                    elseif Eq1 <: _FluidMomentMaxwellEq && Eq2 <: MultiIonEq
                        _ff_moment_to_multiion!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, phys1, phys2, bridge, s2f, 1.0, Eq1, Eq2,
                        )
                    elseif Eq1 <: AbstractSingleFluidMhd && Eq2 <: _FluidMomentMaxwellEq
                        _ff_mhd_to_moment!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, inv_2dx, phys1, phys2, bridge, te_ti, 1.0, Val(ND), Eq1, Eq2,
                        )
                    elseif Eq1 <: AbstractSingleFluidMhd && Eq2 <: MultiIonEq
                        _ff_mhd_to_multiion!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, phys1, phys2, bridge, te_ti, 1.0, Eq1, Eq2,
                        )
                    elseif Eq1 <: _FluidMomentMaxwellEq && Eq2 <: AbstractSingleFluidMhd
                        _ff_moment_to_mhd!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, phys1, phys2, bridge, 1.0, Eq1, Eq2,
                        )
                    else
                        _ff_multiion_to_mhd!(
                            dst_a, i, j, k, u0_a, u1_a, tf, has_snap,
                            xc, yc, zc, phys1, phys2, bridge, 1.0, Eq1, Eq2,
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
        inv_b = inv(bridge)
        te_ti = sim.config.Te_Ti_ratio
        s2f = sim.adapter_state.species_to_fluid
        ND = pgrid.ndim

        for lev in active_coupling_levels(pgrid, sim.config)
            L = lev + 1
            u_mf = primary.state_new[L]
            src_mf = secondary.state_new[L]
            cs_mf = cs_levels[L]
            has_blend = sim.region.blend_width > 0.0 && length(sim.sdf_weights) >= L
            sdf_mf = has_blend ? sim.sdf_weights[L] : u_mf
            plo = AMReX.prob_lo(pgrid, lev)
            dx = AMReX.cell_size(pgrid, lev)
            inv_2dx = (0.5 / dx[1], 0.5 / dx[2], 0.5 / dx[3])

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
                    elseif Eq1 <: AbstractSingleFluidMhd && Eq2 <: AbstractSingleFluidMhd
                        _ff_transfer_mhd_to_mhd!(
                            u_a, i, j, k, src_a, src_a, 1.0, false,
                            xc, yc, zc, phys2, phys1, inv_b, te_ti, eff_alpha, Eq2, Eq1,
                        )
                    elseif Eq1 <: _FluidMomentMaxwellEq && Eq2 <: _FluidMomentMaxwellEq
                        _ff_transfer_moment_to_moment!(
                            u_a, i, j, k, src_a, src_a, 1.0, false,
                            xc, yc, zc, phys2, phys1, inv_b, s2f, eff_alpha, Eq2, Eq1;
                            invert_s2f = true,
                        )
                    elseif Eq1 <: MultiIonEq && Eq2 <: MultiIonEq
                        _ff_transfer_multiion_to_multiion!(
                            u_a, i, j, k, src_a, src_a, 1.0, false,
                            xc, yc, zc, phys2, phys1, inv_b, te_ti, s2f, eff_alpha, Eq2, Eq1;
                            invert_s2f = true,
                        )
                    elseif Eq1 <: MultiIonEq && Eq2 <: _FluidMomentMaxwellEq
                        _ff_moment_to_multiion!(
                            u_a, i, j, k, src_a, src_a, 1.0, false,
                            xc, yc, zc, phys2, phys1, inv_b, s2f, eff_alpha, Eq2, Eq1;
                            s2f_is_mm_indexed = true,
                        )
                    elseif Eq1 <: _FluidMomentMaxwellEq && Eq2 <: MultiIonEq
                        _ff_multiion_to_moment!(
                            u_a, i, j, k, src_a, src_a, 1.0, false,
                            xc, yc, zc, phys2, phys1, inv_b, te_ti, s2f, eff_alpha, Eq2, Eq1;
                            s2f_is_mi_indexed = true,
                        )
                    elseif Eq1 <: AbstractSingleFluidMhd && Eq2 <: _FluidMomentMaxwellEq
                        _ff_moment_to_mhd!(
                            u_a, i, j, k, src_a, src_a, 1.0, false,
                            xc, yc, zc, phys2, phys1, inv_b, eff_alpha, Eq2, Eq1,
                        )
                    elseif Eq1 <: AbstractSingleFluidMhd && Eq2 <: MultiIonEq
                        _ff_multiion_to_mhd!(
                            u_a, i, j, k, src_a, src_a, 1.0, false,
                            xc, yc, zc, phys2, phys1, inv_b, eff_alpha, Eq2, Eq1,
                        )
                    elseif Eq1 <: _FluidMomentMaxwellEq && Eq2 <: AbstractSingleFluidMhd
                        _ff_mhd_to_moment!(
                            u_a, i, j, k, src_a, src_a, 1.0, false,
                            xc, yc, zc, inv_2dx, phys2, phys1, inv_b, te_ti, eff_alpha, Val(ND), Eq2, Eq1,
                        )
                    else
                        _ff_mhd_to_multiion!(
                            u_a, i, j, k, src_a, src_a, 1.0, false,
                            xc, yc, zc, phys2, phys1, inv_b, te_ti, eff_alpha, Eq2, Eq1,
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
