module LingXiaoCouplingFluidExt

using AMReX: AMReX, cell_center, n_levels
using LingXiaoBase: AbstractGeoShape, AbstractRegionDetector, Bit, BoxShape, LingXiaoBase,
    rebuild_status_masks!
using LingXiaoCoupling: CompositeDetector, CouplingConfig,
    CouplingRegion, CurrentDensityDetector, FluidFluidAdapterState, FunctionDetector,
    MagneticShearDetector, MhdTimeSnapshot, PressureGradientDetector, UnitBridge,
    _box_bounds, _ensure_sdf_weights!, _gpu_detect_kinetic_boxes_local!, _is_gpu_grid,
    _make_box_shape,
    active_coupling_levels, build_unit_bridge, coupling_region_mask,
    mark_coupling_region!, validate_coupling_config, verify_shared_grid
import LingXiaoCoupling: CoupledFluidSimulation, CoupledSimulation, _detect_cell, _ensure_snapshot_mfs!,
    _fluid_cell_pressure, _fluid_eq_type, _load_primary_checkpoint!,
    _load_secondary_checkpoint!, _mhd_bulk_state, _mhd_pe_value, _mhd_pi_value, _mhd_val,
    _migrate_fluid_after_dmap!, _mr_restore_non_owned_cells!, _mr_snapshot_overlap_cells,
    _multifluid_EM_cell, _multifluid_nf, _multifluid_species_prim, _new_primary_snapshot,
    _prepare_regrid_secondary_snapshot!, _reset_adapter_buffers_after_load!, _save_primary_checkpoint!,
    _save_secondary_checkpoint!, _snapshot_primary_for_dmap, _write_fluid_feedback_cell!,
    _write_multifluid_species!, advance_kinetic_substep!, advance_primary!,
    compute_kinetic_dt, detect_kinetic_boxes, is_moment_maxwell_physics,
    post_advance_primary!, primary_regrid!, regrid_secondary!, set_snapshot_t1!,
    snapshot_fluid_state!, snapshot_primary_state!, sync_fluid_to_kinetic_fields!,
    sync_fluid_to_kinetic_state!, sync_kinetic_to_fluid!
using LingXiaoFluid: LingXiaoFluid, AbstractSingleFluidMhd,
    FiveMomentEq, FiveMomentPhysics, FluidSolver, MhdMultiSpeciesEq, MultiIonEq, SixMomentEq,
    SixMomentPhysics, TenMomentEq, TenMomentPhysics, advance!, average_down!, eval_b0,
    fill_ghost_cells!, has_b0, iBx, iBy, iBz, iEx, iEy, iEz, iFluidMx, iFluidMy,
    iFluidMz, iFluidP, iFluidPpar, iFluidPxx, iFluidPxy, iFluidPxz, iFluidPyy, iFluidPyz,
    iFluidPzz, iFluidRho, iHyp, iHypB, iHypE, iP, iPe, iPpar, iRho, iRhoUx, iRhoUy, iRhoUz, iSp0,
    nfluid, nspecies, regrid!, use_aniso, use_b, use_hyp, use_pe
using TimerOutputs: TimerOutput, @timeit

const _FluidMomentMaxwellEq = Union{FiveMomentEq, SixMomentEq, TenMomentEq}
const _FluidHeteroTargetEq = Union{_FluidMomentMaxwellEq, MultiIonEq}
const _FluidMagnetizedEq = Union{AbstractSingleFluidMhd, MultiIonEq, _FluidMomentMaxwellEq}

@inline _fluid_eq_type(::FluidSolver{Eq}) where {Eq} = Eq
@inline is_moment_maxwell_physics(::Union{FiveMomentPhysics, SixMomentPhysics, TenMomentPhysics})::Bool = true
@inline _new_primary_snapshot(::FluidSolver) = MhdTimeSnapshot{AMReX.JlMultiFabAllocated}()

@inline _multifluid_nf(::Type{FiveMomentEq{NF}}) where {NF} = NF
@inline _multifluid_nf(::Type{SixMomentEq{NF}}) where {NF} = NF
@inline _multifluid_nf(::Type{TenMomentEq{NF}}) where {NF} = NF

# ------------------------------------------------------------------------------
# FluidSolver Primary / Secondary Lifecycle Hooks & Snapshot
# ------------------------------------------------------------------------------

function _ensure_snapshot_mfs!(snap::MhdTimeSnapshot, fluid::FluidSolver)
    fgrid = fluid.grid
    nlev = n_levels(fgrid)
    nv = Int(AMReX.n_comp(fluid.state_new[1]))
    ng = Int(AMReX.n_grow(fluid.state_new[1]))
    if length(snap.state_t0) != nlev
        snap.state_t0 = [AMReX.allocate_cell_mf(fgrid, lev, nv, ng) for lev in 0:(nlev - 1)]
    else
        for lev in 0:(nlev - 1)
            src = fluid.state_new[lev + 1]
            dst = snap.state_t0[lev + 1]
            if Int(AMReX.n_comp(dst)) != nv || Int(AMReX.n_grow(dst)) != ng ||
                    AMReX.box_array(dst) != AMReX.box_array(src)
                snap.state_t0 = [AMReX.allocate_cell_mf(fgrid, l, nv, ng) for l in 0:(nlev - 1)]
                break
            end
        end
    end
    return snap
end

function snapshot_fluid_state!(snap::MhdTimeSnapshot, fluid::FluidSolver)
    fill_ghost_cells!(fluid, fluid.time)
    _ensure_snapshot_mfs!(snap, fluid)
    nlev = n_levels(fluid.grid)
    nv = Int(AMReX.n_comp(fluid.state_new[1]))
    ng = Int(AMReX.n_grow(fluid.state_new[1]))
    for lev in 0:(nlev - 1)
        AMReX.copy_from!(snap.state_t0[lev + 1], fluid.state_new[lev + 1], 0, 0, nv, ng)
    end
    snap.t0 = fluid.time
    snap.t1 = fluid.time
    snap.valid = true
    return snap
end

advance_primary!(primary::FluidSolver, dt::Float64) = advance!(primary, dt)
post_advance_primary!(primary::FluidSolver, time::Float64) = fill_ghost_cells!(primary, time)
snapshot_primary_state!(snap::MhdTimeSnapshot, primary::FluidSolver) = snapshot_fluid_state!(snap, primary)
set_snapshot_t1!(snap::MhdTimeSnapshot, t1::Float64) = (snap.t1 = t1; snap)
primary_regrid!(primary::FluidSolver, time::Float64) = regrid!(primary, time)

_save_primary_checkpoint!(primary::FluidSolver, dir::AbstractString) =
    LingXiaoFluid.save_checkpoint!(primary, dir)
_load_primary_checkpoint!(primary::FluidSolver, dir::AbstractString) =
    LingXiaoFluid.load_checkpoint!(primary, dir)

_snapshot_primary_for_dmap(fluid::FluidSolver) = LingXiaoFluid.snapshot_for_regrid(fluid)
function _migrate_fluid_after_dmap!(fluid::FluidSolver, snap)
    LingXiaoFluid.reallocate_and_restore_after_regrid!(fluid, snap, fluid.time; migrate_only = true)
    return fluid
end

# ------------------------------------------------------------------------------
# MultiRegion Overlap Arbitration Snapshot / Restore for FluidSolver
# ------------------------------------------------------------------------------

function _mr_snapshot_overlap_cells(primary::FluidSolver, levs::AbstractVector{Int})
    Eq = _fluid_eq_type(primary)
    nv = LingXiaoFluid.nvar(Eq)
    pg = primary.grid
    saved = Dict{Int, AMReX.JlMultiFabAllocated}()
    for lev in levs
        L = lev + 1
        src = primary.state_new[L]
        bak = AMReX.allocate_cell_mf(pg.amr, lev, nv, 0; init_val = 0.0)
        AMReX.copy_from!(bak, src, 0, 0, nv, 0)
        saved[L] = bak
    end
    return saved
end

function _mr_restore_non_owned_cells!(
        primary::FluidSolver,
        saved::Dict{Int, AMReX.JlMultiFabAllocated},
        owner_id::AbstractVector{<:AMReX.JliMultiFab},
        edge_mask::AbstractVector{<:AMReX.JliMultiFab},
        edge_idx::Int,
        levs::AbstractVector{Int},
    )
    Eq = _fluid_eq_type(primary)
    nv = LingXiaoFluid.nvar(Eq)
    e_idx32 = Int32(edge_idx)
    for lev in levs
        L = lev + 1
        dst = primary.state_new[L]
        bak = saved[L]
        o_mf = owner_id[L]
        e_mf = edge_mask[L]
        AMReX.each_fab(dst) do mfi, vbx, d_a
            b_a = AMReX.array4(bak, mfi)
            o_a = AMReX.iarray4(o_mf, mfi)
            e_a = AMReX.iarray4(e_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if Bit.is_kinetic_active(e_a[i, j, k, 1]) && o_a[i, j, k, 1] != e_idx32
                    for c in 1:nv
                        d_a[i, j, k, c] = b_a[i, j, k, c]
                    end
                end
            end
        end
    end
    average_down!(primary)
    fill_ghost_cells!(primary, primary.time)
    return nothing
end

# ------------------------------------------------------------------------------
# Shared Fluid Cell-Translation Helpers (used by Fluid, FluidPIC, BoltzX, Hermite, KA)
# ------------------------------------------------------------------------------

@inline function _mhd_val(u0, u1, i::Int, j::Int, k::Int, c::Int, t_frac::T, has_snap::Bool)::T where {T <: AbstractFloat}
    @inbounds return has_snap ? ((one(T) - t_frac) * T(u0[i, j, k, c]) + t_frac * T(u1[i, j, k, c])) : T(u1[i, j, k, c])
end

@inline function _mhd_bulk_state(
        u0, u1, i::Int, j::Int, k::Int, t_frac::T, has_snap::Bool, ::Type{Eq},
    ) where {T <: AbstractFloat, Eq <: AbstractSingleFluidMhd}
    rho = max(T(1.0e-30), _mhd_val(u0, u1, i, j, k, iRho(Eq), t_frac, has_snap))
    inv_rho = one(T) / rho
    ux = _mhd_val(u0, u1, i, j, k, iRhoUx(Eq), t_frac, has_snap) * inv_rho
    uy = _mhd_val(u0, u1, i, j, k, iRhoUy(Eq), t_frac, has_snap) * inv_rho
    uz = _mhd_val(u0, u1, i, j, k, iRhoUz(Eq), t_frac, has_snap) * inv_rho
    bx = _mhd_val(u0, u1, i, j, k, iBx(Eq), t_frac, has_snap)
    by = _mhd_val(u0, u1, i, j, k, iBy(Eq), t_frac, has_snap)
    bz = _mhd_val(u0, u1, i, j, k, iBz(Eq), t_frac, has_snap)
    p = _mhd_val(u0, u1, i, j, k, iP(Eq), t_frac, has_snap)
    pe = use_pe(Eq) ? _mhd_val(u0, u1, i, j, k, iPe(Eq), t_frac, has_snap) : zero(T)
    return (rho, ux, uy, uz, bx, by, bz, p, pe)
end

@inline function _mhd_bulk_state(
        u0, u1, i::Int, j::Int, k::Int, t_frac::T, has_snap::Bool, ::Type{MultiIonEq{NF, UsePe}},
    ) where {T <: AbstractFloat, NF, UsePe}
    Eq = MultiIonEq{NF, UsePe}
    z0 = zero(T)
    rho = z0
    mx = z0
    my = z0
    mz = z0
    p_tot = z0
    for f in 1:NF
        rf = max(z0, _mhd_val(u0, u1, i, j, k, iFluidRho(Eq, f), t_frac, has_snap))
        rho += rf
        mx += _mhd_val(u0, u1, i, j, k, iFluidMx(Eq, f), t_frac, has_snap)
        my += _mhd_val(u0, u1, i, j, k, iFluidMy(Eq, f), t_frac, has_snap)
        mz += _mhd_val(u0, u1, i, j, k, iFluidMz(Eq, f), t_frac, has_snap)
        p_tot += _mhd_val(u0, u1, i, j, k, iFluidP(Eq, f), t_frac, has_snap)
    end
    rho = max(T(1.0e-30), rho)
    inv_rho = one(T) / rho
    bx = _mhd_val(u0, u1, i, j, k, iBx(Eq), t_frac, has_snap)
    by = _mhd_val(u0, u1, i, j, k, iBy(Eq), t_frac, has_snap)
    bz = _mhd_val(u0, u1, i, j, k, iBz(Eq), t_frac, has_snap)
    pe = UsePe ? _mhd_val(u0, u1, i, j, k, iPe(Eq), t_frac, has_snap) : z0
    return (rho, mx * inv_rho, my * inv_rho, mz * inv_rho, bx, by, bz, p_tot, pe)
end

@inline function _mhd_pe_value(
        p_ion::T, pe_mhd::T, ::Type{Eq}, te_ti::T,
    )::T where {T <: AbstractFloat, Eq}
    if use_pe(Eq)
        return max(zero(T), pe_mhd)
    end
    return max(zero(T), p_ion * (te_ti / (one(T) + te_ti)))
end

@inline function _mhd_pi_value(
        p_ion::T, ::Type{Eq}, te_ti::T,
    )::T where {T <: AbstractFloat, Eq}
    if use_pe(Eq)
        return max(zero(T), p_ion)
    end
    return max(zero(T), p_ion * (one(T) / (one(T) + te_ti)))
end

@inline function _multifluid_EM_cell(
        u0, u1, i::Int, j::Int, k::Int, t_frac::T, has_snap::Bool, ::Type{Eq},
    ) where {T <: AbstractFloat, Eq <: _FluidMomentMaxwellEq}
    return (
        _mhd_val(u0, u1, i, j, k, iBx(Eq), t_frac, has_snap),
        _mhd_val(u0, u1, i, j, k, iBy(Eq), t_frac, has_snap),
        _mhd_val(u0, u1, i, j, k, iBz(Eq), t_frac, has_snap),
        _mhd_val(u0, u1, i, j, k, iEx(Eq), t_frac, has_snap),
        _mhd_val(u0, u1, i, j, k, iEy(Eq), t_frac, has_snap),
        _mhd_val(u0, u1, i, j, k, iEz(Eq), t_frac, has_snap),
    )
end

@inline function _multifluid_species_prim(
        u0, u1, i::Int, j::Int, k::Int, f::Int, t_frac::T, has_snap::Bool,
        ::Type{FiveMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = FiveMomentEq{NF}
    rho = max(T(1.0e-30), _mhd_val(u0, u1, i, j, k, iFluidRho(Eq, f), t_frac, has_snap))
    inv_r = inv(rho)
    ux = _mhd_val(u0, u1, i, j, k, iFluidMx(Eq, f), t_frac, has_snap) * inv_r
    uy = _mhd_val(u0, u1, i, j, k, iFluidMy(Eq, f), t_frac, has_snap) * inv_r
    uz = _mhd_val(u0, u1, i, j, k, iFluidMz(Eq, f), t_frac, has_snap) * inv_r
    p = max(zero(T), _mhd_val(u0, u1, i, j, k, iFluidP(Eq, f), t_frac, has_snap))
    return (rho, ux, uy, uz, p, p, p)
end

@inline function _multifluid_species_prim(
        u0, u1, i::Int, j::Int, k::Int, f::Int, t_frac::T, has_snap::Bool,
        ::Type{SixMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = SixMomentEq{NF}
    rho = max(T(1.0e-30), _mhd_val(u0, u1, i, j, k, iFluidRho(Eq, f), t_frac, has_snap))
    inv_r = inv(rho)
    ux = _mhd_val(u0, u1, i, j, k, iFluidMx(Eq, f), t_frac, has_snap) * inv_r
    uy = _mhd_val(u0, u1, i, j, k, iFluidMy(Eq, f), t_frac, has_snap) * inv_r
    uz = _mhd_val(u0, u1, i, j, k, iFluidMz(Eq, f), t_frac, has_snap) * inv_r
    p = max(zero(T), _mhd_val(u0, u1, i, j, k, iFluidP(Eq, f), t_frac, has_snap))
    return (rho, ux, uy, uz, p, p, p)
end

@inline function _multifluid_species_prim(
        u0, u1, i::Int, j::Int, k::Int, f::Int, t_frac::T, has_snap::Bool,
        ::Type{TenMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = TenMomentEq{NF}
    rho = max(T(1.0e-30), _mhd_val(u0, u1, i, j, k, iFluidRho(Eq, f), t_frac, has_snap))
    inv_r = inv(rho)
    ux = _mhd_val(u0, u1, i, j, k, iFluidMx(Eq, f), t_frac, has_snap) * inv_r
    uy = _mhd_val(u0, u1, i, j, k, iFluidMy(Eq, f), t_frac, has_snap) * inv_r
    uz = _mhd_val(u0, u1, i, j, k, iFluidMz(Eq, f), t_frac, has_snap) * inv_r
    pxx = max(zero(T), _mhd_val(u0, u1, i, j, k, iFluidPxx(Eq, f), t_frac, has_snap))
    pyy = max(zero(T), _mhd_val(u0, u1, i, j, k, iFluidPyy(Eq, f), t_frac, has_snap))
    pzz = max(zero(T), _mhd_val(u0, u1, i, j, k, iFluidPzz(Eq, f), t_frac, has_snap))
    return (rho, ux, uy, uz, pxx, pyy, pzz)
end

@inline function _write_fluid_feedback_cell!(
        u_arr, i::Int, j::Int, k::Int,
        rho::T, mx::T, my::T, mz::T,
        bx1::T, by1::T, bz1::T,
        p_ion::T, p_par::T, pe::T,
        eff_alpha::T, ::Type{Eq},
    ) where {T <: AbstractFloat, Eq <: AbstractSingleFluidMhd}
    om = one(T) - eff_alpha
    pmin = T(1.0e-12)
    @inbounds begin
        rho_old = T(u_arr[i, j, k, iRho(Eq)])
        rho_new = om * rho_old + eff_alpha * rho
        u_arr[i, j, k, iRho(Eq)] = rho_new
        if Eq <: MhdMultiSpeciesEq
            ns = nspecies(Eq)
            sp0 = iSp0(Eq)
            rmin = T(1.0e-30)
            if rho_old > rmin
                fac = rho_new / rho_old
                for s in 0:(ns - 1)
                    u_arr[i, j, k, sp0 + s] = max(zero(T), T(u_arr[i, j, k, sp0 + s]) * fac)
                end
            else
                share = max(zero(T), rho_new) * inv(T(ns))
                for s in 0:(ns - 1)
                    u_arr[i, j, k, sp0 + s] = share
                end
            end
        end
        u_arr[i, j, k, iRhoUx(Eq)] = om * T(u_arr[i, j, k, iRhoUx(Eq)]) + eff_alpha * mx
        u_arr[i, j, k, iRhoUy(Eq)] = om * T(u_arr[i, j, k, iRhoUy(Eq)]) + eff_alpha * my
        u_arr[i, j, k, iRhoUz(Eq)] = om * T(u_arr[i, j, k, iRhoUz(Eq)]) + eff_alpha * mz
        u_arr[i, j, k, iBx(Eq)] = om * T(u_arr[i, j, k, iBx(Eq)]) + eff_alpha * bx1
        u_arr[i, j, k, iBy(Eq)] = om * T(u_arr[i, j, k, iBy(Eq)]) + eff_alpha * by1
        u_arr[i, j, k, iBz(Eq)] = om * T(u_arr[i, j, k, iBz(Eq)]) + eff_alpha * bz1
        if use_pe(Eq)
            u_arr[i, j, k, iPe(Eq)] = om * T(u_arr[i, j, k, iPe(Eq)]) + eff_alpha * max(pmin, pe)
            u_arr[i, j, k, iP(Eq)] = om * T(u_arr[i, j, k, iP(Eq)]) + eff_alpha * max(pmin, p_ion)
        else
            u_arr[i, j, k, iP(Eq)] = om * T(u_arr[i, j, k, iP(Eq)]) + eff_alpha * max(pmin, p_ion + pe)
        end
        if use_aniso(Eq)
            u_arr[i, j, k, iPpar(Eq)] = om * T(u_arr[i, j, k, iPpar(Eq)]) + eff_alpha * max(pmin, p_par)
        end
    end
    return nothing
end

@inline function _write_fluid_feedback_cell!(
        u_arr, i::Int, j::Int, k::Int,
        rho::T, mx::T, my::T, mz::T,
        bx1::T, by1::T, bz1::T,
        p_ion::T, p_par::T, pe::T,
        eff_alpha::T, ::Type{MultiIonEq{NF, UsePe}},
    ) where {T <: AbstractFloat, NF, UsePe}
    Eq = MultiIonEq{NF, UsePe}
    om = one(T) - eff_alpha
    z0 = zero(T)
    pmin = T(1.0e-12)
    rmin = T(1.0e-30)
    inv_nf = inv(T(NF))
    @inbounds begin
        rho_old = z0
        for f in 1:NF
            rho_old += max(z0, T(u_arr[i, j, k, iFluidRho(Eq, f)]))
        end
        inv_old = rho_old > rmin ? inv(rho_old) : inv_nf
        for f in 1:NF
            rf = T(u_arr[i, j, k, iFluidRho(Eq, f)])
            w_f = rho_old > rmin ? max(z0, rf) * inv_old : inv_nf
            u_arr[i, j, k, iFluidRho(Eq, f)] = om * rf + eff_alpha * (w_f * rho)
            u_arr[i, j, k, iFluidMx(Eq, f)] = om * T(u_arr[i, j, k, iFluidMx(Eq, f)]) + eff_alpha * (w_f * mx)
            u_arr[i, j, k, iFluidMy(Eq, f)] = om * T(u_arr[i, j, k, iFluidMy(Eq, f)]) + eff_alpha * (w_f * my)
            u_arr[i, j, k, iFluidMz(Eq, f)] = om * T(u_arr[i, j, k, iFluidMz(Eq, f)]) + eff_alpha * (w_f * mz)
            u_arr[i, j, k, iFluidP(Eq, f)] = om * T(u_arr[i, j, k, iFluidP(Eq, f)]) + eff_alpha * max(pmin, w_f * p_ion)
        end
        u_arr[i, j, k, iBx(Eq)] = om * T(u_arr[i, j, k, iBx(Eq)]) + eff_alpha * bx1
        u_arr[i, j, k, iBy(Eq)] = om * T(u_arr[i, j, k, iBy(Eq)]) + eff_alpha * by1
        u_arr[i, j, k, iBz(Eq)] = om * T(u_arr[i, j, k, iBz(Eq)]) + eff_alpha * bz1
        if UsePe
            u_arr[i, j, k, iPe(Eq)] = om * T(u_arr[i, j, k, iPe(Eq)]) + eff_alpha * max(pmin, pe)
        end
    end
    return nothing
end

@inline function _write_multifluid_species!(
        u_arr, i::Int, j::Int, k::Int, f::Int,
        rho::T, mx::T, my::T, mz::T,
        pxx::T, pyy::T, pzz::T,
        pxy::T, pxz::T, pyz::T,
        p_par::T, eff_alpha::T, ::Type{FiveMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = FiveMomentEq{NF}
    _ = pxy, pxz, pyz, p_par
    om = one(T) - eff_alpha
    pmin = T(1.0e-12)
    p_iso = max(pmin, (pxx + pyy + pzz) / T(3))
    @inbounds begin
        u_arr[i, j, k, iFluidRho(Eq, f)] = om * T(u_arr[i, j, k, iFluidRho(Eq, f)]) + eff_alpha * rho
        u_arr[i, j, k, iFluidMx(Eq, f)] = om * T(u_arr[i, j, k, iFluidMx(Eq, f)]) + eff_alpha * mx
        u_arr[i, j, k, iFluidMy(Eq, f)] = om * T(u_arr[i, j, k, iFluidMy(Eq, f)]) + eff_alpha * my
        u_arr[i, j, k, iFluidMz(Eq, f)] = om * T(u_arr[i, j, k, iFluidMz(Eq, f)]) + eff_alpha * mz
        u_arr[i, j, k, iFluidP(Eq, f)] = om * T(u_arr[i, j, k, iFluidP(Eq, f)]) + eff_alpha * p_iso
    end
    return nothing
end

@inline function _write_multifluid_species!(
        u_arr, i::Int, j::Int, k::Int, f::Int,
        rho::T, mx::T, my::T, mz::T,
        pxx::T, pyy::T, pzz::T,
        pxy::T, pxz::T, pyz::T,
        p_par::T, eff_alpha::T, ::Type{SixMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = SixMomentEq{NF}
    _ = pxy, pxz, pyz
    om = one(T) - eff_alpha
    pmin = T(1.0e-12)
    p_iso = max(pmin, (pxx + pyy + pzz) / T(3))
    @inbounds begin
        u_arr[i, j, k, iFluidRho(Eq, f)] = om * T(u_arr[i, j, k, iFluidRho(Eq, f)]) + eff_alpha * rho
        u_arr[i, j, k, iFluidMx(Eq, f)] = om * T(u_arr[i, j, k, iFluidMx(Eq, f)]) + eff_alpha * mx
        u_arr[i, j, k, iFluidMy(Eq, f)] = om * T(u_arr[i, j, k, iFluidMy(Eq, f)]) + eff_alpha * my
        u_arr[i, j, k, iFluidMz(Eq, f)] = om * T(u_arr[i, j, k, iFluidMz(Eq, f)]) + eff_alpha * mz
        u_arr[i, j, k, iFluidP(Eq, f)] = om * T(u_arr[i, j, k, iFluidP(Eq, f)]) + eff_alpha * p_iso
        u_arr[i, j, k, iFluidPpar(Eq, f)] = om * T(u_arr[i, j, k, iFluidPpar(Eq, f)]) + eff_alpha * max(pmin, p_par)
    end
    return nothing
end

@inline function _write_multifluid_species!(
        u_arr, i::Int, j::Int, k::Int, f::Int,
        rho::T, mx::T, my::T, mz::T,
        pxx::T, pyy::T, pzz::T,
        pxy::T, pxz::T, pyz::T,
        p_par::T, eff_alpha::T, ::Type{TenMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = TenMomentEq{NF}
    _ = p_par
    om = one(T) - eff_alpha
    pmin = T(1.0e-12)
    @inbounds begin
        u_arr[i, j, k, iFluidRho(Eq, f)] = om * T(u_arr[i, j, k, iFluidRho(Eq, f)]) + eff_alpha * rho
        u_arr[i, j, k, iFluidMx(Eq, f)] = om * T(u_arr[i, j, k, iFluidMx(Eq, f)]) + eff_alpha * mx
        u_arr[i, j, k, iFluidMy(Eq, f)] = om * T(u_arr[i, j, k, iFluidMy(Eq, f)]) + eff_alpha * my
        u_arr[i, j, k, iFluidMz(Eq, f)] = om * T(u_arr[i, j, k, iFluidMz(Eq, f)]) + eff_alpha * mz
        u_arr[i, j, k, iFluidPxx(Eq, f)] = om * T(u_arr[i, j, k, iFluidPxx(Eq, f)]) + eff_alpha * max(pmin, pxx)
        u_arr[i, j, k, iFluidPxy(Eq, f)] = om * T(u_arr[i, j, k, iFluidPxy(Eq, f)]) + eff_alpha * pxy
        u_arr[i, j, k, iFluidPxz(Eq, f)] = om * T(u_arr[i, j, k, iFluidPxz(Eq, f)]) + eff_alpha * pxz
        u_arr[i, j, k, iFluidPyy(Eq, f)] = om * T(u_arr[i, j, k, iFluidPyy(Eq, f)]) + eff_alpha * max(pmin, pyy)
        u_arr[i, j, k, iFluidPyz(Eq, f)] = om * T(u_arr[i, j, k, iFluidPyz(Eq, f)]) + eff_alpha * pyz
        u_arr[i, j, k, iFluidPzz(Eq, f)] = om * T(u_arr[i, j, k, iFluidPzz(Eq, f)]) + eff_alpha * max(pmin, pzz)
    end
    return nothing
end

include("fluid_detectors.jl")
include("fluid_fluid.jl")

end # module LingXiaoCouplingFluidExt
