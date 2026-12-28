# GPU unit bridge, non-isbits B0 pre-tabulation, and batched cell indexing

const _FT = AMReX.AMREX_REAL_TYPE

struct _GpuBridge{FT <: AbstractFloat}
    s_t::FT
    s_rho::FT
    s_v::FT
    s_P::FT
    s_B::FT
    s_E::FT
    s_J::FT
    inv_t::FT
    inv_rho::FT
    inv_v::FT
    inv_P::FT
    inv_B::FT
    inv_E::FT
    inv_J::FT
end

@inline function _gpu_bridge(::Type{FT}, b::UnitBridge)::_GpuBridge{FT} where {FT <: AbstractFloat}
    return _GpuBridge{FT}(
        FT(b.s_t), FT(b.s_rho), FT(b.s_v), FT(b.s_P), FT(b.s_B), FT(b.s_E), FT(b.s_J),
        FT(b.inv_t), FT(b.inv_rho), FT(b.inv_v), FT(b.inv_P), FT(b.inv_B), FT(b.inv_E), FT(b.inv_J),
    )
end

const _B0_MF_CACHE = WeakKeyDict{Any, Any}()

@inline function _needs_tabulated_b0(phys)::Bool
    has_b0(phys) || return false
    !isbitstype(typeof(phys)) && return true
    if _FT !== Float64 && hasfield(typeof(phys), :b0_field) && getfield(phys, :b0_field) !== nothing
        return true
    end
    return false
end

function _get_fluid_tabulated_b0_mf(fluid::FluidSolver, lev::Int)
    lvl_vec = get!(_B0_MF_CACHE, fluid) do
        Dict{Int, AMReX.JlMultiFabAllocated}()
    end
    fgrid = fluid.grid
    cached = get(lvl_vec, lev, nothing)
    if cached !== nothing && LC._matches_grid_layout(cached, fgrid, lev)
        return cached
    end
    ba = AMReX.box_array(fgrid, lev)
    dm = AMReX.dist_map(fgrid, lev)
    ng = Int32(fgrid.config.n_ghost)
    dev_mf = AMReX.MultiFab(ba, dm, 3, ng)
    pinned = AMReX.pinned_multifab(dev_mf)
    plo = AMReX.prob_lo(fgrid, lev)
    dx = AMReX.cell_size(fgrid, lev)
    phys = fluid.phys
    AMReX.each_fab(pinned; tiling = false) do _, _, arr
        ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
        @inbounds for k in az, j in ay, i in ax
            xc, yc, zc = cell_center(plo, dx, i, j, k)
            b0 = eval_b0(phys, xc, yc, zc)
            arr[i, j, k, 1] = b0[1]
            arr[i, j, k, 2] = b0[2]
            arr[i, j, k, 3] = b0[3]
        end
    end
    AMReX.copy_mf_to_device!(dev_mf, pinned; nghost = ng, sync = true)
    lvl_vec[lev] = dev_mf
    return dev_mf
end

function _device_b0_args(fluid::FluidSolver, lev::Int, fallback_mf)
    phys = fluid.phys
    if !has_b0(phys)
        return (false, false, LF._to_precision(_FT, phys), amrex_mf_descriptor(fallback_mf))
    elseif _needs_tabulated_b0(phys)
        tab_mf = _get_fluid_tabulated_b0_mf(fluid, lev)
        return (true, true, nothing, amrex_mf_descriptor(tab_mf))
    end
    return (true, false, LF._to_precision(_FT, phys), amrex_mf_descriptor(fallback_mf))
end

@inline function _eval_fluid_b0_dev(
        has_fb0::Bool,
        use_tab_b0::Bool,
        phys_dev::P,
        b0_tab_arr,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        i::Int,
        j::Int,
        k::Int,
    )::NTuple{3, FT} where {P, FT <: AbstractFloat}
    if !has_fb0
        return (zero(FT), zero(FT), zero(FT))
    elseif use_tab_b0 || phys_dev === nothing
        @inbounds return (
            FT(b0_tab_arr[i, j, k, 1]),
            FT(b0_tab_arr[i, j, k, 2]),
            FT(b0_tab_arr[i, j, k, 3]),
        )
    end
    xc, yc, zc = cell_center(plo, dx, i, j, k)
    b = eval_b0(phys_dev, xc, yc, zc)
    return (FT(b[1]), FT(b[2]), FT(b[3]))
end

@inline function _batched_cell_coords(e, I::Int, J::Int, K_fab::Int, max_nz::Int)
    fab_idx = (K_fab - 1) ÷ max_nz + 1
    k0 = (K_fab - 1) % max_nz
    return (fab_idx, I, J, k0)
end
