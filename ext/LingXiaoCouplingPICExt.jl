module LingXiaoCouplingPICExt

using AMReX: AMReX, n_levels
using LingXiaoBase: AbstractGeoShape, Bit, LingXiaoBase, reallocate_fields!, rebuild_status_masks!, signed_distance
using LingXiaoCoupling: CouplingConfig, CouplingRegion,
    FullPICFullPICAdapterState, FullPICTimeSnapshot, HybridFullPicAdapterState,
    HybridHybridAdapterState, HybridTimeSnapshot, UnitBridge,
    _ensure_sdf_weights!, _gpu_clear_node_region_bits!, _is_gpu_grid,
    _matches_grid_layout, _depwarn_kinetic_pair, _require_host_grid,
    active_coupling_levels, build_unit_bridge, coupling_region_mask,
    mark_coupling_region!, validate_coupling_config, verify_shared_grid
import LingXiaoCoupling: CoupledSimulation, _load_primary_checkpoint!, _load_secondary_checkpoint!,
    _mark_pic_node_region!, _new_primary_snapshot, _pic_cell_moments_single,
    _reset_adapter_buffers_after_load!, _save_primary_checkpoint!,
    _save_secondary_checkpoint!, advance_kinetic_substep!, advance_primary!,
    compute_kinetic_dt, post_advance_primary!, primary_regrid!, regrid_secondary!,
    set_snapshot_t1!, snapshot_primary_state!, sync_fluid_to_kinetic_fields!,
    sync_fluid_to_kinetic_state!, sync_kinetic_to_fluid!
using LingXiaoPIC: LingXiaoPIC, ExplicitPICSimulation, HybridSimulation,
    ImplicitPICSimulation, PICGrid, allocate_cell_mf, allocate_node_mf,
    apply_node_B_bc!, apply_node_E_bc!, apply_pe_zero_gradient_bc!,
    average_center_to_node!, calc_hybrid_dt_and_subcycle, calc_implicit_dt,
    explicit_cfl_dt, iMx_, iMy_, iMz_, iPxx_, iPxy_, iPxz_, iPyy_, iPyz_, iPzz_,
    iRho_, inv_cell_size, mark_node_region_bits!, populate_cells_from_arrays!,
    prob_lo, prune_and_refresh_buffer_particles!, step_explicit_pic!, step_hybrid!,
    step_implicit_pic!, sum_all_species_moments!, sum_explicit_species_moments!,
    sum_implicit_species_moments!
using TimerOutputs: TimerOutput, @timeit

const FullPICSimulation = Union{ImplicitPICSimulation, ExplicitPICSimulation}

# ------------------------------------------------------------------------------
# Shared PIC Node Region Marking & Cell-Moment Averaging
# ------------------------------------------------------------------------------

function _mark_pic_node_region!(
        pgrid::PICGrid, region::CouplingRegion;
        levels::AbstractVector{Int} = 0:(n_levels(pgrid) - 1),
    )
    shapes = region.shapes
    buf_w = region.buffer_width
    in_active = (x, y, z) -> begin
        isempty(shapes) && return false
        for s in shapes
            signed_distance(s, x, y, z) <= 0.0 && return true
        end
        return false
    end
    in_buffer = (x, y, z) -> begin
        (isempty(shapes) || buf_w <= 0.0) && return false
        for s in shapes
            d = signed_distance(s, x, y, z)
            if 0.0 < d <= buf_w
                return true
            end
        end
        return false
    end
    mark_node_region_bits!(pgrid, in_active, in_buffer)
    for lev in 0:(n_levels(pgrid) - 1)
        lev in levels && continue
        ns = pgrid.node_status[lev + 1]
        if _is_gpu_grid(pgrid)
            _gpu_clear_node_region_bits!(ns, pgrid, lev)
        else
            AMReX.each_fab(ns) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = arr[i, j, k, 1]
                    st = Bit.remove_kinetic_active(st)
                    st = Bit.remove_kinetic_buffer(st)
                    st = Bit.remove_pic_active(st)
                    st = Bit.remove_pic_buffer(st)
                    arr[i, j, k, 1] = st
                end
            end
            AMReX.fill_boundary!(ns, AMReX.geometry(pgrid, lev))
        end
    end
    return nothing
end

@inline function _pic_cell_moments_single(
        pic_m, i::Int, j::Int, k::Int, k_hi::Int, avg_w::T,
    ) where {T <: AbstractFloat}
    z0 = zero(T)
    rho = z0; mx = z0; my = z0; mz = z0
    pxx = z0; pyy = z0; pzz = z0
    pxy = z0; pxz = z0; pyz = z0
    @inbounds for dk in 0:k_hi, dj in 0:1, di in 0:1
        ii = i + di; jj = j + dj; kk = k + dk
        rho += T(pic_m[ii, jj, kk, iRho_])
        mx += T(pic_m[ii, jj, kk, iMx_])
        my += T(pic_m[ii, jj, kk, iMy_])
        mz += T(pic_m[ii, jj, kk, iMz_])
        pxx += T(pic_m[ii, jj, kk, iPxx_])
        pyy += T(pic_m[ii, jj, kk, iPyy_])
        pzz += T(pic_m[ii, jj, kk, iPzz_])
        pxy += T(pic_m[ii, jj, kk, iPxy_])
        pxz += T(pic_m[ii, jj, kk, iPxz_])
        pyz += T(pic_m[ii, jj, kk, iPyz_])
    end
    return (
        rho * avg_w, mx * avg_w, my * avg_w, mz * avg_w,
        pxx * avg_w, pyy * avg_w, pzz * avg_w,
        pxy * avg_w, pxz * avg_w, pyz * avg_w,
    )
end

# ------------------------------------------------------------------------------
# PIC Secondary & Primary Checkpoint Lifecycle Hooks
# ------------------------------------------------------------------------------

function _save_secondary_checkpoint!(
        secondary::Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation},
        dir::AbstractString,
    )
    return LingXiaoPIC.save_checkpoint!(secondary, dir)
end

function _load_secondary_checkpoint!(
        secondary::Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation},
        dir::AbstractString,
    )
    empty!(secondary.grid.geoms)
    append!(secondary.grid.geoms, AMReX.cache_level_geometries(secondary.grid.amr))
    LingXiaoPIC.rebuild_status_masks!(secondary.grid)
    return LingXiaoPIC.load_checkpoint!(secondary, dir; restore_hierarchy = false)
end

_new_primary_snapshot(::HybridSimulation) = HybridTimeSnapshot{AMReX.JlMultiFabAllocated}()

include("pic_pic.jl")
include("pic_pic_expanded.jl")

end # module LingXiaoCouplingPICExt
