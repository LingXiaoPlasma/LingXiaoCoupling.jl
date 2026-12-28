module LingXiaoCouplingAMReXExt

using AMReX: AMReX, cell_center, n_levels
using LingXiaoBase: AbstractAMReXGrid, AbstractRegionDetector, Bit, BoxShape,
    DynamicRegionShape, LingXiaoBase, amr_core, grid, mark_region_bits!, ndim_spatial,
    primary_solver, secondary_solver, set_boxes!, sync_region_bits!
using LingXiaoCoupling: AbstractSharedGridCoupling, CoupledMhdPicSimulation,
    CoupledSimulation, CouplingConfig, CouplingRegion, LoadBalanceWeights,
    MultiRegionCoupledSimulation, _COUPLING_AB_MASK, _DYN_NEW_CELL_BIT, _gpu_clear_new_cells_bit!,
    _gpu_compute_box_cell_costs!, _gpu_compute_sdf_weights!,
    _gpu_snapshot_kinetic_occupancy!, _gpu_tag_new_cells_bit!,
    _mark_pic_node_region!, _migrate_fluid_after_dmap!,
    _prepare_regrid_secondary_snapshot!, _snapshot_primary_for_dmap, _union_sdf,
    coupling_region, detect_kinetic_boxes, mark_pic_region!,
    regrid_secondary!, sync_fluid_to_kinetic_fields!
import LingXiaoCoupling: _allocate_owned_region_mask, _box_bounds, _clear_new_cells_bit!,
    _empty_region_mask, _empty_sdf_weights, _ensure_sdf_weights!, _fill_sdf_weights_fab!,
    _find_dynamic_shape, _is_gpu_grid, _is_gpu_mf, _make_box_shape, _matches_grid_layout,
    _parallel_barrier,
    _parallel_ioprocessor, _parallel_reduce_max_bool, _rebuild_multiregion_masks!,
    _snapshot_kinetic_occupancy, _tag_new_cells_bit!, _update_pic_dynamic_delta!,
    active_coupling_levels,
    compute_box_costs, compute_load_imbalance, compute_sdf_weights!, interp_state,
    invalidate_snapshot!, mark_coupling_region!, rebalance_coupled!, shared_amr,
    update_dynamic_region!, verify_shared_grid
using TimerOutputs: @timeit

# ------------------------------------------------------------------------------
# Grid-Backend Primitives for AbstractAMReXGrid
# ------------------------------------------------------------------------------

@inline _is_gpu_grid(g::AbstractAMReXGrid)::Bool =
    hasfield(typeof(g), :is_gpu) ? Bool(getfield(g, :is_gpu)) : AMReX.is_gpu_build()

@inline _is_gpu_mf(mf::Union{AMReX.JlMultiFab, AMReX.JliMultiFab})::Bool =
    AMReX.is_gpu_build() && !AMReX.is_host_accessible(mf)

@inline _empty_sdf_weights(::AbstractAMReXGrid) = AMReX.JlMultiFabAllocated[]
@inline _empty_region_mask(::AbstractAMReXGrid) = AMReX.JliMultiFabAllocated[]
@inline _parallel_ioprocessor(::AbstractAMReXGrid)::Bool = Bool(AMReX.parallel_ioprocessor())
@inline _parallel_barrier(::AbstractAMReXGrid) = AMReX.parallel_barrier()
@inline _parallel_reduce_max_bool(::AbstractAMReXGrid, val::Bool)::Bool =
    AMReX.parallel_reduce_max_real(val ? 1.0 : 0.0) > 0.5

function verify_shared_grid(g1::AbstractAMReXGrid, g2::AbstractAMReXGrid)::Bool
    amr_core(g1) === amr_core(g2) || throw(
        ArgumentError(
            "Shared-grid coupling requires identical AMReX.AmrCore hierarchies (got distinct AmrCore instances)."
        )
    )
    return true
end

@inline shared_amr(sim::AbstractSharedGridCoupling) = amr_core(grid(sim))

@inline function active_coupling_levels(g::AbstractAMReXGrid, cfg::CouplingConfig)::UnitRange{Int}
    nlev = n_levels(g)
    if cfg.coupling_levels === :finest
        flev = nlev - 1
        return flev:flev
    end
    lo = min(cfg.min_coupling_level, nlev - 1)
    return lo:(nlev - 1)
end

function mark_coupling_region!(
        cs::AbstractVector{<:AMReX.JliMultiFab},
        g::AbstractAMReXGrid,
        region::CouplingRegion;
        active_bit::Integer = Bit.iKineticActive_,
        buffer_bit::Integer = Bit.iKineticBuffer_,
        levels::AbstractVector{Int} = 0:(n_levels(g) - 1),
    )
    ndim = hasfield(typeof(g), :ndim) ? Int(getfield(g, :ndim)) : ndim_spatial(g)
    ab = Int32(active_bit)
    bb = Int32(buffer_bit)
    for lev in 0:(n_levels(g) - 1)
        shs = (lev in levels) ? region.shapes : ()
        mark_region_bits!(
            cs[lev + 1], AMReX.geometry(g, lev), shs;
            buffer_width = region.buffer_width,
            ndim = ndim,
            active_bit = ab,
            buffer_bit = bb,
        )
    end
    return cs
end

function mark_coupling_region!(
        primary_cs::AbstractVector{<:AMReX.JliMultiFab},
        secondary_cs::AbstractVector{<:AMReX.JliMultiFab},
        g::AbstractAMReXGrid,
        region::CouplingRegion;
        active_bit::Integer = Bit.iKineticActive_,
        buffer_bit::Integer = Bit.iKineticBuffer_,
        levels::AbstractVector{Int} = 0:(n_levels(g) - 1),
    )
    mark_coupling_region!(
        primary_cs, g, region;
        active_bit = active_bit, buffer_bit = buffer_bit, levels = levels,
    )
    mask = (Int32(1) << active_bit) | (Int32(1) << buffer_bit)
    sync_region_bits!(secondary_cs, primary_cs, g; mask = mask)
    return primary_cs
end

function _allocate_owned_region_mask(g::AbstractAMReXGrid)::Vector{AMReX.JliMultiFabAllocated}
    nlev = n_levels(g)
    amr = amr_core(g)
    mask = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    for lev in 0:(nlev - 1)
        # In LingXiaoBase.Bit, Int32(0) represents a valid leaf cell (is_true_leaf(0) == true).
        imf = AMReX.allocate_cell_imf(amr, lev, 1, 1; init_val = Int32(0))
        AMReX.fill_boundary!(imf, AMReX.geometry(g, lev))
        mask[lev + 1] = imf
    end
    if nlev > 1
        LingXiaoBase.mark_refined_cells!(mask, g; mark_neighbours = false)
    end
    return mask
end

# `==` on AMReX.jl's `JlBoxArray` / `JlDistributionMapping` is object identity, and every
# accessor call returns a fresh wrapper, so `box_array(a) == box_array(b)` is always false.
# Layouts must be compared by content.
function _same_boxes(a::AMReX.JlBoxArray, b::AMReX.JlBoxArray)::Bool
    n = Int(AMReX.size(a))
    n == Int(AMReX.size(b)) || return false
    for i in Int32(0):Int32(n - 1)
        AMReX.bounds(AMReX.get_box(a, i)) == AMReX.bounds(AMReX.get_box(b, i)) || return false
    end
    return true
end

function _same_ranks(a::AMReX.JlDistributionMapping, b::AMReX.JlDistributionMapping)::Bool
    n = Int(AMReX.size(a))
    n == Int(AMReX.size(b)) || return false
    for i in Int32(0):Int32(n - 1)
        AMReX.get_rank(a, i) == AMReX.get_rank(b, i) || return false
    end
    return true
end

function _matches_grid_layout(
        mf::AMReX.JlMultiFab, g::AbstractAMReXGrid, lev::Integer; nodal::Bool = false,
    )::Bool
    _same_ranks(AMReX.dmap(mf), AMReX.dist_map(g, lev)) || return false
    ba = nodal ? AMReX.node_box_array(g, lev) : AMReX.box_array(g, lev)
    return _same_boxes(AMReX.box_array(mf), ba)
end

function _matches_grid_layout(
        mfs::AbstractVector{<:AMReX.JlMultiFab}, g::AbstractAMReXGrid; nodal::Bool = false,
    )::Bool
    length(mfs) == n_levels(g) || return false
    return all(lev -> _matches_grid_layout(mfs[lev + 1], g, lev; nodal = nodal), 0:(length(mfs) - 1))
end

function _fill_sdf_weights_fab!(
        w_arr, rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        ndim::Int, shapes::Tuple, bw::Float64,
    )
    if isempty(shapes)
        @inbounds for k in rz, j in ry, i in rx
            w_arr[i, j, k, 1] = 0.0
        end
        return nothing
    end
    has_blend = bw > 0.0
    inv_bw = has_blend ? inv(bw) : 0.0
    @inbounds for k in rz, j in ry, i in rx
        xc, yc, zc = cell_center(plo, dx, i, j, k)
        d = _union_sdf(shapes, xc, yc, zc, ndim)
        if !has_blend
            w_arr[i, j, k, 1] = d <= 0.0 ? 1.0 : 0.0
        elseif d >= 0.0
            w_arr[i, j, k, 1] = 0.0
        elseif d <= -bw
            w_arr[i, j, k, 1] = 1.0
        else
            w_arr[i, j, k, 1] = 0.5 * (1.0 - cos(π * (-d * inv_bw)))
        end
    end
    return nothing
end

function compute_sdf_weights!(
        weights_mfs::AbstractVector{<:AMReX.JlMultiFab},
        g::AbstractAMReXGrid,
        region::CouplingRegion,
    )
    if _is_gpu_grid(g)
        _gpu_compute_sdf_weights!(weights_mfs, g, region)
        return weights_mfs
    end
    ndim = hasfield(typeof(g), :ndim) ? Int(getfield(g, :ndim)) : ndim_spatial(g)
    bw = region.blend_width
    shapes = region.shapes
    nlev = min(length(weights_mfs), n_levels(g))
    for lev in 0:(nlev - 1)
        plo = AMReX.prob_lo(g, lev)
        dx = AMReX.cell_size(g, lev)
        AMReX.each_fab(weights_mfs[lev + 1]) do _, vbx, w_arr
            rx, ry, rz = AMReX.bounds(vbx)
            _fill_sdf_weights_fab!(w_arr, rx, ry, rz, plo, dx, ndim, shapes, bw)
        end
    end
    return weights_mfs
end

function _ensure_sdf_weights!(
        sdf_weights::Vector{AMReX.JlMultiFabAllocated},
        g::AbstractAMReXGrid,
        region::CouplingRegion,
    )
    region.blend_width > 0.0 || return sdf_weights
    if !_matches_grid_layout(sdf_weights, g)
        nlev = n_levels(g)
        resize!(sdf_weights, nlev)
        for lev in 0:(nlev - 1)
            sdf_weights[lev + 1] = AMReX.allocate_cell_mf(g, lev, 1, 0)
        end
    end
    compute_sdf_weights!(sdf_weights, g, region)
    return sdf_weights
end

@inline function interp_state(
        u0::AMReX.Array4View,
        u1::AMReX.Array4View,
        i::Int, j::Int, k::Int, c::Int,
        theta::Float64,
    )::Float64
    @inbounds return (1.0 - theta) * u0[i, j, k, c] + theta * u1[i, j, k, c]
end

@inline function interp_state(
        u1::AMReX.Array4View,
        i::Int, j::Int, k::Int, c::Int,
    )::Float64
    @inbounds return u1[i, j, k, c]
end

# ------------------------------------------------------------------------------
# MultiRegionCoupledSimulation Mask & Owner Arbitration Helpers
# ------------------------------------------------------------------------------

function _clone_non_coupling_mask(g::AbstractAMReXGrid)::Vector{AMReX.JliMultiFabAllocated}
    if !hasfield(typeof(g), :cell_status) || isempty(getfield(g, :cell_status))
        return _allocate_owned_region_mask(g)
    end
    src = getfield(g, :cell_status)
    nlev = n_levels(g)
    amr = amr_core(g)
    keep = ~_COUPLING_AB_MASK
    out = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    for lev in 0:(nlev - 1)
        s_mf = src[lev + 1]
        ng = Int(AMReX.n_grow(s_mf))
        d_mf = AMReX.allocate_cell_imf(amr, lev, 1, ng; init_val = Int32(0))
        AMReX.each_fab(d_mf) do mfi, vbx, dst_a
            src_a = AMReX.iarray4(s_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                dst_a[i, j, k, 1] = src_a[i, j, k, 1] & keep
            end
        end
        AMReX.fill_boundary!(d_mf, AMReX.geometry(g, lev))
        out[lev + 1] = d_mf
    end
    return out
end

function _rebuild_multiregion_masks!(msim::MultiRegionCoupledSimulation)
    pg = grid(msim.primary)
    pg isa AbstractAMReXGrid || return msim
    nlev = n_levels(pg)
    amr = amr_core(pg)
    n_edges = length(msim.edges)

    # 1. Per-edge region masks + secondary status sync
    for edge in msim.edges
        edge.region_mask = _clone_non_coupling_mask(pg)
        levs = active_coupling_levels(pg, edge.sim.config)
        mark_coupling_region!(edge.region_mask, pg, edge.sim.region; levels = levs)
        edge.sim.region_mask = edge.region_mask
        sec_g = grid(secondary_solver(edge.sim))
        if hasfield(typeof(sec_g), :cell_status) && !isempty(getfield(sec_g, :cell_status))
            sync_region_bits!(getfield(sec_g, :cell_status), edge.region_mask, pg; mask = _COUPLING_AB_MASK)
        end
        if hasfield(typeof(sec_g), :node_status)
            _mark_pic_node_region!(sec_g, edge.sim.region; levels = levs)
        end
        empty!(edge.sim.sdf_weights)
        _ensure_sdf_weights!(edge.sim.sdf_weights, pg, edge.sim.region)
    end

    # 2. Priority-based owner_id + overlap detection
    owner = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    prio_arr = [e.priority for e in msim.edges]
    local_overlap = false
    for lev in 0:(nlev - 1)
        o_mf = AMReX.allocate_cell_imf(amr, lev, 1, 0; init_val = Int32(0))
        AMReX.each_fab(o_mf) do mfi, vbx, o_a
            rx, ry, rz = AMReX.bounds(vbx)
            edge_views = ntuple(e -> AMReX.iarray4(msim.edges[e].region_mask[lev + 1], mfi), n_edges)
            @inbounds for k in rz, j in ry, i in rx
                best_e = 0
                best_p = typemin(Int)
                cnt = 0
                for e in 1:n_edges
                    if Bit.is_kinetic_active(edge_views[e][i, j, k, 1])
                        cnt += 1
                        if prio_arr[e] >= best_p
                            best_p = prio_arr[e]
                            best_e = e
                        end
                    end
                end
                cnt >= 2 && (local_overlap = true)
                o_a[i, j, k, 1] = Int32(best_e)
            end
        end
        owner[lev + 1] = o_mf
    end
    msim.owner_id = owner
    msim.has_overlap = _parallel_reduce_max_bool(pg, local_overlap)

    # 3. Union of active/buffer bits onto primary.grid.cell_status (preserving all other bits!)
    if hasfield(typeof(pg), :cell_status) && !isempty(getfield(pg, :cell_status))
        pcs = getfield(pg, :cell_status)
        keep = ~_COUPLING_AB_MASK
        for lev in 0:(nlev - 1)
            AMReX.each_fab(pcs[lev + 1]) do mfi, vbx, p_a
                rx, ry, rz = AMReX.bounds(vbx)
                edge_views = ntuple(e -> AMReX.iarray4(msim.edges[e].region_mask[lev + 1], mfi), n_edges)
                @inbounds for k in rz, j in ry, i in rx
                    ub = Int32(0)
                    for e in 1:n_edges
                        ub |= edge_views[e][i, j, k, 1] & _COUPLING_AB_MASK
                    end
                    p_a[i, j, k, 1] = (p_a[i, j, k, 1] & keep) | ub
                end
            end
            AMReX.fill_boundary!(pcs[lev + 1], AMReX.geometry(pg, lev))
        end
    end
    return msim
end

# ------------------------------------------------------------------------------
# Dynamic Region Box Utilities, Occupancy Tracking & Load Balancing
# ------------------------------------------------------------------------------

@inline _box_bounds(b::BoxShape) =
    (getfield(b, :center) .- getfield(b, :half_extents), getfield(b, :center) .+ getfield(b, :half_extents))

function _make_box_shape(lo::NTuple{3, Float64}, hi::NTuple{3, Float64})::BoxShape{Float64}
    return BoxShape(lo, hi)
end

function _find_dynamic_shape(region::CouplingRegion)
    for sh in region.shapes
        sh isa DynamicRegionShape && return sh
    end
    throw(ArgumentError("CouplingRegion does not contain a DynamicRegionShape."))
end

function _snapshot_kinetic_occupancy(g::AbstractAMReXGrid)
    nlev = n_levels(g)
    old_mfs = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    is_gpu = _is_gpu_grid(g)
    for lev in 0:(nlev - 1)
        dst = AMReX.allocate_cell_imf(g, lev, 1, 0)
        src = g.cell_status[lev + 1]
        if is_gpu
            _gpu_snapshot_kinetic_occupancy!(dst, src)
        else
            AMReX.each_fab(dst) do mfi, vbx, d_arr
                s_arr = AMReX.iarray4(src, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = s_arr[i, j, k, 1]
                    d_arr[i, j, k, 1] = (Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st)) ? Int32(1) : Int32(0)
                end
            end
        end
        old_mfs[lev + 1] = dst
    end
    return old_mfs
end

function _tag_new_cells_bit!(
        target_cs::Vector{AMReX.JliMultiFabAllocated},
        old_occ::Vector{AMReX.JliMultiFabAllocated},
    )
    bit_mask = Int32(1) << _DYN_NEW_CELL_BIT
    if !isempty(target_cs) && _is_gpu_mf(target_cs[1])
        _gpu_tag_new_cells_bit!(target_cs, old_occ, bit_mask)
        return nothing
    end
    nlev = length(target_cs)
    for lev in 1:nlev
        AMReX.each_fab(target_cs[lev]) do mfi, vbx, st_arr
            o_arr = AMReX.iarray4(old_occ[lev], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st = st_arr[i, j, k, 1]
                new_in = Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st)
                if new_in && o_arr[i, j, k, 1] == Int32(0)
                    st_arr[i, j, k, 1] = st | bit_mask
                else
                    st_arr[i, j, k, 1] = st & (~bit_mask)
                end
            end
        end
    end
    return nothing
end

function _clear_new_cells_bit!(target_cs::Vector{AMReX.JliMultiFabAllocated})
    clear_mask = ~(Int32(1) << _DYN_NEW_CELL_BIT)
    if !isempty(target_cs) && _is_gpu_mf(target_cs[1])
        _gpu_clear_new_cells_bit!(target_cs, clear_mask)
        return nothing
    end
    for mf in target_cs
        AMReX.each_fab(mf) do _, vbx, st_arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st_arr[i, j, k, 1] = st_arr[i, j, k, 1] & clear_mask
            end
        end
    end
    return nothing
end

function _update_pic_dynamic_delta!(
        sim::CoupledSimulation,
        old_occ::Vector{AMReX.JliMultiFabAllocated};
        reseed_new_cells::Bool,
        prune_deactivated::Bool,
    )
    _ = old_occ, reseed_new_cells, prune_deactivated
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = false)
    sync_fluid_to_kinetic_state!(sim, 1.0; mode = :buffer)
    return nothing
end

function update_dynamic_region!(
        sim::AbstractSharedGridCoupling,
        source;
        pad_cells::Int = 1,
        merge_distance::Real = 0.0,
        max_boxes::Int = 32,
        reseed_new_cells::Bool = true,
        prune_deactivated::Bool = true,
    )::Vector{BoxShape{Float64}}
    reg = coupling_region(sim)
    dyn = _find_dynamic_shape(reg)
    primary = primary_solver(sim)
    pgrid = grid(primary)

    boxes = if source isa AbstractRegionDetector
        detect_kinetic_boxes(
            primary, source;
            pad_cells = pad_cells, merge_distance = merge_distance, max_boxes = max_boxes,
        )
    elseif source isa AbstractVector{<:BoxShape}
        BoxShape{Float64}[
            let (lo, hi) = _box_bounds(b)
                _make_box_shape(Float64.(Tuple(lo)), Float64.(Tuple(hi)))
            end
            for b in source
        ]
    else
        throw(ArgumentError("update_dynamic_region!: expected AbstractRegionDetector or Vector{<:BoxShape}, got $(typeof(source))"))
    end

    old_occ = _snapshot_kinetic_occupancy(pgrid)
    set_boxes!(dyn, boxes)

    if sim isa CoupledMhdPicSimulation
        mark_pic_region!(sim)
    else
        levs = active_coupling_levels(pgrid, sim.config)
        sec_grid = grid(secondary_solver(sim))
        if hasfield(typeof(sec_grid), :cell_status)
            mark_coupling_region!(pgrid.cell_status, sec_grid.cell_status, pgrid, reg; levels = levs)
        else
            mark_coupling_region!(pgrid.cell_status, pgrid, reg; levels = levs)
        end
        if hasfield(typeof(sec_grid), :node_status)
            _mark_pic_node_region!(sec_grid, reg; levels = levs)
        end
        _ensure_sdf_weights!(sim.sdf_weights, pgrid, reg)
    end

    _update_pic_dynamic_delta!(
        sim, old_occ;
        reseed_new_cells = reseed_new_cells,
        prune_deactivated = prune_deactivated,
    )
    return boxes
end

function compute_box_costs(
        sim::AbstractSharedGridCoupling,
        lev::Integer,
        weights::LoadBalanceWeights = LoadBalanceWeights(),
    )::Vector{Float64}
    primary = primary_solver(sim)
    sec = secondary_solver(sim)
    l = Int(lev)
    pgrid = grid(primary)
    ba = AMReX.box_array(pgrid, l)
    n_boxes = Int(AMReX.size(ba))
    costs = zeros(Float64, n_boxes)

    cs = pgrid.cell_status[l + 1]
    wf = weights.fluid_cell
    wa = weights.kinetic_active_cell
    wb = weights.kinetic_buffer_cell
    wp = weights.particle

    has_species = wp > 0.0 &&
        hasfield(typeof(sec), :species) &&
        !isempty(getfield(sec, :species)) &&
        hasfield(typeof(first(getfield(sec, :species))), :pc)
    if _is_gpu_grid(pgrid)
        _gpu_compute_box_cell_costs!(costs, cs, wf, wa, wb)
        if has_species
            AMReX.each_fab(cs) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                c_p = 0.0
                for sp in getfield(sec, :species)
                    c_p += wp * Float64(AMReX.tile_num_particles(sp.pc, Int32(l), Int32(gidx), Int32(tidx)))
                end
                costs[gidx + 1] += c_p
            end
        end
    else
        AMReX.each_fab(cs) do mfi, vbx, status_arr
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            rx, ry, rz = AMReX.bounds(vbx)
            c = 0.0
            @inbounds for k in rz, j in ry, i in rx
                st = status_arr[i, j, k, 1]
                c += wf
                if Bit.is_kinetic_active(st)
                    c += wa
                elseif Bit.is_kinetic_buffer(st)
                    c += wb
                end
            end
            if has_species
                for sp in getfield(sec, :species)
                    c += wp * Float64(AMReX.tile_num_particles(sp.pc, Int32(l), Int32(gidx), Int32(tidx)))
                end
            end
            costs[gidx + 1] += c
        end
    end

    if Int(AMReX.parallel_nprocs()) > 1 && n_boxes > 0
        AMReX.parallel_reduce_sum_real_vec!(costs)
    end
    for i in eachindex(costs)
        costs[i] = max(costs[i], 1.0)
    end
    return costs
end

function compute_load_imbalance(
        sim::AbstractSharedGridCoupling,
        weights::LoadBalanceWeights = LoadBalanceWeights(),
    )
    pgrid = grid(primary_solver(sim))
    nlev = n_levels(pgrid)
    rank = Int(AMReX.parallel_myproc())
    rank_load = 0.0
    for lev in 0:(nlev - 1)
        costs = compute_box_costs(sim, lev, weights)
        dm = AMReX.dist_map(pgrid, lev)
        for idx in eachindex(costs)
            if Int(AMReX.get_rank(dm, Int32(idx - 1))) == rank
                rank_load += costs[idx]
            end
        end
    end
    nprocs = max(1, Int(AMReX.parallel_nprocs()))
    if nprocs == 1
        return (imbalance = 1.0, min_load = rank_load, max_load = rank_load, mean_load = rank_load, rank_load = rank_load)
    end
    min_l = Float64(AMReX.parallel_reduce_min_real(rank_load))
    max_l = Float64(AMReX.parallel_reduce_max_real(rank_load))
    sum_l = Float64(AMReX.parallel_reduce_sum_real(rank_load))
    mean_l = sum_l / nprocs
    imb = mean_l > 0.0 ? (max_l / mean_l) : 1.0
    return (imbalance = imb, min_load = min_l, max_load = max_l, mean_load = mean_l, rank_load = rank_load)
end

function rebalance_coupled!(
        sim::AbstractSharedGridCoupling;
        weights::LoadBalanceWeights = LoadBalanceWeights(),
        method::Symbol = :knapsack,
        threshold::Real = 1.1,
    )::Bool
    method in (:knapsack, :sfc) ||
        throw(ArgumentError("rebalance_coupled!: method must be :knapsack or :sfc, got $(repr(method))"))
    Int(AMReX.parallel_nprocs()) <= 1 && return false

    stats = compute_load_imbalance(sim, weights)
    stats.imbalance < Float64(threshold) && return false

    @timeit sim.timer "rebalance_coupled!" begin
        primary = primary_solver(sim)
        pgrid = grid(primary)
        amr = amr_core(pgrid)
        nlev = n_levels(pgrid)

        _prepare_regrid_secondary_snapshot!(sim)
        prim_snap = _snapshot_primary_for_dmap(primary)

        for lev in 0:(nlev - 1)
            costs = compute_box_costs(sim, lev, weights)
            ba = AMReX.box_array(pgrid, lev)
            new_dm = method === :knapsack ?
                AMReX.make_knapsack_dmap(costs) :
                AMReX.make_sfc_dmap(costs, ba)
            AMReX.set_dmap!(amr, Int32(lev), new_dm)
        end

        _migrate_fluid_after_dmap!(primary, prim_snap)
        invalidate_snapshot!(sim.snapshot)
        regrid_secondary!(sim, sim.time)

        if !(sim isa CoupledMhdPicSimulation)
            empty!(sim.sdf_weights)
            _ensure_sdf_weights!(sim.sdf_weights, pgrid, sim.region)
        end
    end
    return true
end

end # module LingXiaoCouplingAMReXExt
