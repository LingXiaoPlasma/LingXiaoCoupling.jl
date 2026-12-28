# ==============================================================================
# Shared AMReX Grid Backend: Region Masks, SDF Weights, Dynamic Regions, Load Balancing
# ==============================================================================

const _DYN_NEW_CELL_MASK = Int32(1) << _DYN_NEW_CELL_BIT

@inline _is_gpu_grid(g::AbstractAMReXGrid)::Bool =
    hasfield(typeof(g), :is_gpu) ? Bool(getfield(g, :is_gpu)) : AMReX.is_gpu_build()

# For couplings that loop over cells on the host and have no KernelAbstractions path: on a
# GPU grid those loops would dereference device pointers.
function _require_host_grid(g, label::AbstractString)
    _is_gpu_grid(g) && throw(
        ArgumentError("$label coupling is not yet supported on GPU grids; run it with a CPU AMReX build.")
    )
    return nothing
end

function _default_region_mask(primary)
    pg = grid(primary)
    hasfield(typeof(pg), :cell_status) && return getfield(pg, :cell_status)
    return AMReX.JliMultiFabAllocated[]
end

"""
    verify_shared_grid(g1, g2) -> Bool

Return `true` if `g1` and `g2` wrap the identical `AMReX.AmrCore`; throw an `ArgumentError`
otherwise.
"""
function verify_shared_grid(g1::AbstractAMReXGrid, g2::AbstractAMReXGrid)::Bool
    amr_core(g1) === amr_core(g2) || throw(
        ArgumentError(
            "Shared-grid coupling requires identical AMReX.AmrCore hierarchies (got distinct AmrCore instances)."
        )
    )
    return true
end

"""
    shared_amr(sim::AbstractSharedGridCoupling)

Return the `AMReX.AmrCore` shared by all solvers of `sim`.
"""
@inline shared_amr(sim::AbstractSharedGridCoupling) = amr_core(grid(sim))

"""
    active_coupling_levels(g, cfg::CouplingConfig) -> UnitRange{Int}

Return the 0-based AMR level range coupled under `cfg.coupling_levels` and
`cfg.min_coupling_level`.
"""
@inline function active_coupling_levels(g::AbstractAMReXGrid, cfg::CouplingConfig)::UnitRange{Int}
    nlev = n_levels(g)
    if cfg.coupling_levels === :finest
        flev = nlev - 1
        return flev:flev
    end
    lo = min(cfg.min_coupling_level, nlev - 1)
    return lo:(nlev - 1)
end

"""
    mark_coupling_region!(primary_cs, [secondary_cs,] g, region::CouplingRegion; kwargs...)

Mark active and buffer coupling bits on cell-status masks for `region`.
"""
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

"""
    _matches_grid_layout(mf, g, lev; nodal = false) -> Bool
    _matches_grid_layout(mfs::AbstractVector, g; nodal = false) -> Bool

Whether cached grid data still lives on the current boxes *and* rank assignment of `g`
(on every level, for a per-level vector). The answer is identical on all MPI ranks, so it
can guard collective reallocation.
"""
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

@inline function _sdf_weight_cell!(i::Int, j::Int, k::Int, w, params)
    (; plo, dx, ndim, shapes, blend_width) = params
    d = _union_sdf(shapes, cell_center(plo, dx, i, j, k)..., ndim)
    @inbounds w[i, j, k, 1] = if blend_width > 0.0
        0.5 * (1.0 - cos(π * clamp(-d / blend_width, 0.0, 1.0)))
    else
        d <= 0.0 ? 1.0 : 0.0
    end
    return nothing
end

"""
    compute_sdf_weights!(weights_mfs, g, region::CouplingRegion)

Populate smooth \$C^1\$ cosine SDF weights across `region.blend_width`.
"""
function compute_sdf_weights!(
        weights_mfs::AbstractVector{<:AMReX.JlMultiFab},
        g::AbstractAMReXGrid,
        region::CouplingRegion,
    )
    ndim = hasfield(typeof(g), :ndim) ? Int(getfield(g, :ndim)) : ndim_spatial(g)
    shapes = region.shapes
    for lev in 0:(min(length(weights_mfs), n_levels(g)) - 1)
        mf = weights_mfs[lev + 1]
        params = (;
            plo = AMReX.prob_lo(g, lev), dx = AMReX.cell_size(g, lev),
            ndim, shapes, blend_width = region.blend_width,
        )
        if AMReX.is_device_accessible(mf) && !isbitstype(typeof(shapes))
            # A `DynamicRegionShape` holds a `Vector` and cannot enter a GPU kernel.
            pinned = AMReX.pinned_multifab(mf)
            AMReX.each_fab(pinned; tiling = false) do _, vbx, w
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    _sdf_weight_cell!(i, j, k, w, params)
                end
            end
            AMReX.copy_mf_to_device!(mf, pinned; nghost = 0, sync = true)
        else
            parallel_for_cells!(_sdf_weight_cell!, mf, (mf,), params)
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
    msim.has_overlap = AMReX.parallel_reduce_max_real(local_overlap ? 1.0 : 0.0) > 0.5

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

@inline _in_kinetic_region(st)::Bool = Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st)

function _snapshot_kinetic_occupancy(g::AbstractAMReXGrid)
    return map(0:(n_levels(g) - 1)) do lev
        occ = AMReX.allocate_cell_imf(g, lev, 1, 0)
        parallel_for_cells!(occ, (occ, g.cell_status[lev + 1])) do i, j, k, o, cs, _
            @inbounds o[i, j, k, 1] = Int32(_in_kinetic_region(cs[i, j, k, 1]))
        end
        occ
    end
end

function _tag_new_cells_bit!(
        target_cs::Vector{AMReX.JliMultiFabAllocated},
        old_occ::Vector{AMReX.JliMultiFabAllocated},
    )
    for (mf, occ) in zip(target_cs, old_occ)
        parallel_for_cells!(mf, (mf, occ)) do i, j, k, cs, o, _
            @inbounds begin
                st = cs[i, j, k, 1]
                is_new = _in_kinetic_region(st) && o[i, j, k, 1] == 0
                cs[i, j, k, 1] = is_new ? st | _DYN_NEW_CELL_MASK : st & ~_DYN_NEW_CELL_MASK
            end
        end
    end
    return nothing
end

function _clear_new_cells_bit!(target_cs::Vector{AMReX.JliMultiFabAllocated})
    for mf in target_cs
        parallel_for_cells!(mf, (mf,)) do i, j, k, cs, _
            @inbounds cs[i, j, k, 1] &= ~_DYN_NEW_CELL_MASK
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

"""
    update_dynamic_region!(sim::AbstractSharedGridCoupling, source;
                           pad_cells = 1, merge_distance = 0.0, max_boxes = 32,
                           reseed_new_cells = true, prune_deactivated = true) -> Vector{BoxShape{Float64}}

Update the `DynamicRegionShape` inside `coupling_region(sim)` using either an
`AbstractRegionDetector` or an explicit vector of `BoxShape`s.
"""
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

"""
    compute_box_costs(sim::AbstractSharedGridCoupling, lev::Integer,
                      weights::LoadBalanceWeights = LoadBalanceWeights()) -> Vector{Float64}

Compute MPI-global computational cost weights per box at AMR level `lev`.
"""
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

"""
    compute_load_imbalance(sim::AbstractSharedGridCoupling,
                           weights::LoadBalanceWeights = LoadBalanceWeights())

Compute per-rank load and global imbalance ratio `max_load / mean_load`.
"""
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

"""
    rebalance_coupled!(sim::AbstractSharedGridCoupling;
                       weights::LoadBalanceWeights = LoadBalanceWeights(),
                       method::Symbol = :knapsack,
                       threshold::Real = 1.1) -> Bool

Repartition the shared `AMReX.AmrCore` `DistributionMapping` using kinetic-weighted box costs.
"""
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
