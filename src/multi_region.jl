# ==============================================================================
# MultiRegionCoupledSimulation: N-Solver & 3-Tier Nested Shared-AmrCore Hierarchy
# (Milestone 3D)
# ==============================================================================

"""
    CouplingEdge(sim::AbstractSharedGridCoupling; name = :edge, priority = 1, child = nothing)

Describes one embedded solver coupling edge inside a [`MultiRegionCoupledSimulation`](@ref).

Fields:
- `sim`: Underlying [`CoupledSimulation`](@ref) (or compatible [`AbstractSharedGridCoupling`](@ref))
  connecting the parent primary solver to this edge's secondary solver.
- `name`: Identifier `Symbol` for diagnostics and checkpoint layout.
- `priority`: Overlap arbitration priority; when multiple edges cover the same active cell,
  the edge with the highest `priority` owns feedback on that cell (deterministic tie-break:
  later edge wins on equal priority).
- `child`: Optional nested [`AbstractSharedGridCoupling`](@ref) whose `primary_solver` is
  `secondary_solver(sim)` (enabling 3-tier nested hierarchies such as
  `MHD -> FiveMomentEq -> Hermite` on a single `AMReX.AmrCore`).
- `region_mask`: Per-level coupling-owned `iMultiFab` carrying `Bit.iKineticActive_` and
  `Bit.iKineticBuffer_` bits exclusively for this edge.
"""
mutable struct CouplingEdge{
        CS <: AbstractSharedGridCoupling,
        Ch <: Union{Nothing, AbstractSharedGridCoupling},
    }
    const sim::CS
    const name::Symbol
    const priority::Int
    const child::Ch
    region_mask::Vector{AMReX.JliMultiFabAllocated}
end

function CouplingEdge(
        sim::CS;
        name::Symbol = :edge,
        priority::Int = 1,
        child::Ch = nothing,
    ) where {CS <: AbstractSharedGridCoupling, Ch <: Union{Nothing, AbstractSharedGridCoupling}}
    if child !== nothing
        verify_shared_grid(grid(sim), grid(child))
        primary_solver(child) === secondary_solver(sim) || throw(
            ArgumentError(
                "Nested child edge's primary_solver must be identical (===) to parent edge's secondary_solver."
            )
        )
    end
    return CouplingEdge{CS, Ch}(sim, name, Int(priority), child, AMReX.JliMultiFabAllocated[])
end

"""
    MultiRegionCoupledSimulation(primary, edges; config = CouplingConfig())

Compose `N` embedded solver regions (`edges`) and optional 3-tier nested hierarchies on a
single shared `AMReX.AmrCore` mesh driven by `primary`.

Features:
- Per-edge `region_mask` so sibling edges never clobber each other's active/buffer bits.
- Union of all edges' `Bit.iKineticActive_` and `Bit.iKineticBuffer_` bits mirrored onto
  `primary.grid.cell_status` (when present) via bitmasking, strictly preserving all non-coupling
  bits (e.g. `Bit.iBody_`, `Bit.iExosphere_`, `Bit.iRefined_`).
- Priority-based `owner_id` overlap arbitration (`0` = primary, `1..N` = owning edge index).
- Recursive 3-tier stepping (e.g. `MHD -> 5-Moment -> Hermite`).
- Unified 4-phase N-solver `regrid_coupled!` (snapshot all → regrid primary once → regrid
  all secondaries/children → rebuild masks, `owner_id`, `sdf_weights`, and union mask).
- Rank-independent `save_checkpoint!` / `load_checkpoint!` across all tiers.
"""
mutable struct MultiRegionCoupledSimulation{
        Primary,
        Edges <: Tuple{Vararg{CouplingEdge}},
        SnapT,
    } <: AbstractSharedGridCoupling
    const primary::Primary
    const edges::Edges
    const config::CouplingConfig
    const snapshot::SnapT
    owner_id::Vector{AMReX.JliMultiFabAllocated}
    has_overlap::Bool
    time::Float64
    step::Int
    const timer::TimerOutput
end

@inline LingXiaoBase.grid(msim::MultiRegionCoupledSimulation) = grid(msim.primary)
@inline LingXiaoBase.primary_solver(msim::MultiRegionCoupledSimulation) = msim.primary
@inline LingXiaoBase.simulation_time(msim::MultiRegionCoupledSimulation) = msim.time
@inline LingXiaoBase.simulation_step(msim::MultiRegionCoupledSimulation) = msim.step
@inline LingXiaoBase.units(msim::MultiRegionCoupledSimulation) = LingXiaoBase.units(msim.primary)

const _COUPLING_AB_MASK = (Int32(1) << Bit.iKineticActive_) | (Int32(1) << Bit.iKineticBuffer_)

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

function _normalize_edge(e::CouplingEdge)
    return e
end
function _normalize_edge(sim::AbstractSharedGridCoupling)
    return CouplingEdge(sim)
end

function MultiRegionCoupledSimulation(
        primary::Primary,
        edges_in::Union{Tuple, AbstractVector};
        config::CouplingConfig = CouplingConfig(),
    ) where {Primary}
    isempty(edges_in) && throw(ArgumentError("MultiRegionCoupledSimulation requires at least one CouplingEdge."))
    edges = Tuple(_normalize_edge(e) for e in edges_in)
    pg = grid(primary)
    for (idx, e) in enumerate(edges)
        verify_shared_grid(pg, grid(e.sim))
        primary_solver(e.sim) === primary || throw(
            ArgumentError("Edge $idx ($(e.name)) primary_solver must be identical (===) to MultiRegionCoupledSimulation primary.")
        )
    end
    # Reuse the snapshot type from the first edge (primary solver is identical across all edges)
    snap = edges[1].sim.snapshot isa MhdTimeSnapshot ? MhdTimeSnapshot() :
        edges[1].sim.snapshot isa HybridTimeSnapshot ? HybridTimeSnapshot() :
        deepcopy(edges[1].sim.snapshot)
    invalidate_snapshot!(snap)
    msim = MultiRegionCoupledSimulation{Primary, typeof(edges), typeof(snap)}(
        primary, edges, config, snap,
        AMReX.JliMultiFabAllocated[], false,
        simulation_time(primary), simulation_step(primary),
        TimerOutput("LingXiaoCoupling"),
    )
    _rebuild_multiregion_masks!(msim)
    return msim
end

# ------------------------------------------------------------------------------
# Overlap-Arbitrated Feedback & Recursive 3-Tier Stepping
# ------------------------------------------------------------------------------

function _run_edge_feedback!(
        msim::MultiRegionCoupledSimulation,
        edge::CouplingEdge,
        edge_idx::Int,
    )
    alpha = edge.sim.config.feedback_alpha
    alpha <= 0.0 && return nothing
    if !msim.has_overlap || !(msim.primary isa FluidSolver)
        sync_kinetic_to_fluid!(edge.sim; alpha = alpha)
        return nothing
    end
    # Snapshot primary state on active cells NOT owned by edge_idx, run generic feedback, restore.
    primary = msim.primary
    Eq = _fluid_eq_type(primary)
    nv = LingXiaoFluid.nvar(Eq)
    pg = primary.grid
    levs = active_coupling_levels(pg, edge.sim.config)
    saved = Dict{Int, AMReX.JlMultiFabAllocated}()
    for lev in levs
        L = lev + 1
        src = primary.state_new[L]
        bak = AMReX.allocate_cell_mf(pg.amr, lev, nv, 0; init_val = 0.0)
        AMReX.copy_from!(bak, src, 0, 0, nv, 0)
        saved[L] = bak
    end
    sync_kinetic_to_fluid!(edge.sim; alpha = alpha)
    e_idx32 = Int32(edge_idx)
    for lev in levs
        L = lev + 1
        dst = primary.state_new[L]
        bak = saved[L]
        o_mf = msim.owner_id[L]
        e_mf = edge.region_mask[L]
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

function _advance_edges!(msim::MultiRegionCoupledSimulation, dt_f::Float64)
    for (idx, edge) in enumerate(msim.edges)
        sim = edge.sim
        ecfg = sim.config
        n_sub = ecfg.n_subcycles
        if ecfg.subcycle_mode === :auto
            dt_kin_prim = compute_kinetic_dt(sim)
            if isfinite(dt_kin_prim) && dt_kin_prim > 0.0
                n_sub = max(n_sub, ceil(Int, dt_f / dt_kin_prim))
            end
        end
        n_sub = max(1, n_sub)
        sub_dt_kin = (dt_f / n_sub) * sim.unit_bridge.s_t

        for sub in 1:n_sub
            t_frac = sub / n_sub
            sync_fluid_to_kinetic_fields!(sim, t_frac; overwrite_all = false)
            if edge.child === nothing
                advance_kinetic_substep!(sim, sub_dt_kin, t_frac)
            else
                # 3-tier nested hierarchy: child advances Tier-2 + subcycles Tier-3 + feeds Tier-3 -> Tier-2
                step!(edge.child, sub_dt_kin)
                sync_fluid_to_kinetic_fields!(sim, t_frac; overwrite_all = false)
                post_advance_primary!(secondary_solver(sim), simulation_time(secondary_solver(sim)))
            end
        end

        if ecfg.buffer_refresh_interval > 0 && ((msim.step + 1) % ecfg.buffer_refresh_interval == 0)
            sync_fluid_to_kinetic_state!(sim, 1.0; mode = :buffer)
        end
        _run_edge_feedback!(msim, edge, idx)
    end
    return nothing
end

function step!(msim::MultiRegionCoupledSimulation, dt::Real)
    dt_f = Float64(dt)
    @timeit msim.timer "step!" begin
        cfg = msim.config
        if cfg.splitting === :strang
            dt_half = 0.5 * dt_f
            advance_primary!(msim.primary, dt_half)
            post_advance_primary!(msim.primary, simulation_time(msim.primary))
            if cfg.time_interp_mhd
                snapshot_primary_state!(msim.snapshot, msim.primary)
                set_snapshot_t1!(msim.snapshot, simulation_time(msim.primary))
            end
            _advance_edges!(msim, dt_f)
            advance_primary!(msim.primary, dt_half)
            post_advance_primary!(msim.primary, simulation_time(msim.primary))
            invalidate_snapshot!(msim.snapshot)
        else
            if cfg.time_interp_mhd
                snapshot_primary_state!(msim.snapshot, msim.primary)
            end
            advance_primary!(msim.primary, dt_f)
            post_advance_primary!(msim.primary, simulation_time(msim.primary))
            if cfg.time_interp_mhd
                set_snapshot_t1!(msim.snapshot, simulation_time(msim.primary))
            end
            _advance_edges!(msim, dt_f)
            post_advance_primary!(msim.primary, simulation_time(msim.primary))
        end
        msim.time = simulation_time(msim.primary)
        msim.step += 1
    end
    return dt_f
end

# ------------------------------------------------------------------------------
# Unified 4-Phase N-Solver Regrid (Recursive for 3-Tier Hierarchies)
# ------------------------------------------------------------------------------

function _snapshot_edge_recursive!(edge::CouplingEdge)
    _prepare_regrid_secondary_snapshot!(edge.sim)
    if edge.child !== nothing
        _snapshot_child_recursive!(edge.child)
    end
    return nothing
end

function _snapshot_child_recursive!(child::CoupledSimulation)
    _prepare_regrid_secondary_snapshot!(child)
    return nothing
end

function _snapshot_child_recursive!(child::MultiRegionCoupledSimulation)
    for e in child.edges
        _snapshot_edge_recursive!(e)
    end
    return nothing
end

function _regrid_child_recursive!(child::CoupledSimulation, t::Float64)
    invalidate_snapshot!(child.snapshot)
    regrid_secondary!(child, t)
    empty!(child.sdf_weights)
    _ensure_sdf_weights!(child.sdf_weights, grid(child.primary), child.region)
    return nothing
end

function _regrid_child_recursive!(child::MultiRegionCoupledSimulation, t::Float64)
    invalidate_snapshot!(child.snapshot)
    for e in child.edges
        _regrid_edge_recursive!(e, t)
    end
    _rebuild_multiregion_masks!(child)
    return nothing
end

function _regrid_edge_recursive!(edge::CouplingEdge, t::Float64)
    invalidate_snapshot!(edge.sim.snapshot)
    regrid_secondary!(edge.sim, t)
    if edge.child !== nothing
        _regrid_child_recursive!(edge.child, t)
    end
    return nothing
end

function regrid_coupled!(msim::MultiRegionCoupledSimulation, time::Real = msim.time)
    @timeit msim.timer "regrid_coupled!" begin
        t = Float64(time)
        # Phase 1: Snapshot all secondaries & nested children
        for edge in msim.edges
            _snapshot_edge_recursive!(edge)
        end
        # Phase 2: Regrid primary AmrCore once
        primary_regrid!(msim.primary, t)
        invalidate_snapshot!(msim.snapshot)
        # Phase 3: Regrid all secondaries & nested children on new hierarchy
        for edge in msim.edges
            _regrid_edge_recursive!(edge, t)
        end
        # Phase 4: Rebuild per-edge masks, owner_id, sdf_weights, and primary union mask
        _rebuild_multiregion_masks!(msim)
    end
    return msim
end

# ------------------------------------------------------------------------------
# Rank-Independent Multi-Region Checkpointing
# ------------------------------------------------------------------------------

function _save_edge_checkpoint!(edge::CouplingEdge, dir::AbstractString)
    mkpath(dir)
    _save_secondary_checkpoint!(secondary_solver(edge.sim), joinpath(dir, "secondary"))
    if edge.child !== nothing
        _save_child_checkpoint!(edge.child, joinpath(dir, "child"))
    end
    return dir
end

_save_child_checkpoint!(c::CoupledSimulation, dir::AbstractString) =
    _save_secondary_checkpoint!(secondary_solver(c), dir)
_save_child_checkpoint!(c::MultiRegionCoupledSimulation, dir::AbstractString) =
    save_checkpoint!(c, dir)

function _load_edge_checkpoint!(edge::CouplingEdge, dir::AbstractString)
    _load_secondary_checkpoint!(secondary_solver(edge.sim), joinpath(dir, "secondary"))
    invalidate_snapshot!(edge.sim.snapshot)
    _reset_adapter_buffers_after_load!(edge.sim)
    if edge.child !== nothing
        _load_child_checkpoint!(edge.child, joinpath(dir, "child"))
    end
    return edge
end

function _load_child_checkpoint!(c::CoupledSimulation, dir::AbstractString)
    _load_secondary_checkpoint!(secondary_solver(c), dir)
    invalidate_snapshot!(c.snapshot)
    _reset_adapter_buffers_after_load!(c)
    return c
end

_load_child_checkpoint!(c::MultiRegionCoupledSimulation, dir::AbstractString) =
    load_checkpoint!(c, dir)

function save_checkpoint!(msim::MultiRegionCoupledSimulation, dir::AbstractString)::String
    d = String(dir)
    mkpath(d)
    _save_primary_checkpoint!(msim.primary, joinpath(d, "primary"))
    for (i, edge) in enumerate(msim.edges)
        _save_edge_checkpoint!(edge, joinpath(d, "edge_$i"))
    end
    if AMReX.parallel_ioprocessor()
        hdr = joinpath(d, "Header")
        tmp = joinpath(d, ".tmp_Header_$(getpid())_$(time_ns())")
        try
            open(tmp, "w") do io
                println(io, "coupling_type = MultiRegionCoupledSimulation")
                println(io, "time = ", repr(msim.time))
                println(io, "step = ", msim.step)
                println(io, "n_edges = ", length(msim.edges))
            end
            mv(tmp, hdr; force = true)
        catch
            rm(tmp; force = true)
            rethrow()
        end
    end
    AMReX.parallel_barrier()
    return d
end

function load_checkpoint!(msim::MultiRegionCoupledSimulation, dir::AbstractString)
    d = String(dir)
    hdr = joinpath(d, "Header")
    isfile(hdr) || throw(ArgumentError("MultiRegion checkpoint header not found: $hdr"))
    meta = Dict{String, String}()
    for line in eachline(hdr)
        s = strip(line)
        isempty(s) && continue
        k, v = split(s, '='; limit = 2)
        meta[strip(k)] = strip(v)
    end
    n_chk = parse(Int, meta["n_edges"])
    n_chk == length(msim.edges) || throw(
        ArgumentError("Checkpoint has $n_chk edges, simulation has $(length(msim.edges)).")
    )
    _load_primary_checkpoint!(msim.primary, joinpath(d, "primary"))
    for (i, edge) in enumerate(msim.edges)
        _load_edge_checkpoint!(edge, joinpath(d, "edge_$i"))
    end
    invalidate_snapshot!(msim.snapshot)
    _rebuild_multiregion_masks!(msim)
    msim.time = parse(Float64, meta["time"])
    msim.step = parse(Int, meta["step"])
    AMReX.parallel_barrier()
    return msim
end
