# ==============================================================================
# Rank-Independent Coupled Simulation Checkpoint & Restart (M2A)
# ==============================================================================

_coupled_type_tag(::CoupledMhdPicSimulation) = "CoupledMhdPicSimulation"
_coupled_type_tag(::CoupledSimulation) = "CoupledSimulation"

function _save_primary_checkpoint!(primary::FluidSolver, dir::AbstractString)
    return LingXiaoFluid.save_checkpoint!(primary, dir)
end

function _load_primary_checkpoint!(primary::FluidSolver, dir::AbstractString)
    return LingXiaoFluid.load_checkpoint!(primary, dir)
end

function _save_secondary_checkpoint!(secondary::Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation}, dir::AbstractString)
    return LingXiaoPIC.save_checkpoint!(secondary, dir)
end

function _save_secondary_checkpoint!(secondary, dir::AbstractString)
    error("No coupled checkpoint save handler registered for secondary solver of type $(typeof(secondary))")
end

function _load_secondary_checkpoint!(secondary::Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation}, dir::AbstractString)
    empty!(secondary.grid.geoms)
    append!(secondary.grid.geoms, AMReX.cache_level_geometries(secondary.grid.amr))
    LingXiaoPIC.rebuild_status_masks!(secondary.grid)
    return LingXiaoPIC.load_checkpoint!(secondary, dir; restore_hierarchy = false)
end

function _load_secondary_checkpoint!(secondary, dir::AbstractString)
    error("No coupled checkpoint load handler registered for secondary solver of type $(typeof(secondary))")
end

function _rebuild_coupled_buffers_after_load!(sim::CoupledMhdPicSimulation)
    invalidate_snapshot!(sim.snapshot)
    empty!(sim.snapshot.state_t0)
    empty!(sim.sdf_weights)
    if !isempty(sim.adapter_state.coupling_B)
        nlev = n_levels(sim.fluid.grid)
        pgrid = sim.pic.grid
        sim.adapter_state.coupling_B = [allocate_cell_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
        sim.adapter_state.coupling_moments = [allocate_cell_mf(pgrid, lev, 5) for lev in 0:(nlev - 1)]
    end
    mark_pic_region!(sim)
    return sim
end

function _reset_adapter_buffers_after_load!(sim::AbstractSharedGridCoupling)
    _ = sim
    return nothing
end

function _reset_adapter_buffers_after_load!(sim::CoupledSimulation{<:FluidSolver, <:FullPICSimulation})
    empty!(sim.adapter_state.seed_rho)
    empty!(sim.adapter_state.seed_u)
    empty!(sim.adapter_state.seed_uth)
    empty!(sim.adapter_state.boundary_E_theta)
    return nothing
end

function _serialize_dynamic_boxes(reg::CouplingRegion)::String
    for s in reg.shapes
        if s isa DynamicRegionShape
            parts = String[]
            for b in s.boxes
                lo, hi = _box_bounds(b)
                push!(parts, join((repr(Float64(lo[1])), repr(Float64(lo[2])), repr(Float64(lo[3])),
                                   repr(Float64(hi[1])), repr(Float64(hi[2])), repr(Float64(hi[3]))), ","))
            end
            return join(parts, ";")
        end
    end
    return ""
end

function _restore_dynamic_boxes!(reg::CouplingRegion, raw::AbstractString)
    for s in reg.shapes
        if s isa DynamicRegionShape
            boxes = BoxShape{Float64}[]
            if !isempty(strip(raw))
                for tok in split(raw, ';')
                    ts = strip(tok)
                    isempty(ts) && continue
                    vals = [parse(Float64, strip(v)) for v in split(ts, ',')]
                    length(vals) == 6 && push!(boxes, BoxShape((vals[1], vals[2], vals[3]), (vals[4], vals[5], vals[6])))
                end
            end
            set_boxes!(s, boxes)
            return boxes
        end
    end
    return BoxShape{Float64}[]
end

function _rebuild_coupled_buffers_after_load!(sim::CoupledSimulation)
    invalidate_snapshot!(sim.snapshot)
    empty!(sim.snapshot.state_t0)
    empty!(sim.sdf_weights)
    pgrid = grid(primary_solver(sim))
    sec_grid = grid(secondary_solver(sim))
    levs = active_coupling_levels(pgrid, sim.config)
    if hasfield(typeof(pgrid), :cell_status) && hasfield(typeof(sec_grid), :cell_status)
        mark_coupling_region!(pgrid.cell_status, sec_grid.cell_status, pgrid, sim.region; levels = levs)
    elseif hasfield(typeof(pgrid), :cell_status)
        mark_coupling_region!(pgrid.cell_status, pgrid, sim.region; levels = levs)
    end
    if hasfield(typeof(sec_grid), :node_status)
        _mark_pic_node_region!(sec_grid, sim.region; levels = levs)
    end
    _ensure_sdf_weights!(sim.sdf_weights, pgrid, sim.region)
    _reset_adapter_buffers_after_load!(sim)
    return sim
end

"""
    coupled_checkpoint_callback(dir = "coupled_chk"; dn = 100, dt = 0.0) -> LingXiaoIO.CheckpointCallback

Construct a `LingXiaoIO.CheckpointCallback` that saves rank-independent coupled restart
directories `\$(dir)_\$(lpad(sim.step, 6, '0'))` on the given `EventSchedule` cadence.
"""
function coupled_checkpoint_callback(dir::AbstractString = "coupled_chk"; dn::Integer = 100, dt::Real = 0.0)
    sched = LingXiaoIO.EventSchedule(; dn = dn, dt = dt)
    return LingXiaoIO.CheckpointCallback(dir = dir, schedule = sched) do sim, d
        save_checkpoint!(sim, "$(d)_$(lpad(sim.step, 6, '0'))")
    end
end

"""
    save_checkpoint!(sim::AbstractCoupledSimulation, dir::AbstractString) -> String

Save a rank-independent coupled restart checkpoint into `dir`:
- Primary fluid solver (`joinpath(dir, "fluid")`) via `LingXiaoFluid.save_checkpoint!`.
- Secondary kinetic solver (`joinpath(dir, "kinetic")`) via its registered handler.
- Atomic coupled metadata header (`joinpath(dir, "Header")`) written on the I/O processor.
"""
function save_checkpoint!(sim::AbstractCoupledSimulation, dir::AbstractString)::String
    d = String(dir)
    mkpath(d)
    _save_primary_checkpoint!(primary_solver(sim), joinpath(d, "fluid"))
    _save_secondary_checkpoint!(secondary_solver(sim), joinpath(d, "kinetic"))

    if AMReX.parallel_ioprocessor()
        hdr = joinpath(d, "Header")
        tmp = joinpath(d, ".tmp_Header_$(getpid())_$(time_ns())")
        try
            open(tmp, "w") do io
                println(io, "coupling_type = ", _coupled_type_tag(sim))
                println(io, "time = ", repr(sim.time))
                println(io, "step = ", sim.step)
                dyn_str = _serialize_dynamic_boxes(coupling_region(sim))
                !isempty(dyn_str) && println(io, "dynamic_boxes = ", dyn_str)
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

"""
    load_checkpoint!(sim::AbstractCoupledSimulation, dir::AbstractString) -> sim

Restore a coupled simulation from `dir` written by [`save_checkpoint!`](@ref). Restores the
shared `AMReX.AmrCore` hierarchy once via the primary fluid solver, then reloads the secondary
kinetic solver on the already-restored shared `AmrCore` and refreshes coupling region masks
and adapter scratch buffers. Supports restarting across different MPI rank counts.
"""
function load_checkpoint!(sim::AbstractCoupledSimulation, dir::AbstractString)
    d = String(dir)
    hdr = joinpath(d, "Header")
    isfile(hdr) || throw(ArgumentError("Coupled checkpoint header not found: $hdr"))

    meta = Dict{String, String}()
    for line in eachline(hdr)
        s = strip(line)
        isempty(s) && continue
        parts = split(s, '='; limit = 2)
        length(parts) == 2 && (meta[strip(parts[1])] = strip(parts[2]))
    end

    expected_tag = _coupled_type_tag(sim)
    got_tag = get(meta, "coupling_type", "")
    got_tag == expected_tag || throw(
        ArgumentError("Checkpoint coupling_type=$got_tag does not match $expected_tag"),
    )

    _load_primary_checkpoint!(primary_solver(sim), joinpath(d, "fluid"))
    _load_secondary_checkpoint!(secondary_solver(sim), joinpath(d, "kinetic"))
    if haskey(meta, "dynamic_boxes")
        _restore_dynamic_boxes!(coupling_region(sim), meta["dynamic_boxes"])
    end
    _rebuild_coupled_buffers_after_load!(sim)

    sim.time = parse(Float64, meta["time"])
    sim.step = parse(Int, meta["step"])
    return sim
end
