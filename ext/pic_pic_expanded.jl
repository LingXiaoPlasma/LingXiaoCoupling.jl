# ==============================================================================
# Milestone C: Expanded In-Package PIC <-> PIC Coupling Pairs
#   - FullPIC <-> FullPIC (Implicit <-> Explicit both ways, + homogeneous pairs)
#   - Hybrid <-> Hybrid (homogeneous Hybrid-PIC coupling)
# ==============================================================================

function _validate_pic_species_map(
        primary_species,
        secondary_species,
        species_map::Vector{Int},
    )::Vector{Int}
    n_pri = length(primary_species)
    n_sec = length(secondary_species)
    smap = if isempty(species_map)
        n_pri == n_sec || throw(
            ArgumentError(
                "PIC <-> PIC species count mismatch (primary=$n_pri, secondary=$n_sec); supply explicit `species_map`."
            )
        )
        collect(1:n_sec)
    else
        length(species_map) == n_sec || throw(
            ArgumentError("species_map length ($(length(species_map))) must equal secondary species count ($n_sec).")
        )
        copy(species_map)
    end
    for (s, p_s) in enumerate(smap)
        (1 <= p_s <= n_pri) || throw(ArgumentError("species_map[$s] = $p_s out of 1:$n_pri."))
        qp = primary_species[p_s].config.charge
        qs = secondary_species[s].config.charge
        (qp * qs >= 0.0) || throw(
            ArgumentError("species_map[$s] = $p_s charge sign mismatch (primary q=$qp, secondary q=$qs).")
        )
    end
    return smap
end

@inline function _pic_sum_moments!(p::ImplicitPICSimulation)
    return sum_implicit_species_moments!(p)
end
@inline function _pic_sum_moments!(p::ExplicitPICSimulation)
    return sum_explicit_species_moments!(p)
end
@inline function _pic_sum_moments!(p::HybridSimulation)
    return sum_all_species_moments!(p)
end

function _prune_active_cells!(sp, pgrid::PICGrid, cs_levels)
    nlev = n_levels(pgrid)
    for lev in 0:(nlev - 1)
        cs = cs_levels[lev + 1]
        plo = prob_lo(pgrid, lev)
        inv_dx = inv_cell_size(pgrid, lev)
        AMReX.each_fab(cs) do mfi, vbx, status_arr
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return nothing
            rx, ry, rz = AMReX.bounds(vbx)
            sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
            idv = sv.idcpu
            pxv, pyv, pzv = sv.px, sv.py, sv.pz
            @inbounds for p in 1:np
                AMReX.is_valid_idcpu(idv[p]) || continue
                ic = clamp(floor(Int, (pxv[p] - plo[1]) * inv_dx[1]), first(rx), last(rx))
                jc = clamp(floor(Int, (pyv[p] - plo[2]) * inv_dx[2]), first(ry), last(ry))
                kc = pgrid.is_fake_2d ? first(rz) : clamp(floor(Int, (pzv[p] - plo[3]) * inv_dx[3]), first(rz), last(rz))
                st = status_arr[ic, jc, kc, 1]
                if Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)
                    idv[p] = AMReX.make_invalid_idcpu(idv[p])
                end
            end
        end
    end
    AMReX.redistribute!(sp.pc)
    return nothing
end

# ------------------------------------------------------------------------------
# FullPICSimulation Primary-Solver Hooks & FullPICTimeSnapshot
# ------------------------------------------------------------------------------

_new_primary_snapshot(::FullPICSimulation) = FullPICTimeSnapshot{AMReX.JlMultiFabAllocated}()
advance_primary!(primary::ImplicitPICSimulation, dt::Float64) = step_implicit_pic!(primary, dt)
advance_primary!(primary::ExplicitPICSimulation, dt::Float64) = step_explicit_pic!(primary, dt)
post_advance_primary!(primary::FullPICSimulation, ::Float64) = primary

function snapshot_primary_state!(snap::FullPICTimeSnapshot, primary::FullPICSimulation)
    _pic_sum_moments!(primary)
    pgrid = primary.grid
    nlev = n_levels(pgrid)
    nspec = length(primary.species)
    need_alloc = length(snap.center_B_t0) != nlev ||
        length(snap.node_plasma_t0) != nspec ||
        AMReX.box_array(snap.center_B_t0[1]) != AMReX.box_array(pgrid, 0)
    if need_alloc
        snap.center_B_t0 = [allocate_cell_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
        snap.node_E_t0 = [allocate_node_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
        snap.node_plasma_t0 = [
            [allocate_node_mf(pgrid, lev, 14) for lev in 0:(nlev - 1)] for _ in 1:nspec
        ]
    end
    for lev in 0:(nlev - 1)
        L = lev + 1
        AMReX.copy_from!(snap.center_B_t0[L], primary.center_B[L], 0, 0, 3, 1)
        AMReX.copy_from!(snap.node_E_t0[L], primary.node_E[L], 0, 0, 3, 1)
        for s in 1:nspec
            AMReX.copy_from!(snap.node_plasma_t0[s][L], primary.node_plasma[s][L], 0, 0, 14, 1)
        end
    end
    snap.t0 = primary.time
    snap.t1 = primary.time
    snap.valid = true
    return snap
end

set_snapshot_t1!(snap::FullPICTimeSnapshot, t1::Float64) = (snap.t1 = t1; snap)
primary_regrid!(primary::FullPICSimulation, ::Float64) = LingXiaoPIC.regrid_pic!(primary; load_balance = false)
_save_primary_checkpoint!(primary::FullPICSimulation, dir::AbstractString) =
    LingXiaoPIC.save_checkpoint!(primary, dir)
_load_primary_checkpoint!(primary::FullPICSimulation, dir::AbstractString) =
    LingXiaoPIC.load_checkpoint!(primary, dir)

# ------------------------------------------------------------------------------
# FullPIC <-> FullPIC (Implicit <-> Explicit, Implicit <-> Implicit, Explicit <-> Explicit)
# ------------------------------------------------------------------------------

function _reset_adapter_buffers_after_load!(
        sim::CoupledSimulation{<:FullPICSimulation, <:FullPICSimulation},
    )
    empty!(sim.adapter_state.seed_rho)
    empty!(sim.adapter_state.seed_u)
    empty!(sim.adapter_state.seed_uth)
    empty!(sim.adapter_state.boundary_E_theta)
    return nothing
end

function _ensure_ff_pic_seed_buffers!(state::FullPICFullPICAdapterState, pgrid::PICGrid, nlev::Int)
    if length(state.seed_rho) != nlev ||
            AMReX.box_array(state.seed_rho[1]) != AMReX.box_array(pgrid, 0)
        state.seed_rho = [allocate_cell_mf(pgrid, lev, 1, 0) for lev in 0:(nlev - 1)]
        state.seed_u = [allocate_cell_mf(pgrid, lev, 3, 0) for lev in 0:(nlev - 1)]
        state.seed_uth = [allocate_cell_mf(pgrid, lev, 3, 0) for lev in 0:(nlev - 1)]
    end
    return state
end

function _ensure_ff_pic_boundary_E!(state::FullPICFullPICAdapterState, pgrid::PICGrid, nlev::Int)
    if length(state.boundary_E_theta) != nlev ||
            AMReX.box_array(state.boundary_E_theta[1]) != AMReX.node_box_array(pgrid, 0)
        state.boundary_E_theta = [allocate_node_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
    end
    return state
end

function CoupledSimulation(
        primary::FullPICSimulation,
        secondary::FullPICSimulation;
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(; blend_width = Float64(blend_width)),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        species_map::Vector{Int} = Int[],
        reseed_primary_particles::Bool = false,
        init_fields::Bool = true,
    )
    verify_shared_grid(primary.grid, secondary.grid)
    primary.grid.ndim == secondary.grid.ndim || throw(
        ArgumentError("Spatial dimension mismatch: primary FullPIC has ND=$(primary.grid.ndim), secondary has ND=$(secondary.grid.ndim).")
    )
    validate_coupling_config(config)
    smap = _validate_pic_species_map(primary.species, secondary.species, species_map)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = config.blend_width) :
        region
    bridge = unit_bridge === nothing ?
        build_unit_bridge(primary.units, secondary.units; primary_kind = :pic, secondary_kind = :pic) :
        unit_bridge
    state = FullPICFullPICAdapterState{AMReX.JlMultiFabAllocated}(
        AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[],
        smap,
        reseed_primary_particles,
    )
    sim = CoupledSimulation{typeof(primary), typeof(secondary), typeof(reg.shapes), FullPICFullPICAdapterState{AMReX.JlMultiFabAllocated}}(
        primary, secondary, reg, config, bridge,
        AMReX.JlMultiFabAllocated[], FullPICTimeSnapshot{AMReX.JlMultiFabAllocated}(), state,
        primary.time, primary.step, TimerOutput("LingXiaoCoupling"),
    )
    levs = active_coupling_levels(primary.grid, config)
    mark_coupling_region!(
        coupling_region_mask(sim), secondary.grid.cell_status, primary.grid, reg;
        levels = levs,
    )
    _mark_pic_node_region!(secondary.grid, reg; levels = levs)
    _ensure_sdf_weights!(sim.sdf_weights, primary.grid, reg)
    if init_fields
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    end
    return sim
end

function _copy_fullpic_B_lev!(
        dst_B::AMReX.JlMultiFab,
        pri::FullPICSimulation,
        sec::FullPICSimulation,
        cs_mf::AMReX.JliMultiFab,
        snap::FullPICTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    )
    L = lev + 1
    nlev = n_levels(pri.grid)
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.center_B_t0) == nlev
    src1 = pri.center_B[L]
    src0 = has_snap ? snap.center_B_t0[L] : src1
    has_p_b0 = pri.b0 !== nothing
    has_s_b0 = sec.b0 !== nothing
    pb0_mf = has_p_b0 ? pri.b0.center_B0[L] : src1
    sb0_mf = has_s_b0 ? sec.b0.center_B0[L] : dst_B
    s_B = bridge.s_B
    sp = (!overwrite_all && cfg.sponge_rate > 0.0) ? cfg.sponge_rate : 0.0
    use_sp = sp > 0.0
    om_sp = 1.0 - sp

    AMReX.each_fab(dst_B) do mfi, vbx, d_a
        s1_a = AMReX.array4(src1, mfi)
        s0_a = has_snap ? AMReX.array4(src0, mfi) : s1_a
        cs_a = AMReX.iarray4(cs_mf, mfi)
        pb0_a = has_p_b0 ? AMReX.array4(pb0_mf, mfi) : s1_a
        sb0_a = has_s_b0 ? AMReX.array4(sb0_mf, mfi) : d_a
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            st = cs_a[i, j, k, 1]
            if overwrite_all || !Bit.is_kinetic_active(st)
                for c in 1:3
                    bt = _hf_lerp(s0_a[i, j, k, c], s1_a[i, j, k, c], t_frac, has_snap)
                    has_p_b0 && (bt += pb0_a[i, j, k, c])
                    bs = bt * s_B
                    has_s_b0 && (bs -= sb0_a[i, j, k, c])
                    if use_sp && Bit.is_kinetic_buffer(st)
                        d_a[i, j, k, c] = om_sp * d_a[i, j, k, c] + sp * bs
                    else
                        d_a[i, j, k, c] = bs
                    end
                end
            end
        end
    end
    return nothing
end

function _copy_fullpic_E_lev!(
        dst_E::AMReX.JlMultiFab,
        pri::FullPICSimulation,
        ns_mf::AMReX.JliMultiFab,
        snap::FullPICTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    )
    L = lev + 1
    nlev = n_levels(pri.grid)
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.node_E_t0) == nlev
    src1 = pri.node_E[L]
    src0 = has_snap ? snap.node_E_t0[L] : src1
    s_E = bridge.s_E
    sp = (!overwrite_all && cfg.sponge_rate > 0.0) ? cfg.sponge_rate : 0.0
    use_sp = sp > 0.0
    om_sp = 1.0 - sp

    AMReX.each_fab(dst_E) do mfi, vbx, d_a
        s1_a = AMReX.array4(src1, mfi)
        s0_a = has_snap ? AMReX.array4(src0, mfi) : s1_a
        ns_a = AMReX.iarray4(ns_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            st = ns_a[i, j, k, 1]
            if overwrite_all || !Bit.is_kinetic_active(st)
                for c in 1:3
                    ev = _hf_lerp(s0_a[i, j, k, c], s1_a[i, j, k, c], t_frac, has_snap) * s_E
                    if use_sp && Bit.is_kinetic_buffer(st)
                        d_a[i, j, k, c] = om_sp * d_a[i, j, k, c] + sp * ev
                    else
                        d_a[i, j, k, c] = ev
                    end
                end
            end
        end
    end
    return nothing
end

function sync_fluid_to_kinetic_fields!(
        sim::CoupledSimulation{<:FullPICSimulation, <:FullPICSimulation},
        t_frac::Real = 1.0;
        overwrite_all::Bool = false,
    )
    @timeit sim.timer "sync_fullpic_to_fullpic_fields!" begin
        pri = sim.primary
        sec = sim.secondary
        pgrid = sec.grid
        cs_levels = coupling_region_mask(sim)
        tf = Float64(t_frac)
        for lev in active_coupling_levels(pgrid, sim.config)
            L = lev + 1
            _copy_fullpic_B_lev!(sec.center_B[L], pri, sec, cs_levels[L], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, overwrite_all)
            _copy_fullpic_E_lev!(sec.node_E[L], pri, pgrid.node_status[L], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, overwrite_all)
            AMReX.fill_boundary!(sec.center_B[L], AMReX.geometry(pgrid, lev))
            average_center_to_node!(sec.center_B[L], sec.node_B[L]; is_fake_2d = pgrid.is_fake_2d)
            apply_node_B_bc!(sec, lev, sec.node_B[L]; clamp_lev_boundary = (lev == 0))
            apply_node_E_bc!(pgrid, lev, sec.node_E[L], sec.field_bc; time = sec.time, clamp_lev_boundary = (lev == 0))
        end
    end
    return sim
end

function _fill_pic_seed_from_node_plasma!(
        state,
        src_sim,
        dst_grid::PICGrid,
        s_rho::Float64,
        s_v::Float64,
        s_P::Float64,
        p_s::Int,
        snap_np,
        has_snap::Bool,
        tf::Float64,
    )
    nlev = n_levels(dst_grid)
    k_hi = dst_grid.is_fake_2d ? 0 : 1
    avg_w = dst_grid.is_fake_2d ? 0.25 : 0.125
    for lev in 0:(nlev - 1)
        L = lev + 1
        m1_mf = src_sim.node_plasma[p_s][L]
        m0_mf = has_snap ? snap_np[p_s][L] : m1_mf
        rmf = state.seed_rho[L]
        umf = state.seed_u[L]
        uthmf = state.seed_uth[L]
        AMReX.each_fab(rmf) do mfi, vbx, r_a
            m1_a = AMReX.array4(m1_mf, mfi)
            m0_a = has_snap ? AMReX.array4(m0_mf, mfi) : m1_a
            u_a = AMReX.array4(umf, mfi)
            uth_a = AMReX.array4(uthmf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                rho_p = max(1.0e-30, _hf_lerp(
                    _avg_node_mom_cell(m0_a, i, j, k, iRho_, k_hi, avg_w),
                    _avg_node_mom_cell(m1_a, i, j, k, iRho_, k_hi, avg_w),
                    tf, has_snap,
                ))
                mx = _hf_lerp(_avg_node_mom_cell(m0_a, i, j, k, iMx_, k_hi, avg_w), _avg_node_mom_cell(m1_a, i, j, k, iMx_, k_hi, avg_w), tf, has_snap)
                my = _hf_lerp(_avg_node_mom_cell(m0_a, i, j, k, iMy_, k_hi, avg_w), _avg_node_mom_cell(m1_a, i, j, k, iMy_, k_hi, avg_w), tf, has_snap)
                mz = _hf_lerp(_avg_node_mom_cell(m0_a, i, j, k, iMz_, k_hi, avg_w), _avg_node_mom_cell(m1_a, i, j, k, iMz_, k_hi, avg_w), tf, has_snap)
                ux = mx / rho_p
                uy = my / rho_p
                uz = mz / rho_p
                rho_s = max(1.0e-30, rho_p * s_rho)
                r_a[i, j, k, 1] = rho_s
                u_a[i, j, k, 1] = ux * s_v
                u_a[i, j, k, 2] = uy * s_v
                u_a[i, j, k, 3] = uz * s_v
                pxx = max(1.0e-12, _hf_lerp(_avg_node_mom_cell(m0_a, i, j, k, iPxx_, k_hi, avg_w), _avg_node_mom_cell(m1_a, i, j, k, iPxx_, k_hi, avg_w), tf, has_snap) - mx * ux)
                pyy = max(1.0e-12, _hf_lerp(_avg_node_mom_cell(m0_a, i, j, k, iPyy_, k_hi, avg_w), _avg_node_mom_cell(m1_a, i, j, k, iPyy_, k_hi, avg_w), tf, has_snap) - my * uy)
                pzz = max(1.0e-12, _hf_lerp(_avg_node_mom_cell(m0_a, i, j, k, iPzz_, k_hi, avg_w), _avg_node_mom_cell(m1_a, i, j, k, iPzz_, k_hi, avg_w), tf, has_snap) - mz * uz)
                vth_x = sqrt(max(1.0e-12, pxx * s_P) / rho_s)
                vth_y = sqrt(max(1.0e-12, pyy * s_P) / rho_s)
                vth_z = sqrt(max(1.0e-12, pzz * s_P) / rho_s)
                uth_a[i, j, k, 1] = vth_x
                uth_a[i, j, k, 2] = vth_y
                uth_a[i, j, k, 3] = vth_z
            end
        end
    end
    return nothing
end

function sync_fluid_to_kinetic_state!(
        sim::CoupledSimulation{<:FullPICSimulation, <:FullPICSimulation},
        t_frac::Real = 1.0;
        mode::Symbol = :buffer,
    )
    pri = sim.primary
    sec = sim.secondary
    pgrid = sec.grid
    state = sim.adapter_state
    cfg = sim.config
    bridge = sim.unit_bridge
    nlev = n_levels(pgrid)
    tf = Float64(t_frac)
    has_snap = sim.snapshot.valid && cfg.time_interp_mhd &&
        length(sim.snapshot.node_plasma_t0) == length(pri.species)
    _ensure_ff_pic_seed_buffers!(state, pgrid, nlev)
    if !has_snap
        _pic_sum_moments!(pri)
    end
    for (s, sp) in enumerate(sec.species)
        p_s = state.species_map[s]
        _fill_pic_seed_from_node_plasma!(
            state, pri, pgrid,
            bridge.s_rho, bridge.s_v, bridge.s_P,
            p_s, sim.snapshot.node_plasma_t0, has_snap, tf,
        )
        if mode === :init
            populate_cells_from_arrays!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth,
                st -> Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st);
                weight_scale = 1.0,
            )
        elseif mode === :buffer
            prune_and_refresh_buffer_particles!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth;
                prune_exterior = cfg.prune_exterior_particles,
                refresh_buffer = (cfg.buffer_refresh_interval > 0),
                weight_scale = 1.0,
            )
        elseif mode === :newly_active || mode === :dyn_new
            prune_and_refresh_buffer_particles!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth;
                prune_exterior = cfg.prune_exterior_particles,
                refresh_buffer = false,
                weight_scale = 1.0,
            )
        else
            throw(ArgumentError("Unknown particle sync mode $(repr(mode))."))
        end
    end
    return sim
end

compute_kinetic_dt(sim::CoupledSimulation{<:FullPICSimulation, ImplicitPICSimulation})::Float64 =
    calc_implicit_dt(sim.secondary) * sim.unit_bridge.inv_t
compute_kinetic_dt(sim::CoupledSimulation{<:FullPICSimulation, ExplicitPICSimulation})::Float64 =
    explicit_cfl_dt(sim.secondary) * sim.unit_bridge.inv_t

function advance_kinetic_substep!(
        sim::CoupledSimulation{<:FullPICSimulation, ImplicitPICSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    pri = sim.primary
    sec = sim.secondary
    state = sim.adapter_state
    dt_k = Float64(dt_kin)
    if isempty(sim.region.shapes)
        step_implicit_pic!(sec, dt_k)
        return sim
    end
    _ensure_ff_pic_boundary_E!(state, sec.grid, n_levels(sec.grid))
    tf = Float64(t_frac)
    for lev in active_coupling_levels(sec.grid, sim.config)
        L = lev + 1
        _copy_fullpic_E_lev!(state.boundary_E_theta[L], pri, sec.grid.node_status[L], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, true)
        apply_node_E_bc!(sec.grid, lev, state.boundary_E_theta[L], sec.field_bc; time = sec.time, clamp_lev_boundary = (lev == 0))
    end
    cs_levels = coupling_region_mask(sim)
    pin_cb = (psim, mf, lev, _, kind) -> begin
        if kind === :B
            _copy_fullpic_B_lev!(mf, pri, psim, cs_levels[lev + 1], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, false)
        elseif kind === :E
            _copy_fullpic_E_lev!(mf, pri, psim.grid.node_status[lev + 1], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, false)
        end
        return nothing
    end
    step_implicit_pic!(sec, dt_k; active_only = true, boundary_E_theta = state.boundary_E_theta, boundary_pin_cb = pin_cb)
    return sim
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{<:FullPICSimulation, ExplicitPICSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    pri = sim.primary
    sec = sim.secondary
    dt_k = Float64(dt_kin)
    if isempty(sim.region.shapes)
        step_explicit_pic!(sec, dt_k)
        return sim
    end
    cs_levels = coupling_region_mask(sim)
    tf = Float64(t_frac)
    pin_cb = (psim, mf, lev, _, kind) -> begin
        if kind === :B
            _copy_fullpic_B_lev!(mf, pri, psim, cs_levels[lev + 1], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, false)
        elseif kind === :E
            _copy_fullpic_E_lev!(mf, pri, psim.grid.node_status[lev + 1], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, false)
        end
        return nothing
    end
    step_explicit_pic!(sec, dt_k; boundary_pin_cb = pin_cb)
    return sim
end

function sync_kinetic_to_fluid!(
        sim::CoupledSimulation{<:FullPICSimulation, <:FullPICSimulation};
        alpha::Real = sim.config.feedback_alpha,
    )
    alpha_f = Float64(alpha)
    alpha_f <= 0.0 && return sim
    @timeit sim.timer "sync_fullpic_to_fullpic!" begin
        pri = sim.primary
        sec = sim.secondary
        pgrid = sec.grid
        cs_levels = coupling_region_mask(sim)
        inv_B = sim.unit_bridge.inv_B
        inv_E = sim.unit_bridge.inv_E

        for lev in active_coupling_levels(pgrid, sim.config)
            L = lev + 1
            p_cB = pri.center_B[L]
            s_cB = sec.center_B[L]
            p_nE = pri.node_E[L]
            s_nE = sec.node_E[L]
            cs_mf = cs_levels[L]
            ns_mf = pgrid.node_status[L]
            has_blend = sim.region.blend_width > 0.0 && length(sim.sdf_weights) >= L
            w_mf = has_blend ? sim.sdf_weights[L] : p_cB
            has_p_b0 = pri.b0 !== nothing
            has_s_b0 = sec.b0 !== nothing
            pb0_mf = has_p_b0 ? pri.b0.center_B0[L] : p_cB
            sb0_mf = has_s_b0 ? sec.b0.center_B0[L] : s_cB

            AMReX.each_fab(p_cB) do mfi, vbx, pb_a
                sb_a = AMReX.array4(s_cB, mfi)
                cs_a = AMReX.iarray4(cs_mf, mfi)
                w_a = has_blend ? AMReX.array4(w_mf, mfi) : pb_a
                pb0_a = has_p_b0 ? AMReX.array4(pb0_mf, mfi) : pb_a
                sb0_a = has_s_b0 ? AMReX.array4(sb0_mf, mfi) : sb_a
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = cs_a[i, j, k, 1]
                    (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue
                    eff_a = has_blend ? alpha_f * w_a[i, j, k, 1] : alpha_f
                    eff_a > 0.0 || continue
                    om = 1.0 - eff_a
                    for c in 1:3
                        bt = sb_a[i, j, k, c]
                        has_s_b0 && (bt += sb0_a[i, j, k, c])
                        bp = bt * inv_B
                        has_p_b0 && (bp -= pb0_a[i, j, k, c])
                        pb_a[i, j, k, c] = om * pb_a[i, j, k, c] + eff_a * bp
                    end
                end
            end

            AMReX.each_fab(p_nE) do mfi, vbx, pe_a
                se_a = AMReX.array4(s_nE, mfi)
                ns_a = AMReX.iarray4(ns_mf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                om = 1.0 - alpha_f
                @inbounds for k in rz, j in ry, i in rx
                    st = ns_a[i, j, k, 1]
                    Bit.is_kinetic_active(st) || continue
                    for c in 1:3
                        pe_a[i, j, k, c] = om * pe_a[i, j, k, c] + alpha_f * (se_a[i, j, k, c] * inv_E)
                    end
                end
            end

            AMReX.fill_boundary!(p_cB, AMReX.geometry(pgrid, lev))
            average_center_to_node!(p_cB, pri.node_B[L]; is_fake_2d = pgrid.is_fake_2d)
            apply_node_B_bc!(pri, lev, pri.node_B[L]; clamp_lev_boundary = (lev == 0))
            apply_node_E_bc!(pgrid, lev, p_nE, pri.field_bc; time = pri.time, clamp_lev_boundary = (lev == 0))
        end

        if sim.adapter_state.reseed_primary_particles
            _pic_sum_moments!(sec)
            _ensure_ff_pic_seed_buffers!(sim.adapter_state, sec.grid, n_levels(sec.grid))
            inv_b = inv(sim.unit_bridge)
            for (s, p_s) in enumerate(sim.adapter_state.species_map)
                _fill_pic_seed_from_node_plasma!(
                    sim.adapter_state, sec, sec.grid,
                    inv_b.s_rho, inv_b.s_v, inv_b.s_P,
                    s, sec.node_plasma, false, 1.0,
                )
                _prune_active_cells!(pri.species[p_s], pri.grid, cs_levels)
                populate_cells_from_arrays!(
                    pri.species[p_s], sec.grid,
                    sim.adapter_state.seed_rho, sim.adapter_state.seed_u, sim.adapter_state.seed_uth,
                    st -> Bit.is_true_leaf(st) && Bit.is_kinetic_active(st);
                    weight_scale = 1.0,
                )
            end
        end
    end
    return sim
end

function regrid_secondary!(
        sim::CoupledSimulation{<:FullPICSimulation, <:FullPICSimulation},
        ::Real = sim.time,
    )
    sec = sim.secondary
    pgrid = sec.grid
    reallocate_fields!(sec)
    rebuild_status_masks!(pgrid)
    levs = active_coupling_levels(sim.primary.grid, sim.config)
    mark_coupling_region!(
        coupling_region_mask(sim), pgrid.cell_status, sim.primary.grid, sim.region;
        levels = levs,
    )
    _mark_pic_node_region!(pgrid, sim.region; levels = levs)
    _reset_adapter_buffers_after_load!(sim)
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
    sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    return sim
end

# ------------------------------------------------------------------------------
# HybridSimulation <-> HybridSimulation (Homogeneous Hybrid-PIC Coupling)
# ------------------------------------------------------------------------------

function _reset_adapter_buffers_after_load!(
        sim::CoupledSimulation{HybridSimulation, HybridSimulation},
    )
    empty!(sim.adapter_state.seed_rho)
    empty!(sim.adapter_state.seed_u)
    empty!(sim.adapter_state.seed_uth)
    return nothing
end

function _ensure_hh_seed_buffers!(state::HybridHybridAdapterState, pgrid::PICGrid, nlev::Int)
    if length(state.seed_rho) != nlev ||
            AMReX.box_array(state.seed_rho[1]) != AMReX.box_array(pgrid, 0)
        state.seed_rho = [allocate_cell_mf(pgrid, lev, 1, 0) for lev in 0:(nlev - 1)]
        state.seed_u = [allocate_cell_mf(pgrid, lev, 3, 0) for lev in 0:(nlev - 1)]
        state.seed_uth = [allocate_cell_mf(pgrid, lev, 3, 0) for lev in 0:(nlev - 1)]
    end
    return state
end

function CoupledSimulation(
        primary::HybridSimulation,
        secondary::HybridSimulation;
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(; blend_width = Float64(blend_width)),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        species_map::Vector{Int} = Int[],
        reseed_primary_particles::Bool = false,
        init_fields::Bool = true,
    )
    verify_shared_grid(primary.grid, secondary.grid)
    primary.grid.ndim == secondary.grid.ndim || throw(
        ArgumentError("Spatial dimension mismatch: primary Hybrid has ND=$(primary.grid.ndim), secondary has ND=$(secondary.grid.ndim).")
    )
    validate_coupling_config(config)
    smap = _validate_pic_species_map(primary.species, secondary.species, species_map)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = config.blend_width) :
        region
    bridge = unit_bridge === nothing ?
        build_unit_bridge(primary.units, secondary.units; primary_kind = :pic, secondary_kind = :pic) :
        unit_bridge
    state = HybridHybridAdapterState{AMReX.JlMultiFabAllocated}(
        AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[],
        smap,
        reseed_primary_particles,
    )
    sim = CoupledSimulation{HybridSimulation, HybridSimulation, typeof(reg.shapes), HybridHybridAdapterState{AMReX.JlMultiFabAllocated}}(
        primary, secondary, reg, config, bridge,
        AMReX.JlMultiFabAllocated[], HybridTimeSnapshot{AMReX.JlMultiFabAllocated}(), state,
        primary.time, primary.step, TimerOutput("LingXiaoCoupling"),
    )
    levs = active_coupling_levels(primary.grid, config)
    mark_coupling_region!(
        coupling_region_mask(sim), secondary.grid.cell_status, primary.grid, reg;
        levels = levs,
    )
    _mark_pic_node_region!(secondary.grid, reg; levels = levs)
    _ensure_sdf_weights!(sim.sdf_weights, primary.grid, reg)
    if init_fields
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    end
    return sim
end

function _copy_hh_Pe_lev!(
        dst_Pe::AMReX.JlMultiFab,
        pri::HybridSimulation,
        cs_mf::AMReX.JliMultiFab,
        snap::HybridTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    )
    L = lev + 1
    nlev = n_levels(pri.grid)
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.center_Pe_t0) == nlev
    src1 = pri.center_Pe[L]
    src0 = has_snap ? snap.center_Pe_t0[L] : src1
    s_P = bridge.s_P
    sp = (!overwrite_all && cfg.sponge_rate > 0.0) ? cfg.sponge_rate : 0.0
    use_sp = sp > 0.0
    om_sp = 1.0 - sp
    AMReX.each_fab(dst_Pe) do mfi, vbx, d_a
        s1_a = AMReX.array4(src1, mfi)
        s0_a = has_snap ? AMReX.array4(src0, mfi) : s1_a
        cs_a = AMReX.iarray4(cs_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            st = cs_a[i, j, k, 1]
            if overwrite_all || !Bit.is_kinetic_active(st)
                pv = _hf_lerp(s0_a[i, j, k, 1], s1_a[i, j, k, 1], t_frac, has_snap) * s_P
                if use_sp && Bit.is_kinetic_buffer(st)
                    d_a[i, j, k, 1] = om_sp * d_a[i, j, k, 1] + sp * pv
                else
                    d_a[i, j, k, 1] = pv
                end
            end
        end
    end
    return nothing
end

function sync_fluid_to_kinetic_fields!(
        sim::CoupledSimulation{HybridSimulation, HybridSimulation},
        t_frac::Real = 1.0;
        overwrite_all::Bool = false,
    )
    @timeit sim.timer "sync_hybrid_to_hybrid_fields!" begin
        pri = sim.primary
        sec = sim.secondary
        pgrid = sec.grid
        cs_levels = coupling_region_mask(sim)
        tf = Float64(t_frac)
        for lev in active_coupling_levels(pgrid, sim.config)
            L = lev + 1
            _copy_hybrid_B_to_fullpic_lev!(sec.center_B[L], pri, sec, cs_levels[L], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, overwrite_all)
            _copy_hh_Pe_lev!(sec.center_Pe[L], pri, cs_levels[L], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, overwrite_all)
            if sec.solver_cfg.use_electron_pressure_eq && length(sec.center_Pe_state) >= L
                _copy_hh_Pe_lev!(sec.center_Pe_state[L], pri, cs_levels[L], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, overwrite_all)
                apply_pe_zero_gradient_bc!(pgrid, lev, sec.center_Pe_state[L])
            end
            apply_pe_zero_gradient_bc!(pgrid, lev, sec.center_Pe[L])
            AMReX.fill_boundary!(sec.center_B[L], AMReX.geometry(pgrid, lev))
            average_center_to_node!(sec.center_B[L], sec.node_B[L]; is_fake_2d = pgrid.is_fake_2d)
            apply_node_B_bc!(sec, lev, sec.node_B[L]; clamp_lev_boundary = (lev == 0))
            _copy_hybrid_E_to_node_mf!(sec.node_E[L], pri, pgrid, lev, sim.unit_bridge.s_E, overwrite_all)
            apply_node_E_bc!(pgrid, lev, sec.node_E[L], sec.field_bc; time = sec.time, clamp_lev_boundary = (lev == 0))
        end
    end
    return sim
end

function sync_fluid_to_kinetic_state!(
        sim::CoupledSimulation{HybridSimulation, HybridSimulation},
        t_frac::Real = 1.0;
        mode::Symbol = :buffer,
    )
    pri = sim.primary
    sec = sim.secondary
    pgrid = sec.grid
    state = sim.adapter_state
    cfg = sim.config
    bridge = sim.unit_bridge
    nlev = n_levels(pgrid)
    tf = Float64(t_frac)
    has_snap = sim.snapshot.valid && cfg.time_interp_mhd && length(sim.snapshot.node_plasma_t0) == nlev
    _ensure_hh_seed_buffers!(state, pgrid, nlev)
    if !has_snap || mode === :init
        _pic_sum_moments!(pri)
    end
    use_snap_s = has_snap && length(pri.species) == 1
    itot_p = length(pri.node_plasma)
    for (s, sp) in enumerate(sec.species)
        p_s = state.species_map[s]
        src_idx = use_snap_s ? itot_p : ((1 <= p_s <= itot_p - 1) ? p_s : itot_p)
        snap_vec = use_snap_s ? fill(sim.snapshot.node_plasma_t0, src_idx) : pri.node_plasma
        _fill_pic_seed_from_node_plasma!(
            state, pri, pgrid,
            bridge.s_rho, bridge.s_v, bridge.s_P,
            src_idx, snap_vec, use_snap_s, tf,
        )
        if mode === :init
            populate_cells_from_arrays!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth,
                st -> Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st);
                weight_scale = 1.0,
            )
        elseif mode === :buffer
            prune_and_refresh_buffer_particles!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth;
                prune_exterior = cfg.prune_exterior_particles,
                refresh_buffer = (cfg.buffer_refresh_interval > 0),
                weight_scale = 1.0,
            )
        elseif mode === :newly_active || mode === :dyn_new
            prune_and_refresh_buffer_particles!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth;
                prune_exterior = cfg.prune_exterior_particles,
                refresh_buffer = false,
                weight_scale = 1.0,
            )
        else
            throw(ArgumentError("Unknown particle sync mode $(repr(mode))."))
        end
    end
    return sim
end

function compute_kinetic_dt(sim::CoupledSimulation{HybridSimulation, HybridSimulation})::Float64
    dt_h, _ = calc_hybrid_dt_and_subcycle(sim.secondary)
    return dt_h * sim.unit_bridge.inv_t
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{HybridSimulation, HybridSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    pri = sim.primary
    sec = sim.secondary
    dt_k = Float64(dt_kin)
    if isempty(sim.region.shapes)
        step_hybrid!(sec, dt_k)
        return sim
    end
    cs_levels = coupling_region_mask(sim)
    tf = Float64(t_frac)
    pin_cb = (hsim, mf, lev, _, kind) -> begin
        if kind === :B
            _copy_hybrid_B_to_fullpic_lev!(mf, pri, hsim, cs_levels[lev + 1], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, false)
        elseif kind === :E
            _copy_hybrid_E_to_node_mf!(mf, pri, hsim.grid, lev, sim.unit_bridge.s_E, false)
        end
        return nothing
    end
    step_hybrid!(sec, dt_k; boundary_pin_cb = pin_cb)
    sync_fluid_to_kinetic_fields!(sim, tf; overwrite_all = false)
    return sim
end

function sync_kinetic_to_fluid!(
        sim::CoupledSimulation{HybridSimulation, HybridSimulation};
        alpha::Real = sim.config.feedback_alpha,
    )
    alpha_f = Float64(alpha)
    alpha_f <= 0.0 && return sim
    @timeit sim.timer "sync_hybrid_to_hybrid!" begin
        pri = sim.primary
        sec = sim.secondary
        pgrid = pri.grid
        cs_levels = coupling_region_mask(sim)
        inv_B = sim.unit_bridge.inv_B
        inv_P = sim.unit_bridge.inv_P

        for lev in active_coupling_levels(pgrid, sim.config)
            L = lev + 1
            p_cB = pri.center_B[L]
            s_cB = sec.center_B[L]
            p_pe = pri.center_Pe[L]
            s_pe = sec.center_Pe[L]
            use_pe_eq = pri.solver_cfg.use_electron_pressure_eq && length(pri.center_Pe_state) >= L
            p_pe_s = use_pe_eq ? pri.center_Pe_state[L] : p_pe
            cs_mf = cs_levels[L]
            has_blend = sim.region.blend_width > 0.0 && length(sim.sdf_weights) >= L
            w_mf = has_blend ? sim.sdf_weights[L] : p_cB
            has_p_b0 = pri.b0 !== nothing
            has_s_b0 = sec.b0 !== nothing
            pb0_mf = has_p_b0 ? pri.b0.center_B0[L] : p_cB
            sb0_mf = has_s_b0 ? sec.b0.center_B0[L] : s_cB

            AMReX.each_fab(p_cB) do mfi, vbx, pb_a
                sb_a = AMReX.array4(s_cB, mfi)
                ppe_a = AMReX.array4(p_pe, mfi)
                spe_a = AMReX.array4(s_pe, mfi)
                ppes_a = AMReX.array4(p_pe_s, mfi)
                cs_a = AMReX.iarray4(cs_mf, mfi)
                w_a = has_blend ? AMReX.array4(w_mf, mfi) : pb_a
                pb0_a = has_p_b0 ? AMReX.array4(pb0_mf, mfi) : pb_a
                sb0_a = has_s_b0 ? AMReX.array4(sb0_mf, mfi) : sb_a
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = cs_a[i, j, k, 1]
                    (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue
                    eff_a = has_blend ? alpha_f * w_a[i, j, k, 1] : alpha_f
                    eff_a > 0.0 || continue
                    om = 1.0 - eff_a
                    for c in 1:3
                        bt = sb_a[i, j, k, c]
                        has_s_b0 && (bt += sb0_a[i, j, k, c])
                        bp = bt * inv_B
                        has_p_b0 && (bp -= pb0_a[i, j, k, c])
                        pb_a[i, j, k, c] = om * pb_a[i, j, k, c] + eff_a * bp
                    end
                    pe_blended = om * ppe_a[i, j, k, 1] + eff_a * (spe_a[i, j, k, 1] * inv_P)
                    ppe_a[i, j, k, 1] = pe_blended
                    use_pe_eq && (ppes_a[i, j, k, 1] = pe_blended)
                end
            end
            AMReX.fill_boundary!(p_cB, AMReX.geometry(pgrid, lev))
            average_center_to_node!(p_cB, pri.node_B[L]; is_fake_2d = pgrid.is_fake_2d)
            apply_node_B_bc!(pri, lev, pri.node_B[L]; clamp_lev_boundary = (lev == 0))
            apply_pe_zero_gradient_bc!(pgrid, lev, p_pe)
            use_pe_eq && apply_pe_zero_gradient_bc!(pgrid, lev, p_pe_s)
        end

        if sim.adapter_state.reseed_primary_particles
            _pic_sum_moments!(sec)
            _ensure_hh_seed_buffers!(sim.adapter_state, sec.grid, n_levels(sec.grid))
            inv_b = inv(sim.unit_bridge)
            itot_s = length(sec.node_plasma)
            for (s, p_s) in enumerate(sim.adapter_state.species_map)
                src_idx = (1 <= s <= itot_s - 1) ? s : itot_s
                _fill_pic_seed_from_node_plasma!(
                    sim.adapter_state, sec, sec.grid,
                    inv_b.s_rho, inv_b.s_v, inv_b.s_P,
                    src_idx, sec.node_plasma, false, 1.0,
                )
                _prune_active_cells!(pri.species[p_s], pri.grid, cs_levels)
                populate_cells_from_arrays!(
                    pri.species[p_s], sec.grid,
                    sim.adapter_state.seed_rho, sim.adapter_state.seed_u, sim.adapter_state.seed_uth,
                    st -> Bit.is_true_leaf(st) && Bit.is_kinetic_active(st);
                    weight_scale = 1.0,
                )
            end
        end
    end
    return sim
end

function regrid_secondary!(
        sim::CoupledSimulation{HybridSimulation, HybridSimulation},
        ::Real = sim.time,
    )
    sec = sim.secondary
    pgrid = sec.grid
    reallocate_fields!(sec)
    rebuild_status_masks!(pgrid)
    levs = active_coupling_levels(sim.primary.grid, sim.config)
    mark_coupling_region!(
        coupling_region_mask(sim), pgrid.cell_status, sim.primary.grid, sim.region;
        levels = levs,
    )
    _mark_pic_node_region!(pgrid, sim.region; levels = levs)
    _reset_adapter_buffers_after_load!(sim)
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
    sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    return sim
end
