# ==============================================================================
# Kinetic <-> Kinetic Shared-AmrCore Infrastructure & Hybrid <-> Full-PIC Coupling
# (Milestone 3C)
# ==============================================================================

"""
    _allocate_owned_region_mask(g::AbstractAMReXGrid) -> Vector{AMReX.JliMultiFabAllocated}

Allocate a coupling-owned per-level `iMultiFab` carrying `Bit.iTrueCell_ | Bit.iLeafCell_`
on valid cells (and `iKineticActive_` / `iKineticBuffer_` bits managed by `LingXiaoCoupling`),
for primary solvers whose grid has no `cell_status` (e.g., `LingXiaoBoltzX.DGGrid` and
`LingXiaoHermite.HermiteGrid`).
"""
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
    # Mark cells covered by a finer level with Bit.iRefined_ so is_true_leaf becomes false.
    if nlev > 1
        LingXiaoBase.mark_refined_cells!(mask, g; mark_neighbours = false)
    end
    return mask
end

# ------------------------------------------------------------------------------
# HybridSimulation Primary-Solver Hooks & Time Snapshot
# ------------------------------------------------------------------------------

"""
    HybridTimeSnapshot

Temporal interpolation snapshot holding `center_B`, `center_Pe`, and total ion
`node_plasma` from a primary `HybridSimulation` at `t0`.
"""
mutable struct HybridTimeSnapshot
    center_B_t0::Vector{AMReX.JlMultiFabAllocated}
    center_Pe_t0::Vector{AMReX.JlMultiFabAllocated}
    node_plasma_t0::Vector{AMReX.JlMultiFabAllocated}
    t0::Float64
    t1::Float64
    valid::Bool
end

HybridTimeSnapshot() = HybridTimeSnapshot(
    AMReX.JlMultiFabAllocated[],
    AMReX.JlMultiFabAllocated[],
    AMReX.JlMultiFabAllocated[],
    0.0, 0.0, false,
)

function invalidate_snapshot!(snap::HybridTimeSnapshot)
    snap.valid = false
    return snap
end

function advance_primary!(primary::HybridSimulation, dt::Float64)
    return step_hybrid!(primary, dt)
end

function post_advance_primary!(primary::HybridSimulation, ::Float64)
    return primary
end

function snapshot_primary_state!(snap::HybridTimeSnapshot, primary::HybridSimulation)
    pgrid = primary.grid
    nlev = n_levels(pgrid)
    if length(snap.center_B_t0) != nlev ||
            AMReX.box_array(snap.center_B_t0[1]) != AMReX.box_array(pgrid, 0)
        snap.center_B_t0 = [allocate_cell_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
        snap.center_Pe_t0 = [allocate_cell_mf(pgrid, lev, 1) for lev in 0:(nlev - 1)]
        snap.node_plasma_t0 = [allocate_node_mf(pgrid, lev, 14) for lev in 0:(nlev - 1)]
    end
    for lev in 0:(nlev - 1)
        L = lev + 1
        AMReX.copy_from!(snap.center_B_t0[L], primary.center_B[L], 0, 0, 3, 1)
        AMReX.copy_from!(snap.center_Pe_t0[L], primary.center_Pe[L], 0, 0, 1, 1)
        AMReX.copy_from!(snap.node_plasma_t0[L], primary.node_plasma[end][L], 0, 0, 14, 1)
    end
    snap.t0 = primary.time
    snap.t1 = primary.time
    snap.valid = true
    return snap
end

function set_snapshot_t1!(snap::HybridTimeSnapshot, t1::Float64)
    snap.t1 = t1
    return snap
end

function primary_regrid!(primary::HybridSimulation, ::Float64)
    return LingXiaoPIC.regrid_pic!(primary; load_balance = false)
end

function _save_primary_checkpoint!(primary::HybridSimulation, dir::AbstractString)
    return LingXiaoPIC.save_checkpoint!(primary, dir)
end

function _load_primary_checkpoint!(primary::HybridSimulation, dir::AbstractString)
    return LingXiaoPIC.load_checkpoint!(primary, dir)
end

# ------------------------------------------------------------------------------
# HybridSimulation <-> FullPIC (ImplicitPICSimulation / ExplicitPICSimulation)
# ------------------------------------------------------------------------------

"""
    HybridFullPicAdapterState

Adapter scratch state for shared-`AMReX.AmrCore` `HybridSimulation <-> FullPIC` coupling.
"""
mutable struct HybridFullPicAdapterState
    seed_rho::Vector{AMReX.JlMultiFabAllocated}
    seed_u::Vector{AMReX.JlMultiFabAllocated}
    seed_uth::Vector{AMReX.JlMultiFabAllocated}
    boundary_E_theta::Vector{AMReX.JlMultiFabAllocated}
    ion_frac::Float64
    elec_frac::Float64
end

function _build_hybrid_fullpic_adapter(fullpic::FullPICSimulation)::HybridFullPicAdapterState
    m_i = 0.0
    m_e = 0.0
    for sp in fullpic.species
        cfg = sp.config
        if cfg.charge >= 0.0
            m_i += max(0.0, cfg.mass * cfg.density)
        else
            m_e += max(0.0, cfg.mass * cfg.density)
        end
    end
    m_tot = m_i + m_e
    ion_f = m_tot > 0.0 ? m_i / m_tot : 1.0
    elec_f = m_tot > 0.0 ? m_e / m_tot : 0.0
    return HybridFullPicAdapterState(
        AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[],
        ion_f,
        elec_f,
    )
end

function _reset_adapter_buffers_after_load!(sim::CoupledSimulation{HybridSimulation, <:FullPICSimulation})
    empty!(sim.adapter_state.seed_rho)
    empty!(sim.adapter_state.seed_u)
    empty!(sim.adapter_state.seed_uth)
    empty!(sim.adapter_state.boundary_E_theta)
    return nothing
end

function _ensure_hf_seed_buffers!(state::HybridFullPicAdapterState, pgrid::PICGrid, nlev::Int)
    if length(state.seed_rho) != nlev ||
            AMReX.box_array(state.seed_rho[1]) != AMReX.box_array(pgrid, 0)
        state.seed_rho = [allocate_cell_mf(pgrid, lev, 1, 0) for lev in 0:(nlev - 1)]
        state.seed_u = [allocate_cell_mf(pgrid, lev, 3, 0) for lev in 0:(nlev - 1)]
        state.seed_uth = [allocate_cell_mf(pgrid, lev, 3, 0) for lev in 0:(nlev - 1)]
    end
    return state
end

function _ensure_hf_boundary_E!(state::HybridFullPicAdapterState, pgrid::PICGrid, nlev::Int)
    if length(state.boundary_E_theta) != nlev ||
            AMReX.box_array(state.boundary_E_theta[1]) != AMReX.node_box_array(pgrid, 0)
        state.boundary_E_theta = [allocate_node_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
    end
    return state
end

function CoupledSimulation(
        hybrid::HybridSimulation,
        fullpic::FullPICSimulation;
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(; blend_width = Float64(blend_width)),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        init_fields::Bool = true,
    )
    verify_shared_grid(hybrid.grid, fullpic.grid)
    hybrid.grid.ndim == fullpic.grid.ndim || throw(
        ArgumentError("Spatial dimension mismatch: Hybrid has ND=$(hybrid.grid.ndim), FullPIC has ND=$(fullpic.grid.ndim).")
    )
    validate_coupling_config(config)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = config.blend_width) :
        region
    bridge = unit_bridge === nothing ?
        build_unit_bridge(hybrid.units, fullpic.units; primary_kind = :pic, secondary_kind = :pic) :
        unit_bridge
    state = _build_hybrid_fullpic_adapter(fullpic)
    sim = CoupledSimulation{typeof(hybrid), typeof(fullpic), typeof(reg.shapes), HybridFullPicAdapterState}(
        hybrid, fullpic, reg, config, bridge,
        AMReX.JlMultiFabAllocated[], HybridTimeSnapshot(), state,
        hybrid.time, hybrid.step, TimerOutput("LingXiaoCoupling"),
    )
    levs = active_coupling_levels(hybrid.grid, config)
    mark_coupling_region!(
        coupling_region_mask(sim), fullpic.grid.cell_status, hybrid.grid, reg;
        levels = levs,
    )
    _mark_pic_node_region!(fullpic.grid, reg; levels = levs)
    _ensure_sdf_weights!(sim.sdf_weights, hybrid.grid, reg)
    if init_fields
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    end
    return sim
end

@inline function _hf_lerp(a0::Float64, a1::Float64, t_frac::Float64, has_snap::Bool)::Float64
    return has_snap ? ((1.0 - t_frac) * a0 + t_frac * a1) : a1
end

function _copy_hybrid_B_to_fullpic_lev!(
        dst_B::AMReX.JlMultiFab,
        hybrid::HybridSimulation,
        fullpic::FullPICSimulation,
        cs_mf::AMReX.JliMultiFab,
        snap::HybridTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    )
    L = lev + 1
    nlev = n_levels(hybrid.grid)
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.center_B_t0) == nlev
    src1 = hybrid.center_B[L]
    src0 = has_snap ? snap.center_B_t0[L] : src1
    has_h_b0 = hybrid.b0 !== nothing
    has_f_b0 = fullpic.b0 !== nothing
    hb0_mf = has_h_b0 ? hybrid.b0.center_B0[L] : src1
    fb0_mf = has_f_b0 ? fullpic.b0.center_B0[L] : dst_B
    s_B = bridge.s_B

    AMReX.each_fab(dst_B) do mfi, vbx, d_a
        s1_a = AMReX.array4(src1, mfi)
        s0_a = has_snap ? AMReX.array4(src0, mfi) : s1_a
        cs_a = AMReX.iarray4(cs_mf, mfi)
        hb0_a = has_h_b0 ? AMReX.array4(hb0_mf, mfi) : s1_a
        fb0_a = has_f_b0 ? AMReX.array4(fb0_mf, mfi) : d_a
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            (overwrite_all || !Bit.is_kinetic_active(cs_a[i, j, k, 1])) || continue
            for c in 1:3
                bh = _hf_lerp(s0_a[i, j, k, c], s1_a[i, j, k, c], t_frac, has_snap)
                has_h_b0 && (bh += hb0_a[i, j, k, c])
                bf = bh * s_B
                has_f_b0 && (bf -= fb0_a[i, j, k, c])
                d_a[i, j, k, c] = bf
            end
        end
    end
    AMReX.fill_boundary!(dst_B, AMReX.geometry(fullpic.grid, lev))
    return nothing
end

function _copy_hybrid_E_to_node_mf!(
        dst_E::AMReX.JlMultiFab,
        hybrid::HybridSimulation,
        pgrid::PICGrid,
        lev::Int,
        s_E::Float64,
        overwrite_all::Bool,
    )
    L = lev + 1
    src_E = hybrid.node_E[L]
    ns = pgrid.node_status[L]
    AMReX.each_fab(dst_E) do mfi, vbx, d_a
        s_a = AMReX.array4(src_E, mfi)
        ns_a = AMReX.iarray4(ns, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            (overwrite_all || !Bit.is_kinetic_active(ns_a[i, j, k, 1])) || continue
            for c in 1:3
                d_a[i, j, k, c] = s_a[i, j, k, c] * s_E
            end
        end
    end
    AMReX.fill_boundary!(dst_E, AMReX.geometry(pgrid, lev))
    return nothing
end

function sync_fluid_to_kinetic_fields!(
        sim::CoupledSimulation{HybridSimulation, <:FullPICSimulation},
        t_frac::Real = 1.0;
        overwrite_all::Bool = false,
    )
    @timeit sim.timer "sync_hybrid_to_fullpic_fields!" begin
        hybrid = sim.primary
        fullpic = sim.secondary
        pgrid = fullpic.grid
        cs_levels = coupling_region_mask(sim)
        tf = Float64(t_frac)
        for lev in active_coupling_levels(pgrid, sim.config)
            L = lev + 1
            _copy_hybrid_B_to_fullpic_lev!(
                fullpic.center_B[L], hybrid, fullpic, cs_levels[L],
                sim.snapshot, sim.unit_bridge, sim.config, lev, tf, overwrite_all,
            )
            average_center_to_node!(fullpic.center_B[L], fullpic.node_B[L]; is_fake_2d = pgrid.is_fake_2d)
            apply_node_B_bc!(fullpic, lev, fullpic.node_B[L]; clamp_lev_boundary = (lev == 0))
            _copy_hybrid_E_to_node_mf!(
                fullpic.node_E[L], hybrid, pgrid, lev, sim.unit_bridge.s_E, overwrite_all,
            )
        end
    end
    return sim
end

function _avg_node_mom_cell(m_a, i::Int, j::Int, k::Int, c::Int, k_hi::Int, avg_w::Float64)::Float64
    s = 0.0
    @inbounds for dk in 0:k_hi, dj in 0:1, di in 0:1
        s += m_a[i + di, j + dj, k + dk, c]
    end
    return s * avg_w
end

function sync_fluid_to_kinetic_state!(
        sim::CoupledSimulation{HybridSimulation, <:FullPICSimulation},
        t_frac::Real = 1.0;
        mode::Symbol = :buffer,
    )
    hybrid = sim.primary
    fullpic = sim.secondary
    pgrid = fullpic.grid
    state = sim.adapter_state
    cfg = sim.config
    bridge = sim.unit_bridge
    nlev = n_levels(pgrid)
    tf = Float64(t_frac)
    has_snap = sim.snapshot.valid && cfg.time_interp_mhd && length(sim.snapshot.node_plasma_t0) == nlev
    k_hi = pgrid.is_fake_2d ? 0 : 1
    avg_w = pgrid.is_fake_2d ? 0.25 : 0.125

    _ensure_hf_seed_buffers!(state, pgrid, nlev)
    s_rho = bridge.s_rho
    s_v = bridge.s_v
    s_P = bridge.s_P
    m_i_tot = max(1.0e-30, state.ion_frac)
    m_e_tot = max(1.0e-30, state.elec_frac)

    for (sidx, sp) in enumerate(fullpic.species)
        sp_cfg = sp.config
        is_ion = sp_cfg.charge >= 0.0
        for lev in 0:(nlev - 1)
            L = lev + 1
            m1_mf = hybrid.node_plasma[end][L]
            m0_mf = has_snap ? sim.snapshot.node_plasma_t0[L] : m1_mf
            pe1_mf = hybrid.center_Pe[L]
            pe0_mf = has_snap ? sim.snapshot.center_Pe_t0[L] : pe1_mf
            rmf = state.seed_rho[L]
            umf = state.seed_u[L]
            uthmf = state.seed_uth[L]
            AMReX.each_fab(rmf) do mfi, vbx, r_a
                m1_a = AMReX.array4(m1_mf, mfi)
                m0_a = has_snap ? AMReX.array4(m0_mf, mfi) : m1_a
                pe1_a = AMReX.array4(pe1_mf, mfi)
                pe0_a = has_snap ? AMReX.array4(pe0_mf, mfi) : pe1_a
                u_a = AMReX.array4(umf, mfi)
                uth_a = AMReX.array4(uthmf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    rho_h = max(1.0e-30, _hf_lerp(
                        _avg_node_mom_cell(m0_a, i, j, k, iRho_, k_hi, avg_w),
                        _avg_node_mom_cell(m1_a, i, j, k, iRho_, k_hi, avg_w),
                        tf, has_snap,
                    ))
                    mx_h = _hf_lerp(
                        _avg_node_mom_cell(m0_a, i, j, k, iMx_, k_hi, avg_w),
                        _avg_node_mom_cell(m1_a, i, j, k, iMx_, k_hi, avg_w),
                        tf, has_snap,
                    )
                    my_h = _hf_lerp(
                        _avg_node_mom_cell(m0_a, i, j, k, iMy_, k_hi, avg_w),
                        _avg_node_mom_cell(m1_a, i, j, k, iMy_, k_hi, avg_w),
                        tf, has_snap,
                    )
                    mz_h = _hf_lerp(
                        _avg_node_mom_cell(m0_a, i, j, k, iMz_, k_hi, avg_w),
                        _avg_node_mom_cell(m1_a, i, j, k, iMz_, k_hi, avg_w),
                        tf, has_snap,
                    )
                    ux_h = mx_h / rho_h
                    uy_h = my_h / rho_h
                    uz_h = mz_h / rho_h
                    u_a[i, j, k, 1] = ux_h * s_v
                    u_a[i, j, k, 2] = uy_h * s_v
                    u_a[i, j, k, 3] = uz_h * s_v

                    if is_ion
                        rho_s = max(1.0e-30, rho_h * s_rho)
                        r_a[i, j, k, 1] = rho_s
                        pxx_h = max(1.0e-12, _hf_lerp(
                            _avg_node_mom_cell(m0_a, i, j, k, iPxx_, k_hi, avg_w),
                            _avg_node_mom_cell(m1_a, i, j, k, iPxx_, k_hi, avg_w),
                            tf, has_snap,
                        ) - mx_h * ux_h)
                        pyy_h = max(1.0e-12, _hf_lerp(
                            _avg_node_mom_cell(m0_a, i, j, k, iPyy_, k_hi, avg_w),
                            _avg_node_mom_cell(m1_a, i, j, k, iPyy_, k_hi, avg_w),
                            tf, has_snap,
                        ) - my_h * uy_h)
                        pzz_h = max(1.0e-12, _hf_lerp(
                            _avg_node_mom_cell(m0_a, i, j, k, iPzz_, k_hi, avg_w),
                            _avg_node_mom_cell(m1_a, i, j, k, iPzz_, k_hi, avg_w),
                            tf, has_snap,
                        ) - mz_h * uz_h)
                        p_iso = max(1.0e-12, (pxx_h + pyy_h + pzz_h) / 3.0) * s_P
                        vth = sqrt(p_iso / rho_s)
                        uth_a[i, j, k, 1] = vth
                        uth_a[i, j, k, 2] = vth
                        uth_a[i, j, k, 3] = vth
                    else
                        rho_e = max(1.0e-30, rho_h * (m_e_tot / m_i_tot) * s_rho)
                        pe_h = max(1.0e-12, _hf_lerp(pe0_a[i, j, k, 1], pe1_a[i, j, k, 1], tf, has_snap)) * s_P
                        r_a[i, j, k, 1] = rho_e
                        vthe = sqrt(pe_h / rho_e)
                        uth_a[i, j, k, 1] = vthe
                        uth_a[i, j, k, 2] = vthe
                        uth_a[i, j, k, 3] = vthe
                    end
                end
            end
        end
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
        _ = sidx
    end
    return sim
end

function compute_kinetic_dt(sim::CoupledSimulation{HybridSimulation, ImplicitPICSimulation})::Float64
    return calc_implicit_dt(sim.secondary) * sim.unit_bridge.inv_t
end

function compute_kinetic_dt(sim::CoupledSimulation{HybridSimulation, ExplicitPICSimulation})::Float64
    return explicit_cfl_dt(sim.secondary) * sim.unit_bridge.inv_t
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{HybridSimulation, ImplicitPICSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    hybrid = sim.primary
    fullpic = sim.secondary
    state = sim.adapter_state
    dt_k = Float64(dt_kin)
    if isempty(sim.region.shapes)
        step_implicit_pic!(fullpic, dt_k)
        return sim
    end
    _ensure_hf_boundary_E!(state, fullpic.grid, n_levels(fullpic.grid))
    cs_levels = coupling_region_mask(sim)
    tf = Float64(t_frac)
    pin_cb = (psim, mf, lev, _, kind) -> begin
        if kind === :B
            _copy_hybrid_B_to_fullpic_lev!(mf, hybrid, psim, cs_levels[lev + 1], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, false)
        elseif kind === :E
            _copy_hybrid_E_to_node_mf!(mf, hybrid, psim.grid, lev, sim.unit_bridge.s_E, false)
        end
        return nothing
    end
    step_implicit_pic!(fullpic, dt_k; active_only = true, boundary_E_theta = state.boundary_E_theta, boundary_pin_cb = pin_cb)
    return sim
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{HybridSimulation, ExplicitPICSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    hybrid = sim.primary
    fullpic = sim.secondary
    dt_k = Float64(dt_kin)
    if isempty(sim.region.shapes)
        step_explicit_pic!(fullpic, dt_k)
        return sim
    end
    cs_levels = coupling_region_mask(sim)
    tf = Float64(t_frac)
    pin_cb = (psim, mf, lev, _, kind) -> begin
        if kind === :B
            _copy_hybrid_B_to_fullpic_lev!(mf, hybrid, psim, cs_levels[lev + 1], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, false)
        elseif kind === :E
            _copy_hybrid_E_to_node_mf!(mf, hybrid, psim.grid, lev, sim.unit_bridge.s_E, false)
        end
        return nothing
    end
    step_explicit_pic!(fullpic, dt_k; boundary_pin_cb = pin_cb)
    return sim
end

function sync_kinetic_to_fluid!(
        sim::CoupledSimulation{HybridSimulation, <:FullPICSimulation};
        alpha::Real = sim.config.feedback_alpha,
    )
    alpha_f = Float64(alpha)
    alpha_f <= 0.0 && return sim
    @timeit sim.timer "sync_fullpic_to_hybrid!" begin
        hybrid = sim.primary
        fullpic = sim.secondary
        pgrid = fullpic.grid
        cs_levels = coupling_region_mask(sim)
        inv_B = sim.unit_bridge.inv_B
        inv_P = sim.unit_bridge.inv_P
        k_hi = pgrid.is_fake_2d ? 0 : 1
        avg_w = pgrid.is_fake_2d ? 0.25 : 0.125
        e_idx = findfirst(sp -> sp.config.charge < 0.0, fullpic.species)

        for lev in active_coupling_levels(pgrid, sim.config)
            L = lev + 1
            h_cB = hybrid.center_B[L]
            f_cB = fullpic.center_B[L]
            h_pe = hybrid.center_Pe[L]
            use_pe_eq = hybrid.solver_cfg.use_electron_pressure_eq && length(hybrid.center_Pe_state) >= L
            h_pe_s = use_pe_eq ? hybrid.center_Pe_state[L] : h_pe
            cs_mf = cs_levels[L]
            has_blend = sim.region.blend_width > 0.0 && length(sim.sdf_weights) >= L
            w_mf = has_blend ? sim.sdf_weights[L] : h_cB
            has_h_b0 = hybrid.b0 !== nothing
            has_f_b0 = fullpic.b0 !== nothing
            hb0_mf = has_h_b0 ? hybrid.b0.center_B0[L] : h_cB
            fb0_mf = has_f_b0 ? fullpic.b0.center_B0[L] : f_cB
            fe_mf = e_idx !== nothing ? fullpic.node_plasma[e_idx][L] : nothing

            AMReX.each_fab(h_cB) do mfi, vbx, hb_a
                fb_a = AMReX.array4(f_cB, mfi)
                pe_a = AMReX.array4(h_pe, mfi)
                pes_a = AMReX.array4(h_pe_s, mfi)
                cs_a = AMReX.iarray4(cs_mf, mfi)
                w_a = has_blend ? AMReX.array4(w_mf, mfi) : hb_a
                hb0_a = has_h_b0 ? AMReX.array4(hb0_mf, mfi) : hb_a
                fb0_a = has_f_b0 ? AMReX.array4(fb0_mf, mfi) : fb_a
                fe_a = fe_mf !== nothing ? AMReX.array4(fe_mf, mfi) : nothing
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = cs_a[i, j, k, 1]
                    (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue
                    eff_a = has_blend ? alpha_f * w_a[i, j, k, 1] : alpha_f
                    eff_a > 0.0 || continue
                    om = 1.0 - eff_a
                    for c in 1:3
                        bt = fb_a[i, j, k, c]
                        has_f_b0 && (bt += fb0_a[i, j, k, c])
                        bh = bt * inv_B
                        has_h_b0 && (bh -= hb0_a[i, j, k, c])
                        hb_a[i, j, k, c] = om * hb_a[i, j, k, c] + eff_a * bh
                    end
                    if fe_a !== nothing
                        re = _avg_node_mom_cell(fe_a, i, j, k, iRho_, k_hi, avg_w)
                        if re > 1.0e-20
                            mxe = _avg_node_mom_cell(fe_a, i, j, k, iMx_, k_hi, avg_w)
                            mye = _avg_node_mom_cell(fe_a, i, j, k, iMy_, k_hi, avg_w)
                            mze = _avg_node_mom_cell(fe_a, i, j, k, iMz_, k_hi, avg_w)
                            pxxe = _avg_node_mom_cell(fe_a, i, j, k, iPxx_, k_hi, avg_w) - mxe * mxe / re
                            pyye = _avg_node_mom_cell(fe_a, i, j, k, iPyy_, k_hi, avg_w) - mye * mye / re
                            pzze = _avg_node_mom_cell(fe_a, i, j, k, iPzz_, k_hi, avg_w) - mze * mze / re
                            pe_new = max(1.0e-12, ((pxxe + pyye + pzze) / 3.0) * inv_P)
                            blended = om * pe_a[i, j, k, 1] + eff_a * pe_new
                            pe_a[i, j, k, 1] = blended
                            use_pe_eq && (pes_a[i, j, k, 1] = blended)
                        end
                    end
                end
            end
            AMReX.fill_boundary!(h_cB, AMReX.geometry(pgrid, lev))
            average_center_to_node!(h_cB, hybrid.node_B[L]; is_fake_2d = pgrid.is_fake_2d)
            apply_node_B_bc!(hybrid, lev, hybrid.node_B[L]; clamp_lev_boundary = (lev == 0))
        end
    end
    return sim
end

function regrid_secondary!(sim::CoupledSimulation{HybridSimulation, <:FullPICSimulation}, ::Real = sim.time)
    fullpic = sim.secondary
    pgrid = fullpic.grid
    reallocate_fields!(fullpic)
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
