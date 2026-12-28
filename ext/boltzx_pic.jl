mutable struct BoltzXFullPicAdapterState
    seed_rho::Vector{AMReX.JlMultiFabAllocated}
    seed_u::Vector{AMReX.JlMultiFabAllocated}
    seed_uth::Vector{AMReX.JlMultiFabAllocated}
    boundary_E_theta::Vector{AMReX.JlMultiFabAllocated}
    bx_rho::Vector{AMReX.JlMultiFabAllocated}
    bx_mx::Vector{AMReX.JlMultiFabAllocated}
    bx_my::Vector{AMReX.JlMultiFabAllocated}
    bx_mz::Vector{AMReX.JlMultiFabAllocated}
    bx_pxx::Vector{AMReX.JlMultiFabAllocated}
    bx_pyy::Vector{AMReX.JlMultiFabAllocated}
    bx_pzz::Vector{AMReX.JlMultiFabAllocated}
    bx_pxy::Vector{AMReX.JlMultiFabAllocated}
    bx_pxz::Vector{AMReX.JlMultiFabAllocated}
    bx_pyz::Vector{AMReX.JlMultiFabAllocated}
    ion_frac::Float64
    elec_frac::Float64
end

function _build_bfp_adapter(fullpic::FullPICSimulation)::BoltzXFullPicAdapterState
    m_i = 0.0; m_e = 0.0
    for sp in fullpic.species
        cfg = sp.config
        if cfg.charge >= 0.0
            m_i += max(0.0, cfg.mass * cfg.density)
        else
            m_e += max(0.0, cfg.mass * cfg.density)
        end
    end
    m_tot = m_i + m_e
    return BoltzXFullPicAdapterState(
        AMReX.JlMultiFabAllocated[], AMReX.JlMultiFabAllocated[], AMReX.JlMultiFabAllocated[], AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[], AMReX.JlMultiFabAllocated[], AMReX.JlMultiFabAllocated[], AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[], AMReX.JlMultiFabAllocated[], AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[], AMReX.JlMultiFabAllocated[], AMReX.JlMultiFabAllocated[],
        m_tot > 0.0 ? m_i / m_tot : 1.0,
        m_tot > 0.0 ? m_e / m_tot : 0.0,
    )
end

function _ensure_bfp_buffers!(state::BoltzXFullPicAdapterState, vlasov::BoltzXSimulation, pgrid::PICGrid)
    nlev = n_levels(pgrid)
    if !_matches_grid_layout(state.seed_rho, pgrid)
        state.seed_rho = [allocate_cell_mf(pgrid, l, 1, 0) for l in 0:(nlev - 1)]
        state.seed_u = [allocate_cell_mf(pgrid, l, 3, 0) for l in 0:(nlev - 1)]
        state.seed_uth = [allocate_cell_mf(pgrid, l, 3, 0) for l in 0:(nlev - 1)]
        state.boundary_E_theta = [allocate_node_mf(pgrid, l, 3) for l in 0:(nlev - 1)]
        bnn = vlasov.fields.n_nodes
        alloc_b(l) = AMReX.allocate_cell_mf(vlasov.grid.amr, l, bnn, 0; init_val = 0.0)
        state.bx_rho = [alloc_b(l) for l in 0:(nlev - 1)]
        state.bx_mx = [alloc_b(l) for l in 0:(nlev - 1)]
        state.bx_my = [alloc_b(l) for l in 0:(nlev - 1)]
        state.bx_mz = [alloc_b(l) for l in 0:(nlev - 1)]
        state.bx_pxx = [alloc_b(l) for l in 0:(nlev - 1)]
        state.bx_pyy = [alloc_b(l) for l in 0:(nlev - 1)]
        state.bx_pzz = [alloc_b(l) for l in 0:(nlev - 1)]
        state.bx_pxy = [alloc_b(l) for l in 0:(nlev - 1)]
        state.bx_pxz = [alloc_b(l) for l in 0:(nlev - 1)]
        state.bx_pyz = [alloc_b(l) for l in 0:(nlev - 1)]
    end
    return state
end

function _reset_adapter_buffers_after_load!(sim::CoupledSimulation{<:BoltzXSimulation, <:FullPICSimulation})
    empty!(sim.adapter_state.seed_rho)
    empty!(sim.adapter_state.seed_u)
    empty!(sim.adapter_state.seed_uth)
    empty!(sim.adapter_state.boundary_E_theta)
    return nothing
end

function CoupledSimulation(
        vlasov::BoltzXSimulation{ND},
        fullpic::FullPICSimulation;
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(; blend_width = Float64(blend_width)),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        init_fields::Bool = true,
    ) where {ND}
    verify_shared_grid(vlasov.grid, fullpic.grid)
    _depwarn_kinetic_pair("BoltzX ↔ Full-PIC")
    _require_host_grid(vlasov.grid, "BoltzX ↔ Full-PIC")
    ND == fullpic.grid.ndim || throw(
        ArgumentError("Spatial dimension mismatch: BoltzX has ND=$ND, FullPIC has ND=$(fullpic.grid.ndim).")
    )
    validate_coupling_config(config)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = config.blend_width) :
        region
    bridge = unit_bridge === nothing ?
        build_unit_bridge(vlasov.units, fullpic.units; primary_kind = :boltzx, secondary_kind = :pic) :
        unit_bridge
    owned_mask = _allocate_owned_region_mask(vlasov.grid)
    state = _build_bfp_adapter(fullpic)
    sim = CoupledSimulation{typeof(vlasov), typeof(fullpic), typeof(reg.shapes), BoltzXFullPicAdapterState}(
        vlasov, fullpic, reg, config, bridge,
        AMReX.JlMultiFabAllocated[], BoltzXTimeSnapshot{AMReX.JlMultiFabAllocated}(), state,
        vlasov.t, vlasov.step, TimerOutput("LingXiaoCoupling"), owned_mask,
    )
    levs = active_coupling_levels(vlasov.grid, config)
    mark_coupling_region!(
        coupling_region_mask(sim), fullpic.grid.cell_status, vlasov.grid, reg;
        levels = levs,
    )
    _mark_pic_node_region!(fullpic.grid, reg; levels = levs)
    _ensure_sdf_weights!(sim.sdf_weights, vlasov.grid, reg)
    if init_fields
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    end
    return sim
end

function _copy_boltzx_B_to_fullpic_lev!(
        dst_B::AMReX.JlMultiFab,
        vlasov::BoltzXSimulation{ND},
        fullpic::FullPICSimulation,
        cs_mf::AMReX.JliMultiFab,
        snap::BoltzXTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    ) where {ND}
    L = lev + 1
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.Bx_t0) == n_levels(vlasov.grid)
    bw = vlasov.basis_f64.w
    bf = vlasov.fields
    s_B = bridge.s_B
    has_fb0 = fullpic.b0 !== nothing
    fb0_mf = has_fb0 ? fullpic.b0.center_B0[L] : dst_B
    is_f2d = (ND <= 2)

    AMReX.each_fab(dst_B) do mfi, vbx, d_a
        bx1 = AMReX.array4(bf.Bx[L], mfi); by1 = AMReX.array4(bf.By[L], mfi); bz1 = AMReX.array4(bf.Bz[L], mfi)
        bx0 = has_snap ? AMReX.array4(snap.Bx_t0[L], mfi) : bx1
        by0 = has_snap ? AMReX.array4(snap.By_t0[L], mfi) : by1
        bz0 = has_snap ? AMReX.array4(snap.Bz_t0[L], mfi) : bz1
        cs_a = AMReX.iarray4(cs_mf, mfi)
        fb0_a = has_fb0 ? AMReX.array4(fb0_mf, mfi) : d_a
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            kc = is_f2d ? 0 : k
            (overwrite_all || !Bit.is_kinetic_active(cs_a[i, j, kc, 1])) || continue
            bx_v = dg_gll_to_fv(bx1, i, j, k, bw, Val(ND))
            by_v = dg_gll_to_fv(by1, i, j, k, bw, Val(ND))
            bz_v = dg_gll_to_fv(bz1, i, j, k, bw, Val(ND))
            if has_snap
                om = 1.0 - t_frac
                bx_v = om * dg_gll_to_fv(bx0, i, j, k, bw, Val(ND)) + t_frac * bx_v
                by_v = om * dg_gll_to_fv(by0, i, j, k, bw, Val(ND)) + t_frac * by_v
                bz_v = om * dg_gll_to_fv(bz0, i, j, k, bw, Val(ND)) + t_frac * bz_v
            end
            d_a[i, j, k, 1] = bx_v * s_B - (has_fb0 ? fb0_a[i, j, k, 1] : 0.0)
            d_a[i, j, k, 2] = by_v * s_B - (has_fb0 ? fb0_a[i, j, k, 2] : 0.0)
            d_a[i, j, k, 3] = bz_v * s_B - (has_fb0 ? fb0_a[i, j, k, 3] : 0.0)
        end
    end
    AMReX.fill_boundary!(dst_B, AMReX.geometry(fullpic.grid, lev))
    return nothing
end

function _copy_boltzx_E_to_node_mf!(
        dst_E::AMReX.JlMultiFab,
        vlasov::BoltzXSimulation{ND},
        pgrid::PICGrid,
        lev::Int,
        s_E::Float64,
        overwrite_all::Bool,
    ) where {ND}
    L = lev + 1
    bw = vlasov.basis_f64.w
    bf = vlasov.fields
    ns = pgrid.node_status[L]
    AMReX.each_fab(dst_E) do mfi, vbx, d_a
        ex_a = AMReX.array4(bf.Ex[L], mfi)
        ey_a = AMReX.array4(bf.Ey[L], mfi)
        ez_a = AMReX.array4(bf.Ez[L], mfi)
        ns_a = AMReX.iarray4(ns, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        ix_lo, ix_hi = first(axes(ex_a, 1)), last(axes(ex_a, 1))
        iy_lo, iy_hi = first(axes(ex_a, 2)), last(axes(ex_a, 2))
        iz_lo, iz_hi = first(axes(ex_a, 3)), last(axes(ex_a, 3))
        @inbounds for k in rz, j in ry, i in rx
            (overwrite_all || !Bit.is_kinetic_active(ns_a[i, j, k, 1])) || continue
            ic = clamp(i, ix_lo, ix_hi); jc = clamp(j, iy_lo, iy_hi); kc = clamp(k, iz_lo, iz_hi)
            d_a[i, j, k, 1] = dg_gll_to_fv(ex_a, ic, jc, kc, bw, Val(ND)) * s_E
            d_a[i, j, k, 2] = dg_gll_to_fv(ey_a, ic, jc, kc, bw, Val(ND)) * s_E
            d_a[i, j, k, 3] = dg_gll_to_fv(ez_a, ic, jc, kc, bw, Val(ND)) * s_E
        end
    end
    AMReX.fill_boundary!(dst_E, AMReX.geometry(pgrid, lev))
    return nothing
end

function sync_fluid_to_kinetic_fields!(
        sim::CoupledSimulation{<:BoltzXSimulation{ND}, <:FullPICSimulation},
        t_frac::Real = 1.0;
        overwrite_all::Bool = false,
    ) where {ND}
    vlasov = sim.primary
    fullpic = sim.secondary
    pgrid = fullpic.grid
    cs_levels = coupling_region_mask(sim)
    tf = Float64(t_frac)
    for lev in active_coupling_levels(pgrid, sim.config)
        L = lev + 1
        _copy_boltzx_B_to_fullpic_lev!(
            fullpic.center_B[L], vlasov, fullpic, cs_levels[L],
            sim.snapshot, sim.unit_bridge, sim.config, lev, tf, overwrite_all,
        )
        average_center_to_node!(fullpic.center_B[L], fullpic.node_B[L]; is_fake_2d = pgrid.is_fake_2d)
        apply_node_B_bc!(fullpic, lev, fullpic.node_B[L]; clamp_lev_boundary = (lev == 0))
        _copy_boltzx_E_to_node_mf!(
            fullpic.node_E[L], vlasov, pgrid, lev, sim.unit_bridge.s_E, overwrite_all,
        )
    end
    return sim
end

function sync_fluid_to_kinetic_state!(
        sim::CoupledSimulation{<:BoltzXSimulation{ND}, <:FullPICSimulation},
        t_frac::Real = 1.0;
        mode::Symbol = :buffer,
    ) where {ND}
    _ = t_frac
    vlasov = sim.primary
    fullpic = sim.secondary
    pgrid = fullpic.grid
    state = sim.adapter_state
    cfg = sim.config
    nlev = n_levels(pgrid)
    _ensure_bfp_buffers!(state, vlasov, pgrid)
    bw = vlasov.basis_f64.w
    s_rho = sim.unit_bridge.s_rho
    s_v = sim.unit_bridge.s_v
    s_P = sim.unit_bridge.s_P
    m_i_tot = max(1.0e-30, state.ion_frac)
    m_e_tot = max(1.0e-30, state.elec_frac)

    for lev in 0:(nlev - 1)
        L = lev + 1
        compute_pressure_moments!(
            state.bx_rho[L], state.bx_mx[L], state.bx_my[L], state.bx_mz[L],
            state.bx_pxx[L], state.bx_pyy[L], state.bx_pzz[L],
            state.bx_pxy[L], state.bx_pxz[L], state.bx_pyz[L],
            vlasov, lev,
        )
    end

    for sp in fullpic.species
        is_ion = sp.config.charge >= 0.0
        for lev in 0:(nlev - 1)
            L = lev + 1
            AMReX.each_fab(state.seed_rho[L]) do mfi, vbx, r_a
                u_a = AMReX.array4(state.seed_u[L], mfi)
                uth_a = AMReX.array4(state.seed_uth[L], mfi)
                rho_a = AMReX.array4(state.bx_rho[L], mfi)
                mx_a = AMReX.array4(state.bx_mx[L], mfi)
                my_a = AMReX.array4(state.bx_my[L], mfi)
                mz_a = AMReX.array4(state.bx_mz[L], mfi)
                pxx_a = AMReX.array4(state.bx_pxx[L], mfi)
                pyy_a = AMReX.array4(state.bx_pyy[L], mfi)
                pzz_a = AMReX.array4(state.bx_pzz[L], mfi)
                pe_a = AMReX.array4(vlasov.fields.Pe[L], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    rv = max(1.0e-30, dg_gll_to_fv(rho_a, i, j, k, bw, Val(ND)))
                    ux_v = dg_gll_to_fv(mx_a, i, j, k, bw, Val(ND)) / rv
                    uy_v = dg_gll_to_fv(my_a, i, j, k, bw, Val(ND)) / rv
                    uz_v = dg_gll_to_fv(mz_a, i, j, k, bw, Val(ND)) / rv
                    u_a[i, j, k, 1] = ux_v * s_v
                    u_a[i, j, k, 2] = uy_v * s_v
                    u_a[i, j, k, 3] = uz_v * s_v
                    if is_ion
                        rs = max(1.0e-30, rv * s_rho)
                        r_a[i, j, k, 1] = rs
                        p_iso = max(1.0e-12, (
                            dg_gll_to_fv(pxx_a, i, j, k, bw, Val(ND)) +
                                dg_gll_to_fv(pyy_a, i, j, k, bw, Val(ND)) +
                                dg_gll_to_fv(pzz_a, i, j, k, bw, Val(ND))
                        ) / 3.0) * s_P
                        vth = sqrt(p_iso / rs)
                        uth_a[i, j, k, 1] = vth; uth_a[i, j, k, 2] = vth; uth_a[i, j, k, 3] = vth
                    else
                        re = max(1.0e-30, rv * (m_e_tot / m_i_tot) * s_rho)
                        r_a[i, j, k, 1] = re
                        pe_s = max(1.0e-12, dg_gll_to_fv(pe_a, i, j, k, bw, Val(ND)) * s_P)
                        vthe = sqrt(pe_s / re)
                        uth_a[i, j, k, 1] = vthe; uth_a[i, j, k, 2] = vthe; uth_a[i, j, k, 3] = vthe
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
        else
            prune_and_refresh_buffer_particles!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth;
                prune_exterior = cfg.prune_exterior_particles,
                refresh_buffer = (mode === :buffer && cfg.buffer_refresh_interval > 0),
                weight_scale = 1.0,
            )
        end
    end
    return sim
end

function compute_kinetic_dt(sim::CoupledSimulation{<:BoltzXSimulation, ImplicitPICSimulation})::Float64
    return calc_implicit_dt(sim.secondary) * sim.unit_bridge.inv_t
end

function compute_kinetic_dt(sim::CoupledSimulation{<:BoltzXSimulation, ExplicitPICSimulation})::Float64
    return explicit_cfl_dt(sim.secondary) * sim.unit_bridge.inv_t
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{<:BoltzXSimulation, ImplicitPICSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    vlasov = sim.primary
    fullpic = sim.secondary
    state = sim.adapter_state
    dt_k = Float64(dt_kin)
    if isempty(sim.region.shapes)
        step_implicit_pic!(fullpic, dt_k)
        return sim
    end
    _ensure_bfp_buffers!(state, vlasov, fullpic.grid)
    cs_levels = coupling_region_mask(sim)
    tf = Float64(t_frac)
    pin_cb = (psim, mf, lev, _, kind) -> begin
        if kind === :B
            _copy_boltzx_B_to_fullpic_lev!(mf, vlasov, psim, cs_levels[lev + 1], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, false)
        elseif kind === :E
            _copy_boltzx_E_to_node_mf!(mf, vlasov, psim.grid, lev, sim.unit_bridge.s_E, false)
        end
        return nothing
    end
    step_implicit_pic!(fullpic, dt_k; active_only = true, boundary_E_theta = state.boundary_E_theta, boundary_pin_cb = pin_cb)
    return sim
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{<:BoltzXSimulation, ExplicitPICSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    vlasov = sim.primary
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
            _copy_boltzx_B_to_fullpic_lev!(mf, vlasov, psim, cs_levels[lev + 1], sim.snapshot, sim.unit_bridge, sim.config, lev, tf, false)
        elseif kind === :E
            _copy_boltzx_E_to_node_mf!(mf, vlasov, psim.grid, lev, sim.unit_bridge.s_E, false)
        end
        return nothing
    end
    step_explicit_pic!(fullpic, dt_k; boundary_pin_cb = pin_cb)
    return sim
end

function _bfp_avg_node(m_a, i::Int, j::Int, k::Int, c::Int, k_hi::Int, avg_w::Float64)::Float64
    s = 0.0
    @inbounds for dk in 0:k_hi, dj in 0:1, di in 0:1
        s += m_a[i + di, j + dj, k + dk, c]
    end
    return s * avg_w
end

function sync_kinetic_to_fluid!(
        sim::CoupledSimulation{<:BoltzXSimulation{ND}, <:FullPICSimulation};
        alpha::Real = sim.config.feedback_alpha,
    ) where {ND}
    alpha_f = Float64(alpha)
    alpha_f <= 0.0 && return sim
    vlasov = sim.primary
    fullpic = sim.secondary
    pgrid = fullpic.grid
    cs_levels = coupling_region_mask(sim)
    inv_B = sim.unit_bridge.inv_B
    inv_P = sim.unit_bridge.inv_P
    k_hi = pgrid.is_fake_2d ? 0 : 1
    avg_w = pgrid.is_fake_2d ? 0.25 : 0.125
    nn_b = vlasov.fields.n_nodes
    is_f2d = (ND <= 2)
    e_idx = findfirst(sp -> sp.config.charge < 0.0, fullpic.species)
    bf = vlasov.fields

    for lev in active_coupling_levels(pgrid, sim.config)
        L = lev + 1
        cB = fullpic.center_B[L]
        cs_mf = cs_levels[L]
        has_blend = sim.region.blend_width > 0.0 && length(sim.sdf_weights) >= L
        w_mf = has_blend ? sim.sdf_weights[L] : cB
        has_fb0 = fullpic.b0 !== nothing
        fb0_mf = has_fb0 ? fullpic.b0.center_B0[L] : cB
        fe_mf = e_idx !== nothing ? fullpic.node_plasma[e_idx][L] : nothing

        AMReX.each_fab(cB) do mfi, vbx, fb_a
            bbx = AMReX.array4(bf.Bx[L], mfi); bby = AMReX.array4(bf.By[L], mfi); bbz = AMReX.array4(bf.Bz[L], mfi)
            bpe = AMReX.array4(bf.Pe[L], mfi)
            cs_a = AMReX.iarray4(cs_mf, mfi)
            w_a = has_blend ? AMReX.array4(w_mf, mfi) : nothing
            fb0_a = has_fb0 ? AMReX.array4(fb0_mf, mfi) : fb_a
            fe_a = fe_mf !== nothing ? AMReX.array4(fe_mf, mfi) : nothing
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                kc = is_f2d ? 0 : k
                st = cs_a[i, j, kc, 1]
                (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue
                eff_a = w_a !== nothing ? alpha_f * w_a[i, j, kc, 1] : alpha_f
                eff_a > 0.0 || continue
                om = 1.0 - eff_a
                bx_v = (fb_a[i, j, k, 1] + (has_fb0 ? fb0_a[i, j, k, 1] : 0.0)) * inv_B
                by_v = (fb_a[i, j, k, 2] + (has_fb0 ? fb0_a[i, j, k, 2] : 0.0)) * inv_B
                bz_v = (fb_a[i, j, k, 3] + (has_fb0 ? fb0_a[i, j, k, 3] : 0.0)) * inv_B
                for s in 1:nn_b
                    bbx[i, j, k, s] = om * bbx[i, j, k, s] + eff_a * bx_v
                    bby[i, j, k, s] = om * bby[i, j, k, s] + eff_a * by_v
                    bbz[i, j, k, s] = om * bbz[i, j, k, s] + eff_a * bz_v
                end
                if fe_a !== nothing
                    re = _bfp_avg_node(fe_a, i, j, k, iRho_, k_hi, avg_w)
                    if re > 1.0e-20
                        mxe = _bfp_avg_node(fe_a, i, j, k, iMx_, k_hi, avg_w)
                        mye = _bfp_avg_node(fe_a, i, j, k, iMy_, k_hi, avg_w)
                        mze = _bfp_avg_node(fe_a, i, j, k, iMz_, k_hi, avg_w)
                        pe_v = max(1.0e-12, (
                            (_bfp_avg_node(fe_a, i, j, k, iPxx_, k_hi, avg_w) - mxe * mxe / re) +
                                (_bfp_avg_node(fe_a, i, j, k, iPyy_, k_hi, avg_w) - mye * mye / re) +
                                (_bfp_avg_node(fe_a, i, j, k, iPzz_, k_hi, avg_w) - mze * mze / re)
                        ) / 3.0 * inv_P)
                        for s in 1:nn_b
                            bpe[i, j, k, s] = om * bpe[i, j, k, s] + eff_a * pe_v
                        end
                    end
                end
            end
        end
        geom_l = AMReX.geometry(vlasov.grid, lev)
        for mf in (bf.Bx[L], bf.By[L], bf.Bz[L], bf.Pe[L])
            fill_field_ghosts!(mf, geom_l, vlasov.grid.P, Val(ND); is_periodic = vlasov.grid.is_periodic)
        end
    end
    return sim
end

function regrid_secondary!(sim::CoupledSimulation{<:BoltzXSimulation, <:FullPICSimulation}, ::Real = sim.time)
    fullpic = sim.secondary
    pgrid = fullpic.grid
    reallocate_fields!(fullpic)
    LingXiaoPIC.rebuild_status_masks!(pgrid)
    sim.region_mask = _allocate_owned_region_mask(sim.primary.grid)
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

