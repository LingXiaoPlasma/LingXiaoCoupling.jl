module LingXiaoCouplingBoltzXHermiteExt

using AMReX: AMReX
using LingXiaoBase: AbstractGeoShape, Bit, reallocate_fields!, step!
using LingXiaoBoltzX: Simulation as BoltzXSimulation,
    compute_moments!, compute_pressure_moments!,
    fill_field_ghosts!, set_cells_maxwellian!
using LingXiaoHermite: HermiteSimulation, compute_cfl_dt,
    compute_moments! as compute_hermite_moments!, extract_hermite_moments!,
    fill_em_ghosts!, fill_maxwellian_1d_coeffs!
import LingXiaoCoupling: CoupledSimulation, CouplingConfig, CouplingRegion, UnitBridge,
    _allocate_owned_region_mask, _ensure_sdf_weights!, _matches_grid_layout,
    _depwarn_kinetic_pair, _require_host_grid, _reset_adapter_buffers_after_load!,
    active_coupling_levels, advance_kinetic_substep!,
    build_unit_bridge, compute_kinetic_dt, coupling_region_mask, dg_gll_to_fv,
    invalidate_snapshot!, mark_coupling_region!, regrid_secondary!,
    set_snapshot_t1!, snapshot_primary_state!,
    sync_fluid_to_kinetic_fields!, sync_fluid_to_kinetic_state!, sync_kinetic_to_fluid!,
    validate_coupling_config, verify_shared_grid
using TimerOutputs: TimerOutput, @timeit

# ==============================================================================
# BoltzX <-> Hermite Shared-AmrCore Macroscopic-Moment Coupling (Milestone 3C)
# Exchanges DG-averaged macroscopic moments (n, u, P_ij, Pe) and EM fields (E, B);
# full velocity-space quadrature projection is deferred to a separate stage.
# ==============================================================================

mutable struct BoltzXHermiteAdapterState
    # BoltzX-side pressure moment buffers (at coupling level)
    bx_rho::Union{Nothing, AMReX.JlMultiFabAllocated}
    bx_mx::Union{Nothing, AMReX.JlMultiFabAllocated}
    bx_my::Union{Nothing, AMReX.JlMultiFabAllocated}
    bx_mz::Union{Nothing, AMReX.JlMultiFabAllocated}
    bx_pxx::Union{Nothing, AMReX.JlMultiFabAllocated}
    bx_pyy::Union{Nothing, AMReX.JlMultiFabAllocated}
    bx_pzz::Union{Nothing, AMReX.JlMultiFabAllocated}
    bx_pxy::Union{Nothing, AMReX.JlMultiFabAllocated}
    bx_pxz::Union{Nothing, AMReX.JlMultiFabAllocated}
    bx_pyz::Union{Nothing, AMReX.JlMultiFabAllocated}
    # BoltzX Maxwellian seeding buffers (cell-centered, 1-comp, n_ghost=0)
    seed_n::Union{Nothing, AMReX.JlMultiFabAllocated}
    seed_ux::Union{Nothing, AMReX.JlMultiFabAllocated}
    seed_uy::Union{Nothing, AMReX.JlMultiFabAllocated}
    seed_uz::Union{Nothing, AMReX.JlMultiFabAllocated}
    seed_vth::Union{Nothing, AMReX.JlMultiFabAllocated}
    # Hermite-side moment extraction buffers
    h_rho::Union{Nothing, AMReX.JlMultiFabAllocated}
    h_mx::Union{Nothing, AMReX.JlMultiFabAllocated}
    h_my::Union{Nothing, AMReX.JlMultiFabAllocated}
    h_mz::Union{Nothing, AMReX.JlMultiFabAllocated}
    h_pxx::Union{Nothing, AMReX.JlMultiFabAllocated}
    h_pyy::Union{Nothing, AMReX.JlMultiFabAllocated}
    h_pzz::Union{Nothing, AMReX.JlMultiFabAllocated}
    h_pxy::Union{Nothing, AMReX.JlMultiFabAllocated}
    h_pxz::Union{Nothing, AMReX.JlMultiFabAllocated}
    h_pyz::Union{Nothing, AMReX.JlMultiFabAllocated}
    h_pe::Union{Nothing, AMReX.JlMultiFabAllocated}
    cx::Vector{Float64}
    cy::Vector{Float64}
    cz::Vector{Float64}
end

BoltzXHermiteAdapterState() = BoltzXHermiteAdapterState(
    nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing,
    nothing, nothing, nothing, nothing, nothing,
    nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing,
    Float64[], Float64[], Float64[],
)

function _ensure_bh_buffers!(
        state::BoltzXHermiteAdapterState,
        bsim::BoltzXSimulation{ND},
        hsim::HermiteSimulation{ND},
    ) where {ND}
    hgrid = hsim.grid
    lev = hgrid.coupling_level
    nn = hgrid.P^ND
    if state.h_rho === nothing || !_matches_grid_layout(state.h_rho, hgrid, lev)
        alloc_h() = AMReX.allocate_cell_mf(hgrid.amr, lev, nn, 0; init_val = 0.0)
        state.h_rho = alloc_h()
        state.h_mx = alloc_h()
        state.h_my = alloc_h()
        state.h_mz = alloc_h()
        state.h_pxx = alloc_h()
        state.h_pyy = alloc_h()
        state.h_pzz = alloc_h()
        state.h_pxy = alloc_h()
        state.h_pxz = alloc_h()
        state.h_pyz = alloc_h()
        state.h_pe = alloc_h()

        bgrid = bsim.grid
        bnn = bgrid.P^ND
        alloc_b() = AMReX.allocate_cell_mf(bgrid.amr, lev, bnn, 0; init_val = 0.0)
        state.bx_rho = alloc_b()
        state.bx_mx = alloc_b()
        state.bx_my = alloc_b()
        state.bx_mz = alloc_b()
        state.bx_pxx = alloc_b()
        state.bx_pyy = alloc_b()
        state.bx_pzz = alloc_b()
        state.bx_pxy = alloc_b()
        state.bx_pxz = alloc_b()
        state.bx_pyz = alloc_b()

        alloc_s() = AMReX.allocate_cell_mf(bgrid.amr, lev, bnn, 0; init_val = 0.0)
        state.seed_n = alloc_s()
        state.seed_ux = alloc_s()
        state.seed_uy = alloc_s()
        state.seed_uz = alloc_s()
        state.seed_vth = alloc_s()
    end
    return state
end

function _ensure_bh_coeff_scratch!(state::BoltzXHermiteAdapterState, M::NTuple{3, Int})
    length(state.cx) < M[1] && resize!(state.cx, M[1])
    length(state.cy) < M[2] && resize!(state.cy, M[2])
    length(state.cz) < M[3] && resize!(state.cz, M[3])
    return state.cx, state.cy, state.cz
end

function _infer_bh_mass_ratio(hsim::HermiteSimulation)::Float64
    m_i = 1.0
    m_e = 1.0
    for st in hsim.species_states
        sp = st.species
        if sp.q > 0.0
            m_i = Float64(sp.m)
        elseif sp.q < 0.0
            m_e = Float64(sp.m)
        end
    end
    return max(1.0, m_i / max(m_e, 1.0e-30))
end

mutable struct BoltzXSnapshotLight
    t0::Float64
    t1::Float64
    valid::Bool
end
BoltzXSnapshotLight() = BoltzXSnapshotLight(0.0, 0.0, false)

invalidate_snapshot!(snap::BoltzXSnapshotLight) = (snap.valid = false; snap)
function snapshot_primary_state!(snap::BoltzXSnapshotLight, p::BoltzXSimulation)
    snap.t0 = p.t; snap.t1 = p.t; snap.valid = true
    return snap
end
set_snapshot_t1!(snap::BoltzXSnapshotLight, t1::Float64) = (snap.t1 = t1; snap)

function _reset_adapter_buffers_after_load!(sim::CoupledSimulation{<:BoltzXSimulation, <:HermiteSimulation})
    sim.adapter_state = BoltzXHermiteAdapterState()
    return nothing
end

function CoupledSimulation(
        vlasov::BoltzXSimulation{ND},
        hermite::HermiteSimulation{ND};
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(; blend_width = Float64(blend_width)),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        init_fields::Bool = true,
    ) where {ND}
    verify_shared_grid(vlasov.grid, hermite.grid)
    _depwarn_kinetic_pair("BoltzX ↔ Hermite")
    _require_host_grid(vlasov.grid, "BoltzX ↔ Hermite")
    validate_coupling_config(config)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = config.blend_width) :
        region
    mu = _infer_bh_mass_ratio(hermite)
    bridge = unit_bridge === nothing ?
        build_unit_bridge(
            vlasov.units, hermite.units;
            primary_kind = :boltzx,
            secondary_kind = :hermite,
            wpe_wce = hermite.wpe_wce,
            mass_ratio = mu,
            rho_includes_electrons = true,
        ) :
        unit_bridge
    owned_mask = _allocate_owned_region_mask(vlasov.grid)
    state = BoltzXHermiteAdapterState()
    sim = CoupledSimulation{typeof(vlasov), typeof(hermite), typeof(reg.shapes), BoltzXHermiteAdapterState}(
        vlasov, hermite, reg, config, bridge,
        AMReX.JlMultiFabAllocated[], BoltzXSnapshotLight(), state,
        vlasov.t, vlasov.step, TimerOutput("LingXiaoCoupling"), owned_mask,
    )
    mark_coupling_region!(
        coupling_region_mask(sim), vlasov.grid, reg;
        levels = active_coupling_levels(vlasov.grid, config),
    )
    _ensure_sdf_weights!(sim.sdf_weights, vlasov.grid, reg)
    if init_fields
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    end
    return sim
end

@inline function _write_const_nodes!(arr, i::Int, j::Int, k::Int, nn::Int, val::Float64)
    @inbounds for s in 1:nn
        arr[i, j, k, s] = val
    end
    return nothing
end

function sync_fluid_to_kinetic_fields!(
        sim::CoupledSimulation{<:BoltzXSimulation{ND}, <:HermiteSimulation{ND}},
        t_frac::Real = 1.0;
        overwrite_all::Bool = false,
    ) where {ND}
    _ = t_frac
    vlasov = sim.primary
    hsim = sim.secondary
    hgrid = hsim.grid
    lev = hgrid.coupling_level
    L = lev + 1
    cs_mf = coupling_region_mask(sim)[L]
    bw_gll = vlasov.basis_f64.w
    nn_h = hgrid.P^ND
    is_f2d = (ND <= 2)
    s_B = sim.unit_bridge.s_B
    s_E = sim.unit_bridge.s_E
    bf = vlasov.fields
    hf = hsim.fields

    AMReX.each_fab(hf.Bx) do mfi, vbx, hbx_a
        hby_a = AMReX.array4(hf.By, mfi)
        hbz_a = AMReX.array4(hf.Bz, mfi)
        hex_a = AMReX.array4(hf.Ex, mfi)
        hey_a = AMReX.array4(hf.Ey, mfi)
        hez_a = AMReX.array4(hf.Ez, mfi)
        bbx_a = AMReX.array4(bf.Bx[L], mfi)
        bby_a = AMReX.array4(bf.By[L], mfi)
        bbz_a = AMReX.array4(bf.Bz[L], mfi)
        bex_a = AMReX.array4(bf.Ex[L], mfi)
        bey_a = AMReX.array4(bf.Ey[L], mfi)
        bez_a = AMReX.array4(bf.Ez[L], mfi)
        cs_a = AMReX.iarray4(cs_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            kc = is_f2d ? 0 : k
            (overwrite_all || !Bit.is_kinetic_active(cs_a[i, j, kc, 1])) || continue
            _write_const_nodes!(hbx_a, i, j, k, nn_h, dg_gll_to_fv(bbx_a, i, j, k, bw_gll, Val(ND)) * s_B)
            _write_const_nodes!(hby_a, i, j, k, nn_h, dg_gll_to_fv(bby_a, i, j, k, bw_gll, Val(ND)) * s_B)
            _write_const_nodes!(hbz_a, i, j, k, nn_h, dg_gll_to_fv(bbz_a, i, j, k, bw_gll, Val(ND)) * s_B)
            _write_const_nodes!(hex_a, i, j, k, nn_h, dg_gll_to_fv(bex_a, i, j, k, bw_gll, Val(ND)) * s_E)
            _write_const_nodes!(hey_a, i, j, k, nn_h, dg_gll_to_fv(bey_a, i, j, k, bw_gll, Val(ND)) * s_E)
            _write_const_nodes!(hez_a, i, j, k, nn_h, dg_gll_to_fv(bez_a, i, j, k, bw_gll, Val(ND)) * s_E)
        end
    end
    fill_em_ghosts!(hf, hgrid; bc_type = hsim.bc_type)
    return sim
end

function sync_fluid_to_kinetic_state!(
        sim::CoupledSimulation{<:BoltzXSimulation{ND}, <:HermiteSimulation{ND}},
        t_frac::Real = 1.0;
        mode::Symbol = :buffer,
    ) where {ND}
    _ = t_frac
    vlasov = sim.primary
    hsim = sim.secondary
    hgrid = hsim.grid
    lev = hgrid.coupling_level
    L = lev + 1
    state = sim.adapter_state
    _ensure_bh_buffers!(state, vlasov, hsim)

    compute_pressure_moments!(
        state.bx_rho, state.bx_mx, state.bx_my, state.bx_mz,
        state.bx_pxx, state.bx_pyy, state.bx_pzz,
        state.bx_pxy, state.bx_pxz, state.bx_pyz,
        vlasov, lev,
    )

    cs_mf = coupling_region_mask(sim)[L]
    bw_gll = vlasov.basis_f64.w
    is_f2d = (ND <= 2)
    s_rho = sim.unit_bridge.s_rho
    s_v = sim.unit_bridge.s_v
    s_P = sim.unit_bridge.s_P
    mu = _infer_bh_mass_ratio(hsim)

    pred = if mode === :init
        isempty(sim.region.shapes) ? (_ -> true) : (st -> Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st))
    else
        st -> !Bit.is_kinetic_active(st)
    end

    for st in hsim.species_states
        sp = st.species
        Mx, My, Mz = sp.M
        cx, cy, cz = _ensure_bh_coeff_scratch!(state, sp.M)
        ux_b, uy_b, uz_b = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
        ax, ay, az = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
        ms = Float64(sp.m)
        is_ele = sp.q < 0.0
        m_vol = ms * ax * ay * az

        for patch in st.patches
            FT = eltype(patch.C)
            C = patch.C
            C0 = patch.C0
            rx, ry, rz = patch.rx, patch.ry, patch.rz
            AMReX.each_fab(state.bx_rho) do mfi, _, rho_a
                Int(AMReX.grid_index(mfi)) == patch.grid_idx || return
                cs_a = AMReX.iarray4(cs_mf, mfi)
                mx_a = AMReX.array4(state.bx_mx, mfi)
                my_a = AMReX.array4(state.bx_my, mfi)
                mz_a = AMReX.array4(state.bx_mz, mfi)
                pxx_a = AMReX.array4(state.bx_pxx, mfi)
                pyy_a = AMReX.array4(state.bx_pyy, mfi)
                pzz_a = AMReX.array4(state.bx_pzz, mfi)
                pxy_a = AMReX.array4(state.bx_pxy, mfi)
                pxz_a = AMReX.array4(state.bx_pxz, mfi)
                pyz_a = AMReX.array4(state.bx_pyz, mfi)
                pe_a = AMReX.array4(vlasov.fields.Pe[L], mfi)
                nn_h = patch.n_nodes
                @inbounds for k in rz, j in ry, i in rx
                    kc = is_f2d ? 0 : k
                    pred(cs_a[i, j, kc, 1]) || continue
                    rf_i = max(1.0e-30, dg_gll_to_fv(rho_a, i, j, k, bw_gll, Val(ND)) * s_rho)
                    vx = (dg_gll_to_fv(mx_a, i, j, k, bw_gll, Val(ND)) * s_rho * s_v) / rf_i
                    vy = (dg_gll_to_fv(my_a, i, j, k, bw_gll, Val(ND)) * s_rho * s_v) / rf_i
                    vz = (dg_gll_to_fv(mz_a, i, j, k, bw_gll, Val(ND)) * s_rho * s_v) / rf_i
                    if is_ele
                        rho_s = rf_i / mu
                        n_s = rho_s / max(ms, 1.0e-30)
                        pe_s = max(1.0e-12, dg_gll_to_fv(pe_a, i, j, k, bw_gll, Val(ND)) * s_P)
                        vTe = sqrt(pe_s / max(rho_s, 1.0e-30))
                        fill_maxwellian_1d_coeffs!(cx, Mx, vx, vTe, ux_b, ax)
                        fill_maxwellian_1d_coeffs!(cy, My, vy, vTe, uy_b, ay)
                        fill_maxwellian_1d_coeffs!(cz, Mz, vz, vTe, uz_b, az)
                        pxy_s = 0.0; pxz_s = 0.0; pyz_s = 0.0
                    else
                        n_s = rf_i / max(ms, 1.0e-30)
                        pxx_s = max(1.0e-12, dg_gll_to_fv(pxx_a, i, j, k, bw_gll, Val(ND)) * s_P)
                        pyy_s = max(1.0e-12, dg_gll_to_fv(pyy_a, i, j, k, bw_gll, Val(ND)) * s_P)
                        pzz_s = max(1.0e-12, dg_gll_to_fv(pzz_a, i, j, k, bw_gll, Val(ND)) * s_P)
                        pxy_s = dg_gll_to_fv(pxy_a, i, j, k, bw_gll, Val(ND)) * s_P
                        pxz_s = dg_gll_to_fv(pxz_a, i, j, k, bw_gll, Val(ND)) * s_P
                        pyz_s = dg_gll_to_fv(pyz_a, i, j, k, bw_gll, Val(ND)) * s_P
                        fill_maxwellian_1d_coeffs!(cx, Mx, vx, sqrt(pxx_s / rf_i), ux_b, ax)
                        fill_maxwellian_1d_coeffs!(cy, My, vy, sqrt(pyy_s / rf_i), uy_b, ay)
                        fill_maxwellian_1d_coeffs!(cz, Mz, vz, sqrt(pzz_s / rf_i), uz_b, az)
                    end
                    ix = i - first(rx) + 1
                    iy = j - first(ry) + 1
                    iz = k - first(rz) + 1
                    for s in 1:nn_h
                        for p in 1:Mz, m in 1:My
                            d_pm = n_s * cz[p] * cy[m]
                            for n in 1:Mx
                                val = FT(d_pm * cx[n])
                                C[n, m, p, s, ix, iy, iz] = val
                                C0[n, m, p, s, ix, iy, iz] = val
                            end
                        end
                        if !is_ele
                            if pxy_s != 0.0 && Mx >= 2 && My >= 2
                                dv = FT((2.0 * pxy_s) / (m_vol * ax * ay))
                                C[2, 2, 1, s, ix, iy, iz] += dv; C0[2, 2, 1, s, ix, iy, iz] += dv
                            end
                            if pxz_s != 0.0 && Mx >= 2 && Mz >= 2
                                dv = FT((2.0 * pxz_s) / (m_vol * ax * az))
                                C[2, 1, 2, s, ix, iy, iz] += dv; C0[2, 1, 2, s, ix, iy, iz] += dv
                            end
                            if pyz_s != 0.0 && My >= 2 && Mz >= 2
                                dv = FT((2.0 * pyz_s) / (m_vol * ay * az))
                                C[1, 2, 2, s, ix, iy, iz] += dv; C0[1, 2, 2, s, ix, iy, iz] += dv
                            end
                        end
                    end
                end
            end
        end
    end
    compute_hermite_moments!(hsim.fields, hsim.species_states, hgrid)
    return sim
end

function compute_kinetic_dt(sim::CoupledSimulation{<:BoltzXSimulation, <:HermiteSimulation})::Float64
    return compute_cfl_dt(sim.secondary) * sim.unit_bridge.inv_t
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{<:BoltzXSimulation, <:HermiteSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    hsim = sim.secondary
    dt_H = Float64(dt_kin)
    if isempty(sim.region.shapes)
        step!(hsim; dt = dt_H)
        return sim
    end
    sync_fluid_to_kinetic_fields!(sim, t_frac; overwrite_all = false)
    sync_fluid_to_kinetic_state!(sim, t_frac; mode = :buffer)
    active_mask = coupling_region_mask(sim)[hsim.grid.coupling_level + 1]
    step!(hsim; dt = dt_H, active_mask = active_mask)
    return sim
end

function sync_kinetic_to_fluid!(
        sim::CoupledSimulation{<:BoltzXSimulation{ND}, <:HermiteSimulation{ND}};
        alpha::Real = sim.config.feedback_alpha,
    ) where {ND}
    alpha_f = Float64(alpha)
    alpha_f <= 0.0 && return sim
    @timeit sim.timer "sync_hermite_to_boltzx!" begin
        vlasov = sim.primary
        hsim = sim.secondary
        hgrid = hsim.grid
        lev = hgrid.coupling_level
        L = lev + 1
        state = sim.adapter_state
        _ensure_bh_buffers!(state, vlasov, hsim)

        extract_hermite_moments!(
            state.h_rho, state.h_mx, state.h_my, state.h_mz,
            state.h_pxx, state.h_pyy, state.h_pzz,
            state.h_pxy, state.h_pxz, state.h_pyz,
            hsim.species_states, hgrid;
            pe_mf = state.h_pe,
        )

        cs_mf = coupling_region_mask(sim)[L]
        has_blend = sim.region.blend_width > 0.0 && length(sim.sdf_weights) >= L
        w_mf = has_blend ? sim.sdf_weights[L] : cs_mf
        hw_gll = hsim.basis_f64.w
        nn_b = vlasov.grid.P^ND
        is_f2d = (ND <= 2)
        inv_rho = sim.unit_bridge.inv_rho
        inv_m = sim.unit_bridge.inv_rho * sim.unit_bridge.inv_v
        inv_P = sim.unit_bridge.inv_P
        inv_B = sim.unit_bridge.inv_B
        inv_E = sim.unit_bridge.inv_E
        bf = vlasov.fields
        hf = hsim.fields

        # Blend (B, E, Pe) and prepare shifted-Maxwellian seed arrays on active cells
        AMReX.each_fab(state.seed_n) do mfi, vbx, sn_a
            sux_a = AMReX.array4(state.seed_ux, mfi)
            suy_a = AMReX.array4(state.seed_uy, mfi)
            suz_a = AMReX.array4(state.seed_uz, mfi)
            svth_a = AMReX.array4(state.seed_vth, mfi)
            cs_a = AMReX.iarray4(cs_mf, mfi)
            w_a = has_blend ? AMReX.array4(w_mf, mfi) : nothing
            rho_a = AMReX.array4(state.h_rho, mfi)
            mx_a = AMReX.array4(state.h_mx, mfi)
            my_a = AMReX.array4(state.h_my, mfi)
            mz_a = AMReX.array4(state.h_mz, mfi)
            pxx_a = AMReX.array4(state.h_pxx, mfi)
            pyy_a = AMReX.array4(state.h_pyy, mfi)
            pzz_a = AMReX.array4(state.h_pzz, mfi)
            pe_a = AMReX.array4(state.h_pe, mfi)
            hbx_a = AMReX.array4(hf.Bx, mfi)
            hby_a = AMReX.array4(hf.By, mfi)
            hbz_a = AMReX.array4(hf.Bz, mfi)
            hex_a = AMReX.array4(hf.Ex, mfi)
            hey_a = AMReX.array4(hf.Ey, mfi)
            hez_a = AMReX.array4(hf.Ez, mfi)
            bbx_a = AMReX.array4(bf.Bx[L], mfi)
            bby_a = AMReX.array4(bf.By[L], mfi)
            bbz_a = AMReX.array4(bf.Bz[L], mfi)
            bex_a = AMReX.array4(bf.Ex[L], mfi)
            bey_a = AMReX.array4(bf.Ey[L], mfi)
            bez_a = AMReX.array4(bf.Ez[L], mfi)
            bpe_a = AMReX.array4(bf.Pe[L], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                kc = is_f2d ? 0 : k
                st_b = cs_a[i, j, kc, 1]
                (Bit.is_true_leaf(st_b) && Bit.is_kinetic_active(st_b)) || continue
                eff_a = w_a !== nothing ? alpha_f * w_a[i, j, kc, 1] : alpha_f
                eff_a > 0.0 || continue
                om = 1.0 - eff_a
                bx_v = dg_gll_to_fv(hbx_a, i, j, k, hw_gll, Val(ND)) * inv_B
                by_v = dg_gll_to_fv(hby_a, i, j, k, hw_gll, Val(ND)) * inv_B
                bz_v = dg_gll_to_fv(hbz_a, i, j, k, hw_gll, Val(ND)) * inv_B
                ex_v = dg_gll_to_fv(hex_a, i, j, k, hw_gll, Val(ND)) * inv_E
                ey_v = dg_gll_to_fv(hey_a, i, j, k, hw_gll, Val(ND)) * inv_E
                ez_v = dg_gll_to_fv(hez_a, i, j, k, hw_gll, Val(ND)) * inv_E
                pe_v = max(1.0e-12, dg_gll_to_fv(pe_a, i, j, k, hw_gll, Val(ND)) * inv_P)
                for s in 1:nn_b
                    bbx_a[i, j, k, s] = om * bbx_a[i, j, k, s] + eff_a * bx_v
                    bby_a[i, j, k, s] = om * bby_a[i, j, k, s] + eff_a * by_v
                    bbz_a[i, j, k, s] = om * bbz_a[i, j, k, s] + eff_a * bz_v
                    bex_a[i, j, k, s] = om * bex_a[i, j, k, s] + eff_a * ex_v
                    bey_a[i, j, k, s] = om * bey_a[i, j, k, s] + eff_a * ey_v
                    bez_a[i, j, k, s] = om * bez_a[i, j, k, s] + eff_a * ez_v
                    bpe_a[i, j, k, s] = om * bpe_a[i, j, k, s] + eff_a * pe_v
                end
                rv = max(1.0e-30, dg_gll_to_fv(rho_a, i, j, k, hw_gll, Val(ND)) * inv_rho)
                ux_v = (dg_gll_to_fv(mx_a, i, j, k, hw_gll, Val(ND)) * inv_m) / rv
                uy_v = (dg_gll_to_fv(my_a, i, j, k, hw_gll, Val(ND)) * inv_m) / rv
                uz_v = (dg_gll_to_fv(mz_a, i, j, k, hw_gll, Val(ND)) * inv_m) / rv
                pxx_v = max(0.0, dg_gll_to_fv(pxx_a, i, j, k, hw_gll, Val(ND)) * inv_P)
                pyy_v = max(0.0, dg_gll_to_fv(pyy_a, i, j, k, hw_gll, Val(ND)) * inv_P)
                pzz_v = max(0.0, dg_gll_to_fv(pzz_a, i, j, k, hw_gll, Val(ND)) * inv_P)
                p_iso = max(1.0e-12, (pxx_v + pyy_v + pzz_v) / 3.0)
                vth_v = sqrt(p_iso / rv)
                for s in 1:nn_b
                    sn_a[i, j, k, s] = rv
                    sux_a[i, j, k, s] = ux_v
                    suy_a[i, j, k, s] = uy_v
                    suz_a[i, j, k, s] = uz_v
                    svth_a[i, j, k, s] = vth_v
                end
            end
        end

        set_cells_maxwellian!(
            vlasov.phase[L], vlasov.basis_x, vlasov.basis_v, vlasov.grid,
            state.seed_n, state.seed_ux, state.seed_uy, state.seed_uz, state.seed_vth,
            cs_mf, st -> Bit.is_true_leaf(st) && Bit.is_kinetic_active(st),
        )
        compute_moments!(vlasov.fields, vlasov.phase[L], vlasov.basis_v, vlasov.grid; n_floor = vlasov.n_floor)
        geom_l = AMReX.geometry(vlasov.grid, lev)
        for mf in (bf.Bx[L], bf.By[L], bf.Bz[L], bf.Ex[L], bf.Ey[L], bf.Ez[L], bf.Pe[L], bf.n[L], bf.ux[L], bf.uy[L], bf.uz[L])
            fill_field_ghosts!(mf, geom_l, vlasov.grid.P, Val(ND); is_periodic = vlasov.grid.is_periodic)
        end
    end
    return sim
end

function regrid_secondary!(sim::CoupledSimulation{<:BoltzXSimulation, <:HermiteSimulation}, ::Real = sim.time)
    vlasov = sim.primary
    hsim = sim.secondary
    reallocate_fields!(hsim)
    sim.region_mask = _allocate_owned_region_mask(vlasov.grid)
    mark_coupling_region!(
        coupling_region_mask(sim), vlasov.grid, sim.region;
        levels = active_coupling_levels(vlasov.grid, sim.config),
    )
    _reset_adapter_buffers_after_load!(sim)
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
    sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    return sim
end

end # module LingXiaoCouplingBoltzXHermiteExt
