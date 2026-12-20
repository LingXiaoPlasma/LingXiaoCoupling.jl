# ==============================================================================
# Milestone 3A Tests: Five/Six/TenMomentEq <-> LingXiaoHermite
# ==============================================================================

@testset "Milestone 3A: Moment-Maxwell <-> Hermite Coupling" begin
    scfg_5 = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, n_stage = 2, cfl = 0.4, use_threading = false)
    bc_per = BCConfig()

    # 1. FiveMomentEq{2} <-> HermiteSimulation (uniform equilibrium + direct E,B + step!)
    gcfg_5 = GridConfig(
        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
        blocking_factor = 4, n_ghost = 2,
    )
    fg_5 = FluidGrid(gcfg_5)
    phys_5 = FiveMomentPhysics(FiveMomentEq{2}; q_over_m = (1.0, -25.0), c_light = 2.0, hyp_decay = 0.1)
    fl_5 = FluidSolver(fg_5, phys_5; solver_cfg = scfg_5, bc_cfg = bc_per)
    # (rho_i, vx_i, vy_i, vz_i, p_i, rho_e, vx_e, vy_e, vz_e, p_e, Bx, By, Bz, Ex, Ey, Ez, HypB, HypE)
    u5_init = SVector(
        1.0, 0.0, 0.0, 0.0, 0.25,
        0.04, 0.0, 0.0, 0.0, 0.25,
        0.1, 0.2, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    init_state!(fl_5, (x, y, z) -> u5_init; is_primitive = true)

    csim_5 = CoupledMhdHermiteSimulation(
        fl_5;
        Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125, feedback_alpha = 1.0,
    )
    @test csim_5.adapter_state.species_to_fluid == [2, 1]
    @test csim_5.unit_bridge.s_v ≈ 0.5 rtol = 1.0e-12
    @test csim_5.unit_bridge.s_B ≈ 0.5 rtol = 1.0e-12
    @test csim_5.unit_bridge.s_E ≈ 0.25 rtol = 1.0e-12

    # Direct (E, B) sync check
    AMReX.each_fab(csim_5.secondary.fields.Bx) do _, vbx, bx_a
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            @test bx_a[i, j, k, 1] ≈ 0.1 * csim_5.unit_bridge.s_B rtol = 1.0e-12
        end
    end

    @test isfinite(compute_kinetic_dt(csim_5))
    step!(csim_5, 0.0002)
    step!(csim_5, 0.0002)
    @test csim_5.step == 2
    ok_5 = true
    AMReX.each_fab(fl_5.state_new[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            for c in 1:nvar(FiveMomentEq{2})
                isfinite(arr[i, j, k, c]) || (ok_5 = false)
            end
            (arr[i, j, k, iFluidRho(FiveMomentEq{2}, 1)] > 0.0 && arr[i, j, k, iFluidRho(FiveMomentEq{2}, 2)] > 0.0) || (ok_5 = false)
            (arr[i, j, k, iFluidP(FiveMomentEq{2}, 1)] > 0.0 && arr[i, j, k, iFluidP(FiveMomentEq{2}, 2)] > 0.0) || (ok_5 = false)
        end
    end
    @test ok_5

    # 2. TenMomentEq{2} <-> HermiteSimulation (full 6-component symmetric pressure tensor round-trip)
    fg_10 = FluidGrid(gcfg_5)
    phys_10 = TenMomentPhysics(TenMomentEq{2}; q_over_m = (1.0, -25.0), c_light = 1.0, hyp_decay = 0.1)
    fl_10 = FluidSolver(fg_10, phys_10; solver_cfg = scfg_5, bc_cfg = bc_per)
    # Fluid 1 (ion): rho=1.0, u=(0.05, -0.02, 0.03), Pxx=0.40, Pxy=0.05, Pxz=-0.03, Pyy=0.30, Pyz=0.02, Pzz=0.25
    # Fluid 2 (elec): rho=0.04, u=(0.02, 0.01, -0.01), Pxx=0.35, Pxy=-0.02, Pxz=0.01, Pyy=0.28, Pyz=-0.01, Pzz=0.32
    # EM: B=(0.2, -0.3, 0.7), E=(0.01, -0.02, 0.005)
    u10_init = SVector(
        1.0, 0.05, -0.02, 0.03, 0.40, 0.05, -0.03, 0.30, 0.02, 0.25,
        0.04, 0.02, 0.01, -0.01, 0.35, -0.02, 0.01, 0.28, -0.01, 0.32,
        0.2, -0.3, 0.7, 0.01, -0.02, 0.005, 0.0, 0.0,
    )
    init_state!(fl_10, (x, y, z) -> u10_init; is_primitive = true)

    csim_10 = CoupledMhdHermiteSimulation(
        fl_10;
        Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125, feedback_alpha = 1.0,
    )
    @test csim_10.adapter_state.species_to_fluid == [2, 1]

    # Save exact pre-sync conservative state on active cells, perturb fluid slightly, or round-trip directly
    sync_fluid_to_kinetic_state!(csim_10, 1.0; mode = :init)
    sync_fluid_to_kinetic_fields!(csim_10, 1.0; overwrite_all = true)
    sync_kinetic_to_fluid!(csim_10; alpha = 1.0)

    max_err_10 = 0.0
    n_active_10 = 0
    cs_10 = coupling_region_mask(csim_10)[1]
    AMReX.each_fab(fl_10.state_new[1]) do mfi, vbx, arr
        cs_a = AMReX.iarray4(cs_10, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            Bit.is_kinetic_active(cs_a[i, j, k, 1]) || continue
            n_active_10 += 1
            for f in 1:2
                rho0 = f == 1 ? 1.0 : 0.04
                ux0 = f == 1 ? 0.05 : 0.02
                uy0 = f == 1 ? -0.02 : 0.01
                uz0 = f == 1 ? 0.03 : -0.01
                pxx0 = f == 1 ? 0.40 : 0.35
                pxy0 = f == 1 ? 0.05 : -0.02
                pxz0 = f == 1 ? -0.03 : 0.01
                pyy0 = f == 1 ? 0.30 : 0.28
                pyz0 = f == 1 ? 0.02 : -0.01
                pzz0 = f == 1 ? 0.25 : 0.32
                max_err_10 = max(max_err_10, abs(arr[i, j, k, iFluidRho(TenMomentEq{2}, f)] - rho0))
                max_err_10 = max(max_err_10, abs(arr[i, j, k, iFluidMx(TenMomentEq{2}, f)] - rho0 * ux0))
                max_err_10 = max(max_err_10, abs(arr[i, j, k, iFluidMy(TenMomentEq{2}, f)] - rho0 * uy0))
                max_err_10 = max(max_err_10, abs(arr[i, j, k, iFluidMz(TenMomentEq{2}, f)] - rho0 * uz0))
                max_err_10 = max(max_err_10, abs(arr[i, j, k, iFluidPxx(TenMomentEq{2}, f)] - pxx0))
                max_err_10 = max(max_err_10, abs(arr[i, j, k, iFluidPxy(TenMomentEq{2}, f)] - pxy0))
                max_err_10 = max(max_err_10, abs(arr[i, j, k, iFluidPxz(TenMomentEq{2}, f)] - pxz0))
                max_err_10 = max(max_err_10, abs(arr[i, j, k, iFluidPyy(TenMomentEq{2}, f)] - pyy0))
                max_err_10 = max(max_err_10, abs(arr[i, j, k, iFluidPyz(TenMomentEq{2}, f)] - pyz0))
                max_err_10 = max(max_err_10, abs(arr[i, j, k, iFluidPzz(TenMomentEq{2}, f)] - pzz0))
            end
            max_err_10 = max(max_err_10, abs(arr[i, j, k, iBx(TenMomentEq{2})] - 0.2))
            max_err_10 = max(max_err_10, abs(arr[i, j, k, iBy(TenMomentEq{2})] - (-0.3)))
            max_err_10 = max(max_err_10, abs(arr[i, j, k, iBz(TenMomentEq{2})] - 0.7))
            max_err_10 = max(max_err_10, abs(arr[i, j, k, iEx(TenMomentEq{2})] - 0.01))
            max_err_10 = max(max_err_10, abs(arr[i, j, k, iEy(TenMomentEq{2})] - (-0.02)))
            max_err_10 = max(max_err_10, abs(arr[i, j, k, iEz(TenMomentEq{2})] - 0.005))
        end
    end
    @test n_active_10 > 0
    @test max_err_10 < 1.0e-10

    step!(csim_10, 0.0002)
    step!(csim_10, 0.0002)
    @test csim_10.step == 2
    ok_10 = true
    AMReX.each_fab(fl_10.state_new[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, c in 1:nvar(TenMomentEq{2})
            isfinite(arr[i, j, k, c]) || (ok_10 = false)
        end
    end
    @test ok_10

    # 3. SixMomentEq{2} <-> HermiteSimulation (non-axis-aligned B, distinct Ppar != Pperp round-trip)
    fg_6 = FluidGrid(gcfg_5)
    phys_6 = SixMomentPhysics(SixMomentEq{2}; q_over_m = (1.0, -25.0), c_light = 1.0, hyp_decay = 0.1)
    fl_6 = FluidSolver(fg_6, phys_6; solver_cfg = scfg_5, bc_cfg = bc_per)
    # SixMomentEq{2} layout per fluid: (Rho, Mx, My, Mz, Ppar, P)
    u6_init = SVector(
        1.0, 0.03, -0.02, 0.01, 0.45, 0.30,
        0.04, 0.01, 0.02, -0.01, 0.20, 0.28,
        0.3, -0.4, 0.5, 0.01, -0.01, 0.02, 0.0, 0.0,
    )
    init_state!(fl_6, (x, y, z) -> u6_init; is_primitive = true)

    csim_6 = CoupledMhdHermiteSimulation(
        fl_6;
        Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125, feedback_alpha = 1.0,
    )
    sync_fluid_to_kinetic_state!(csim_6, 1.0; mode = :init)
    sync_fluid_to_kinetic_fields!(csim_6, 1.0; overwrite_all = true)
    sync_kinetic_to_fluid!(csim_6; alpha = 1.0)

    max_err_6 = 0.0
    n_active_6 = 0
    cs_6 = coupling_region_mask(csim_6)[1]
    AMReX.each_fab(fl_6.state_new[1]) do mfi, vbx, arr
        cs_a = AMReX.iarray4(cs_6, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            Bit.is_kinetic_active(cs_a[i, j, k, 1]) || continue
            n_active_6 += 1
            max_err_6 = max(max_err_6, abs(arr[i, j, k, iFluidPpar(SixMomentEq{2}, 1)] - 0.45))
            max_err_6 = max(max_err_6, abs(arr[i, j, k, iFluidP(SixMomentEq{2}, 1)] - 0.30))
            max_err_6 = max(max_err_6, abs(arr[i, j, k, iFluidPpar(SixMomentEq{2}, 2)] - 0.20))
            max_err_6 = max(max_err_6, abs(arr[i, j, k, iFluidP(SixMomentEq{2}, 2)] - 0.28))
        end
    end
    @test n_active_6 > 0
    @test max_err_6 < 1.0e-10

    step!(csim_6, 0.0002)
    step!(csim_6, 0.0002)
    @test csim_6.step == 2
    ok_6 = true
    AMReX.each_fab(fl_6.state_new[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, c in 1:nvar(SixMomentEq{2})
            isfinite(arr[i, j, k, c]) || (ok_6 = false)
        end
    end
    @test ok_6
end
