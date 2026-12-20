# ==============================================================================
# Milestone 3B Tests: Fluid <-> Fluid Shared-AmrCore Coupling
# ==============================================================================

@testset "Milestone 3B: Fluid <-> Fluid Coupling" begin
    bc_per = BCConfig()
    scfg_pin = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MC, n_stage = 2, cfl = 0.4, use_threading = false, use_active_cell_mask = false)
    scfg_mask = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MC, n_stage = 2, cfl = 0.4, use_threading = false, use_active_cell_mask = true)

    # 1. Homogeneous MhdEq <-> MhdEq: pinning vs opt-in active-cell mask agreement
    function _make_mhd_wave(scfg_sec; active_mask_only::Bool, units_sec = NormalizedUnits())
        gcfg = GridConfig(
            n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
            blocking_factor = 4, n_ghost = 2,
        )
        fg1 = FluidGrid(gcfg)
        fg2 = FluidGrid(fg1.amr, gcfg)
        fl1 = FluidSolver(fg1, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_pin, bc_cfg = bc_per)
        fl2 = FluidSolver(fg2, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_sec, bc_cfg = bc_per, units = units_sec)
        init_state!(
            fl1,
            (x, y, z) -> SVector(
                1.0 + 0.05 * sin(2π * x),
                0.05 * sin(2π * x),
                0.05 * cos(2π * y),
                0.0,
                1.0,
                0.05 * sin(2π * x),
                0.05 * cos(2π * y),
                0.5,
            );
            is_primitive = true,
        )
        reg_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),)
        csim = CoupledFluidSimulation(
            fl1, fl2;
            pic_shapes = reg_shapes,
            buffer_width = 0.125,
            config = CouplingConfig(feedback_alpha = 1.0, n_subcycles = 1),
            active_mask_only = active_mask_only,
        )
        return csim
    end

    # active_mask_only = true without solver_cfg.use_active_cell_mask must throw
    gcfg_chk = GridConfig(
        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
        blocking_factor = 4, n_ghost = 2,
    )
    fg_c1 = FluidGrid(gcfg_chk)
    fg_c2 = FluidGrid(fg_c1.amr, gcfg_chk)
    fl_c1 = FluidSolver(fg_c1, MhdPhysics(MhdEq); solver_cfg = scfg_pin, bc_cfg = bc_per)
    fl_c2 = FluidSolver(fg_c2, MhdPhysics(MhdEq); solver_cfg = scfg_pin, bc_cfg = bc_per)
    @test_throws ArgumentError CoupledFluidSimulation(
        fl_c1, fl_c2;
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125,
        active_mask_only = true,
    )

    sim_pin = _make_mhd_wave(scfg_pin; active_mask_only = false)
    sim_msk = _make_mhd_wave(scfg_mask; active_mask_only = true)
    @test sim_pin.primary.grid.amr === sim_pin.secondary.grid.amr
    for _ in 1:5
        dt = min(LingXiaoFluid.compute_dt(sim_pin.primary), compute_kinetic_dt(sim_pin)) * 0.5
        step!(sim_pin, dt)
        step!(sim_msk, dt)
    end
    @test sim_pin.step == 5 && sim_msk.step == 5

    max_diff_pm = 0.0
    l2_diff_pm = 0.0
    n_act = 0
    cs_m = coupling_region_mask(sim_pin)[1]
    AMReX.each_fab(sim_pin.primary.state_new[1]) do mfi, vbx, a1
        a2 = AMReX.array4(sim_msk.primary.state_new[1], mfi)
        cs_a = AMReX.iarray4(cs_m, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            Bit.is_kinetic_active(cs_a[i, j, k, 1]) || continue
            n_act += 1
            for c in 1:nvar(MhdEq)
                d = abs(a1[i, j, k, c] - a2[i, j, k, c])
                max_diff_pm = max(max_diff_pm, d)
                l2_diff_pm += d * d
            end
        end
    end
    l2_diff_pm = sqrt(l2_diff_pm / max(1, n_act * nvar(MhdEq)))
    @test n_act > 0
    @test max_diff_pm < 1.0e-2
    @test l2_diff_pm < 5.0e-3

    # 2. Heterogeneous: MhdEq <-> FiveMomentEq{2}, TenMomentEq{2}, MultiIonEq{2, true}
    function _test_hetero_mhd(phys2)
        gcfg = GridConfig(
            n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
            blocking_factor = 4, n_ghost = 2,
        )
        fg1 = FluidGrid(gcfg)
        fg2 = FluidGrid(fg1.amr, gcfg)
        fl1 = FluidSolver(fg1, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_pin, bc_cfg = bc_per)
        fl2 = FluidSolver(fg2, phys2; solver_cfg = scfg_pin, bc_cfg = bc_per)
        init_state!(fl1, (x, y, z) -> SVector(1.0, 0.02, -0.01, 0.0, 0.2, 0.3, 0.8, 0.5); is_primitive = true)
        csim = CoupledFluidSimulation(
            fl1, fl2;
            pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
            buffer_width = 0.125,
            config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 1),
        )
        @test isfinite(compute_kinetic_dt(csim))
        step!(csim, 0.001)
        step!(csim, 0.001)
        @test csim.step == 2
        ok = true
        AMReX.each_fab(fl1.state_new[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                for c in 1:nvar(MhdEq)
                    isfinite(arr[i, j, k, c]) || (ok = false)
                end
                arr[i, j, k, iRho(MhdEq)] > 0.5 || (ok = false)
                arr[i, j, k, iP(MhdEq)] > 0.1 || (ok = false)
            end
        end
        @test ok
    end

    _test_hetero_mhd(FiveMomentPhysics(FiveMomentEq{2}; q_over_m = (1.0, -25.0), c_light = 2.0, hyp_decay = 0.1))
    _test_hetero_mhd(TenMomentPhysics(TenMomentEq{2}; q_over_m = (1.0, -25.0), c_light = 2.0, hyp_decay = 0.1))
    _test_hetero_mhd(LingXiaoFluid.MultiIonPhysics(MultiIonEq{2, true}))

    # 3. 2-level AMR regrid_coupled! on MhdEq <-> MhdEq
    ref_ff = AbstractGeoShape[BoxShape((0.375, 0.375, -1.0), (0.625, 0.625, 2.0))]
    gcfg_amr = GridConfig(
        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 1, max_grid_size = 8,
        blocking_factor = 4, n_ghost = 2,
    )
    fg_a1 = FluidGrid(gcfg_amr; refine_shapes = ref_ff)
    fg_a2 = FluidGrid(fg_a1.amr, gcfg_amr; refine_shapes = ref_ff)
    fl_a1 = FluidSolver(fg_a1, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_pin, bc_cfg = bc_per)
    fl_a2 = FluidSolver(fg_a2, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_pin, bc_cfg = bc_per)
    init_state!(fl_a1, (x, y, z) -> SVector(1.0 + 0.05 * sin(2π * x), 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5); is_primitive = true)
    sim_amr = CoupledFluidSimulation(
        fl_a1, fl_a2;
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125,
        config = CouplingConfig(feedback_alpha = 0.5, coupling_levels = :all),
    )
    step!(sim_amr, 0.002)
    regrid_coupled!(sim_amr, sim_amr.time)
    step!(sim_amr, 0.002)
    @test sim_amr.step == 2
    @test AMReX.n_levels(sim_amr.primary.grid) == AMReX.n_levels(sim_amr.secondary.grid)

    # 4. Checkpoint save/load round-trip on MhdEq <-> MhdEq
    mktempdir() do tmpdir
        chk_dir = joinpath(tmpdir, "ff_chk")
        LingXiaoCoupling.save_checkpoint!(sim_pin, chk_dir)
        sim_rst = _make_mhd_wave(scfg_pin; active_mask_only = false)
        init_state!(sim_rst.primary, (x, y, z) -> SVector(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0); is_primitive = true)
        LingXiaoCoupling.load_checkpoint!(sim_rst, chk_dir)
        @test sim_rst.step == sim_pin.step
        @test sim_rst.time ≈ sim_pin.time rtol = 1.0e-12
        max_chk = 0.0
        AMReX.each_fab(sim_pin.primary.state_new[1]) do mfi, vbx, a1
            a2 = AMReX.array4(sim_rst.primary.state_new[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, c in 1:nvar(MhdEq)
                max_chk = max(max_chk, abs(a1[i, j, k, c] - a2[i, j, k, c]))
            end
        end
        @test max_chk < 1.0e-12
    end
end
