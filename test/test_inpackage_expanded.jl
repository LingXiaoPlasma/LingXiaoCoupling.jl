# ==============================================================================
# Milestones B & C Tests: Expanded In-Package Fluid <-> Fluid & PIC <-> PIC Pairs
# ==============================================================================

@testset "Milestone B: Expanded Fluid <-> Fluid Coupling Pairs" begin
    bc_per = BCConfig()
    gcfg = GridConfig(
        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
        blocking_factor = 4, n_ghost = 2,
    )
    scfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, n_stage = 2, cfl = 0.4, use_threading = false)
    scfg_msk = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, n_stage = 2, cfl = 0.4, use_threading = false, use_active_cell_mask = true)
    reg_box = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),)

    function _cell0(solver, comp::Int)
        v = Ref(0.0)
        AMReX.each_fab(solver.state_new[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            v[] = arr[first(rx) + 3, first(ry) + 3, first(rz), comp]
        end
        return v[]
    end

    # 1. Heterogeneous single-fluid MHD <-> MHD: MhdEq <-> MhdPeEq, MhdAnisoPEq, MhdMultiSpeciesEq{2}
    fg1 = FluidGrid(gcfg)
    fg2 = FluidGrid(fg1.amr, gcfg)
    fl_mhd = FluidSolver(fg1, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
    fl_pe = FluidSolver(fg2, MhdPhysics(MhdPeEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
    init_state!(fl_mhd, (x, y, z) -> SVector(1.2, 0.1, -0.05, 0.0, 0.8, 0.6, 0.0, 1.0); is_primitive = true)
    sim_mp = CoupledFluidSimulation(
        fl_mhd, fl_pe; pic_shapes = reg_box, buffer_width = 0.125,
        config = CouplingConfig(feedback_alpha = 1.0, Te_Ti_ratio = 0.25),
    )
    @test isapprox(_cell0(fl_pe, iPe(MhdPeEq)), 0.2; atol = 1.0e-12)
    @test isapprox(_cell0(fl_pe, iP(MhdPeEq)), 0.8; atol = 1.0e-12)
    couple!(sim_mp, :both)
    @test isapprox(_cell0(fl_mhd, iP(MhdEq)), 1.0; atol = 1.0e-12)

    # MhdEq <-> MhdAnisoPEq
    fg3 = FluidGrid(fg1.amr, gcfg)
    fl_an = FluidSolver(fg3, MhdPhysics(MhdAnisoPEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
    sim_ma = CoupledFluidSimulation(fl_mhd, fl_an; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 1.0))
    @test isapprox(_cell0(fl_an, iPpar(MhdAnisoPEq)), 1.0; atol = 1.0e-12)
    step!(sim_ma, 0.002)
    @test sim_ma.step == 1
    @test isapprox(_cell0(fl_mhd, iRho(MhdEq)), 1.2; atol = 1.0e-11)

    # MhdEq <-> MhdMultiSpeciesEq{2}
    EqMS = LingXiaoFluid.MhdMultiSpeciesEq{2}
    fg4 = FluidGrid(fg1.amr, gcfg)
    fl_ms = FluidSolver(fg4, MhdPhysics(EqMS; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
    init_state!(fl_ms, (x, y, z) -> SVector(1.0, 0.7, 0.3, 0.0, 0.0, 0.0, 0.8, 0.6, 0.0, 1.0); is_primitive = true)
    sim_mms = CoupledFluidSimulation(fl_mhd, fl_ms; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 1.0))
    @test isapprox(_cell0(fl_ms, LingXiaoFluid.iSp0(EqMS)), 0.7 * 1.2; atol = 1.0e-12)
    @test isapprox(_cell0(fl_ms, LingXiaoFluid.iSp0(EqMS) + 1), 0.3 * 1.2; atol = 1.0e-12)
    couple!(sim_mms, :both)
    @test isapprox(_cell0(fl_mhd, iRho(MhdEq)), 1.2; atol = 1.0e-12)

    # 2. Moment-Maxwell hierarchy: Five <-> Six <-> Ten (exact gyrotropic tensor rotation in rotated B + c_light bridge!)
    fg_mm1 = FluidGrid(gcfg)
    fg_mm2 = FluidGrid(fg_mm1.amr, gcfg)
    fg_mm3 = FluidGrid(fg_mm1.amr, gcfg)
    fl_6m = FluidSolver(fg_mm1, SixMomentPhysics(SixMomentEq{2}; c_light = 10.0, q_over_m = (1.0, -25.0)); solver_cfg = scfg, bc_cfg = bc_per)
    fl_10m = FluidSolver(fg_mm2, TenMomentPhysics(TenMomentEq{2}; c_light = 5.0, q_over_m = (1.0, -25.0)); solver_cfg = scfg, bc_cfg = bc_per)
    fl_5m = FluidSolver(fg_mm3, FiveMomentPhysics(FiveMomentEq{2}; c_light = 10.0, q_over_m = (1.0, -25.0)); solver_cfg = scfg, bc_cfg = bc_per)

    # Rotated B = (1, 1, 0)/sqrt(2), P_iso = 1.0, P_par = 1.6 -> P_perp = 0.7
    # Pxx = Pyy = 1.15, Pxy = 0.45, Pzz = 0.7, Pxz = Pyz = 0
    inv_s2 = inv(sqrt(2.0))
    init_state!(
        fl_6m,
        (x, y, z) -> SVector(
            1.0, 0.0, 0.0, 0.0, 1.6, 1.0,
            0.04, 0.0, 0.0, 0.0, 0.5, 0.5,
            inv_s2, inv_s2, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
        );
        is_primitive = true,
    )
    sim_6_10 = CoupledFluidSimulation(fl_6m, fl_10m; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 1.0))
    @test sim_6_10.unit_bridge.s_t ≈ 2.0
    @test sim_6_10.unit_bridge.s_P ≈ 0.25
    # Verify rotated tensor components in TenMoment (scaled by s_P = 0.25)
    @test isapprox(_cell0(fl_10m, iFluidPxx(TenMomentEq{2}, 1)), 1.15 * 0.25; atol = 1.0e-12)
    @test isapprox(_cell0(fl_10m, iFluidPyy(TenMomentEq{2}, 1)), 1.15 * 0.25; atol = 1.0e-12)
    @test isapprox(_cell0(fl_10m, iFluidPxy(TenMomentEq{2}, 1)), 0.45 * 0.25; atol = 1.0e-12)
    @test isapprox(_cell0(fl_10m, iFluidPzz(TenMomentEq{2}, 1)), 0.70 * 0.25; atol = 1.0e-12)
    # Round-trip feedback back into SixMoment must recover exact (Ppar, P) < 1e-12
    sync_kinetic_to_fluid!(sim_6_10; alpha = 1.0)
    @test isapprox(_cell0(fl_6m, iFluidPpar(SixMomentEq{2}, 1)), 1.6; atol = 1.0e-12)
    @test isapprox(_cell0(fl_6m, iFluidP(SixMomentEq{2}, 1)), 1.0; atol = 1.0e-12)

    # Five <-> Ten (both directions)
    init_state!(
        fl_5m,
        (x, y, z) -> SVector(
            1.0, 0.0, 0.0, 0.0, 0.9,
            0.04, 0.0, 0.0, 0.0, 0.3,
            inv_s2, inv_s2, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
        );
        is_primitive = true,
    )
    sim_5_10 = CoupledFluidSimulation(fl_5m, fl_10m; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 1.0))
    couple!(sim_5_10, :both)
    @test isapprox(_cell0(fl_5m, iFluidP(FiveMomentEq{2}, 1)), 0.9; atol = 1.0e-12)
    @test isapprox(_cell0(fl_5m, iFluidP(FiveMomentEq{2}, 2)), 0.3; atol = 1.0e-12)

    sim_10_6 = CoupledFluidSimulation(fl_10m, fl_6m; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 1.0))
    couple!(sim_10_6, :both)
    @test isapprox(_cell0(fl_6m, iFluidP(SixMomentEq{2}, 1)), 0.9; atol = 1.0e-12)

    # 3. MultiIonEq{2, true} <-> MultiIonEq{2, false}
    fg_mi1 = FluidGrid(gcfg)
    fg_mi2 = FluidGrid(fg_mi1.amr, gcfg)
    fl_mi_pe = FluidSolver(fg_mi1, MultiIonPhysics(MultiIonEq{2, true}; mass_ion = (1.0, 16.0), charge_ion = (1.0, 1.0)); solver_cfg = scfg, bc_cfg = bc_per)
    fl_mi_no = FluidSolver(fg_mi2, MultiIonPhysics(MultiIonEq{2, false}; mass_ion = (1.0, 16.0), charge_ion = (1.0, 1.0)); solver_cfg = scfg, bc_cfg = bc_per)
    init_state!(
        fl_mi_pe,
        (x, y, z) -> SVector(
            0.8, 0.0, 0.0, 0.0, 0.4,
            0.4, 0.0, 0.0, 0.0, 0.2,
            0.0, 0.0, 1.0,
            0.3,
        );
        is_primitive = true,
    )
    sim_mi_pair = CoupledFluidSimulation(fl_mi_pe, fl_mi_no; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 1.0, Te_Ti_ratio = 0.5))
    p_tot_no = _cell0(fl_mi_no, iFluidP(MultiIonEq{2, false}, 1)) + _cell0(fl_mi_no, iFluidP(MultiIonEq{2, false}, 2))
    @test isapprox(p_tot_no, 0.9; atol = 1.0e-12)
    sync_kinetic_to_fluid!(sim_mi_pair; alpha = 1.0)
    @test isapprox(_cell0(fl_mi_pe, iPe(MultiIonEq{2, true})), 0.3; atol = 1.0e-12)

    # 4. MultiIonEq{2, true} <-> FiveMomentEq{3} & TenMomentEq{3} (quasineutral electrons + active_mask_only)
    fg_mi3 = FluidGrid(fg_mi1.amr, gcfg)
    fl_5m3 = FluidSolver(fg_mi3, FiveMomentPhysics(FiveMomentEq{3}; q_over_m = (1.0, 1.0 / 16.0, -25.0), c_light = 10.0); solver_cfg = scfg_msk, bc_cfg = bc_per)
    sim_mi_5m = CoupledFluidSimulation(fl_mi_pe, fl_5m3; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 1.0), active_mask_only = true)
    # Quasineutral electron density: (1.0*0.8 + (1/16)*0.4) / 25.0 = 0.825 / 25.0 = 0.033
    @test isapprox(_cell0(fl_5m3, iFluidRho(FiveMomentEq{3}, 3)), 0.825 / 25.0; atol = 1.0e-12)
    @test isapprox(_cell0(fl_5m3, iFluidP(FiveMomentEq{3}, 3)), 0.3; atol = 1.0e-12)
    couple!(sim_mi_5m, :both)
    @test isapprox(_cell0(fl_mi_pe, iFluidRho(MultiIonEq{2, true}, 1)), 0.8; atol = 1.0e-12)
    @test isapprox(_cell0(fl_mi_pe, iFluidRho(MultiIonEq{2, true}, 2)), 0.4; atol = 1.0e-12)
    @test isapprox(_cell0(fl_mi_pe, iPe(MultiIonEq{2, true})), 0.3; atol = 1.0e-12)

    # Reverse: FiveMomentEq{3} -> MultiIonEq{2, true}
    sim_5m_mi = CoupledFluidSimulation(fl_5m3, fl_mi_pe; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 1.0))
    couple!(sim_5m_mi, :both)
    @test isapprox(_cell0(fl_5m3, iFluidP(FiveMomentEq{3}, 3)), 0.3; atol = 1.0e-12)

    # 5. Reversed fidelity: TenMomentEq{2} -> MhdEq & MultiIonEq{2, true} -> MhdEq
    fg_rev1 = FluidGrid(gcfg)
    fg_rev2 = FluidGrid(fg_rev1.amr, gcfg)
    fl_10r = FluidSolver(fg_rev1, TenMomentPhysics(TenMomentEq{2}; c_light = 10.0, q_over_m = (1.0, -25.0)); solver_cfg = scfg, bc_cfg = bc_per)
    fl_mhdr = FluidSolver(fg_rev2, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
    init_state!(
        fl_10r,
        (x, y, z) -> SVector(
            0.96, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.5,
            0.04, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.25, 0.0, 0.25,
            0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
        );
        is_primitive = true,
    )
    sim_10_mhd = CoupledFluidSimulation(fl_10r, fl_mhdr; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 1.0))
    @test isapprox(_cell0(fl_mhdr, iRho(MhdEq)), 1.0; atol = 1.0e-12)
    @test isapprox(_cell0(fl_mhdr, iP(MhdEq)), 0.75; atol = 1.0e-12)
    step!(sim_10_mhd, 0.001)
    @test sim_10_mhd.step == 1

    # 6. ScalarEq <-> MhdEq must still throw ArgumentError
    fg_s1 = FluidGrid(gcfg)
    fg_s2 = FluidGrid(fg_s1.amr, gcfg)
    fl_sc = FluidSolver(fg_s1, LingXiaoFluid.ScalarPhysics(); solver_cfg = scfg, bc_cfg = bc_per)
    fl_mhd_s = FluidSolver(fg_s2, MhdPhysics(MhdEq); solver_cfg = scfg, bc_cfg = bc_per)
    @test_throws ArgumentError CoupledFluidSimulation(fl_sc, fl_mhd_s; pic_shapes = reg_box)
end

@testset "Milestone C: Expanded PIC <-> PIC Coupling Pairs" begin
    pgcfg = PICGridConfig(
        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
        n_ghost = 2,
    )
    fbc_p = FieldBCConfig()
    pbc_p = ParticleBCConfig()
    sp_fp = [
        SpeciesConfig(name = "ion", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02)),
        SpeciesConfig(name = "elec", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1)),
    ]
    sp_hy = [
        SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05)),
    ]
    reg_box = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),)
    icfg = ImplicitSolverConfig(theta = 0.55, cfl = 0.4, max_iter = 20, tol = 1.0e-6)
    ecfg = ExplicitSolverConfig(n_subcycle = 1, cfl = 0.4, shape_order = 1)
    hcfg = HybridSolverConfig(electron_temperature = 0.1, use_hall = false, use_upwind = false)

    function _fill_uniform_B!(sim, bx::Float64)
        AMReX.each_fab(sim.center_B[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = bx
                arr[i, j, k, 2] = 0.0
                arr[i, j, k, 3] = 0.0
            end
        end
        LingXiaoPIC.average_center_to_node!(sim.center_B[1], sim.node_B[1]; is_fake_2d = sim.grid.is_fake_2d)
        LingXiaoPIC.apply_node_B_bc!(sim, 0, sim.node_B[1]; clamp_lev_boundary = true)
    end

    function _max_abs_B_diff(sim, bx_ref::Float64)
        md = Ref(0.0)
        AMReX.each_fab(sim.center_B[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                md[] = max(md[], abs(arr[i, j, k, 1] - bx_ref))
            end
        end
        return md[]
    end

    # 1. ImplicitPIC -> ExplicitPIC
    g1 = PICGrid(pgcfg)
    g2 = PICGrid(g1.amr, pgcfg)
    imp1 = ImplicitPICSimulation(g1, sp_fp; solver_cfg = icfg, field_bc = fbc_p, part_bc = pbc_p)
    exp1 = ExplicitPICSimulation(g2, sp_fp; solver_cfg = ecfg, field_bc = fbc_p, part_bc = pbc_p)
    _fill_uniform_B!(imp1, 1.0)
    for sp in imp1.species
        init_particles_maxwellian!(sp, g1)
    end
    cs_ie = CoupledSimulation(imp1, exp1; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 0.5))
    @test imp1.grid.amr === exp1.grid.amr
    @test isapprox(_max_abs_B_diff(exp1, 1.0), 0.0; atol = 1.0e-14)
    @test step!(cs_ie, 0.005) == 0.005
    @test cs_ie.step == 1
    @test isfinite(_max_abs_B_diff(imp1, 1.0)) && isfinite(_max_abs_B_diff(exp1, 1.0))
    # Checkpoint/restart round-trip for FullPIC <-> FullPIC
    mktempdir() do d
        LingXiaoCoupling.save_checkpoint!(cs_ie, d)
        step!(cs_ie, 0.005)
        @test cs_ie.step == 2
        LingXiaoCoupling.load_checkpoint!(cs_ie, d)
        @test cs_ie.step == 1
    end
    regrid_coupled!(cs_ie, cs_ie.time)
    @test cs_ie.step == 1

    # 2. ExplicitPIC -> ImplicitPIC (reverse direction)
    g3 = PICGrid(pgcfg)
    g4 = PICGrid(g3.amr, pgcfg)
    exp2 = ExplicitPICSimulation(g3, sp_fp; solver_cfg = ecfg, field_bc = fbc_p, part_bc = pbc_p)
    imp2 = ImplicitPICSimulation(g4, sp_fp; solver_cfg = icfg, field_bc = fbc_p, part_bc = pbc_p)
    _fill_uniform_B!(exp2, 0.75)
    for sp in exp2.species
        init_particles_maxwellian!(sp, g3)
    end
    cs_ei = CoupledSimulation(exp2, imp2; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 0.5))
    @test isapprox(_max_abs_B_diff(imp2, 0.75), 0.0; atol = 1.0e-14)
    @test step!(cs_ei, 0.005) == 0.005
    @test cs_ei.step == 1
    @test isfinite(_max_abs_B_diff(exp2, 0.75))

    # 3. Homogeneous ImplicitPIC <-> ImplicitPIC & ExplicitPIC <-> ExplicitPIC
    g5 = PICGrid(pgcfg)
    g6 = PICGrid(g5.amr, pgcfg)
    imp_a = ImplicitPICSimulation(g5, sp_fp; solver_cfg = icfg, field_bc = fbc_p, part_bc = pbc_p)
    imp_b = ImplicitPICSimulation(g6, sp_fp; solver_cfg = icfg, field_bc = fbc_p, part_bc = pbc_p)
    _fill_uniform_B!(imp_a, 0.5)
    for sp in imp_a.species
        init_particles_maxwellian!(sp, g5)
    end
    cs_ii = CoupledSimulation(imp_a, imp_b; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 0.5))
    @test step!(cs_ii, 0.005) == 0.005
    @test cs_ii.step == 1

    g7 = PICGrid(pgcfg)
    g8 = PICGrid(g7.amr, pgcfg)
    exp_a = ExplicitPICSimulation(g7, sp_fp; solver_cfg = ecfg, field_bc = fbc_p, part_bc = pbc_p)
    exp_b = ExplicitPICSimulation(g8, sp_fp; solver_cfg = ecfg, field_bc = fbc_p, part_bc = pbc_p)
    _fill_uniform_B!(exp_a, 0.5)
    for sp in exp_a.species
        init_particles_maxwellian!(sp, g7)
    end
    cs_ee = CoupledSimulation(exp_a, exp_b; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 0.5))
    @test step!(cs_ee, 0.005) == 0.005
    @test cs_ee.step == 1

    # 4. Homogeneous Hybrid <-> Hybrid + checkpoint/restart + reseed_primary_particles
    gh1 = PICGrid(pgcfg)
    gh2 = PICGrid(gh1.amr, pgcfg)
    hy1 = HybridSimulation(gh1, sp_hy; solver_cfg = hcfg, field_bc = fbc_p, part_bc = pbc_p)
    hy2 = HybridSimulation(gh2, sp_hy; solver_cfg = hcfg, field_bc = fbc_p, part_bc = pbc_p)
    _fill_uniform_B!(hy1, 1.0)
    for sp in hy1.species
        init_particles_maxwellian!(sp, gh1)
    end
    cs_hh = CoupledSimulation(hy1, hy2; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 0.5))
    @test isapprox(_max_abs_B_diff(hy2, 1.0), 0.0; atol = 1.0e-14)
    @test step!(cs_hh, 0.005) == 0.005
    @test cs_hh.step == 1
    mktempdir() do d
        LingXiaoCoupling.save_checkpoint!(cs_hh, d)
        step!(cs_hh, 0.005)
        @test cs_hh.step == 2
        LingXiaoCoupling.load_checkpoint!(cs_hh, d)
        @test cs_hh.step == 1
    end

    # Verify reseed_primary_particles = true prunes before repopulating (no particle doubling)
    ghr1 = PICGrid(pgcfg)
    ghr2 = PICGrid(ghr1.amr, pgcfg)
    hyr1 = HybridSimulation(ghr1, sp_hy; solver_cfg = hcfg, field_bc = fbc_p, part_bc = pbc_p)
    hyr2 = HybridSimulation(ghr2, sp_hy; solver_cfg = hcfg, field_bc = fbc_p, part_bc = pbc_p)
    _fill_uniform_B!(hyr1, 1.0)
    for sp in hyr1.species
        init_particles_maxwellian!(sp, ghr1)
    end
    np_before = Int(AMReX.total_number_of_particles(hyr1.species[1].pc))
    cs_hh_r = CoupledSimulation(
        hyr1, hyr2;
        pic_shapes = reg_box,
        buffer_width = 0.125,
        config = CouplingConfig(feedback_alpha = 0.5),
        reseed_primary_particles = true,
    )
    @test step!(cs_hh_r, 0.005) == 0.005
    np_after = Int(AMReX.total_number_of_particles(hyr1.species[1].pc))
    @test isfinite(_max_abs_B_diff(hyr1, 1.0))
    @test np_after == np_before

    # 5. Hybrid <-> FullPIC checkpoint/restart round-trip (verifies reset_snapshot_buffers! fix)
    gh3 = PICGrid(pgcfg)
    gf3 = PICGrid(gh3.amr, pgcfg)
    hy3 = HybridSimulation(gh3, sp_hy; solver_cfg = hcfg, field_bc = fbc_p, part_bc = pbc_p)
    ex3 = ExplicitPICSimulation(gf3, sp_fp; solver_cfg = ecfg, field_bc = fbc_p, part_bc = pbc_p)
    _fill_uniform_B!(hy3, 1.0)
    for sp in hy3.species
        init_particles_maxwellian!(sp, gh3)
    end
    cs_hf = CoupledSimulation(hy3, ex3; pic_shapes = reg_box, buffer_width = 0.125, config = CouplingConfig(feedback_alpha = 0.5))
    step!(cs_hf, 0.005)
    mktempdir() do d
        LingXiaoCoupling.save_checkpoint!(cs_hf, d)
        step!(cs_hf, 0.005)
        LingXiaoCoupling.load_checkpoint!(cs_hf, d)
        @test cs_hf.step == 1
        @test !cs_hf.snapshot.valid
    end
end
