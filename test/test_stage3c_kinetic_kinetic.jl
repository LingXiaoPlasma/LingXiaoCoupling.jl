# ==============================================================================
# Milestone 3C Tests: Kinetic <-> Kinetic Shared-AmrCore Coupling
#   - HybridSimulation <-> ImplicitPICSimulation
#   - HybridSimulation <-> ExplicitPICSimulation
#   - BoltzXSimulation <-> ImplicitPICSimulation (coupling-owned region_mask)
#   - BoltzXSimulation <-> HermiteSimulation (macroscopic moments, owned mask)
# ==============================================================================

@testset "Milestone 3C: Kinetic <-> Kinetic Coupling" begin
    # Helper: shared-AmrCore PICGrid pair
    function _make_pic_pair(; n_cells = (8, 8, 1), max_grid_size = 8)
        gcfg = LingXiaoPIC.GridConfig(
            n_cells = n_cells, prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true), max_level = 0, max_grid_size = max_grid_size,
            n_ghost = 2,
        )
        pg1 = PICGrid(gcfg)
        pg2 = PICGrid(pg1.amr, gcfg)
        return pg1, pg2
    end

    fbc = FieldBCConfig()
    pbc = ParticleBCConfig()
    sp_hyb = [SpeciesConfig(mass = 1.0, charge = 1.0, density = 1.0, ppc = (2, 2, 1), u_th = (0.2, 0.2, 0.2))]
    sp_fp = [
        SpeciesConfig(mass = 1.0, charge = 1.0, density = 1.0, ppc = (2, 2, 1), u_th = (0.2, 0.2, 0.2)),
        SpeciesConfig(mass = 0.04, charge = -1.0, density = 1.0, ppc = (2, 2, 1), u_th = (1.0, 1.0, 1.0)),
    ]
    h_scfg = HybridSolverConfig(electron_temperature = 0.5, use_hall = true, use_upwind = false)
    imp_scfg = ImplicitSolverConfig(tol = 1.0e-6, max_iter = 50, charge_conserving = false, correct_divE = true)
    exp_scfg = ExplicitSolverConfig(n_subcycle = 1, use_predictor_corrector = false)
    reg_box = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),)

    # 1. HybridSimulation <-> ImplicitPICSimulation
    pg_h1, pg_f1 = _make_pic_pair()
    hyb1 = HybridSimulation(pg_h1, sp_hyb; solver_cfg = h_scfg, field_bc = fbc, part_bc = pbc)
    for l in 1:AMReX.n_levels(pg_h1)
        AMReX.each_fab(hyb1.center_B[l]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = 0.0; arr[i, j, k, 2] = 0.0; arr[i, j, k, 3] = 1.0
            end
        end
        LingXiaoPIC.average_center_to_node!(hyb1.center_B[l], hyb1.node_B[l]; is_fake_2d = pg_h1.is_fake_2d)
    end
    imp1 = ImplicitPICSimulation(pg_f1, sp_fp; solver_cfg = imp_scfg, field_bc = fbc, part_bc = pbc)
    sim_hi = CoupledSimulation(
        hyb1, imp1;
        pic_shapes = reg_box, buffer_width = 0.125,
        config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 1, time_interp_mhd = false),
    )
    @test sim_hi.primary.grid.amr === sim_hi.secondary.grid.amr
    @test isfinite(compute_kinetic_dt(sim_hi))
    couple!(sim_hi, :both)
    step!(sim_hi, 0.002)
    step!(sim_hi, 0.002)
    @test sim_hi.step == 2
    ok_hi = true
    AMReX.each_fab(hyb1.center_B[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, c in 1:3
            isfinite(arr[i, j, k, c]) || (ok_hi = false)
        end
    end
    @test ok_hi

    # 2. HybridSimulation <-> ExplicitPICSimulation
    pg_h2, pg_f2 = _make_pic_pair()
    hyb2 = HybridSimulation(pg_h2, sp_hyb; solver_cfg = h_scfg, field_bc = fbc, part_bc = pbc)
    for l in 1:AMReX.n_levels(pg_h2)
        AMReX.each_fab(hyb2.center_B[l]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = 0.0; arr[i, j, k, 2] = 0.0; arr[i, j, k, 3] = 1.0
            end
        end
        LingXiaoPIC.average_center_to_node!(hyb2.center_B[l], hyb2.node_B[l]; is_fake_2d = pg_h2.is_fake_2d)
    end
    exp2 = ExplicitPICSimulation(pg_f2, sp_fp; solver_cfg = exp_scfg, field_bc = fbc, part_bc = pbc)
    sim_he = CoupledSimulation(
        hyb2, exp2;
        pic_shapes = reg_box, buffer_width = 0.125,
        config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 1, time_interp_mhd = false),
    )
    @test isfinite(compute_kinetic_dt(sim_he))
    couple!(sim_he, :both)
    step!(sim_he, 0.002)
    step!(sim_he, 0.002)
    @test sim_he.step == 2
    ok_he = true
    AMReX.each_fab(hyb2.center_B[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, c in 1:3
            isfinite(arr[i, j, k, c]) || (ok_he = false)
        end
    end
    @test ok_he

    # 3. BoltzXSimulation <-> ImplicitPICSimulation (coupling-owned region_mask)
    gcfg_b = LingXiaoPIC.GridConfig(
        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
        n_ghost = 2,
    )
    pg_b = PICGrid(gcfg_b)
    bgrid1 = LingXiaoBoltzX.DGGrid{2}(
        pg_b.amr, (4, 4, 4), ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0));
        P = 2, Pv = 2, max_grid_size = (8, 8, 1), Bx0 = 0.0,
    )
    bsim1 = LingXiaoBoltzX.Simulation(;
        dim = 2, Nv = (4, 4, 4), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        P = 2, Pv = 2, cfl = 0.2, electron_model = :pe, Te = 0.5, stepper = :ssprk3,
        grid_override = bgrid1,
    )
    LingXiaoBoltzX.init_maxwellian!(
        bsim1;
        n_fn = (x, y, z) -> 1.0,
        u_fn = (x, y, z) -> (0.0, 0.0, 0.0),
        B_fn = (x, y, z) -> (0.0, 0.0, 1.0),
        vth = 0.5,
    )
    AMReX.set_val!(bsim1.fields.Pe[1], 0.5)

    imp_b = ImplicitPICSimulation(pg_b, sp_fp; solver_cfg = imp_scfg, field_bc = fbc, part_bc = pbc)
    sim_bp = CoupledSimulation(
        bsim1, imp_b;
        pic_shapes = reg_box, buffer_width = 0.125,
        config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 1, time_interp_mhd = false),
    )
    @test !isempty(sim_bp.region_mask)
    @test sim_bp.primary.grid.amr === sim_bp.secondary.grid.amr
    @test isfinite(compute_kinetic_dt(sim_bp))
    couple!(sim_bp, :both)
    step!(sim_bp, 0.001)
    step!(sim_bp, 0.001)
    @test sim_bp.step == 2
    ok_bp = true
    AMReX.each_fab(bsim1.fields.Bz[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, s in 1:bsim1.fields.n_nodes
            isfinite(arr[i, j, k, s]) || (ok_bp = false)
        end
    end
    @test ok_bp

    # 4. BoltzXSimulation <-> HermiteSimulation (macroscopic moments, coupling-owned mask)
    pg_bh = PICGrid(gcfg_b)
    bgrid2 = LingXiaoBoltzX.DGGrid{2}(
        pg_bh.amr, (4, 4, 4), ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0));
        P = 2, Pv = 2, max_grid_size = (8, 8, 1), Bx0 = 0.0,
    )
    bsim2 = LingXiaoBoltzX.Simulation(;
        dim = 2, Nv = (4, 4, 4), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        P = 2, Pv = 2, cfl = 0.2, electron_model = :pe, Te = 0.5, stepper = :ssprk3,
        grid_override = bgrid2,
    )
    LingXiaoBoltzX.init_maxwellian!(
        bsim2;
        n_fn = (x, y, z) -> 1.0,
        u_fn = (x, y, z) -> (0.0, 0.0, 0.0),
        B_fn = (x, y, z) -> (0.0, 0.0, 1.0),
        vth = 0.5,
    )
    AMReX.set_val!(bsim2.fields.Pe[1], 0.5)
    hgrid_b = LingXiaoHermite.HermiteGrid{2}(pg_bh.amr; P = 2, coupling_level = 0)
    sp_h = [
        LingXiaoHermite.HermiteSpecies(:e; q = -1.0, m = 1.0 / 25.0, Nv = (3, 3, 3), alpha = (2.0, 2.0, 2.0)),
        LingXiaoHermite.HermiteSpecies(:i; q = 1.0, m = 1.0, Nv = (3, 3, 3), alpha = (1.0, 1.0, 1.0)),
    ]
    hsim_b = LingXiaoHermite.HermiteSimulation(hgrid_b; species = sp_h, wpe_wce = 2.0)
    sim_bh = CoupledSimulation(
        bsim2, hsim_b;
        pic_shapes = reg_box, buffer_width = 0.125,
        config = CouplingConfig(feedback_alpha = 1.0, n_subcycles = 1, time_interp_mhd = false),
    )
    @test !isempty(sim_bh.region_mask)
    @test sim_bh.primary.grid.amr === sim_bh.secondary.grid.amr
    @test isfinite(compute_kinetic_dt(sim_bh))
    sync_fluid_to_kinetic_fields!(sim_bh, 1.0; overwrite_all = true)
    sync_fluid_to_kinetic_state!(sim_bh, 1.0; mode = :init)
    sync_kinetic_to_fluid!(sim_bh; alpha = 1.0)
    step!(sim_bh, 0.0002)
    step!(sim_bh, 0.0002)
    @test sim_bh.step == 2
    ok_bh = true
    AMReX.each_fab(bsim2.fields.Bz[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, s in 1:bsim2.fields.n_nodes
            isfinite(arr[i, j, k, s]) || (ok_bh = false)
        end
    end
    @test ok_bh
end
