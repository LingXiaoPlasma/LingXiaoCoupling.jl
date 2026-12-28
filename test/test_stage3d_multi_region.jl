# ==============================================================================
# Milestone 3D Tests: MultiRegionCoupledSimulation (N-Solver & 3-Tier Nested)
# ==============================================================================

@testset "Milestone 3D: MultiRegionCoupledSimulation" begin
    bc_per = BCConfig()
    scfg_m = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, n_stage = 2, cfl = 0.4, use_threading = false)

    # 1. Disjoint 2-region coupling on one AmrCore: MhdEq primary + FiveMomentEq{2} (left) + Hermite (right)
    #    Also verify primary union mask preserves non-coupling bits (e.g. bit 20), 2-level AMR regrid_coupled!, and checkpointing.
    function _make_disjoint_mr(; max_level::Int = 0, refine_shapes::Vector{AbstractGeoShape} = AbstractGeoShape[])
        gcfg = GridConfig(
            n_cells = (16, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 1.0, 1.0),
            is_periodic = (true, true, true), max_level = max_level, max_grid_size = 8,
            blocking_factor = 4, n_ghost = 2,
        )
        fg0 = FluidGrid(gcfg; refine_shapes = refine_shapes)
        fg1 = FluidGrid(fg0.amr, gcfg; refine_shapes = refine_shapes)
        fl0 = FluidSolver(fg0, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_m, bc_cfg = bc_per)
        fl1 = FluidSolver(fg1, FiveMomentPhysics(FiveMomentEq{2}; q_over_m = (1.0, -25.0), c_light = 2.0, hyp_decay = 0.1); solver_cfg = scfg_m, bc_cfg = bc_per)
        init_state!(fl0, (x, y, z) -> SVector(1.0, 0.01, 0.0, 0.0, 0.2, 0.1, 0.9, 0.5); is_primitive = true)

        # Stamp a non-coupling status bit (bit 20) on cell (0, 0, 0) to verify union mask preserves it
        AMReX.each_fab(fg0.cell_status[1]) do _, vbx, cs_a
            rx, ry, rz = AMReX.bounds(vbx)
            if 0 in rx && 0 in ry && 0 in rz
                cs_a[0, 0, 0, 1] |= Int32(1) << 20
            end
        end

        e1_sim = CoupledFluidSimulation(
            fl0, fl1;
            pic_shapes = (BoxShape((0.125, 0.125, -1.0), (0.625, 0.875, 2.0)),),
            buffer_width = 0.125,
            config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 1, coupling_levels = :all),
        )
        # Edge 2 on the right using a second MhdEq FluidSolver (supports full multi-level AMR regrid & checkpoint)
        fg2 = FluidGrid(fg0.amr, gcfg; refine_shapes = refine_shapes)
        fl2 = FluidSolver(fg2, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_m, bc_cfg = bc_per)
        e2_sim = CoupledFluidSimulation(
            fl0, fl2;
            pic_shapes = (BoxShape((1.375, 0.125, -1.0), (1.875, 0.875, 2.0)),),
            buffer_width = 0.125,
            config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 1, coupling_levels = :all),
        )
        msim = MultiRegionCoupledSimulation(
            fl0,
            (
                CouplingEdge(e1_sim; name = :five_mom, priority = 1),
                CouplingEdge(e2_sim; name = :mhd_patch, priority = 2),
            );
            config = CouplingConfig(time_interp_mhd = false),
        )
        return msim
    end

    msim = _make_disjoint_mr()
    @test !msim.has_overlap
    @test msim.edges[1].sim.primary.grid.amr === msim.edges[2].sim.secondary.grid.amr

    # Verify non-coupling bit 20 was preserved and union mask includes both edges
    bit20_ok = true
    n_owner1 = 0
    n_owner2 = 0
    n_union_active = 0
    AMReX.each_fab(msim.primary.grid.cell_status[1]) do mfi, vbx, p_a
        o_a = AMReX.iarray4(msim.owner_id[1], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            if i == 0 && j == 0 && k == 0
                bit20_ok &= ((p_a[i, j, k, 1] & (Int32(1) << 20)) != 0)
            end
            o_a[i, j, k, 1] == 1 && (n_owner1 += 1)
            o_a[i, j, k, 1] == 2 && (n_owner2 += 1)
            Bit.is_kinetic_active(p_a[i, j, k, 1]) && (n_union_active += 1)
        end
    end
    @test bit20_ok
    @test n_owner1 > 0 && n_owner2 > 0
    @test n_union_active == n_owner1 + n_owner2

    step!(msim, 0.001)
    step!(msim, 0.001)
    @test msim.step == 2
    ok_mr = true
    AMReX.each_fab(msim.primary.state_new[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, c in 1:nvar(MhdEq)
            isfinite(arr[i, j, k, c]) || (ok_mr = false)
        end
    end
    @test ok_mr

    # Checkpoint round-trip
    mktempdir() do tmpdir
        chk_dir = joinpath(tmpdir, "mr_chk")
        LingXiaoCoupling.save_checkpoint!(msim, chk_dir)
        msim_rst = _make_disjoint_mr()
        init_state!(msim_rst.primary, (x, y, z) -> SVector(2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0); is_primitive = true)
        LingXiaoCoupling.load_checkpoint!(msim_rst, chk_dir)
        @test msim_rst.step == msim.step
        @test msim_rst.time ≈ msim.time rtol = 1.0e-12
        max_chk = 0.0
        AMReX.each_fab(msim.primary.state_new[1]) do mfi, vbx, a1
            a2 = AMReX.array4(msim_rst.primary.state_new[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, c in 1:nvar(MhdEq)
                max_chk = max(max_chk, abs(a1[i, j, k, c] - a2[i, j, k, c]))
            end
        end
        @test max_chk < 1.0e-12
    end

    # 2-level AMR regrid_coupled!
    msim_amr = _make_disjoint_mr(; max_level = 1, refine_shapes = AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))])
    step!(msim_amr, 0.001)
    regrid_coupled!(msim_amr, msim_amr.time)
    step!(msim_amr, 0.001)
    @test msim_amr.step == 2
    @test AMReX.n_levels(msim_amr.primary.grid) == AMReX.n_levels(msim_amr.edges[1].sim.secondary.grid)
    @test AMReX.n_levels(msim_amr.primary.grid) == AMReX.n_levels(msim_amr.edges[2].sim.secondary.grid)

    # 2. Priority overlap arbitration: Edge 2 (priority 5) beats Edge 1 (priority 1) on overlap
    gcfg_ov = GridConfig(
        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
        blocking_factor = 4, n_ghost = 2,
    )
    fg_p = FluidGrid(gcfg_ov)
    fg_e1 = FluidGrid(fg_p.amr, gcfg_ov)
    fg_e2 = FluidGrid(fg_p.amr, gcfg_ov)
    fl_p = FluidSolver(fg_p, MhdPhysics(MhdEq); solver_cfg = scfg_m, bc_cfg = bc_per)
    fl_e1 = FluidSolver(fg_e1, MhdPhysics(MhdEq); solver_cfg = scfg_m, bc_cfg = bc_per)
    fl_e2 = FluidSolver(fg_e2, MhdPhysics(MhdEq); solver_cfg = scfg_m, bc_cfg = bc_per)
    init_state!(fl_p, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
    sim_o1 = CoupledFluidSimulation(
        fl_p, fl_e1;
        pic_shapes = (BoxShape((0.125, 0.125, -1.0), (0.75, 0.875, 2.0)),),
        buffer_width = 0.0, config = CouplingConfig(feedback_alpha = 1.0),
    )
    sim_o2 = CoupledFluidSimulation(
        fl_p, fl_e2;
        pic_shapes = (BoxShape((0.375, 0.125, -1.0), (0.875, 0.875, 2.0)),),
        buffer_width = 0.0, config = CouplingConfig(feedback_alpha = 1.0),
    )
    msim_ov = MultiRegionCoupledSimulation(
        fl_p,
        (
            CouplingEdge(sim_o1; name = :low_prio, priority = 1),
            CouplingEdge(sim_o2; name = :high_prio, priority = 5),
        );
        config = CouplingConfig(time_interp_mhd = false),
    )
    @test msim_ov.has_overlap
    # Set distinct densities on edge 1 (rho=1.5) and edge 2 (rho=2.5) and invoke feedback arbitration directly
    AMReX.each_fab(fl_e1.state_new[1]) do _, vbx, a
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            a[i, j, k, iRho(MhdEq)] = 1.5
        end
    end
    AMReX.each_fab(fl_e2.state_new[1]) do _, vbx, a
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            a[i, j, k, iRho(MhdEq)] = 2.5
        end
    end
    LingXiaoCoupling._run_edge_feedback!(msim_ov, msim_ov.edges[1], 1)
    LingXiaoCoupling._run_edge_feedback!(msim_ov, msim_ov.edges[2], 2)
    ov_ok = true
    n_ov = 0
    AMReX.each_fab(fl_p.state_new[1]) do mfi, vbx, p_a
        o_a = AMReX.iarray4(msim_ov.owner_id[1], mfi)
        e1_a = AMReX.iarray4(msim_ov.edges[1].region_mask[1], mfi)
        e2_a = AMReX.iarray4(msim_ov.edges[2].region_mask[1], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            in1 = Bit.is_kinetic_active(e1_a[i, j, k, 1])
            in2 = Bit.is_kinetic_active(e2_a[i, j, k, 1])
            if in1 && in2
                n_ov += 1
                (o_a[i, j, k, 1] == 2 && p_a[i, j, k, iRho(MhdEq)] ≈ 2.5) || (ov_ok = false)
            elseif in1
                (o_a[i, j, k, 1] == 1 && p_a[i, j, k, iRho(MhdEq)] ≈ 1.5) || (ov_ok = false)
            end
        end
    end
    @test n_ov > 0
    @test ov_ok

    # 3. 3-tier nested hierarchy: MhdEq -> FiveMomentEq{2} -> HermiteSimulation on one AmrCore
    fg_t1 = FluidGrid(gcfg_ov)
    fg_t2 = FluidGrid(fg_t1.amr, gcfg_ov)
    fl_t1 = FluidSolver(fg_t1, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_m, bc_cfg = bc_per)
    fl_t2 = FluidSolver(fg_t2, FiveMomentPhysics(FiveMomentEq{2}; q_over_m = (1.0, -25.0), c_light = 2.0, hyp_decay = 0.1); solver_cfg = scfg_m, bc_cfg = bc_per)
    init_state!(fl_t1, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.8, 0.5); is_primitive = true)

    sim_t12 = CoupledFluidSimulation(
        fl_t1, fl_t2;
        pic_shapes = (BoxShape((0.125, 0.125, -1.0), (0.875, 0.875, 2.0)),),
        buffer_width = 0.125,
        config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 2),
    )
    sim_t23 = CoupledMhdHermiteSimulation(
        fl_t2;
        Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125,
        feedback_alpha = 0.5,
    )
    msim_3t = MultiRegionCoupledSimulation(
        fl_t1,
        (CouplingEdge(sim_t12; name = :tier2_5m, priority = 1, child = sim_t23),);
        config = CouplingConfig(time_interp_mhd = true),
    )
    @test msim_3t.primary.grid.amr === sim_t23.secondary.grid.amr
    @test sim_t12.snapshot === msim_3t.snapshot
    @test sim_t23.snapshot !== msim_3t.snapshot
    step!(msim_3t, 0.0002)
    step!(msim_3t, 0.0002)
    @test msim_3t.step == 2
    @test fl_t2.step == 4
    @test sim_t23.step == 4
    ok_3t = true
    AMReX.each_fab(fl_t1.state_new[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, c in 1:nvar(MhdEq)
            isfinite(arr[i, j, k, c]) || (ok_3t = false)
        end
    end
    @test ok_3t

    # 4. A single-edge multi-region run reproduces the plain two-solver run, including time
    #    interpolation of the primary while subcycling
    function _run_single_edge(; multi::Bool, interp::Bool)
        fl_a = FluidSolver(FluidGrid(gcfg_ov), MhdPhysics(MhdEq); solver_cfg = scfg_m, bc_cfg = bc_per)
        fg_b = FluidGrid(fl_a.grid.amr, gcfg_ov)
        fl_b = FluidSolver(fg_b, MhdPhysics(MhdEq); solver_cfg = scfg_m, bc_cfg = bc_per)
        init_state!(
            fl_a, (x, y, z) -> SVector(1.0 + 0.3 * sinpi(2x), 0.5, 0.0, 0.0, 0.0, 0.1, 0.5, 0.5);
            is_primitive = true,
        )
        cfg = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 2, time_interp_mhd = interp)
        pair = CoupledFluidSimulation(
            fl_a, fl_b;
            pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
            buffer_width = 0.125, config = cfg,
        )
        sim = multi ? MultiRegionCoupledSimulation(fl_a, (CouplingEdge(pair),); config = cfg) : pair
        for _ in 1:3
            step!(sim, 0.01)
        end
        rho = Float64[]
        for fl in (fl_a, fl_b)
            AMReX.each_fab(fl.state_new[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                append!(rho, arr[i, j, k, iRho(MhdEq)] for i in rx, j in ry, k in rz)
            end
        end
        return rho
    end
    rho_pair = _run_single_edge(; multi = false, interp = true)
    @test _run_single_edge(; multi = true, interp = true) ≈ rho_pair rtol = 1.0e-13
    @test !isapprox(_run_single_edge(; multi = true, interp = false), rho_pair; rtol = 1.0e-6)

    # 5. CPU-only couplings refuse a GPU grid up front instead of dereferencing device pointers
    fg_gpu = FluidGrid((f === :is_gpu ? true : getfield(fg_p, f) for f in fieldnames(FluidGrid))...)
    fl_gpu = FluidSolver(fg_gpu, MhdPhysics(MhdEq); solver_cfg = scfg_m, bc_cfg = bc_per)
    not_on_gpu = r"not yet supported on GPU"
    @test_throws not_on_gpu CoupledFluidSimulation(fl_gpu, fl_e1)
    @test_throws not_on_gpu MultiRegionCoupledSimulation(fl_gpu, (CouplingEdge(sim_o1),))
end
