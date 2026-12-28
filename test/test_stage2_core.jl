# ==============================================================================
# Milestone 2 Tests: Generic UnitBridge, Factored Regrid/CT Migration & Core
# ==============================================================================

@testset "Milestone 2: Generalized Shared-AmrCore Infrastructure" begin
    # 1. Generic UnitBridge across physical unit systems + L0 mismatch on HybridUnits
    hu = HybridUnits()
    mu_match = MhdUnits(; L0 = hu.di, rho0 = hu.n0 * hu.m_i, U0 = hu.vA)
    mu_bad = MhdUnits(; L0 = 2.0 * hu.di, rho0 = hu.n0 * hu.m_i, U0 = hu.vA)
    @test_throws ArgumentError build_unit_bridge(mu_bad, hu)

    # Physical <-> Physical, Mhd <-> Mhd, Hybrid <-> Physical, Hybrid <-> Hermite
    mu_2 = MhdUnits(; L0 = hu.di, rho0 = 4.0 * hu.n0 * hu.m_i, U0 = 2.0 * hu.vA)
    b_mm = build_unit_bridge(mu_match, mu_2)
    @test b_mm.s_rho ≈ 0.25 rtol = 1.0e-12
    @test b_mm.s_v ≈ 0.5 rtol = 1.0e-12
    @test b_mm.s_t ≈ 2.0 rtol = 1.0e-12
    b_mm_inv = build_unit_bridge(mu_2, mu_match)
    @test b_mm_inv.s_rho ≈ b_mm.inv_rho rtol = 1.0e-12
    @test b_mm_inv.s_v ≈ b_mm.inv_v rtol = 1.0e-12

    pu = LingXiaoCoupling._default_pic_physical_units(mu_match)
    b_hp = build_unit_bridge(hu, pu)
    b_ph = build_unit_bridge(pu, hu)
    @test b_hp.s_B * b_ph.s_B ≈ 1.0 rtol = 1.0e-12
    @test b_hp.s_E * b_ph.s_E ≈ 1.0 rtol = 1.0e-12

    # Symmetric NormalizedUnits bridges
    b_bp = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); primary_kind = :boltzx, secondary_kind = :pic)
    b_pb = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); primary_kind = :pic, secondary_kind = :boltzx)
    @test b_bp.s_B ≈ sqrt(4.0 * π)
    @test b_bp.s_B * b_pb.s_B ≈ 1.0 rtol = 1.0e-12

    b_pp = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); primary_kind = :pic, secondary_kind = :pic)
    @test b_pp.s_B == 1.0 && b_pp.s_t == 1.0 && b_pp.s_rho == 1.0

    b_5h = build_unit_bridge(
        NormalizedUnits(), NormalizedUnits();
        primary_kind = :fluid, secondary_kind = :hermite,
        primary_phys = FiveMomentPhysics(FiveMomentEq{2}; c_light = 5.0),
    )
    @test b_5h.s_t ≈ 5.0
    @test b_5h.s_v ≈ 0.2
    @test b_5h.s_B ≈ 0.2
    @test b_5h.s_E ≈ 0.04

    p5a = FiveMomentPhysics(FiveMomentEq{2}; c_light = 10.0)
    p5b = FiveMomentPhysics(FiveMomentEq{2}; c_light = 5.0)
    b_ff = build_unit_bridge(
        NormalizedUnits(), NormalizedUnits();
        primary_kind = :fluid, secondary_kind = :fluid,
        primary_phys = p5a, secondary_phys = p5b,
    )
    @test b_ff.s_t ≈ 2.0
    @test b_ff.s_v ≈ 0.5

    # 2. FluidSolver snapshot_for_regrid / reallocate_and_restore_after_regrid! (including CT)
    bc_per = BCConfig(
        xlo = BC_PERIODIC, xhi = BC_PERIODIC,
        ylo = BC_PERIODIC, yhi = BC_PERIODIC,
        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
    )
    gcfg_ct = GridConfig(
        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 0, max_grid_size = 4,
        blocking_factor = 4, n_ghost = 2,
    )
    fg_ct = FluidGrid(gcfg_ct)
    fl_ct = FluidSolver(
        fg_ct, MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
        solver_cfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4, use_ct = true),
        bc_cfg = bc_per,
    )
    init_state!(fl_ct, (x, y, z) -> SVector(1.0, 0.1, 0.0, 0.0, 1.0, 0.2 * sin(2π * x), 0.0, 0.5); is_primitive = true)
    snap_ct = LingXiaoFluid.snapshot_for_regrid(fl_ct)
    @test snap_ct.use_ct == true
    @test length(snap_ct.old_face_B) == 1
    b_norm_before = AMReX.norm0(fl_ct.face_B[1][2], 0, 0)
    LingXiaoFluid.reallocate_and_restore_after_regrid!(fl_ct, snap_ct, fl_ct.time; migrate_only = true)
    @test isapprox(AMReX.norm0(fl_ct.face_B[1][2], 0, 0), b_norm_before; rtol = 1.0e-14)
    @test isapprox(AMReX.norm0(fl_ct.face_B_old[1][2], 0, 0), b_norm_before; rtol = 1.0e-14)

    # 3. coupling_region_mask accessor on CoupledSimulation
    sim_mask = _make_coupled_sim(; max_level = 0)
    @test length(sim_mask.fluid.grid.cell_status) == 1
    fg_h = FluidGrid(gcfg_ct)
    fl_h = FluidSolver(fg_h, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD), bc_cfg = bc_per)
    init_state!(fl_h, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5); is_primitive = true)
    cs_h = CoupledMhdHermiteSimulation(
        fl_h; Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.0,
    )
    @test coupling_region_mask(cs_h) === fl_h.grid.cell_status

    # 4. Cached buffers are reused on an unchanged layout and rejected on a changed one
    matches = LingXiaoCoupling._matches_grid_layout
    sim_l = _make_coupled_sim(; max_level = 1)
    g_l = sim_l.pic.grid
    @test matches([AMReX.allocate_cell_mf(g_l, lev, 1, 0) for lev in 0:1], g_l)
    @test matches([AMReX.allocate_node_mf(g_l, lev, 1, 0) for lev in 0:1], g_l; nodal = true)
    ba_fine = AMReX.box_array(g_l, 1)
    AMReX.max_size!(ba_fine, 4, 4, 4)
    mf_fine = AMReX.MultiFab(ba_fine, AMReX.DistributionMapping(ba_fine), 1, 0)
    @test !matches([AMReX.allocate_cell_mf(g_l, 0, 1, 0), mf_fine], g_l)
    @test !matches([AMReX.allocate_cell_mf(g_l, 0, 1, 0)], g_l)

    sync_fluid_to_kinetic_state!(sim_l; mode = :buffer)
    seed = sim_l.adapter_state.seed_rho
    @test matches(seed, g_l)
    sync_fluid_to_kinetic_state!(sim_l; mode = :buffer)
    @test sim_l.adapter_state.seed_rho === seed
    regrid_coupled!(sim_l)
    @test isempty(seed)
end
