# ==============================================================================
# Milestone 1 Regression Tests (Bugs & Sibling Contract Fixes)
# ==============================================================================

using LingXiaoBase: LingXiaoBase
using LingXiaoFluid: LingXiaoFluid

@testset "Milestone 1: Bug Fixes & Sibling Contracts" begin
    bc_per = BCConfig(
        xlo = BC_PERIODIC, xhi = BC_PERIODIC,
        ylo = BC_PERIODIC, yhi = BC_PERIODIC,
        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
    )
    scfg_m1 = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4)

    # 1. Bitmask reservation & CompositeDetector isbitstype
    @test LingXiaoBase.Bit.iDynNewCell_ == Int32(30)
    @test LingXiaoBase.Bit.is_dyn_new_cell(Int32(1) << 30)
    @test !LingXiaoBase.Bit.is_dyn_new_cell(Int32(0))
    cdet_tup = CompositeDetector((CurrentDensityDetector(; threshold = 0.5), PressureGradientDetector(; threshold = 0.5)); mode = :any)
    cdet_vec = CompositeDetector([CurrentDensityDetector(; threshold = 0.5), MagneticShearDetector(; threshold = 0.2)]; mode = :all)
    @test isbitstype(typeof(cdet_tup))
    @test isbitstype(typeof(cdet_vec))
    @test cdet_tup.detectors isa Tuple
    @test cdet_vec.detectors isa Tuple

    # 2. FluidGrid & PICGrid ndim_spatial + PIC simulation LingXiaoBase accessors
    gcfg_2d = GridConfig(
        n_cells = (8, 8, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_level = 0,
        max_grid_size = 8,
        blocking_factor = 4,
        n_ghost = 2,
    )
    fg_m1 = FluidGrid(gcfg_2d)
    @test LingXiaoBase.ndim_spatial(fg_m1) == 2

    fl_m1 = FluidSolver(fg_m1, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_m1, bc_cfg = bc_per)
    init_state!(fl_m1, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)

    sp_fp = [
        SpeciesConfig(name = "ion", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01)),
        SpeciesConfig(name = "electron", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05)),
    ]

    # 3. Implicit Full-PIC: LingXiaoBase accessors, update_dynamic_region!, load_checkpoint! + DynamicRegionShape
    dyn_imp = DynamicRegionShape([BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))])
    sim_imp = CoupledMhdImplicitPicSimulation(
        fl_m1, sp_fp;
        pic_shapes = (dyn_imp,),
        buffer_width = 0.0,
        config = CouplingConfig(feedback_alpha = 0.5, preserve_kinetic_on_regrid = true),
        pic_solver_cfg = ImplicitSolverConfig(tol = 1.0e-8, max_iter = 50, charge_conserving = false),
    )
    @test grid(sim_imp.secondary) === sim_imp.secondary.grid
    @test LingXiaoBase.ndim_spatial(sim_imp.secondary.grid) == 2
    @test simulation_time(sim_imp.secondary) == sim_imp.secondary.time
    @test simulation_step(sim_imp.secondary) == sim_imp.secondary.step
    @test units(sim_imp.secondary) === sim_imp.secondary.units

    # Dynamic region update (previously threw MethodError: no method matching grid(::ImplicitPICSimulation))
    new_boxes = [BoxShape((0.125, 0.125, -1.0), (0.875, 0.875, 2.0))]
    update_dynamic_region!(sim_imp, new_boxes)
    @test length(dyn_imp.boxes) == 1
    @test step!(sim_imp, 0.001) == 0.001

    # Check coupled_checkpoint_callback is exported
    cb = coupled_checkpoint_callback("chk_test"; dn = 10)
    @test cb.dir == "chk_test"

    mktempdir() do tmpdir
        chk = joinpath(tmpdir, "imp_chk")
        save_checkpoint!(sim_imp, chk)
        @test isfile(joinpath(chk, "Header"))
        @test occursin("dynamic_boxes", read(joinpath(chk, "Header"), String))

        fg_r = FluidGrid(gcfg_2d)
        fl_r = FluidSolver(fg_r, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_m1, bc_cfg = bc_per)
        init_state!(fl_r, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
        dyn_r = DynamicRegionShape(BoxShape{Float64}[])
        sim_r = CoupledMhdImplicitPicSimulation(
            fl_r, sp_fp;
            pic_shapes = (dyn_r,),
            buffer_width = 0.0,
            config = CouplingConfig(feedback_alpha = 0.5),
            pic_solver_cfg = ImplicitSolverConfig(tol = 1.0e-8, max_iter = 50, charge_conserving = false),
        )
        load_checkpoint!(sim_r, chk)
        @test sim_r.step == sim_imp.step
        @test sim_r.time ≈ sim_imp.time atol = 1.0e-14
        @test length(dyn_r.boxes) == 1
        @test step!(sim_r, 0.001) == 0.001
    end

    # 4. Hermite simulation_time & simulation_step overrides + checkpoint & dynamic region
    fg_hm = FluidGrid(gcfg_2d)
    fl_hm = FluidSolver(fg_hm, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_m1, bc_cfg = bc_per)
    init_state!(fl_hm, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
    dyn_hm = DynamicRegionShape([BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))])
    sim_hm = CoupledMhdHermiteSimulation(
        fl_hm;
        Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
        pic_shapes = (dyn_hm,), buffer_width = 0.125, feedback_alpha = 0.5,
    )
    @test simulation_time(sim_hm.secondary) == sim_hm.secondary.t
    @test simulation_step(sim_hm.secondary) == sim_hm.secondary.step
    update_dynamic_region!(sim_hm, [BoxShape((0.125, 0.125, -1.0), (0.875, 0.875, 2.0))])
    @test step!(sim_hm, 0.0001) == 0.0001

    # 5. BoltzX checkpoint + dynamic region
    fg_bx = FluidGrid(gcfg_2d)
    fl_bx = FluidSolver(fg_bx, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_m1, bc_cfg = bc_per)
    init_state!(fl_bx, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
    dyn_bx = DynamicRegionShape([BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))])
    sim_bx = CoupledMhdBoltzXSimulation(
        fl_bx;
        Nv = (4, 4, 4), v_bounds = (-3.0, 3.0), P = 2, Pv = 2,
        pic_shapes = (dyn_bx,), buffer_width = 0.125, feedback_alpha = 0.5,
    )
    update_dynamic_region!(sim_bx, [BoxShape((0.125, 0.125, -1.0), (0.875, 0.875, 2.0))])
    @test step!(sim_bx, 0.0005) == 0.0005

    # Hybrid-PIC inherits the fluid's analytic B0 in PIC units
    b0_dip = LingXiaoBase.Dipole(SVector(0.0, 0.0, 0.1)) + LingXiaoBase.UniformField(SVector(0.1, 0.2, 0.3))
    fl_b0 = FluidSolver(FluidGrid(gcfg_2d), MhdPhysics(MhdEq; b0_field = b0_dip); solver_cfg = scfg_m1, bc_cfg = bc_per)
    init_state!(fl_b0, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5); is_primitive = true)
    sim_b0 = CoupledMhdPicSimulation(
        fl_b0, [SpeciesConfig(charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.1, 0.1, 0.1))];
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        unit_bridge = UnitBridge(; s_B = 2.5),
    )
    x_b0 = (0.3, 0.6, 0.5)
    @test LingXiaoPIC.eval_b0(sim_b0.pic.b0.field, x_b0...) ≈ 2.5 * b0_dip(x_b0...) rtol = 1.0e-14

    # 6. FluidSolver load_checkpoint! with restore_hierarchy = false
    mktempdir() do tmpdir
        fdir = joinpath(tmpdir, "fluid_chk")
        LingXiaoFluid.save_checkpoint!(fl_m1, fdir)
        fg_f2 = FluidGrid(gcfg_2d)
        fl_f2 = FluidSolver(fg_f2, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_m1, bc_cfg = bc_per)
        LingXiaoFluid.load_checkpoint!(fl_f2, fdir; restore_hierarchy = false)
        @test fl_f2.step == fl_m1.step
        @test fl_f2.time ≈ fl_m1.time atol = 1.0e-14
    end

    # 7. _fluid_eq_type correctness on MultiIonEq & FiveMomentEq (parameters[1] is NF::Int)
    fg_eq = FluidGrid(gcfg_2d)
    fl_mi = FluidSolver(fg_eq, MultiIonPhysics(MultiIon2Eq; gamma = 5.0 / 3.0); solver_cfg = scfg_m1, bc_cfg = bc_per)
    @test LingXiaoCoupling._fluid_eq_type(fl_mi) === MultiIon2Eq
    fl_5m = FluidSolver(FluidGrid(gcfg_2d), FiveMomentPhysics(FiveMomentEq{2}; c_light = 5.0); solver_cfg = scfg_m1, bc_cfg = bc_per)
    @test LingXiaoCoupling._fluid_eq_type(fl_5m) === FiveMomentEq{2}
    @test typeof(fl_mi.phys).parameters[1] isa Int
    @test typeof(fl_5m.phys).parameters[1] isa Int
end
