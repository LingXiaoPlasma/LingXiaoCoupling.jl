using AMReX: AMReX
using Krylov: Krylov
using LingXiaoBase: AbstractGeoShape, Bit, BoxShape, DynamicRegionShape, simulation_step,
    simulation_time
using LingXiaoCoupling
using LingXiaoFluid: AmrConfig, BCConfig, BC_PERIODIC, FLUX_RUSANOV, FiveMomentEq, FiveMomentPhysics,
    FluidGrid, FluidSolver, GridConfig, LIMITER_MINMOD, MhdEq, MhdPhysics, SolverConfig,
    TenMomentEq, TenMomentPhysics, init_state!, n_levels
using LingXiaoPIC: ExplicitPICSimulation, ExplicitSolverConfig, FieldBCConfig,
    GridConfig as PICGridConfig, ImplicitPICSimulation, ImplicitSolverConfig,
    ParticleBCConfig, PICGrid, SpeciesConfig, init_particles_maxwellian!
using StaticArrays: SVector
using Test: @test, @testset

for (pkg_name, pkg_dir) in (("LingXiaoBoltzX", "LingXiaoBoltzX.jl"), ("LingXiaoHermite", "LingXiaoHermite.jl"))
    if Base.find_package(pkg_name) === nothing
        cand = normpath(joinpath(@__DIR__, "..", "..", pkg_dir))
        isdir(cand) && push!(LOAD_PATH, cand)
    end
end
const _HAS_BOLTZX = Base.find_package("LingXiaoBoltzX") !== nothing
const _HAS_HERMITE = Base.find_package("LingXiaoHermite") !== nothing
_HAS_BOLTZX && (@eval using LingXiaoBoltzX: LingXiaoBoltzX)
_HAS_HERMITE && (@eval using LingXiaoHermite: LingXiaoHermite)

AMReX.amrex_init(false)
try
    let
        @testset "LingXiaoCoupling 2-Rank MPI Test" begin
            rank = Int(AMReX.parallel_myproc())
            nprocs = Int(AMReX.parallel_nprocs())
            @test nprocs >= 1

            refine_shapes = AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))]
            gcfg = GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true),
                max_level = 1,
                ref_ratio = 2,
                max_grid_size = 8,
                blocking_factor = 4,
                n_ghost = 2,
            )
            fgrid = FluidGrid(gcfg; refine_shapes = refine_shapes)
            phys = MhdPhysics(MhdEq; gamma = 5.0 / 3.0)
            fluid = FluidSolver(
                fgrid, phys;
                solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
                amr_cfg = AmrConfig(refine_shapes = refine_shapes, grad_threshold = 0.15),
                bc_cfg = BCConfig(
                    xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                    ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                    zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                ),
            )
            init_state!(
                fluid,
                (x, y, z) -> (
                    1.0 + 0.05 * cos(2π * x),
                    0.02 * sin(2π * y),
                    0.0,
                    0.0,
                    1.0,
                    0.05 * sin(2π * x),
                    0.0,
                    0.2,
                );
                is_primitive = true,
            )

            sp_cfgs = [
                SpeciesConfig(
                    name = "proton",
                    charge = 1.0,
                    mass = 1.0,
                    ppc = (2, 2, 1),
                    density = 1.0,
                    u_bulk = (0.0, 0.0, 0.0),
                    u_th = (0.05, 0.05, 0.05),
                ),
            ]
            coupled = CoupledMhdPicSimulation(
                fluid, sp_cfgs;
                pic_shapes = refine_shapes,
                buffer_width = 0.125,
                config = CouplingConfig(feedback_alpha = 0.5, subcycle_mode = :auto, blend_width = 0.0625),
            )

            @test coupled.fluid.grid.amr === coupled.pic.grid.amr
            @test n_levels(coupled.fluid.grid) == 2
            @test n_levels(coupled.pic.grid) == 2

            np0 = Int(AMReX.total_number_of_particles(coupled.pic.species[1].pc))
            @test np0 > 0

            step!(coupled, 0.001)
            @test simulation_step(coupled) == 1

            regrid_coupled!(coupled, simulation_time(coupled))
            @test Int(AMReX.total_number_of_particles(coupled.pic.species[1].pc)) == np0

            step!(coupled, 0.001)
            @test simulation_step(coupled) == 2
            @test Int(AMReX.total_number_of_particles(coupled.pic.species[1].pc)) == np0

            active_ok = true
            AMReX.each_fab(coupled.fluid.grid.cell_status[1]) do mfi, vbx, fa
                pa = AMReX.iarray4(coupled.pic.grid.cell_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if Bit.is_pic_active(fa[i, j, k, 1]) != Bit.is_pic_active(pa[i, j, k, 1])
                        active_ok = false
                    end
                end
            end
            @test active_ok
            rank == 0 && println("LingXiaoCoupling MPI test passed on $nprocs ranks (np=$np0).")
        end

        @testset "LingXiaoCoupling 2-Rank MPI Full-PIC Test" begin
            gcfg_fp = GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true),
                max_level = 0,
                max_grid_size = 8,
                blocking_factor = 4,
                n_ghost = 2,
            )
            fgrid_fp = FluidGrid(gcfg_fp)
            fluid_fp = FluidSolver(
                fgrid_fp, MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
                solver_cfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
                bc_cfg = BCConfig(
                    xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                    ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                    zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                ),
            )
            init_state!(fluid_fp, (x, y, z) -> (1.0, 0.05, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2); is_primitive = true)
            sp_fp = [
                SpeciesConfig(name = "proton", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02)),
                SpeciesConfig(name = "electron", charge = -1.0, mass = 0.04, ppc = (2, 2, 1), density = 0.04, u_bulk = (0.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1)),
            ]
            csim_fp = CoupledMhdImplicitPicSimulation(
                fluid_fp, sp_fp;
                pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                buffer_width = 0.125,
                config = CouplingConfig(feedback_alpha = 0.5, subcycle_mode = :auto, init_region_only = true, prune_exterior_particles = false),
                pic_solver_cfg = ImplicitSolverConfig(tol = 1.0e-8, max_iter = 100, charge_conserving = false),
            )
            @test csim_fp.primary.grid.amr === csim_fp.secondary.grid.amr
            @test step!(csim_fp, 0.002) == 0.002
            @test simulation_step(csim_fp) == 1
            ey_ext = 0.05 * sqrt(4.0 * pi)
            ext_ok = true
            ns1 = csim_fp.secondary.grid.node_status[1]
            AMReX.each_fab(csim_fp.secondary.node_E[1]) do mfi, vbx, arr
                ns_arr = AMReX.iarray4(ns1, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if !Bit.is_kinetic_active(ns_arr[i, j, k, 1])
                        isapprox(arr[i, j, k, 2], ey_ext; atol = 1.0e-10) || (ext_ok = false)
                    end
                end
            end
            @test ext_ok
            Int(AMReX.parallel_myproc()) == 0 && println("LingXiaoCoupling Full-PIC MPI test passed on $(Int(AMReX.parallel_nprocs())) ranks.")
        end

        if _HAS_BOLTZX
            @testset "LingXiaoCoupling 2-Rank MPI BoltzX Test" begin
                gcfg_bx = GridConfig(
                    n_cells = (8, 8, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true),
                    max_level = 0,
                    max_grid_size = 4,
                    blocking_factor = 4,
                    n_ghost = 2,
                )
                fgrid_bx = FluidGrid(gcfg_bx)
                fluid_bx = FluidSolver(
                    fgrid_bx, MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
                    solver_cfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
                    bc_cfg = BCConfig(
                        xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                        ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                    ),
                )
                init_state!(fluid_bx, (x, y, z) -> (1.0, 0.0, 0.02 * sin(2π * x), 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
                csim_bx = CoupledMhdBoltzXSimulation(
                    fluid_bx;
                    Nv = (4, 4, 4), v_bounds = (-4.0, 4.0), P = 2, Pv = 3, Bx0 = 0.0,
                    pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                    buffer_width = 0.125, feedback_alpha = 0.5, n_subcycles = 2, sparse = false,
                )
                @test csim_bx.primary.grid.amr === csim_bx.secondary.grid.amr
                @test step!(csim_bx, 0.001) == 0.001
                @test simulation_step(csim_bx) == 1
                ok_bx = true
                AMReX.each_fab(csim_bx.primary.state_new[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx, c in 1:8
                        isfinite(arr[i, j, k, c]) || (ok_bx = false)
                    end
                end
                @test ok_bx
                Int(AMReX.parallel_myproc()) == 0 && println("LingXiaoCoupling BoltzX MPI test passed on $(Int(AMReX.parallel_nprocs())) ranks.")
            end
        end

        if _HAS_HERMITE
            @testset "LingXiaoCoupling 2-Rank MPI Hermite Test" begin
                ref_h = AbstractGeoShape[BoxShape((0.375, 0.375, -1.0), (0.625, 0.625, 2.0))]
                gcfg_h = GridConfig(
                    n_cells = (16, 16, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true),
                    max_level = 1,
                    ref_ratio = 2,
                    max_grid_size = 8,
                    blocking_factor = 4,
                    n_ghost = 2,
                )
                fgrid_h = FluidGrid(gcfg_h; refine_shapes = ref_h)
                fluid_h = FluidSolver(
                    fgrid_h, MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
                    solver_cfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
                    amr_cfg = AmrConfig(regrid_interval = 1, refine_shapes = ref_h, grad_threshold = 0.15),
                    bc_cfg = BCConfig(
                        xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                        ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                    ),
                )
                init_state!(fluid_h, (x, y, z) -> (1.0 + 0.05 * cos(2π * x), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
                csim_h = CoupledMhdHermiteSimulation(
                    fluid_h;
                    Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
                    coupling_level = 1,
                    pic_shapes = ref_h, buffer_width = 0.0, feedback_alpha = 0.5,
                )
                @test csim_h.primary.grid.amr === csim_h.secondary.grid.amr
                @test csim_h.secondary.grid.coupling_level == 1
                @test step!(csim_h, 0.0001) == 0.0001
                regrid_coupled!(csim_h, simulation_time(csim_h))
                @test step!(csim_h, 0.0001) == 0.0001
                @test simulation_step(csim_h) == 2
                ok_h = true
                for mf in (csim_h.primary.state_new[1], csim_h.primary.state_new[2])
                    AMReX.each_fab(mf) do _, vbx, arr
                        rx, ry, rz = AMReX.bounds(vbx)
                        for k in rz, j in ry, i in rx, c in 1:8
                            isfinite(arr[i, j, k, c]) || (ok_h = false)
                        end
                    end
                end
                @test ok_h
                Int(AMReX.parallel_myproc()) == 0 && println("LingXiaoCoupling Hermite MPI test passed on $(Int(AMReX.parallel_nprocs())) ranks.")
            end
        end

        @testset "LingXiaoCoupling 2-Rank MPI Dynamic Region & Load Balance (M2B)" begin
            nprocs = Int(AMReX.parallel_nprocs())
            gcfg_d = GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true),
                max_level = 0,
                max_grid_size = 8,
                blocking_factor = 4,
                n_ghost = 2,
            )
            fg_d = FluidGrid(gcfg_d)
            fl_d = FluidSolver(
                fg_d, MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
                solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
                bc_cfg = BCConfig(
                    xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                    ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                    zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                ),
            )
            init_state!(
                fl_d,
                (x, y, z) -> (1.0, 0.0, 0.0, 0.0, 0.0, tanh((x - 0.25) / 0.05), 0.0, 0.5);
                is_primitive = true,
            )
            jdet = CurrentDensityDetector(; threshold = 2.0, relative = true)
            boxes = detect_kinetic_boxes(fl_d, jdet; pad_cells = 0)
            n_lo = Int(round(Float64(AMReX.parallel_reduce_min_real(Float64(length(boxes))))))
            n_hi = Int(round(Float64(AMReX.parallel_reduce_max_real(Float64(length(boxes))))))
            @test n_lo == n_hi
            @test length(boxes) >= 1

            dyn = DynamicRegionShape(boxes)
            sp_d = [
                SpeciesConfig(
                    name = "proton", charge = 1.0, mass = 1.0, ppc = (2, 2, 1),
                    density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02),
                ),
            ]
            csim_d = CoupledMhdPicSimulation(
                fl_d, sp_d;
                pic_shapes = (dyn,),
                buffer_width = 0.0625,
                config = CouplingConfig(feedback_alpha = 0.5, init_region_only = true, prune_exterior_particles = true),
            )
            stats = compute_load_imbalance(csim_d)
            @test stats.imbalance >= 1.0
            @test stats.max_load >= stats.mean_load >= stats.min_load

            did_rebal = rebalance_coupled!(csim_d; method = :knapsack, threshold = 0.0)
            @test did_rebal == (nprocs > 1)
            @test step!(csim_d, 0.001) == 0.001
            @test Int(AMReX.total_number_of_particles(csim_d.pic.species[1].pc)) > 0
            ok_d = true
            AMReX.each_fab(csim_d.fluid.state_new[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, c in 1:8
                    isfinite(arr[i, j, k, c]) || (ok_d = false)
                end
            end
            @test ok_d
        end

        @testset "MPI rebalance_coupled! rejects buffers on the old rank assignment" begin
            fg_r = FluidGrid(
                GridConfig(
                    n_cells = (16, 16, 1),
                    prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true),
                    max_level = 0, max_grid_size = 4, blocking_factor = 4, n_ghost = 2,
                )
            )
            fl_r = FluidSolver(fg_r, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); bc_cfg = BCConfig())
            init_state!(fl_r, (x, y, z) -> (1.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.5); is_primitive = true)
            sp_r = [
                SpeciesConfig(
                    name = "proton", charge = 1.0, mass = 1.0, ppc = (2, 2, 1),
                    density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02),
                ),
            ]
            # Corner region: all kinetic cost starts on one rank, so rebalancing must move boxes
            sim_r = CoupledMhdPicSimulation(
                fl_r, sp_r;
                pic_shapes = (BoxShape((0.0, 0.0, -1.0), (0.3, 0.3, 2.0)),),
                config = CouplingConfig(init_region_only = true, prune_exterior_particles = true),
            )
            pg_r = sim_r.pic.grid
            matches = LingXiaoCoupling._matches_grid_layout
            extract_pic_coupling_state!(sim_r, 0)
            sync_fluid_to_kinetic_state!(sim_r; mode = :buffer)
            old_seed = copy(sim_r.adapter_state.seed_rho)
            @test matches(old_seed, pg_r)
            moved = rebalance_coupled!(sim_r; threshold = 0.0)
            @test moved == (Int(AMReX.parallel_nprocs()) > 1)
            @test matches(old_seed, pg_r) == !moved
            @test matches(sim_r.coupling_B, pg_r)
            @test step!(sim_r, 0.001) == 0.001
        end

        @testset "MPI MultiRegionCoupledSimulation step! & regrid_coupled!" begin
            ref_mr = AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))]
            gcfg_mr = GridConfig(
                n_cells = (16, 8, 1),
                prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 1.0, 1.0),
                is_periodic = (true, true, true),
                max_level = 1, max_grid_size = 8, blocking_factor = 4, n_ghost = 2,
            )
            fg_mr0 = FluidGrid(gcfg_mr; refine_shapes = ref_mr)
            fg_mr1 = FluidGrid(fg_mr0.amr, gcfg_mr; refine_shapes = ref_mr)
            fg_mr2 = FluidGrid(fg_mr0.amr, gcfg_mr; refine_shapes = ref_mr)
            scfg_mr = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, n_stage = 2, cfl = 0.4, use_threading = false)
            bc_mr = BCConfig(
                xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                zlo = BC_PERIODIC, zhi = BC_PERIODIC,
            )
            fl_mr0 = FluidSolver(fg_mr0, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_mr, bc_cfg = bc_mr)
            fl_mr1 = FluidSolver(fg_mr1, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_mr, bc_cfg = bc_mr)
            fl_mr2 = FluidSolver(fg_mr2, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_mr, bc_cfg = bc_mr)
            init_state!(fl_mr0, (x, y, z) -> (1.0 + 0.05 * sin(π * x), 0.0, 0.0, 0.0, 0.2, 0.1, 0.9, 0.5); is_primitive = true)

            e_mr1 = CoupledFluidSimulation(
                fl_mr0, fl_mr1;
                pic_shapes = (BoxShape((0.125, 0.125, -1.0), (0.625, 0.875, 2.0)),),
                buffer_width = 0.125,
                config = CouplingConfig(feedback_alpha = 0.5, coupling_levels = :all),
            )
            e_mr2 = CoupledFluidSimulation(
                fl_mr0, fl_mr2;
                pic_shapes = (BoxShape((1.375, 0.125, -1.0), (1.875, 0.875, 2.0)),),
                buffer_width = 0.125,
                config = CouplingConfig(feedback_alpha = 0.5, coupling_levels = :all),
            )
            msim_mpi = MultiRegionCoupledSimulation(
                fl_mr0,
                (
                    CouplingEdge(e_mr1; name = :left_mhd, priority = 1),
                    CouplingEdge(e_mr2; name = :right_mhd, priority = 2),
                );
                config = CouplingConfig(time_interp_mhd = false),
            )
            @test !msim_mpi.has_overlap
            @test step!(msim_mpi, 0.001) == 0.001
            regrid_coupled!(msim_mpi, msim_mpi.time)
            @test step!(msim_mpi, 0.001) == 0.001
            @test msim_mpi.step == 2
            @test AMReX.n_levels(msim_mpi.primary.grid) == AMReX.n_levels(msim_mpi.edges[1].sim.secondary.grid)
            @test AMReX.n_levels(msim_mpi.primary.grid) == AMReX.n_levels(msim_mpi.edges[2].sim.secondary.grid)
            ok_mr_mpi = true
            AMReX.each_fab(msim_mpi.primary.state_new[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, c in 1:8
                    isfinite(arr[i, j, k, c]) || (ok_mr_mpi = false)
                end
            end
            @test ok_mr_mpi
        end

        @testset "MPI Expanded In-Package Fluid-Fluid & PIC-PIC" begin
            gcfg_ip = GridConfig(
                n_cells = (16, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 1.0, 1.0),
                is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
                blocking_factor = 4, n_ghost = 2,
            )
            scfg_ip = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, n_stage = 2, cfl = 0.4, use_threading = false)
            bc_ip = BCConfig()
            fg_5 = FluidGrid(gcfg_ip)
            fg_10 = FluidGrid(fg_5.amr, gcfg_ip)
            fl_5 = FluidSolver(fg_5, FiveMomentPhysics(FiveMomentEq{2}; c_light = 10.0, q_over_m = (1.0, -25.0)); solver_cfg = scfg_ip, bc_cfg = bc_ip)
            fl_10 = FluidSolver(fg_10, TenMomentPhysics(TenMomentEq{2}; c_light = 5.0, q_over_m = (1.0, -25.0)); solver_cfg = scfg_ip, bc_cfg = bc_ip)
            init_state!(
                fl_5,
                (x, y, z) -> SVector(
                    1.0, 0.0, 0.0, 0.0, 0.8,
                    0.04, 0.0, 0.0, 0.0, 0.2,
                    0.0, 0.0, 1.0,
                    0.0, 0.0, 0.0, 0.0, 0.0,
                );
                is_primitive = true,
            )
            cs_5_10 = CoupledFluidSimulation(
                fl_5, fl_10;
                pic_shapes = (BoxShape((0.5, 0.25, -1.0), (1.5, 0.75, 2.0)),),
                buffer_width = 0.125,
                config = CouplingConfig(feedback_alpha = 1.0),
            )
            @test step!(cs_5_10, 0.001) == 0.001
            @test cs_5_10.step == 1
            ok_5_10 = true
            AMReX.each_fab(fl_5.state_new[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, c in 1:18
                    isfinite(arr[i, j, k, c]) || (ok_5_10 = false)
                end
            end
            @test ok_5_10

            pgcfg_ip = PICGridConfig(
                n_cells = (16, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 1.0, 1.0),
                is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
                n_ghost = 2,
            )
            sp_ip = [
                SpeciesConfig(name = "ion", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02)),
                SpeciesConfig(name = "elec", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1)),
            ]
            pg1 = PICGrid(pgcfg_ip)
            pg2 = PICGrid(pg1.amr, pgcfg_ip)
            imp_m = ImplicitPICSimulation(pg1, sp_ip; solver_cfg = ImplicitSolverConfig(theta = 0.55, cfl = 0.4, max_iter = 20, tol = 1.0e-6), field_bc = FieldBCConfig(), part_bc = ParticleBCConfig())
            exp_m = ExplicitPICSimulation(pg2, sp_ip; solver_cfg = ExplicitSolverConfig(n_subcycle = 1, cfl = 0.4, shape_order = 1), field_bc = FieldBCConfig(), part_bc = ParticleBCConfig())
            for sp in imp_m.species
                init_particles_maxwellian!(sp, pg1)
            end
            cs_ie_m = CoupledSimulation(
                imp_m, exp_m;
                pic_shapes = (BoxShape((0.5, 0.25, -1.0), (1.5, 0.75, 2.0)),),
                buffer_width = 0.125,
                config = CouplingConfig(feedback_alpha = 0.5),
            )
            @test step!(cs_ie_m, 0.005) == 0.005
            @test cs_ie_m.step == 1
        end
    end
finally
    GC.gc()
    if AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end
