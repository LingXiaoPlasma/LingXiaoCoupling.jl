# ==============================================================================
# CouplingRegion / CouplingConfig Interplay in the Fluid <-> Kinetic Constructors
# ==============================================================================

function _region_test_fluid()
    fluid = FluidSolver(
        FluidGrid(
            GridConfig(
                n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
                blocking_factor = 4, n_ghost = 2,
            ),
        ),
        MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
        solver_cfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
        bc_cfg = BCConfig(),
    )
    init_state!(fluid, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
    return fluid
end

const _REGION_TEST_SHAPE = BoxShape((0.125, 0.125, -1.0), (0.875, 0.875, 2.0))
const _REGION_TEST_ION = SpeciesConfig(
    name = "ion", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.1, 0.1, 0.1),
)
const _REGION_TEST_ELECTRON = SpeciesConfig(
    name = "electron", charge = -1.0, mass = 0.04, ppc = (2, 2, 1), density = 0.04, u_th = (0.2, 0.2, 0.2),
)
const _REGION_TEST_PAIRS = (
    boltzx = (fluid; kw...) -> CoupledMhdBoltzXSimulation(
        fluid; Nv = (4, 4, 4), v_bounds = (-3.0, 3.0), P = 2, Pv = 2, kw...,
    ),
    hybrid_pic = (fluid; kw...) -> CoupledMhdPicSimulation(fluid, [_REGION_TEST_ION]; kw...),
    implicit_pic = (fluid; kw...) -> CoupledMhdImplicitPicSimulation(
        fluid, [_REGION_TEST_ION, _REGION_TEST_ELECTRON]; kw...,
    ),
)

function _valid_cells(mf, comp)
    out = Float64[]
    AMReX.each_fab(mf; tiling = false) do _, vbx, a
        rx, ry, rz = AMReX.bounds(vbx)
        append!(out, a[i, j, k, comp] for i in rx, j in ry, k in rz)
    end
    return out
end

@testset "Region and config" begin
    @testset "Feedback uses region.blend_width: $name" for (name, build) in pairs(_REGION_TEST_PAIRS)
        fluid = _region_test_fluid()
        sim = build(
            fluid;
            region = CouplingRegion(_REGION_TEST_SHAPE; buffer_width = 0.0625, blend_width = 0.2),
            config = CouplingConfig(),
        )
        w = _valid_cells(sim.sdf_weights[1], 1)
        @test any(x -> 0.0 < x < 1.0, w)

        # Feedback on density is linear in the weight, so blended = old + w * (unblended - old).
        function density_after_feedback()
            init_state!(fluid, (x, y, z) -> SVector(3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
            couple!(sim, :pic_to_fluid; alpha = 1.0)
            return _valid_cells(fluid.state_new[1], iRho(MhdEq))
        end
        blended = density_after_feedback()
        empty!(sim.sdf_weights)
        sharp = density_after_feedback()
        @test any(<(2.0), sharp)
        @test blended ≈ 3.0 .+ w .* (sharp .- 3.0) rtol = 1.0e-12
    end

    @testset "SDF weights follow the cosine ramp" begin
        g = _region_test_fluid().grid
        box = BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))
        weights(shape, bw) = _valid_cells(
            compute_sdf_weights!([AMReX.allocate_cell_mf(g, 0, 1, 0)], g, CouplingRegion(shape; blend_width = bw))[1], 1,
        )
        # Depth of cell center `x` inside the box along one axis
        depth(x) = 0.25 - abs(x - 0.5)
        ramp(d) = d <= 0 ? 0.0 : d >= 0.125 ? 1.0 : 0.5 * (1 - cospi(d / 0.125))
        expected = Float64[]
        AMReX.each_fab(g.cell_status[1]; tiling = false) do _, vbx, _
            rx, ry, _ = AMReX.bounds(vbx)
            append!(expected, ramp(min(depth((i + 0.5) / 16), depth((j + 0.5) / 16))) for i in rx, j in ry)
        end
        @test weights(box, 0.125) ≈ expected atol = 1.0e-14
        @test weights(box, 0.0) == Float64.(expected .> 0)
        @test weights(DynamicRegionShape([box]), 0.125) == weights(box, 0.125)
        @test all(iszero, weights((), 0.125))
    end

    @testset "New-cell bit marks only newly covered cells" begin
        g = _region_test_fluid().grid
        mark!(hi) = mark_coupling_region!(g.cell_status, g, CouplingRegion(BoxShape((0.25, 0.25, -1.0), (hi, hi, 2.0))))
        in_region() = Bit.is_kinetic_active.(Int32.(_valid_cells(g.cell_status[1], 1)))
        is_new() = Bit.is_dyn_new_cell.(Int32.(_valid_cells(g.cell_status[1], 1)))
        mark!(0.5)
        old = in_region()
        occ = LingXiaoCoupling._snapshot_kinetic_occupancy(g)
        mark!(0.75)
        LingXiaoCoupling._tag_new_cells_bit!(g.cell_status, occ)
        @test count(is_new()) == 8^2 - 4^2
        @test is_new() == in_region() .& .!old
        LingXiaoCoupling._clear_new_cells_bit!(g.cell_status)
        @test !any(is_new())
        @test count(in_region()) == 8^2
    end

    @testset "Conflicting region/config keywords: $name" for (name, build) in pairs(_REGION_TEST_PAIRS)
        fluid = _region_test_fluid()
        region = CouplingRegion(_REGION_TEST_SHAPE; buffer_width = 0.0625, blend_width = 0.1)
        config = CouplingConfig(; feedback_alpha = 0.5, blend_width = 0.1)
        for kw in (
                (; region, pic_shapes = (_REGION_TEST_SHAPE,)),
                (; region, buffer_width = 0.0625),
                (; region, config = CouplingConfig(; blend_width = 0.2)),
                (; region, blend_width = 0.2),
                (; region, blend_width = 0.0),
                (; config, feedback_alpha = 1.0),
                (; config, blend_width = 0.0),
            )
            @test_throws ArgumentError build(fluid; kw...)
        end
        sim = build(fluid; region, config, feedback_alpha = 0.5, blend_width = 0.1)
        @test sim.region === region
        @test sim.config === config
    end

    @testset "CoupledMhdPicSimulation steps, regrids, and restarts" begin
        sim = _make_coupled_sim(; max_level = 1)
        @test sim isa CoupledSimulation
        @test step!(sim, 0.001) == 0.001
        np = AMReX.total_number_of_particles(sim.pic.species[1].pc)
        regrid_coupled!(sim)
        @test AMReX.total_number_of_particles(sim.pic.species[1].pc) == np
        @test any(Bit.is_kinetic_active.(Int32.(_valid_cells(sim.pic.grid.cell_status[1], 1))))
        step!(sim, 0.001)

        mktempdir() do dir
            save_checkpoint!(sim, dir)
            # Tag written by LingXiaoCoupling 0.1
            header = joinpath(dir, "Header")
            write(header, replace(read(header, String), "CoupledSimulation" => "CoupledMhdPicSimulation"))
            restarted = _make_coupled_sim(; max_level = 1)
            load_checkpoint!(restarted, dir)
            @test simulation_step(restarted) == 2
            @test step!(restarted, 0.001) == 0.001
        end
    end
end
