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
end
