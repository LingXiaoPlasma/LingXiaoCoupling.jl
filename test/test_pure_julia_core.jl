# ==============================================================================
# Milestone A Tests: Pure-Julia Core & Isolated Symmetric Extension Loading
# ==============================================================================

@testset "Milestone A: Pure-Julia Core & Isolated Extensions" begin
    cpu_env = Base.active_project()

    # 1. Pure-Julia core: NO AMReX, Fluid, PIC, BoltzX, or Hermite loaded
    pure_script = raw"""
    using Test
    using LingXiaoBase
    using LingXiaoCoupling

    loaded = Set(String(nameof(m)) for m in values(Base.loaded_modules))
    for banned in ("AMReX", "LingXiaoFluid", "LingXiaoPIC", "LingXiaoBoltzX", "LingXiaoHermite")
        @test !(banned in loaded)
    end

    # Minimal pure-Julia mock grid & solvers (zero AMReX)
    mutable struct MockGrid{ND} <: LingXiaoBase.AbstractPlasmaGrid{ND}
        n::Int
    end

    mutable struct MockSolver <: LingXiaoBase.AbstractPlasmaSimulation
        grid::MockGrid{2}
        u::Vector{Float64}
        time::Float64
        step::Int
        units::LingXiaoBase.NormalizedUnits
    end

    LingXiaoCoupling.advance_primary!(s::MockSolver, dt::Float64) = (s.u .+= dt; s.time += dt; s.step += 1; s)
    LingXiaoCoupling.post_advance_primary!(s::MockSolver, ::Float64) = s
    LingXiaoCoupling.primary_regrid!(s::MockSolver, ::Float64) = s
    LingXiaoCoupling._save_primary_checkpoint!(s::MockSolver, dir::AbstractString) = (mkpath(dir); write(joinpath(dir, "u.txt"), join(s.u, ",")))
    LingXiaoCoupling._load_primary_checkpoint!(s::MockSolver, dir::AbstractString) = (s.u .= parse.(Float64, split(read(joinpath(dir, "u.txt"), String), ",")); s)
    LingXiaoCoupling._save_secondary_checkpoint!(s::MockSolver, dir::AbstractString) = LingXiaoCoupling._save_primary_checkpoint!(s, dir)
    LingXiaoCoupling._load_secondary_checkpoint!(s::MockSolver, dir::AbstractString) = LingXiaoCoupling._load_primary_checkpoint!(s, dir)

    function LingXiaoCoupling.sync_fluid_to_kinetic_fields!(sim::CoupledSimulation{MockSolver, MockSolver}, ::Float64 = 1.0; overwrite_all::Bool = false)
        _ = overwrite_all
        sim.secondary.u[1] = sim.primary.u[1] * sim.unit_bridge.s_rho
        return sim
    end
    LingXiaoCoupling.sync_fluid_to_kinetic_state!(sim::CoupledSimulation{MockSolver, MockSolver}, ::Float64 = 1.0; mode::Symbol = :buffer) = sim
    LingXiaoCoupling.compute_kinetic_dt(::CoupledSimulation{MockSolver, MockSolver}) = 0.05
    LingXiaoCoupling.advance_kinetic_substep!(sim::CoupledSimulation{MockSolver, MockSolver}, dt_k::Float64, ::Float64 = 1.0) = (sim.secondary.u .+= 2.0 * dt_k; sim.secondary.time += dt_k; sim)
    function LingXiaoCoupling.sync_kinetic_to_fluid!(sim::CoupledSimulation{MockSolver, MockSolver}; alpha::Real = sim.config.feedback_alpha)
        a = Float64(alpha)
        sim.primary.u .= (1.0 - a) .* sim.primary.u .+ a .* (sim.secondary.u .* sim.unit_bridge.inv_rho)
        return sim
    end
    LingXiaoCoupling.regrid_secondary!(sim::CoupledSimulation{MockSolver, MockSolver}, ::Real = sim.time) = sim

    g = MockGrid{2}(4)
    p = MockSolver(g, [1.0, 2.0], 0.0, 0, LingXiaoBase.NormalizedUnits())
    s1 = MockSolver(g, [1.0, 2.0], 0.0, 0, LingXiaoBase.NormalizedUnits())
    s2 = MockSolver(g, [1.0, 2.0], 0.0, 0, LingXiaoBase.NormalizedUnits())
    @test verify_shared_grid(g, g)
    @test_throws ArgumentError verify_shared_grid(g, MockGrid{2}(4))

    cs1 = CoupledSimulation(
        p, s1, CouplingRegion(), CouplingConfig(feedback_alpha = 0.5, n_subcycles = 2),
        build_unit_bridge(p.units, s1.units; primary_kind = :fluid, secondary_kind = :fluid),
        Any[], LingXiaoCoupling.NullTimeSnapshot(), nothing, 0.0, 0,
        LingXiaoCoupling.TimerOutput("mock"), Any[],
    )
    cs2 = CoupledSimulation(
        p, s2, CouplingRegion(), CouplingConfig(feedback_alpha = 0.25, n_subcycles = 1),
        identity_unit_bridge(),
        Any[], LingXiaoCoupling.NullTimeSnapshot(), nothing, 0.0, 0,
        LingXiaoCoupling.TimerOutput("mock"), Any[],
    )
    couple!(cs1, :both)
    step!(cs1, 0.1)
    @test cs1.step == 1
    @test cs1.time ≈ 0.1
    regrid_coupled!(cs1)
    mktempdir() do d
        save_checkpoint!(cs1, d)
        p.u .= -99.0
        load_checkpoint!(cs1, d)
        @test p.u[1] != -99.0
        @test cs1.step == 1
    end

    msim = MultiRegionCoupledSimulation(p, (CouplingEdge(cs1; name = :e1), CouplingEdge(cs2; name = :e2)))
    step!(msim, 0.1)
    @test msim.step == 2
    regrid_coupled!(msim)
    mktempdir() do d
        save_checkpoint!(msim, d)
        p.u .= -42.0
        load_checkpoint!(msim, d)
        @test p.u[1] != -42.0
        @test msim.step == 2
    end
    println("PURE_JULIA_OK")
    """
    out_pure = read(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(cpu_env)) -e $pure_script`, String)
    @test occursin("PURE_JULIA_OK", out_pure)

    # 2. Isolated Fluid-only load: LingXiaoPIC must NOT be loaded
    fluid_script = raw"""
    using Test, AMReX, LingXiaoFluid, LingXiaoCoupling
    loaded = Set(String(nameof(m)) for m in values(Base.loaded_modules))
    @test !("LingXiaoPIC" in loaded)
    @test !("LingXiaoBoltzX" in loaded)
    @test !("LingXiaoHermite" in loaded)
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingAMReXExt) !== nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingFluidExt) !== nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingPICExt) === nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingFluidPICExt) === nothing
    println("FLUID_ONLY_OK")
    """
    out_fl = read(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(cpu_env)) -e $fluid_script`, String)
    @test occursin("FLUID_ONLY_OK", out_fl)

    # 3. Isolated PIC-only load: LingXiaoFluid must NOT be loaded
    pic_script = raw"""
    using Test, AMReX, LingXiaoPIC, LingXiaoCoupling
    loaded = Set(String(nameof(m)) for m in values(Base.loaded_modules))
    @test !("LingXiaoFluid" in loaded)
    @test !("LingXiaoBoltzX" in loaded)
    @test !("LingXiaoHermite" in loaded)
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingAMReXExt) !== nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingPICExt) !== nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingFluidExt) === nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingFluidPICExt) === nothing
    println("PIC_ONLY_OK")
    """
    out_pic = read(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(cpu_env)) -e $pic_script`, String)
    @test occursin("PIC_ONLY_OK", out_pic)

    # 4. Isolated BoltzX + Hermite load: neither Fluid nor PIC must be loaded
    bxh_script = raw"""
    using Test, AMReX, LingXiaoBoltzX, LingXiaoHermite, LingXiaoCoupling
    loaded = Set(String(nameof(m)) for m in values(Base.loaded_modules))
    @test !("LingXiaoFluid" in loaded)
    @test !("LingXiaoPIC" in loaded)
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingBoltzXExt) !== nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingHermiteExt) !== nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingBoltzXHermiteExt) !== nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingFluidBoltzXExt) === nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingFluidHermiteExt) === nothing
    println("BOLTZX_HERMITE_ONLY_OK")
    """
    out_bxh = read(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(cpu_env)) -e $bxh_script`, String)
    @test occursin("BOLTZX_HERMITE_ONLY_OK", out_bxh)
end
