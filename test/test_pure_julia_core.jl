# ==============================================================================
# Milestone A Tests: Core & Isolated Symmetric Extension Loading
# ==============================================================================

@testset "Milestone A: Core & Isolated Extensions" begin
    cpu_env = Base.active_project()

    # 1. Core alone: no solver package is loaded
    core_script = raw"""
        using Test, LingXiaoCoupling
    loaded = Set(String(nameof(m)) for m in values(Base.loaded_modules))
        for banned in ("LingXiaoFluid", "LingXiaoPIC", "LingXiaoBoltzX", "LingXiaoHermite")
        @test !(banned in loaded)
    end
        println("CORE_ONLY_OK")
    """
    out_core = read(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(cpu_env)) -e $core_script`, String)
    @test occursin("CORE_ONLY_OK", out_core)

    # 2. Isolated Fluid-only load: LingXiaoPIC must NOT be loaded
    fluid_script = raw"""
        using Test, LingXiaoFluid, LingXiaoCoupling
    loaded = Set(String(nameof(m)) for m in values(Base.loaded_modules))
    @test !("LingXiaoPIC" in loaded)
    @test !("LingXiaoBoltzX" in loaded)
    @test !("LingXiaoHermite" in loaded)
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingFluidExt) !== nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingPICExt) === nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingFluidPICExt) === nothing
    println("FLUID_ONLY_OK")
    """
    out_fl = read(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(cpu_env)) -e $fluid_script`, String)
    @test occursin("FLUID_ONLY_OK", out_fl)

    # 3. Isolated PIC-only load: LingXiaoFluid must NOT be loaded
    pic_script = raw"""
        using Test, LingXiaoPIC, LingXiaoCoupling
    loaded = Set(String(nameof(m)) for m in values(Base.loaded_modules))
    @test !("LingXiaoFluid" in loaded)
    @test !("LingXiaoBoltzX" in loaded)
    @test !("LingXiaoHermite" in loaded)
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingPICExt) !== nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingFluidExt) === nothing
    @test Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingFluidPICExt) === nothing
    println("PIC_ONLY_OK")
    """
    out_pic = read(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(cpu_env)) -e $pic_script`, String)
    @test occursin("PIC_ONLY_OK", out_pic)

    # 4. Isolated BoltzX + Hermite load: neither Fluid nor PIC must be loaded
    bxh_script = raw"""
        using Test, LingXiaoBoltzX, LingXiaoHermite, LingXiaoCoupling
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
