```@meta
CurrentModule = LingXiaoCoupling
```

# Setup, Configuration & Units

## Installation & Symmetric Extensions

`LingXiaoCoupling.jl` is a **pure-Julia coupling orchestrator** whose hard `[deps]` are strictly `LingXiaoBase`, `LingXiaoIO`, `PrecompileTools`, and `TimerOutputs`. Grid backends (`AMReX`), plasma solvers (`LingXiaoFluid`, `LingXiaoPIC`, `LingXiaoBoltzX`, `LingXiaoHermite`), space-weather models (`Exosphere`, `IonosphereElectrodynamics`), and GPU kernels (`KernelAbstractions`, `Adapt`) are all loaded lazily via 17 symmetric package extensions (`[weakdeps]`):

| Extension | Trigger Packages | Purpose |
| :--- | :--- | :--- |
| `LingXiaoCouplingAMReXExt` | `AMReX` | Shared-`AmrCore` grid backend, bitmasks, SDF weights, dynamic regions, load balancing |
| `LingXiaoCouplingAMReXKAExt` | `AMReX`, `KernelAbstractions`, `Adapt` | Shared AMReX GPU descriptor cache, stream helpers, SDF/occupancy/cost kernels |
| `LingXiaoCouplingFluidExt` | `AMReX`, `LingXiaoFluid` | Fluid lifecycle hooks, detectors, and all in-package `Fluid ↔ Fluid` coupling pairs |
| `LingXiaoCouplingPICExt` | `AMReX`, `LingXiaoPIC` | PIC lifecycle hooks, `Hybrid ↔ FullPIC`, `FullPIC ↔ FullPIC`, and `Hybrid ↔ Hybrid` |
| `LingXiaoCouplingBoltzXExt` | `AMReX`, `LingXiaoBoltzX` | `BoltzXSimulation` primary/secondary lifecycle & checkpoint hooks |
| `LingXiaoCouplingHermiteExt` | `AMReX`, `LingXiaoHermite` | `HermiteSimulation` lifecycle & checkpoint hooks |
| `LingXiaoCouplingFluidPICExt` | `AMReX`, `LingXiaoFluid`, `LingXiaoPIC` | `Fluid ↔ Hybrid-PIC` and `Fluid ↔ Full-PIC` coupling |
| `LingXiaoCouplingFluidBoltzXExt` | `AMReX`, `LingXiaoFluid`, `LingXiaoBoltzX` | `Fluid ↔ BoltzX` coupling |
| `LingXiaoCouplingFluidHermiteExt` | `AMReX`, `LingXiaoFluid`, `LingXiaoHermite` | `Fluid ↔ Hermite` (incl. `Five/Six/TenMomentEq`) coupling |
| `LingXiaoCouplingBoltzXPICExt` | `AMReX`, `LingXiaoBoltzX`, `LingXiaoPIC` | `BoltzX ↔ Full-PIC` coupling |
| `LingXiaoCouplingBoltzXHermiteExt` | `AMReX`, `LingXiaoBoltzX`, `LingXiaoHermite` | Macroscopic-moment `BoltzX ↔ Hermite` coupling |
| `LingXiaoCouplingExosphereExt` | `AMReX`, `Exosphere`, `LingXiaoFluid`, `LingXiaoPIC` | Non-double-counted Exosphere charge-neutral coupling |
| `LingXiaoCouplingIonosphereExt` | `AMReX`, `IonosphereElectrodynamics`, `LingXiaoFluid`, `LingXiaoPIC` | Shared `IonosphereSolver` FAC/potential coupling |
| `LingXiaoCouplingFluidPICKAExt` | `AMReX`, `LingXiaoFluid`, `LingXiaoPIC`, `KernelAbstractions`, `Adapt` | GPU kernels for `Fluid ↔ PIC` and fluid detectors |
| `LingXiaoCouplingKAIonosphereExt` | `AMReX`, `LingXiaoFluid`, `LingXiaoPIC`, `IonosphereElectrodynamics`, `KernelAbstractions`, `Adapt` | GPU kernels for coupled FAC extraction |
| `LingXiaoCouplingFluidBoltzXKAExt` | `AMReX`, `LingXiaoFluid`, `LingXiaoBoltzX`, `KernelAbstractions`, `Adapt` | GPU kernels for `Fluid ↔ BoltzX` |
| `LingXiaoCouplingFluidHermiteKAExt` | `AMReX`, `LingXiaoFluid`, `LingXiaoHermite`, `KernelAbstractions`, `Adapt` | GPU kernels for `Fluid ↔ Hermite` |

Pure-Julia users who load only `LingXiaoCoupling` never pull in `AMReX`, `LingXiaoFluid`, or `LingXiaoPIC`; single-solver users (e.g. `LingXiaoFluid` only, `LingXiaoPIC` only, or `LingXiaoBoltzX + LingXiaoHermite`) only activate the extensions matching the packages they import.

## Defining `CouplingRegion` Geometry

[`CouplingRegion`](@ref) accepts a single `AbstractGeoShape`, a tuple, or a vector of shapes (converted to a concrete tuple internally for allocation-free kernels):

```julia
# Single box kinetic core with 0.125 buffer shell and 0.0625 C¹ SDF blend ramp
region = CouplingRegion(
    BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0));
    buffer_width = 0.125,
    blend_width = 0.0625,
)

# Heterogeneous union of multiple regions
multi_region = CouplingRegion(
    (BoxShape((0.1, 0.2, -1.0), (0.4, 0.8, 2.0)), SphereShape((0.7, 0.5, 0.5), 0.15));
    buffer_width = 0.1,
)
```

For convenience, coupled constructors also accept keyword arguments `pic_shapes = ...`, `buffer_width = ...`, and `blend_width = ...` directly when a prebuilt `region` is not passed.

## `CouplingConfig` Reference

[`CouplingConfig`](@ref) validates and controls all temporal, relaxation, buffer, and AMR-level policies:

| Field | Default | Meaning & Valid Range |
| :--- | :--- | :--- |
| `feedback_alpha` | `1.0` | Maximum relaxation weight $\alpha \in [0, 1]$ (`0.0` = one-way coupling). |
| `blend_width` | `0.0` | Cosine SDF ramp width inside active boundary ($\ge 0$). |
| `subcycle_mode` | `:fixed` | `:fixed` (exactly `n_subcycles` steps per fluid `dt`) or `:auto` (CFL-limited via `compute_kinetic_dt`, floored at `n_subcycles` steps). |
| `n_subcycles` | `1` | Minimum kinetic substeps per primary fluid step ($\ge 1$). |
| `time_interp_mhd` | `true` | Linearly interpolate boundary/buffer primary state between `t^n` and `t^{n+1}` during subcycling. |
| `buffer_refresh_interval` | `0` | Macro-step cadence for [`sync_fluid_to_kinetic_state!`](@ref) (`mode = :buffer`) after feedback (`0` = disabled). |
| `init_region_only` | `false` | When `true`, populate PIC particles only in `active \| buffer` cells on initialization. |
| `prune_exterior_particles` | `false` | When `true`, prune/refresh PIC particles outside `active \| buffer`. |
| `Te_Ti_ratio` | `1.0` | Electron-to-ion pressure split $T_e / T_i \ge 0$ when single-fluid `MhdEq` omits a separate electron pressure equation (`!use_pe(Eq)`). |
| `preserve_kinetic_on_regrid` | `true` | Keep overlapping kinetic fields/distributions/particles across `regrid_coupled!`. |
| `coupling_levels` | `:all` | `:all` (every AMR level in `min_coupling_level:finest_level`) or `:finest` (only `finest_level`). |
| `min_coupling_level` | `0` | Lowest 0-based AMR level coupled when `coupling_levels === :all`. |
| `sponge_rate` | `0.0` | Buffer relaxation weight $\in [0, 1]$ used by explicit EM damping / buffer pinning. |
| `splitting` | `:lie` | Operator-splitting order (`:lie` or `:strang`). |

## Unit Systems & Bridge Overrides

By default, every constructor calls [`build_unit_bridge`](@ref)`(primary.units, secondary.units; primary_phys = ..., ...)` automatically:

- **Physical units**: Both solvers must share the same reference length scale `L0` (`isapprox(L_p, L_s; rtol = 1e-6)`).
- **Dimensionless (`NormalizedUnits`)**: Automatic exact symmetric scaling factors are derived from solver kinds and physics (`c_light` for 5/6/10-moment systems, `sqrt(4π)` for PIC CGS-Gaussian, identity for BoltzX, and `wpe_wce` / `mass_ratio` for Hermite).
- **Custom scaling**: Pass `unit_bridge = UnitBridge(; s_t = ..., ...)` to any coupled constructor to override automatic factors.
