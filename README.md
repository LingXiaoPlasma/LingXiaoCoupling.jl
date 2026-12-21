<img align="right" src="docs/src/assets/logo.svg" alt="LingXiaoPlasma logo" width="110">

# LingXiaoCoupling.jl

Pure-Julia multi-solver coupling orchestrator for the **LingXiaoPlasma** (**灵鸮 / 凌霄**, *Língxiāo*) ecosystem. Core dependencies are strictly pure Julia (`LingXiaoBase`, `LingXiaoIO`, `PrecompileTools`, `TimerOutputs`); `AMReX`, `LingXiaoFluid`, `LingXiaoPIC`, `LingXiaoBoltzX`, `LingXiaoHermite`, space-weather models, and GPU kernels load lazily via 17 symmetric package extensions.

## Features

- **Pure-Julia Core & Symmetric Extensions**:
  - `AbstractSharedGridCoupling` (`<: LingXiaoBase.AbstractCoupledSimulation`), `CoupledSimulation`, `MultiRegionCoupledSimulation`, `CouplingEdge`, `CouplingRegion`, `CouplingConfig`, `UnitBridge` (`build_unit_bridge`), and `fv_to_dg_gll!` / `dg_gll_to_fv` work on any `AbstractPlasmaGrid` without loading C++ `AMReX`.
  - Symmetric grid (`AMReXExt`, `AMReXKAExt`), single-solver (`FluidExt`, `PICExt`, `BoltzXExt`, `HermiteExt`), and cross-package pair extensions (`FluidPICExt`, `FluidBoltzXExt`, `FluidHermiteExt`, `BoltzXPICExt`, `BoltzXHermiteExt`, plus KA GPU and space-weather extensions).
- **In-Package Coupling**:
  - **`LingXiaoFluid ↔ LingXiaoFluid`** (`LingXiaoCouplingFluidExt`): homogeneous pairs, heterogeneous single-fluid MHD (`MhdEq`, `MhdHypEq`, `MhdPeEq`, `MhdHypPeEq`, `MhdAnisoPEq`, `MhdMultiSpeciesEq`), moment-Maxwell hierarchy (`Five ↔ Six ↔ TenMomentEq` with exact gyrotropic tensor rotation & `c_light` bridge), `MultiIonEq ↔ MultiIonEq`, `MultiIonEq ↔ Five/Six/TenMomentEq`, and reversed-fidelity multi-fluid → MHD. Supports both exterior pinning and opt-in active-cell masking.
  - **`LingXiaoPIC ↔ LingXiaoPIC`** (`LingXiaoCouplingPICExt`): `Hybrid ↔ FullPIC`, `ImplicitPIC ↔ ExplicitPIC` (both directions), and homogeneous `Implicit`, `Explicit`, and `Hybrid` pairs.
- **Cross-Package Coupling**:
  - `Fluid ↔ Hybrid-PIC / Full-PIC` (`LingXiaoCouplingFluidPICExt`): `CoupledMhdPicSimulation`, `CoupledMhdImplicitPicSimulation`, `CoupledMhdExplicitPicSimulation`.
  - `Fluid ↔ BoltzX` (`LingXiaoCouplingFluidBoltzXExt`) and `BoltzX ↔ Full-PIC` (`LingXiaoCouplingBoltzXPICExt`).
  - `Fluid ↔ Hermite` (`LingXiaoCouplingFluidHermiteExt`, incl. `Five/Six/TenMomentEq`).
  - `BoltzX ↔ Hermite` (`LingXiaoCouplingBoltzXHermiteExt`, macroscopic moments).
- **N-Solver & Nested Hierarchies**:
  - `MultiRegionCoupledSimulation` composes `N` sibling edges with per-edge region masks, priority-based overlap arbitration, recursive 3-tier nesting, unified 4-phase AMR `regrid_coupled!`, and rank-independent checkpoint/restart.
