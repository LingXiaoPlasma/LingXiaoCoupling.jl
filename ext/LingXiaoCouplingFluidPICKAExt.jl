module LingXiaoCouplingFluidPICKAExt

using AMReX: AMReX, n_levels
using KernelAbstractions: KernelAbstractions, @index, @kernel, @localmem, @synchronize
using LingXiaoBase: Bit, BoxShape, _launch_batched_3d!, amrex_mf_descriptor, with_amrex_stream
using LingXiaoCoupling: LingXiaoCoupling, CompositeDetector, CouplingConfig,
    CurrentDensityDetector, FunctionDetector, MagneticShearDetector,
    MhdFullPicAdapterState, MhdPicAdapterState, MhdTimeSnapshot,
    PressureGradientDetector, UnitBridge, _detect_cell, _make_box_shape,
    _mhd_bulk_state, _mhd_pe_value, _mhd_pi_value, _mhd_val, _multifluid_EM_cell,
    _multifluid_nf, _multifluid_species_prim, _pic_cell_moments_single,
    _write_fluid_feedback_cell!, _write_multifluid_species!
import LingXiaoCoupling: _gpu_clear_node_region_bits!,
    _gpu_copy_fluid_B_Pe_to_hybrid!, _gpu_copy_fluid_B_to_fullpic!,
    _gpu_copy_fluid_E_to_node_mf!, _gpu_detect_kinetic_boxes_local!,
    _gpu_fill_fullpic_mhd_seed!, _gpu_fill_fullpic_multifluid_seed!,
    _gpu_fill_hybrid_seed_arrays!, _gpu_inject_fullpic_mhd_to_fluid!,
    _gpu_inject_fullpic_multifluid_to_fluid!, _gpu_inject_hybrid_to_fluid!,
    _gpu_pin_hybrid_exterior_moments!, _gpu_pin_hybrid_stage_E!,
    _gpu_sync_newly_activated_hybrid_fields!
using LingXiaoFluid: LingXiaoFluid, AbstractSingleFluidMhd, FiveMomentEq, FluidSolver,
    MultiIonEq, SixMomentEq, TenMomentEq, cell_center, eval_b0, has_b0, iBx, iBy, iBz,
    iEx, iEy, iEz, use_aniso, use_b, use_pe
using LingXiaoPIC: LingXiaoPIC, ExplicitPICSimulation, HybridSimulation,
    ImplicitPICSimulation, PICGrid, apply_fake2d_k_clamp!, eval_b0 as eval_pic_b0,
    iMx_, iMy_, iMz_, iPxx_, iPxy_, iPxz_, iPyy_, iPyz_, iPzz_, iRho_,
    polytropic_closure

const KA = KernelAbstractions
const LC = LingXiaoCoupling
const LF = LingXiaoFluid
const LP = LingXiaoPIC
const FullPICSimulation = Union{ImplicitPICSimulation, ExplicitPICSimulation}
const MultiFluidEMEq = Union{FiveMomentEq, SixMomentEq, TenMomentEq}

include("ka/cache.jl")
include("ka/pic_kernels.jl")
include("ka/fluid_pic_dynamic_kernels.jl")

end # module LingXiaoCouplingFluidPICKAExt
