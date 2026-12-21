module LingXiaoCouplingAMReXKAExt

using AMReX: AMReX
using KernelAbstractions: KernelAbstractions, @index, @kernel, @localmem, @synchronize
using LingXiaoBase: Bit
using LingXiaoCoupling: LingXiaoCoupling, CouplingRegion, UnitBridge, _fill_sdf_weights_fab!
import LingXiaoCoupling: _gpu_clear_new_cells_bit!, _gpu_compute_box_cell_costs!,
    _gpu_compute_sdf_weights!, _gpu_get_desc, _gpu_snapshot_kinetic_occupancy!,
    _gpu_tag_new_cells_bit!, _gpu_with_ext_stream

const KA = KernelAbstractions
const LC = LingXiaoCoupling
const cell_center = AMReX.cell_center

include("ka/amrex_cache.jl")
include("ka/amrex_kernels.jl")

end # module LingXiaoCouplingAMReXKAExt
