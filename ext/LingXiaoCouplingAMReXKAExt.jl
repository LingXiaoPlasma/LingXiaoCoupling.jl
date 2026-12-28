module LingXiaoCouplingAMReXKAExt

using AMReX: AMReX
using KernelAbstractions: KernelAbstractions, @index, @kernel, @localmem, @synchronize
using LingXiaoBase: Bit, amrex_mf_descriptor, with_amrex_stream
import LingXiaoCoupling: _gpu_compute_box_cell_costs!

const KA = KernelAbstractions

include("ka/amrex_kernels.jl")

end # module LingXiaoCouplingAMReXKAExt
