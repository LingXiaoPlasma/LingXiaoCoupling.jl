module LingXiaoCouplingKAIonosphereExt

using Adapt: adapt
using AMReX: AMReX
using IonosphereElectrodynamics: eval_B0
using KernelAbstractions: KernelAbstractions, @index, @kernel
using LingXiaoBase: Bit
using LingXiaoCoupling: LingXiaoCoupling, AbstractCoupledSimulation, CoupledIonosphereManager
using LingXiaoFluid: LingXiaoFluid, eval_b0, has_b0, iBx, iBy, iBz
using LingXiaoPIC: eval_b0 as eval_pic_b0

import LingXiaoCoupling: _gpu_extract_coupled_fac!

const KA = KernelAbstractions
const LC = LingXiaoCoupling
const LF = LingXiaoFluid

@inline _get_desc(mf) = LC._gpu_get_desc(mf)
@inline _with_ext_stream(f::F) where {F} = LC._gpu_with_ext_stream(f)

include("ka/ionosphere_kernels.jl")

end
