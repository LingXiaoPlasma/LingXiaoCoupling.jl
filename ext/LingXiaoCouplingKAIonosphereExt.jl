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

@inline _get_desc(mf) = Base.get_extension(LC, :LingXiaoCouplingKAExt)._get_desc(mf)
@inline _with_ext_stream(f::F) where {F} = Base.get_extension(LC, :LingXiaoCouplingKAExt)._with_ext_stream(f)

include("ka/ionosphere_kernels.jl")

end
