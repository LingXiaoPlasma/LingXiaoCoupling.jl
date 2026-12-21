module LingXiaoCouplingHermiteExt

using LingXiaoHermite: LingXiaoHermite, HermiteSimulation
import LingXiaoCoupling: _load_secondary_checkpoint!, _save_secondary_checkpoint!

_save_secondary_checkpoint!(secondary::HermiteSimulation, dir::AbstractString) =
    LingXiaoHermite.save_checkpoint!(secondary, dir)
_load_secondary_checkpoint!(secondary::HermiteSimulation, dir::AbstractString) =
    LingXiaoHermite.load_checkpoint!(secondary, dir; restore_hierarchy = false)

end # module LingXiaoCouplingHermiteExt
