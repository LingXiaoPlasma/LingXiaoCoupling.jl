module LingXiaoCouplingBoltzXExt

using LingXiaoBoltzX: LingXiaoBoltzX, Simulation as BoltzXSimulation
import LingXiaoCoupling: _load_secondary_checkpoint!, _save_secondary_checkpoint!

_save_secondary_checkpoint!(secondary::BoltzXSimulation, dir::AbstractString) =
    LingXiaoBoltzX.save_checkpoint(dir, secondary)
_load_secondary_checkpoint!(secondary::BoltzXSimulation, dir::AbstractString) =
    LingXiaoBoltzX.load_checkpoint!(dir, secondary; restore_hierarchy = false)

end # module LingXiaoCouplingBoltzXExt
