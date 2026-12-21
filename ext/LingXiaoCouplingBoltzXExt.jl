module LingXiaoCouplingBoltzXExt

using AMReX: AMReX, n_levels
using LingXiaoBase: reallocate_fields!, step!
using LingXiaoBoltzX: LingXiaoBoltzX, Simulation as BoltzXSimulation
using LingXiaoCoupling: BoltzXTimeSnapshot
import LingXiaoCoupling: _load_primary_checkpoint!, _load_secondary_checkpoint!,
    _new_primary_snapshot, _save_primary_checkpoint!, _save_secondary_checkpoint!,
    advance_primary!, post_advance_primary!, primary_regrid!, set_snapshot_t1!,
    snapshot_primary_state!

_new_primary_snapshot(::BoltzXSimulation) = BoltzXTimeSnapshot{AMReX.JlMultiFabAllocated}()

advance_primary!(primary::BoltzXSimulation, dt::Float64) = step!(primary; dt = dt)
post_advance_primary!(primary::BoltzXSimulation, ::Float64) = primary

function snapshot_primary_state!(snap::BoltzXTimeSnapshot, primary::BoltzXSimulation{ND}) where {ND}
    g = primary.grid
    nlev = n_levels(g)
    nn = primary.fields.n_nodes
    if length(snap.Bx_t0) != nlev || AMReX.box_array(snap.Bx_t0[1]) != AMReX.box_array(g, 0)
        alloc(l) = AMReX.allocate_cell_mf(g.amr, l, nn, 1; init_val = 0.0)
        snap.Bx_t0 = [alloc(l) for l in 0:(nlev - 1)]
        snap.By_t0 = [alloc(l) for l in 0:(nlev - 1)]
        snap.Bz_t0 = [alloc(l) for l in 0:(nlev - 1)]
        snap.Ex_t0 = [alloc(l) for l in 0:(nlev - 1)]
        snap.Ey_t0 = [alloc(l) for l in 0:(nlev - 1)]
        snap.Ez_t0 = [alloc(l) for l in 0:(nlev - 1)]
    end
    bf = primary.fields
    for l in 1:nlev
        AMReX.copy_from!(snap.Bx_t0[l], bf.Bx[l], 0, 0, nn, 1)
        AMReX.copy_from!(snap.By_t0[l], bf.By[l], 0, 0, nn, 1)
        AMReX.copy_from!(snap.Bz_t0[l], bf.Bz[l], 0, 0, nn, 1)
        AMReX.copy_from!(snap.Ex_t0[l], bf.Ex[l], 0, 0, nn, 1)
        AMReX.copy_from!(snap.Ey_t0[l], bf.Ey[l], 0, 0, nn, 1)
        AMReX.copy_from!(snap.Ez_t0[l], bf.Ez[l], 0, 0, nn, 1)
    end
    snap.t0 = primary.t
    snap.t1 = primary.t
    snap.valid = true
    return snap
end

set_snapshot_t1!(snap::BoltzXTimeSnapshot, t1::Float64) = (snap.t1 = t1; snap)

function primary_regrid!(primary::BoltzXSimulation, ::Float64)
    AMReX.regrid_levels!(primary.grid.amr, 0, primary.t)
    reallocate_fields!(primary)
    return primary
end

_save_primary_checkpoint!(primary::BoltzXSimulation, dir::AbstractString) =
    LingXiaoBoltzX.save_checkpoint(dir, primary)
_load_primary_checkpoint!(primary::BoltzXSimulation, dir::AbstractString) =
    LingXiaoBoltzX.load_checkpoint!(dir, primary; restore_hierarchy = true)

_save_secondary_checkpoint!(secondary::BoltzXSimulation, dir::AbstractString) =
    LingXiaoBoltzX.save_checkpoint(dir, secondary)
_load_secondary_checkpoint!(secondary::BoltzXSimulation, dir::AbstractString) =
    LingXiaoBoltzX.load_checkpoint!(dir, secondary; restore_hierarchy = false)

end # module LingXiaoCouplingBoltzXExt
