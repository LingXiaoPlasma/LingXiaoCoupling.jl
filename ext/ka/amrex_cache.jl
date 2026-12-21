# Pure-AMReX GPU descriptor caching and stream serialization (no Fluid/PIC deps)

const _FT = AMReX.AMREX_REAL_TYPE

struct _GpuBridge{FT <: AbstractFloat}
    s_t::FT
    s_rho::FT
    s_v::FT
    s_P::FT
    s_B::FT
    s_E::FT
    s_J::FT
    inv_t::FT
    inv_rho::FT
    inv_v::FT
    inv_P::FT
    inv_B::FT
    inv_E::FT
    inv_J::FT
end

@inline function _gpu_bridge(::Type{FT}, b::UnitBridge)::_GpuBridge{FT} where {FT <: AbstractFloat}
    return _GpuBridge{FT}(
        FT(b.s_t), FT(b.s_rho), FT(b.s_v), FT(b.s_P), FT(b.s_B), FT(b.s_E), FT(b.s_J),
        FT(b.inv_t), FT(b.inv_rho), FT(b.inv_v), FT(b.inv_P), FT(b.inv_B), FT(b.inv_E), FT(b.inv_J),
    )
end

const _MF_DESC_CACHE = WeakKeyDict{Any, Any}()
const _IN_GPU_STREAM = Ref{Bool}(false)

function _get_desc(mf)
    if mf isa AMReX.JlMultiFabAllocated || mf isa AMReX.JliMultiFabAllocated
        cached = get(_MF_DESC_CACHE, mf, nothing)
        cached !== nothing && return cached::AMReX.BatchedMFDescriptor
        desc = AMReX.batched_mf_descriptor(mf)
        _MF_DESC_CACHE[mf] = desc
        return desc
    end
    return AMReX.batched_mf_descriptor(mf)
end

@inline function _with_ext_stream(f::F) where {F}
    if _IN_GPU_STREAM[]
        return f()
    end
    _IN_GPU_STREAM[] = true
    try
        return AMReX.with_julia_stream(f; sync_on_exit = true)
    finally
        _IN_GPU_STREAM[] = false
    end
end

@inline _gpu_get_desc(mf) = _get_desc(mf)
@inline _gpu_with_ext_stream(f::F) where {F} = _with_ext_stream(f)

@inline function _choose_wg(mx::Int, my::Int, mzf::Int; max_threads::Int = 128)::NTuple{3, Int}
    nx = clamp(mx, 1, 32)
    rem_y = max(1, max_threads ÷ nx)
    ny = clamp(my, 1, min(8, rem_y))
    nz = clamp(mzf, 1, max(1, max_threads ÷ (nx * ny)))
    return (nx, ny, nz)
end

@inline function _batched_cell_coords(e, I::Int, J::Int, K_fab::Int, max_nz::Int)
    fab_idx = (K_fab - 1) ÷ max_nz + 1
    k0 = (K_fab - 1) % max_nz
    return (fab_idx, I, J, k0)
end

@inline function _launch_batched!(
        kernel_fn,
        backend,
        desc::AMReX.BatchedMFDescriptor,
        args...,
    )
    nfab = desc.n_fabs
    mx = Int(desc.max_valid_dims[1])
    my = Int(desc.max_valid_dims[2])
    mz = Int(desc.max_valid_dims[3])
    (nfab > 0 && mx > 0 && my > 0 && mz > 0) || return nothing
    wg = _choose_wg(mx, my, mz)
    kernel_fn(backend, wg)(args..., mz; ndrange = (mx, my, mz * nfab))
    return nothing
end
