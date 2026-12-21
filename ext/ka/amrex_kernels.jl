# GPU KernelAbstractions kernels for SDF weights, dynamic region adaptation,
# load-balance cost estimation, and coupled ionosphere FAC extraction

@kernel function _compute_sdf_weights_kernel!(
        w_entries,
        plo::NTuple{3, Float64},
        dx::NTuple{3, Float64},
        ndim::Int,
        shapes::ST,
        has_shapes::Bool,
        has_blend::Bool,
        inv_bw::Float64,
        max_nz::Int,
    ) where {ST}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(w_entries, I, J, K_fab, max_nz)
    e = w_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        arr = e.arr
        if !has_shapes
            @inbounds arr[i, j, k, 1] = 0.0
        else
            xc, yc, zc = cell_center(plo, dx, i, j, k)
            d = LC._union_sdf(shapes, xc, yc, zc, ndim)
            val = if !has_blend
                d <= 0.0 ? 1.0 : 0.0
            elseif d >= 0.0
                0.0
            elseif d <= -inv(inv_bw)
                1.0
            else
                0.5 * (1.0 - cos(Float64(pi) * (-d * inv_bw)))
            end
            @inbounds arr[i, j, k, 1] = val
        end
    end
end

function _gpu_compute_sdf_weights!(
        weights_mfs::AbstractVector{<:AMReX.JlMultiFab},
        g,
        region::CouplingRegion,
    )::Nothing
    ndim = hasfield(typeof(g), :ndim) ? Int(getfield(g, :ndim)) : LC.ndim_spatial(g)
    bw = region.blend_width
    shapes = region.shapes
    nlev = min(length(weights_mfs), AMReX.n_levels(g))
    has_shapes = !isempty(shapes)
    has_blend = bw > 0.0
    inv_bw = has_blend ? inv(bw) : 0.0

    if !has_shapes || isbitstype(typeof(shapes))
        _with_ext_stream() do
            for lev in 0:(nlev - 1)
                mf = weights_mfs[lev + 1]
                d_w = _get_desc(mf)
                d_w.n_fabs == 0 && continue
                backend = KA.get_backend(d_w.entries)
                plo = AMReX.prob_lo(g, lev)
                dx = AMReX.cell_size(g, lev)
                _launch_batched!(
                    _compute_sdf_weights_kernel!, backend, d_w,
                    d_w.entries, plo, dx, ndim, shapes, has_shapes, has_blend, inv_bw,
                )
            end
        end
    else
        for lev in 0:(nlev - 1)
            mf = weights_mfs[lev + 1]
            pinned = AMReX.pinned_multifab(mf)
            plo = AMReX.prob_lo(g, lev)
            dx = AMReX.cell_size(g, lev)
            AMReX.each_fab(pinned; tiling = false) do _, vbx, w_arr
                rx, ry, rz = AMReX.bounds(vbx)
                _fill_sdf_weights_fab!(w_arr, rx, ry, rz, plo, dx, ndim, shapes, bw)
            end
            AMReX.copy_mf_to_device!(mf, pinned; nghost = 0, sync = true)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Dynamic Region Bit Operations & Hybrid Field Sync
# ------------------------------------------------------------------------------

@kernel function _snapshot_occ_kernel!(dst_entries, src_entries, max_nz::Int)
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(dst_entries, I, J, K_fab, max_nz)
    e = dst_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        dst_a = e.arr
        src_a = src_entries[fab_idx].arr
        @inbounds begin
            st = src_a[i, j, k, 1]
            dst_a[i, j, k, 1] = (Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st)) ? Int32(1) : Int32(0)
        end
    end
end

function _gpu_snapshot_kinetic_occupancy!(
        dst::AMReX.JliMultiFab,
        src::AMReX.JliMultiFab,
    )::Nothing
    d_dst = _get_desc(dst)
    d_dst.n_fabs == 0 && return nothing
    d_src = _get_desc(src)
    backend = KA.get_backend(d_dst.entries)
    _with_ext_stream() do
        _launch_batched!(_snapshot_occ_kernel!, backend, d_dst, d_dst.entries, d_src.entries)
    end
    return nothing
end

@kernel function _tag_new_cells_kernel!(st_entries, occ_entries, bit_mask::Int32, max_nz::Int)
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(st_entries, I, J, K_fab, max_nz)
    e = st_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        st_arr = e.arr
        o_arr = occ_entries[fab_idx].arr
        @inbounds begin
            st = st_arr[i, j, k, 1]
            new_in = Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st)
            if new_in && o_arr[i, j, k, 1] == Int32(0)
                st_arr[i, j, k, 1] = st | bit_mask
            else
                st_arr[i, j, k, 1] = st & (~bit_mask)
            end
        end
    end
end

function _gpu_tag_new_cells_bit!(
        target_cs::AbstractVector{<:AMReX.JliMultiFab},
        old_occ::AbstractVector{<:AMReX.JliMultiFab},
        bit_mask::Int32,
    )::Nothing
    _with_ext_stream() do
        for lev in eachindex(target_cs)
            d_st = _get_desc(target_cs[lev])
            d_st.n_fabs == 0 && continue
            d_occ = _get_desc(old_occ[lev])
            backend = KA.get_backend(d_st.entries)
            _launch_batched!(
                _tag_new_cells_kernel!, backend, d_st,
                d_st.entries, d_occ.entries, bit_mask,
            )
        end
    end
    return nothing
end

@kernel function _clear_new_cells_kernel!(st_entries, clear_mask::Int32, max_nz::Int)
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(st_entries, I, J, K_fab, max_nz)
    e = st_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        st_arr = e.arr
        @inbounds st_arr[i, j, k, 1] = st_arr[i, j, k, 1] & clear_mask
    end
end

function _gpu_clear_new_cells_bit!(
        target_cs::AbstractVector{<:AMReX.JliMultiFab},
        clear_mask::Int32,
    )::Nothing
    _with_ext_stream() do
        for lev in eachindex(target_cs)
            d_st = _get_desc(target_cs[lev])
            d_st.n_fabs == 0 && continue
            backend = KA.get_backend(d_st.entries)
            _launch_batched!(
                _clear_new_cells_kernel!, backend, d_st,
                d_st.entries, clear_mask,
            )
        end
    end
    return nothing
end

@kernel function _box_cell_costs_kernel!(
        out_costs,
        out_gids,
        cs_entries,
        wf::Float64,
        wa::Float64,
        wb::Float64,
    )
    tid = @index(Local, Linear)
    fab_idx = @index(Group, Linear)
    sh = @localmem Float64 256

    e = cs_entries[fab_idx]
    cs_arr = e.arr
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    lo_x = Int(e.valid_lo[1])
    lo_y = Int(e.valid_lo[2])
    lo_z = Int(e.valid_lo[3])
    ntot = nx * ny * nz

    acc = 0.0
    idx0 = tid - 1
    while idx0 < ntot
        ix = idx0 % nx
        rem = idx0 ÷ nx
        iy = rem % ny
        iz = rem ÷ ny
        @inbounds st = cs_arr[lo_x + ix, lo_y + iy, lo_z + iz, 1]
        acc += wf
        if Bit.is_kinetic_active(st)
            acc += wa
        elseif Bit.is_kinetic_buffer(st)
            acc += wb
        end
        idx0 += 256
    end

    @inbounds sh[tid] = acc
    @synchronize()

    stride = 128
    while stride >= 1
        if tid <= stride
            @inbounds sh[tid] += sh[tid + stride]
        end
        @synchronize()
        stride >>= 1
    end

    if tid == 1
        @inbounds begin
            out_costs[fab_idx] = sh[1]
            out_gids[fab_idx] = e.gid
        end
    end
end

function _gpu_compute_box_cell_costs!(
        costs::Vector{Float64},
        cs::AMReX.JliMultiFab,
        wf::Float64,
        wa::Float64,
        wb::Float64,
    )::Nothing
    d_cs = _get_desc(cs)
    d_cs.n_fabs == 0 && return nothing
    backend = KA.get_backend(d_cs.entries)
    out_costs_dev = KA.zeros(backend, Float64, d_cs.n_fabs)
    out_gids_dev = KA.zeros(backend, Int32, d_cs.n_fabs)
    _with_ext_stream() do
        _box_cell_costs_kernel!(backend, (256, 1))(
            out_costs_dev, out_gids_dev, d_cs.entries, wf, wa, wb;
            ndrange = (256, d_cs.n_fabs),
        )
    end
    out_costs_h = Array(out_costs_dev)
    out_gids_h = Array(out_gids_dev)
    @inbounds for f in 1:(d_cs.n_fabs)
        costs[Int(out_gids_h[f]) + 1] += out_costs_h[f]
    end
    return nothing
end

