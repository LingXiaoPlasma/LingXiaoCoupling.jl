# Per-FAB reduction of kinetic-weighted cell costs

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
    d_cs = amrex_mf_descriptor(cs)
    d_cs.n_fabs == 0 && return nothing
    backend = KA.get_backend(d_cs.entries)
    out_costs_dev = KA.zeros(backend, Float64, d_cs.n_fabs)
    out_gids_dev = KA.zeros(backend, Int32, d_cs.n_fabs)
    with_amrex_stream(; sync_on_exit = true) do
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
