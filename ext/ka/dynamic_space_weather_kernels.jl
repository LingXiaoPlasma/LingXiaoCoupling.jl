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

@kernel function _sync_new_hybrid_fields_kernel!(
        cb_entries,
        cpe_entries,
        u_entries,
        cs_entries,
        pb0_entries,
        b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::P,
        ::Type{Eq},
        new_bit::Int,
        has_fb0::Bool,
        use_tab_b0::Bool,
        has_pb0::Bool,
        use_pe_eq::Bool,
        s_B::FT,
        s_P::FT,
        te_ti::FT,
        max_nz::Int,
    ) where {Eq, P, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(cb_entries, I, J, K_fab, max_nz)
    e_cb = cb_entries[fab_idx]
    nx = Int(e_cb.valid_dims[1])
    ny = Int(e_cb.valid_dims[2])
    nz = Int(e_cb.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_cb.valid_lo[1]) + i0 - 1
        j = Int(e_cb.valid_lo[2]) + j0 - 1
        k = Int(e_cb.valid_lo[3]) + k0

        b_arr = e_cb.arr
        pe_arr = cpe_entries[fab_idx].arr
        u_arr = u_entries[fab_idx].arr
        cs_arr = cs_entries[fab_idx].arr
        b0_arr = pb0_entries[fab_idx].arr
        b0_tab_arr = b0_tab_entries[fab_idx].arr

        z0 = zero(FT)
        o1 = one(FT)
        @inbounds st = cs_arr[i, j, k, 1]
        if Bit.check_bit(st, new_bit)
            _, _, _, _, bx, by, bz, p, pe_mhd = _mhd_bulk_state(u_arr, u_arr, i, j, k, o1, false, Eq)
            b0f = _eval_fluid_b0_dev(
                has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, i, j, k,
            )
            bx += b0f[1]
            by += b0f[2]
            bz += b0f[3]
            @inbounds begin
                b0p1 = has_pb0 ? FT(b0_arr[i, j, k, 1]) : z0
                b0p2 = has_pb0 ? FT(b0_arr[i, j, k, 2]) : z0
                b0p3 = has_pb0 ? FT(b0_arr[i, j, k, 3]) : z0
                b_arr[i, j, k, 1] = bx * s_B - b0p1
                b_arr[i, j, k, 2] = by * s_B - b0p2
                b_arr[i, j, k, 3] = bz * s_B - b0p3
                if use_pe_eq
                    pe_arr[i, j, k, 1] = _mhd_pe_value(p, pe_mhd, Eq, te_ti) * s_P
                end
            end
        end
    end
end

function _gpu_sync_newly_activated_hybrid_fields!(
        fluid::FluidSolver{Eq},
        pic::HybridSimulation,
        bridge::UnitBridge,
        cfg::CouplingConfig,
    )::Nothing where {Eq}
    nlev = n_levels(fluid.grid)
    has_pb0 = pic.b0 !== nothing
    s_B = _FT(bridge.s_B)
    s_P = _FT(bridge.s_P)
    use_pe_eq = pic.solver_cfg.use_electron_pressure_eq
    te_ti = _FT(cfg.Te_Ti_ratio)
    new_bit = Int(LC._DYN_NEW_CELL_BIT)

    _with_ext_stream() do
        for lev in 0:(nlev - 1)
            src = fluid.state_new[lev + 1]
            cs = pic.grid.cell_status[lev + 1]
            cB = pic.center_B[lev + 1]
            cPe = use_pe_eq ? pic.center_Pe_state[lev + 1] : cB
            pb0 = has_pb0 ? pic.b0.center_B0[lev + 1] : cB
            plo = _FT.(AMReX.prob_lo(fluid.grid, lev))
            dx = _FT.(AMReX.cell_size(fluid.grid, lev))

            d_cb = _get_desc(cB)
            d_cb.n_fabs == 0 && continue
            d_cpe = _get_desc(cPe)
            d_u = _get_desc(src)
            d_cs = _get_desc(cs)
            d_pb0 = _get_desc(pb0)
            has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, cB)
            backend = KA.get_backend(d_cb.entries)

            _launch_batched!(
                _sync_new_hybrid_fields_kernel!, backend, d_cb,
                d_cb.entries, d_cpe.entries, d_u.entries, d_cs.entries,
                d_pb0.entries, d_b0tab.entries, plo, dx, phys_dev, Eq, new_bit,
                has_fb0, use_tab_b0, has_pb0, use_pe_eq, s_B, s_P, te_ti,
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Dynamic Feature Detection & Bounding-Box Reduction
# ------------------------------------------------------------------------------

@inline function _detect_cell_dev(
        d::CurrentDensityDetector,
        ::Type{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    return _detect_cell_j_dev(d, Eq, u_arr, dx, ndim, i, j, k)
end

@inline function _detect_cell_j_dev(
        d::CurrentDensityDetector,
        ::Type{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    use_b(Eq) || return false
    ibx, iby, ibz = iBx(Eq), iBy(Eq), iBz(Eq)
    im, ip, jm, jp, km, kp = LC._fd_stencil_bounds(u_arr, i, j, k, ndim)
    inv_dx = ip > im ? inv((ip - im) * dx[1]) : 0.0
    inv_dy = (ndim >= 2 && jp > jm) ? inv((jp - jm) * dx[2]) : 0.0
    inv_dz = (ndim >= 3 && kp > km) ? inv((kp - km) * dx[3]) : 0.0
    @inbounds begin
        dbz_dy = ndim >= 2 ? (Float64(u_arr[i, jp, k, ibz]) - Float64(u_arr[i, jm, k, ibz])) * inv_dy : 0.0
        dby_dz = ndim >= 3 ? (Float64(u_arr[i, j, kp, iby]) - Float64(u_arr[i, j, km, iby])) * inv_dz : 0.0
        dbx_dz = ndim >= 3 ? (Float64(u_arr[i, j, kp, ibx]) - Float64(u_arr[i, j, km, ibx])) * inv_dz : 0.0
        dbz_dx = (Float64(u_arr[ip, j, k, ibz]) - Float64(u_arr[im, j, k, ibz])) * inv_dx
        dby_dx = (Float64(u_arr[ip, j, k, iby]) - Float64(u_arr[im, j, k, iby])) * inv_dx
        dbx_dy = ndim >= 2 ? (Float64(u_arr[i, jp, k, ibx]) - Float64(u_arr[i, jm, k, ibx])) * inv_dy : 0.0
        bx = Float64(u_arr[i, j, k, ibx])
        by = Float64(u_arr[i, j, k, iby])
        bz = Float64(u_arr[i, j, k, ibz])
    end
    jmag = sqrt((dbz_dy - dby_dz)^2 + (dbx_dz - dbz_dx)^2 + (dby_dx - dbx_dy)^2)
    if d.relative
        bmag = sqrt(bx * bx + by * by + bz * bz)
        return (jmag / (bmag + d.b_floor)) >= d.threshold
    end
    return jmag >= d.threshold
end

@inline function _detect_cell_dev(
        d::MagneticShearDetector,
        ::Type{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    _ = dx
    use_b(Eq) || return false
    ibx, iby, ibz = iBx(Eq), iBy(Eq), iBz(Eq)
    im, ip, jm, jp, km, kp = LC._fd_stencil_bounds(u_arr, i, j, k, ndim)
    bf2 = d.b_floor * d.b_floor
    smax = LC._pair_shear(u_arr, im, j, k, ip, j, k, ibx, iby, ibz, bf2)
    if ndim >= 2
        smax = max(smax, LC._pair_shear(u_arr, i, jm, k, i, jp, k, ibx, iby, ibz, bf2))
    end
    if ndim >= 3
        smax = max(smax, LC._pair_shear(u_arr, i, j, km, i, j, kp, ibx, iby, ibz, bf2))
    end
    return smax >= d.threshold
end

@inline function _detect_cell_dev(
        d::PressureGradientDetector,
        ::Type{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    im, ip, jm, jp, km, kp = LC._fd_stencil_bounds(u_arr, i, j, k, ndim)
    dp_dx = ip > im ? (LC._fluid_cell_pressure(u_arr, ip, j, k, Eq) - LC._fluid_cell_pressure(u_arr, im, j, k, Eq)) / ((ip - im) * dx[1]) : 0.0
    dp_dy = (ndim >= 2 && jp > jm) ? (LC._fluid_cell_pressure(u_arr, i, jp, k, Eq) - LC._fluid_cell_pressure(u_arr, i, jm, k, Eq)) / ((jp - jm) * dx[2]) : 0.0
    dp_dz = (ndim >= 3 && kp > km) ? (LC._fluid_cell_pressure(u_arr, i, j, kp, Eq) - LC._fluid_cell_pressure(u_arr, i, j, km, Eq)) / ((kp - km) * dx[3]) : 0.0
    gradp = sqrt(dp_dx * dp_dx + dp_dy * dp_dy + dp_dz * dp_dz)
    if d.relative
        p0 = abs(LC._fluid_cell_pressure(u_arr, i, j, k, Eq))
        dx_eff = ndim == 1 ? dx[1] : (ndim == 2 ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3]))
        return (gradp * dx_eff / (p0 + d.p_floor)) >= d.threshold
    end
    return gradp >= d.threshold
end

@inline _comp_any(::Tuple{}, ::Type{Eq}, u_arr, dx, ndim, i, j, k) where {Eq} = false
@inline function _comp_any(dt::Tuple, ::Type{Eq}, u_arr, dx, ndim, i, j, k)::Bool where {Eq}
    return _detect_cell_dev(dt[1], Eq, u_arr, dx, ndim, i, j, k) ||
        _comp_any(Base.tail(dt), Eq, u_arr, dx, ndim, i, j, k)
end

@inline _comp_all(::Tuple{}, ::Type{Eq}, u_arr, dx, ndim, i, j, k) where {Eq} = true
@inline function _comp_all(dt::Tuple, ::Type{Eq}, u_arr, dx, ndim, i, j, k)::Bool where {Eq}
    return _detect_cell_dev(dt[1], Eq, u_arr, dx, ndim, i, j, k) &&
        _comp_all(Base.tail(dt), Eq, u_arr, dx, ndim, i, j, k)
end

@inline function _detect_cell_dev(
        d::CompositeDetector,
        ::Type{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    if !d.is_all
        return _comp_any(d.detectors, Eq, u_arr, dx, ndim, i, j, k)
    end
    return _comp_all(d.detectors, Eq, u_arr, dx, ndim, i, j, k)
end

@kernel function _detect_fab_bounds_kernel!(
        out_bounds,
        u_entries,
        cs_entries,
        det::D,
        ::Type{Eq},
        dx::NTuple{3, Float64},
        ndim::Int,
        check_leaf::Bool,
    ) where {D, Eq}
    tid = @index(Local, Linear)
    fab_idx = @index(Group, Linear)
    sh = @localmem Int32 (256, 7)

    e_u = u_entries[fab_idx]
    u_arr = e_u.arr
    cs_arr = cs_entries[fab_idx].arr
    nx = Int(e_u.valid_dims[1])
    ny = Int(e_u.valid_dims[2])
    nz = Int(e_u.valid_dims[3])
    lo_x = Int(e_u.valid_lo[1])
    lo_y = Int(e_u.valid_lo[2])
    lo_z = Int(e_u.valid_lo[3])
    nxy = nx * ny
    ntot = nxy * nz

    hit = Int32(0)
    imin = typemax(Int32)
    imax = typemin(Int32)
    jmin = typemax(Int32)
    jmax = typemin(Int32)
    kmin = typemax(Int32)
    kmax = typemin(Int32)

    idx0 = tid - 1
    while idx0 < ntot
        ix = idx0 % nx
        rem = idx0 ÷ nx
        iy = rem % ny
        iz = rem ÷ ny
        i = lo_x + ix
        j = lo_y + iy
        k = lo_z + iz

        @inbounds st = cs_arr[i, j, k, 1]
        valid = !Bit.is_body(st) && (!check_leaf || Bit.is_true_leaf(st))
        if valid && _detect_cell_dev(det, Eq, u_arr, dx, ndim, i, j, k)
            hit = Int32(1)
            ii = Int32(i)
            jj = Int32(j)
            kk = Int32(k)
            ii < imin && (imin = ii)
            ii > imax && (imax = ii)
            jj < jmin && (jmin = jj)
            jj > jmax && (jmax = jj)
            kk < kmin && (kmin = kk)
            kk > kmax && (kmax = kk)
        end
        idx0 += 256
    end

    @inbounds begin
        sh[tid, 1] = hit
        sh[tid, 2] = imin
        sh[tid, 3] = imax
        sh[tid, 4] = jmin
        sh[tid, 5] = jmax
        sh[tid, 6] = kmin
        sh[tid, 7] = kmax
    end
    @synchronize()

    stride = 128
    while stride >= 1
        if tid <= stride
            o = tid + stride
            @inbounds if sh[o, 1] != Int32(0)
                if sh[tid, 1] == Int32(0)
                    sh[tid, 1] = Int32(1)
                    sh[tid, 2] = sh[o, 2]
                    sh[tid, 3] = sh[o, 3]
                    sh[tid, 4] = sh[o, 4]
                    sh[tid, 5] = sh[o, 5]
                    sh[tid, 6] = sh[o, 6]
                    sh[tid, 7] = sh[o, 7]
                else
                    sh[o, 2] < sh[tid, 2] && (sh[tid, 2] = sh[o, 2])
                    sh[o, 3] > sh[tid, 3] && (sh[tid, 3] = sh[o, 3])
                    sh[o, 4] < sh[tid, 4] && (sh[tid, 4] = sh[o, 4])
                    sh[o, 5] > sh[tid, 5] && (sh[tid, 5] = sh[o, 5])
                    sh[o, 6] < sh[tid, 6] && (sh[tid, 6] = sh[o, 6])
                    sh[o, 7] > sh[tid, 7] && (sh[tid, 7] = sh[o, 7])
                end
            end
        end
        @synchronize()
        stride >>= 1
    end

    if tid == 1
        @inbounds for m in 1:7
            out_bounds[m, fab_idx] = sh[1, m]
        end
    end
end

function _gpu_detect_kinetic_boxes_local!(
        local_boxes::Vector{BoxShape{Float64}},
        fluid::FluidSolver{Eq},
        detector,
        det_lev::Int,
        pad_cells::Int,
    )::Nothing where {Eq}
    fgrid = fluid.grid
    nlev = AMReX.n_levels(fgrid)
    L = det_lev + 1
    ndim = fgrid.ndim
    mf = fluid.state_new[L]
    cs = fgrid.cell_status[L]
    plo = AMReX.prob_lo(fgrid, det_lev)
    dx = AMReX.cell_size(fgrid, det_lev)
    dom_lo = fgrid.config.prob_lo
    dom_hi = fgrid.config.prob_hi
    check_leaf = det_lev < (nlev - 1)

    if !(detector isa FunctionDetector) && isbitstype(typeof(detector)) && !has_b0(fluid.phys)
        d_u = _get_desc(mf)
        d_u.n_fabs == 0 && return nothing
        d_cs = _get_desc(cs)
        backend = KA.get_backend(d_u.entries)
        out_dev = KA.zeros(backend, Int32, 7, d_u.n_fabs)
        _with_ext_stream() do
            _detect_fab_bounds_kernel!(backend, (256, 1))(
                out_dev, d_u.entries, d_cs.entries, detector, Eq, dx, ndim, check_leaf;
                ndrange = (256, d_u.n_fabs),
            )
        end
        out_h = Array(out_dev)
        @inbounds for f in 1:(d_u.n_fabs)
            out_h[1, f] != Int32(0) || continue
            imin = Int(out_h[2, f])
            imax = Int(out_h[3, f])
            jmin = Int(out_h[4, f])
            jmax = Int(out_h[5, f])
            kmin = Int(out_h[6, f])
            kmax = Int(out_h[7, f])
            lx = max(dom_lo[1], plo[1] + (imin - pad_cells) * dx[1])
            hx = min(dom_hi[1], plo[1] + (imax + 1 + pad_cells) * dx[1])
            ly = ndim >= 2 ? max(dom_lo[2], plo[2] + (jmin - pad_cells) * dx[2]) : (dom_lo[2] - dx[2])
            hy = ndim >= 2 ? min(dom_hi[2], plo[2] + (jmax + 1 + pad_cells) * dx[2]) : (dom_hi[2] + dx[2])
            lz = ndim >= 3 ? max(dom_lo[3], plo[3] + (kmin - pad_cells) * dx[3]) : (dom_lo[3] - dx[3])
            hz = ndim >= 3 ? min(dom_hi[3], plo[3] + (kmax + 1 + pad_cells) * dx[3]) : (dom_hi[3] + dx[3])
            push!(local_boxes, _make_box_shape((lx, ly, lz), (hx, hy, hz)))
        end
        return nothing
    end

    hm = AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf), mf; nghost = fgrid.config.n_ghost, sync = true)
    hcs = AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(cs), cs; nghost = 0, sync = true)
    AMReX.each_fab(hm) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(hcs, mfi)
        imin = typemax(Int)
        imax = typemin(Int)
        jmin = typemax(Int)
        jmax = typemin(Int)
        kmin = typemax(Int)
        kmax = typemin(Int)
        any_hit = false
        @inbounds for k in rz, j in ry, i in rx
            st = cs_arr[i, j, k, 1]
            Bit.is_body(st) && continue
            (check_leaf && !Bit.is_true_leaf(st)) && continue
            if _detect_cell(detector, fluid, u_arr, dx, ndim, det_lev, i, j, k)
                any_hit = true
                i < imin && (imin = i)
                i > imax && (imax = i)
                j < jmin && (jmin = j)
                j > jmax && (jmax = j)
                k < kmin && (kmin = k)
                k > kmax && (kmax = k)
            end
        end
        if any_hit
            lx = max(dom_lo[1], plo[1] + (imin - pad_cells) * dx[1])
            hx = min(dom_hi[1], plo[1] + (imax + 1 + pad_cells) * dx[1])
            ly = ndim >= 2 ? max(dom_lo[2], plo[2] + (jmin - pad_cells) * dx[2]) : (dom_lo[2] - dx[2])
            hy = ndim >= 2 ? min(dom_hi[2], plo[2] + (jmax + 1 + pad_cells) * dx[2]) : (dom_hi[2] + dx[2])
            lz = ndim >= 3 ? max(dom_lo[3], plo[3] + (kmin - pad_cells) * dx[3]) : (dom_lo[3] - dx[3])
            hz = ndim >= 3 ? min(dom_hi[3], plo[3] + (kmax + 1 + pad_cells) * dx[3]) : (dom_hi[3] + dx[3])
            push!(local_boxes, _make_box_shape((lx, ly, lz), (hx, hy, hz)))
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Kinetic-Weighted Box Cell Cost Reduction
# ------------------------------------------------------------------------------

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

