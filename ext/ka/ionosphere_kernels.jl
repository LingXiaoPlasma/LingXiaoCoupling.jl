# ------------------------------------------------------------------------------
# Coupled Ionosphere FAC Extraction (GPU Path)
# ------------------------------------------------------------------------------

@inline function _pic_trilin_dev(
        arr, i0::Int, j0::Int, k0::Int, i1::Int, j1::Int, k1::Int,
        wx::Float64, wy::Float64, wz::Float64, c::Int,
    )::Float64
    ax = axes(arr, 1)
    ay = axes(arr, 2)
    az = axes(arr, 3)
    xa = clamp(i0, first(ax), last(ax))
    xb = clamp(i1, first(ax), last(ax))
    ya = clamp(j0, first(ay), last(ay))
    yb = clamp(j1, first(ay), last(ay))
    za = clamp(k0, first(az), last(az))
    zb = clamp(k1, first(az), last(az))
    omx = 1.0 - wx
    omy = 1.0 - wy
    omz = 1.0 - wz
    @inbounds begin
        c00 = omx * Float64(arr[xa, ya, za, c]) + wx * Float64(arr[xb, ya, za, c])
        c10 = omx * Float64(arr[xa, yb, za, c]) + wx * Float64(arr[xb, yb, za, c])
        c01 = omx * Float64(arr[xa, ya, zb, c]) + wx * Float64(arr[xb, ya, zb, c])
        c11 = omx * Float64(arr[xa, yb, zb, c]) + wx * Float64(arr[xb, yb, zb, c])
    end
    c0 = omy * c00 + wy * c10
    c1 = omy * c01 + wy * c11
    return omz * c0 + wz * c1
end

@inline function _cell_curl_b1_dev(
        arr, i::Int, j::Int, k::Int,
        cbx::Int, cby::Int, cbz::Int,
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
    )::NTuple{3, Float64}
    ax = axes(arr, 1)
    ay = axes(arr, 2)
    az = axes(arr, 3)

    dBx_dy = 0.0
    dBx_dz = 0.0
    dBy_dx = 0.0
    dBy_dz = 0.0
    dBz_dx = 0.0
    dBz_dy = 0.0

    @inbounds begin
        if active[1]
            im = max(first(ax), i - 1)
            ip = min(last(ax), i + 1)
            span = Float64(ip - im)
            if span > 0.0
                s = inv_dx[1] / span
                dBy_dx = (Float64(arr[ip, j, k, cby]) - Float64(arr[im, j, k, cby])) * s
                dBz_dx = (Float64(arr[ip, j, k, cbz]) - Float64(arr[im, j, k, cbz])) * s
            end
        end
        if active[2]
            jm = max(first(ay), j - 1)
            jp = min(last(ay), j + 1)
            span = Float64(jp - jm)
            if span > 0.0
                s = inv_dx[2] / span
                dBx_dy = (Float64(arr[i, jp, k, cbx]) - Float64(arr[i, jm, k, cbx])) * s
                dBz_dy = (Float64(arr[i, jp, k, cbz]) - Float64(arr[i, jm, k, cbz])) * s
            end
        end
        if active[3]
            km = max(first(az), k - 1)
            kp = min(last(az), k + 1)
            span = Float64(kp - km)
            if span > 0.0
                s = inv_dx[3] / span
                dBx_dz = (Float64(arr[i, j, kp, cbx]) - Float64(arr[i, j, km, cbx])) * s
                dBy_dz = (Float64(arr[i, j, kp, cby]) - Float64(arr[i, j, km, cby])) * s
            end
        end
    end
    return (dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
end

@inline function _trilin_curl_dev(
        arr, i0::Int, j0::Int, k0::Int, i1::Int, j1::Int, k1::Int,
        wx::Float64, wy::Float64, wz::Float64,
        cbx::Int, cby::Int, cbz::Int,
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
    )::NTuple{3, Float64}
    ax = axes(arr, 1)
    ay = axes(arr, 2)
    az = axes(arr, 3)
    xa = clamp(i0, first(ax), last(ax))
    xb = clamp(i1, first(ax), last(ax))
    ya = clamp(j0, first(ay), last(ay))
    yb = clamp(j1, first(ay), last(ay))
    za = clamp(k0, first(az), last(az))
    zb = clamp(k1, first(az), last(az))

    j000 = _cell_curl_b1_dev(arr, xa, ya, za, cbx, cby, cbz, inv_dx, active)
    j100 = _cell_curl_b1_dev(arr, xb, ya, za, cbx, cby, cbz, inv_dx, active)
    j010 = _cell_curl_b1_dev(arr, xa, yb, za, cbx, cby, cbz, inv_dx, active)
    j110 = _cell_curl_b1_dev(arr, xb, yb, za, cbx, cby, cbz, inv_dx, active)
    j001 = _cell_curl_b1_dev(arr, xa, ya, zb, cbx, cby, cbz, inv_dx, active)
    j101 = _cell_curl_b1_dev(arr, xb, ya, zb, cbx, cby, cbz, inv_dx, active)
    j011 = _cell_curl_b1_dev(arr, xa, yb, zb, cbx, cby, cbz, inv_dx, active)
    j111 = _cell_curl_b1_dev(arr, xb, yb, zb, cbx, cby, cbz, inv_dx, active)

    omx = 1.0 - wx
    omy = 1.0 - wy
    omz = 1.0 - wz
    return ntuple(3) do d
        c00 = omx * j000[d] + wx * j100[d]
        c10 = omx * j010[d] + wx * j110[d]
        c01 = omx * j001[d] + wx * j101[d]
        c11 = omx * j011[d] + wx * j111[d]
        c0 = omy * c00 + wy * c10
        c1 = omy * c01 + wy * c11
        omz * c0 + wz * c1
    end
end

@kernel function _extract_coupled_fac_kernel!(
        out_flat,
        found_dev,
        valid_dev,
        pts_dev,
        b_iono_mag_dev,
        br_over_b_dev,
        u_entries,
        cs_entries,
        pb_entries,
        plo::NTuple{3, Float64},
        phi_hi::NTuple{3, Float64},
        dx::NTuple{3, Float64},
        inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool},
        nx_dom::Int,
        ny_dom::Int,
        nz_dom::Int,
        n_fabs::Int,
        npts::Int,
        ibx::Int,
        iby::Int,
        ibz::Int,
        has_b_fl::Bool,
        phys_dev::P,
        has_pic_b0::Bool,
        pic_b0_dev::PB,
        fm_dev::FM,
        pic_fac_scale::Float64,
        fluid_fac_scale::Float64,
    ) where {P, PB, FM}
    idx = @index(Global, Linear)
    if idx <= npts
        @inbounds begin
            is_ready = !found_dev[idx] && valid_dev[idx]
            x = pts_dev[1, idx]
            y = pts_dev[2, idx]
            z = pts_dev[3, idx]
        end
        if is_ready
            rx_rel = active[1] ? (x - plo[1]) * inv_dx[1] : 0.0
            ry_rel = active[2] ? (y - plo[2]) * inv_dx[2] : 0.0
            rz_rel = active[3] ? (z - plo[3]) * inv_dx[3] : 0.0

            ic = active[1] ? (x == phi_hi[1] ? min(floor(Int, rx_rel), nx_dom - 1) : floor(Int, rx_rel)) : 0
            jc = active[2] ? (y == phi_hi[2] ? min(floor(Int, ry_rel), ny_dom - 1) : floor(Int, ry_rel)) : 0
            kc = active[3] ? (z == phi_hi[3] ? min(floor(Int, rz_rel), nz_dom - 1) : floor(Int, rz_rel)) : 0

            for fab_idx in 1:n_fabs
                @inbounds e_u = u_entries[fab_idx]
                lo_x = Int(e_u.valid_lo[1]); hi_x = lo_x + Int(e_u.valid_dims[1]) - 1
                lo_y = Int(e_u.valid_lo[2]); hi_y = lo_y + Int(e_u.valid_dims[2]) - 1
                lo_z = Int(e_u.valid_lo[3]); hi_z = lo_z + Int(e_u.valid_dims[3]) - 1
                if lo_x <= ic <= hi_x && lo_y <= jc <= hi_y && lo_z <= kc <= hi_z
                    u_arr = e_u.arr
                    @inbounds cs_arr = cs_entries[fab_idx].arr
                    @inbounds pb_arr = pb_entries[fab_idx].arr

                    fi = active[1] ? (rx_rel - 0.5) : 0.0
                    fj = active[2] ? (ry_rel - 0.5) : 0.0
                    fk = active[3] ? (rz_rel - 0.5) : 0.0
                    i0 = floor(Int, fi); j0 = floor(Int, fj); k0 = floor(Int, fk)
                    wx = fi - i0; wy = fj - j0; wz = fk - k0
                    i1 = active[1] ? (i0 + 1) : i0
                    j1 = active[2] ? (j0 + 1) : j0
                    k1 = active[3] ? (k0 + 1) : k0

                    @inbounds use_pic = Bit.is_kinetic_active(cs_arr[ic, jc, kc, 1])
                    @inbounds bi_mag = b_iono_mag_dev[idx]
                    @inbounds br_b = br_over_b_dev[idx]

                    val = 0.0
                    if use_pic
                        bx1 = _pic_trilin_dev(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 1)
                        by1 = _pic_trilin_dev(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 2)
                        bz1 = _pic_trilin_dev(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 3)
                        b0_s = has_pic_b0 ? eval_pic_b0(pic_b0_dev, x, y, z) : eval_B0(fm_dev, (x, y, z))
                        bx = bx1 + Float64(b0_s[1])
                        by = by1 + Float64(b0_s[2])
                        bz = bz1 + Float64(b0_s[3])
                        bmag2 = bx * bx + by * by + bz * bz
                        if bmag2 > 1.0e-30
                            bmag = sqrt(bmag2)
                            jx, jy, jz = _trilin_curl_dev(
                                pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 1, 2, 3, inv_dx, active,
                            )
                            jpar = (jx * bx + jy * by + jz * bz) / bmag
                            val = pic_fac_scale * jpar * (bi_mag / bmag) * br_b
                        end
                    else
                        bx1 = _pic_trilin_dev(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibx)
                        by1 = _pic_trilin_dev(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, iby)
                        bz1 = _pic_trilin_dev(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibz)
                        b0_s = has_b_fl ? eval_b0(phys_dev, x, y, z) : eval_B0(fm_dev, (x, y, z))
                        bx = bx1 + Float64(b0_s[1])
                        by = by1 + Float64(b0_s[2])
                        bz = bz1 + Float64(b0_s[3])
                        bmag2 = bx * bx + by * by + bz * bz
                        if bmag2 > 1.0e-30
                            bmag = sqrt(bmag2)
                            jx, jy, jz = _trilin_curl_dev(
                                u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibx, iby, ibz, inv_dx, active,
                            )
                            jpar = (jx * bx + jy * by + jz * bz) / bmag
                            val = fluid_fac_scale * jpar * (bi_mag / bmag) * br_b
                        end
                    end
                    @inbounds begin
                        out_flat[idx] = val
                        out_flat[npts + idx] = 1.0
                    end
                    break
                end
            end
        end
    end
end

function _gpu_extract_coupled_fac!(
        mgr::CoupledIonosphereManager{FT},
        coupled::CS,
    )::Matrix{FT} where {FT <: AbstractFloat, CS <: AbstractCoupledSimulation}
    fluid = LC.primary_solver(coupled)
    pic = LC.secondary_solver(coupled)
    fgrid = fluid.grid
    phys = fluid.phys
    has_b_fl = has_b0(phys)

    typeof(phys) <: LF.AbstractPhysics || throw(ArgumentError("Invalid fluid physics"))
    eqT = LC._fluid_eq_type(fluid)
    ibx, iby, ibz = iBx(eqT), iBy(eqT), iBz(eqT)

    nt = mgr.solver.n_theta
    np = mgr.solver.n_phi
    npts = nt * np
    fill!(mgr.jr_buf, zero(FT))
    fill!(mgr.found_mask, false)

    active = fgrid.active_dirs
    nlev = AMReX.n_levels(fgrid)
    flat = mgr.flat_buf

    has_pic_b0 = pic.b0 !== nothing
    pure_gpu = isbitstype(typeof(mgr.field_model)) &&
        (!has_b_fl || isbitstype(typeof(phys))) &&
        (!has_pic_b0 || isbitstype(typeof(pic.b0.field)))

    if !pure_gpu
        # Fallback to pinned host staging when field models are non-isbits (e.g., spherical harmonics)
        for lev in (nlev - 1):-1:0
            fill!(flat, 0.0)
            plo = AMReX.prob_lo(fgrid, lev)
            phi_hi = AMReX.prob_hi(fgrid, lev)
            dx = AMReX.cell_size(fgrid, lev)
            inv_dx = (active[1] ? 1.0 / dx[1] : 0.0, active[2] ? 1.0 / dx[2] : 0.0, active[3] ? 1.0 / dx[3] : 0.0)
            nx_dom = round(Int, (phi_hi[1] - plo[1]) / dx[1])
            ny_dom = round(Int, (phi_hi[2] - plo[2]) / dx[2])
            nz_dom = round(Int, (phi_hi[3] - plo[3]) / dx[3])

            u_mf = fluid.state_new[lev + 1]
            cs_mf = fgrid.cell_status[lev + 1]
            p_bmf = pic.center_B[lev + 1]
            geom = AMReX.geometry(fgrid, lev)
            AMReX.fill_boundary!(u_mf, geom)
            AMReX.fill_boundary!(p_bmf, geom)

            hu = AMReX.copy_mf_to_host!(AMReX.pinned_multifab(u_mf), u_mf; nghost = -1, sync = true)
            hcs = AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(cs_mf), cs_mf; nghost = -1, sync = true)
            hp = AMReX.copy_mf_to_host!(AMReX.pinned_multifab(p_bmf), p_bmf; nghost = -1, sync = true)
            AMReX.each_fab(hu) do mfi, vbx, u_arr
                cs_arr = AMReX.iarray4(hcs, mfi)
                pb_arr = AMReX.array4(hp, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for idx in 1:npts
                    mgr.found_mask[idx] && continue
                    mgr.pt_valid[idx] || continue
                    x, y, z = mgr.sample_pts[idx]
                    rx_rel = active[1] ? (x - plo[1]) * inv_dx[1] : 0.0
                    ry_rel = active[2] ? (y - plo[2]) * inv_dx[2] : 0.0
                    rz_rel = active[3] ? (z - plo[3]) * inv_dx[3] : 0.0
                    ic = active[1] ? (x == phi_hi[1] ? min(floor(Int, rx_rel), nx_dom - 1) : floor(Int, rx_rel)) : 0
                    jc = active[2] ? (y == phi_hi[2] ? min(floor(Int, ry_rel), ny_dom - 1) : floor(Int, ry_rel)) : 0
                    kc = active[3] ? (z == phi_hi[3] ? min(floor(Int, rz_rel), nz_dom - 1) : floor(Int, rz_rel)) : 0
                    if (ic in rx) && (jc in ry) && (kc in rz)
                        fi = active[1] ? (rx_rel - 0.5) : 0.0
                        fj = active[2] ? (ry_rel - 0.5) : 0.0
                        fk = active[3] ? (rz_rel - 0.5) : 0.0
                        i0 = floor(Int, fi); j0 = floor(Int, fj); k0 = floor(Int, fk)
                        wx = fi - i0; wy = fj - j0; wz = fk - k0
                        i1 = active[1] ? (i0 + 1) : i0
                        j1 = active[2] ? (j0 + 1) : j0
                        k1 = active[3] ? (k0 + 1) : k0
                        use_pic = Bit.is_kinetic_active(cs_arr[ic, jc, kc, 1])
                        if use_pic
                            bx1 = LF._trilin_scalar(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 1)
                            by1 = LF._trilin_scalar(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 2)
                            bz1 = LF._trilin_scalar(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 3)
                            b0_s = has_pic_b0 ? eval_pic_b0(pic.b0.field, x, y, z) : eval_B0(mgr.field_model, (x, y, z))
                            bx = bx1 + Float64(b0_s[1]); by = by1 + Float64(b0_s[2]); bz = bz1 + Float64(b0_s[3])
                            bmag2 = bx * bx + by * by + bz * bz
                            if bmag2 > 1.0e-30
                                bmag = sqrt(bmag2)
                                jx, jy, jz = LF._trilin_curl_b1(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 1, 2, 3, inv_dx, active)
                                flat[idx] = mgr.pic_fac_scale * ((jx * bx + jy * by + jz * bz) / bmag) * (mgr.b_iono_mag[idx] / bmag) * mgr.br_over_b[idx]
                            end
                        else
                            bx1 = LF._trilin_scalar(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibx)
                            by1 = LF._trilin_scalar(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, iby)
                            bz1 = LF._trilin_scalar(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibz)
                            b0_s = has_b_fl ? eval_b0(phys, x, y, z) : eval_B0(mgr.field_model, (x, y, z))
                            bx = bx1 + Float64(b0_s[1]); by = by1 + Float64(b0_s[2]); bz = bz1 + Float64(b0_s[3])
                            bmag2 = bx * bx + by * by + bz * bz
                            if bmag2 > 1.0e-30
                                bmag = sqrt(bmag2)
                                jx, jy, jz = LF._trilin_curl_b1(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibx, iby, ibz, inv_dx, active)
                                flat[idx] = mgr.fluid_fac_scale * ((jx * bx + jy * by + jz * bz) / bmag) * (mgr.b_iono_mag[idx] / bmag) * mgr.br_over_b[idx]
                            end
                        end
                        flat[npts + idx] = 1.0
                    end
                end
            end
            AMReX.parallel_reduce_sum_real_vec!(flat)
            all_done = true
            @inbounds for idx in 1:npts
                if !mgr.found_mask[idx]
                    cnt = flat[npts + idx]
                    if cnt > 0.0
                        mgr.jr_buf[mod1(idx, nt), fld1(idx, nt)] = FT(flat[idx] / cnt)
                        mgr.found_mask[idx] = true
                    elseif mgr.pt_valid[idx]
                        all_done = false
                    end
                end
            end
            all_done && break
        end
        copyto!(mgr.fluid_coupler.jr_buf, mgr.jr_buf)
        copyto!(mgr.pic_coupler.jr_buf, mgr.jr_buf)
        return mgr.jr_buf
    end

    # Pure GPU path
    pts_h = Matrix{Float64}(undef, 3, npts)
    @inbounds for idx in 1:npts
        p = mgr.sample_pts[idx]
        pts_h[1, idx] = Float64(p[1])
        pts_h[2, idx] = Float64(p[2])
        pts_h[3, idx] = Float64(p[3])
    end

    d_u0_probe = amrex_mf_descriptor(fluid.state_new[1])
    backend = KA.get_backend(d_u0_probe.entries)
    pts_dev = adapt(backend, pts_h)
    valid_dev = adapt(backend, Vector{Bool}(mgr.pt_valid))
    b_iono_dev = adapt(backend, Vector{Float64}(mgr.b_iono_mag))
    br_over_b_dev = adapt(backend, Vector{Float64}(mgr.br_over_b))
    found_h = Vector{Bool}(undef, npts)
    found_dev = KA.zeros(backend, Bool, npts)
    out_dev = KA.zeros(backend, Float64, 2 * npts)
    phys_dev = has_b_fl ? phys : nothing
    pic_b0_dev = has_pic_b0 ? pic.b0.field : nothing

    for lev in (nlev - 1):-1:0
        plo = AMReX.prob_lo(fgrid, lev)
        phi_hi = AMReX.prob_hi(fgrid, lev)
        dx = AMReX.cell_size(fgrid, lev)
        inv_dx = (active[1] ? 1.0 / dx[1] : 0.0, active[2] ? 1.0 / dx[2] : 0.0, active[3] ? 1.0 / dx[3] : 0.0)
        nx_dom = round(Int, (phi_hi[1] - plo[1]) / dx[1])
        ny_dom = round(Int, (phi_hi[2] - plo[2]) / dx[2])
        nz_dom = round(Int, (phi_hi[3] - plo[3]) / dx[3])

        u_mf = fluid.state_new[lev + 1]
        cs_mf = fgrid.cell_status[lev + 1]
        p_bmf = pic.center_B[lev + 1]
        geom = AMReX.geometry(fgrid, lev)
        d_u = amrex_mf_descriptor(u_mf)
        d_cs = amrex_mf_descriptor(cs_mf)
        d_pb = amrex_mf_descriptor(p_bmf)

        with_amrex_stream(; sync_on_exit = true) do
            AMReX.fill_boundary!(u_mf, geom)
            AMReX.fill_boundary!(p_bmf, geom)
            fill!(out_dev, 0.0)
            copyto!(found_h, mgr.found_mask)
            copyto!(found_dev, found_h)
            if d_u.n_fabs > 0 && npts > 0
                _extract_coupled_fac_kernel!(backend, 128)(
                    out_dev, found_dev, valid_dev, pts_dev, b_iono_dev, br_over_b_dev,
                    d_u.entries, d_cs.entries, d_pb.entries,
                    plo, phi_hi, dx, inv_dx, active, nx_dom, ny_dom, nz_dom,
                    d_u.n_fabs, npts, ibx, iby, ibz,
                    has_b_fl, phys_dev, has_pic_b0, pic_b0_dev, mgr.field_model,
                    Float64(mgr.pic_fac_scale), Float64(mgr.fluid_fac_scale);
                    ndrange = npts,
                )
            end
        end

        copyto!(flat, out_dev)
        AMReX.parallel_reduce_sum_real_vec!(flat)

        all_done = true
        @inbounds for idx in 1:npts
            if !mgr.found_mask[idx]
                cnt = flat[npts + idx]
                if cnt > 0.0
                    mgr.jr_buf[mod1(idx, nt), fld1(idx, nt)] = FT(flat[idx] / cnt)
                    mgr.found_mask[idx] = true
                elseif mgr.pt_valid[idx]
                    all_done = false
                end
            end
        end
        all_done && break
    end

    copyto!(mgr.fluid_coupler.jr_buf, mgr.jr_buf)
    copyto!(mgr.pic_coupler.jr_buf, mgr.jr_buf)
    return mgr.jr_buf
end
