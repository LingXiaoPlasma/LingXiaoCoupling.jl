@inline function _fluid_cell_pressure(u_arr, i::Int, j::Int, k::Int, ::Type{Eq})::Float64 where {Eq}
    if Eq <: AbstractSingleFluidMhd
        return Float64(u_arr[i, j, k, iP(Eq)]) + (use_pe(Eq) ? Float64(u_arr[i, j, k, iPe(Eq)]) : 0.0)
    elseif Eq <: MultiIonEq
        p = use_pe(Eq) ? Float64(u_arr[i, j, k, iPe(Eq)]) : 0.0
        for f in 1:nfluid(Eq)
            p += Float64(u_arr[i, j, k, iFluidP(Eq, f)])
        end
        return p
    elseif Eq <: Union{FiveMomentEq, SixMomentEq}
        p = 0.0
        for f in 1:nfluid(Eq)
            p += Float64(u_arr[i, j, k, iFluidP(Eq, f)])
        end
        return p
    elseif Eq <: TenMomentEq
        p = 0.0
        for f in 1:nfluid(Eq)
            pxx = Float64(u_arr[i, j, k, iFluidPxx(Eq, f)])
            pyy = Float64(u_arr[i, j, k, iFluidPyy(Eq, f)])
            pzz = Float64(u_arr[i, j, k, iFluidPzz(Eq, f)])
            p += (pxx + pyy + pzz) / 3.0
        end
        return p
    end
    return Float64(u_arr[i, j, k, 1])
end

@inline function _fd_stencil_bounds(u_arr, i::Int, j::Int, k::Int, ndim::Int)
    ax1, ax2, ax3 = axes(u_arr, 1), axes(u_arr, 2), axes(u_arr, 3)
    im = max(i - 1, first(ax1))
    ip = min(i + 1, last(ax1))
    jm = ndim >= 2 ? max(j - 1, first(ax2)) : j
    jp = ndim >= 2 ? min(j + 1, last(ax2)) : j
    km = ndim >= 3 ? max(k - 1, first(ax3)) : k
    kp = ndim >= 3 ? min(k + 1, last(ax3)) : k
    return im, ip, jm, jp, km, kp
end

@inline function _detect_cell(
        d::CurrentDensityDetector,
        fluid::FluidSolver{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        lev::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    _ = fluid, lev
    use_b(Eq) || return false
    ibx, iby, ibz = iBx(Eq), iBy(Eq), iBz(Eq)
    im, ip, jm, jp, km, kp = _fd_stencil_bounds(u_arr, i, j, k, ndim)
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
        if has_b0(fluid.phys)
            plo = AMReX.prob_lo(fluid.grid, lev)
            xc, yc, zc = cell_center(plo, dx, i, j, k)
            b0x, b0y, b0z = eval_b0(fluid.phys, xc, yc, zc)
            bx += Float64(b0x)
            by += Float64(b0y)
            bz += Float64(b0z)
        end
        bmag = sqrt(bx * bx + by * by + bz * bz)
        return (jmag / (bmag + d.b_floor)) >= d.threshold
    end
    return jmag >= d.threshold
end

@inline function _pair_shear(
        u_arr, im::Int, jm::Int, km::Int, ip::Int, jp::Int, kp::Int,
        ibx::Int, iby::Int, ibz::Int, bfloor2::Float64,
    )::Float64
    @inbounds begin
        bxm = Float64(u_arr[im, jm, km, ibx])
        bym = Float64(u_arr[im, jm, km, iby])
        bzm = Float64(u_arr[im, jm, km, ibz])
        bxp = Float64(u_arr[ip, jp, kp, ibx])
        byp = Float64(u_arr[ip, jp, kp, iby])
        bzp = Float64(u_arr[ip, jp, kp, ibz])
    end
    mm = sqrt(bxm * bxm + bym * bym + bzm * bzm)
    mp = sqrt(bxp * bxp + byp * byp + bzp * bzp)
    denom = mm * mp + bfloor2
    return 1.0 - (bxm * bxp + bym * byp + bzm * bzp) / denom
end

@inline function _pair_shear_b0(
        u_arr, phys, plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        im::Int, jm::Int, km::Int, ip::Int, jp::Int, kp::Int,
        ibx::Int, iby::Int, ibz::Int, bfloor2::Float64,
    )::Float64
    @inbounds begin
        bxm = Float64(u_arr[im, jm, km, ibx])
        bym = Float64(u_arr[im, jm, km, iby])
        bzm = Float64(u_arr[im, jm, km, ibz])
        bxp = Float64(u_arr[ip, jp, kp, ibx])
        byp = Float64(u_arr[ip, jp, kp, iby])
        bzp = Float64(u_arr[ip, jp, kp, ibz])
    end
    if has_b0(phys)
        xm, ym, zm = cell_center(plo, dx, im, jm, km)
        b0xm, b0ym, b0zm = eval_b0(phys, xm, ym, zm)
        bxm += Float64(b0xm); bym += Float64(b0ym); bzm += Float64(b0zm)
        xp, yp, zp = cell_center(plo, dx, ip, jp, kp)
        b0xp, b0yp, b0zp = eval_b0(phys, xp, yp, zp)
        bxp += Float64(b0xp); byp += Float64(b0yp); bzp += Float64(b0zp)
    end
    mm = sqrt(bxm * bxm + bym * bym + bzm * bzm)
    mp = sqrt(bxp * bxp + byp * byp + bzp * bzp)
    denom = mm * mp + bfloor2
    return 1.0 - (bxm * bxp + bym * byp + bzm * bzp) / denom
end

@inline function _detect_cell(
        d::MagneticShearDetector,
        fluid::FluidSolver{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        lev::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    use_b(Eq) || return false
    ibx, iby, ibz = iBx(Eq), iBy(Eq), iBz(Eq)
    im, ip, jm, jp, km, kp = _fd_stencil_bounds(u_arr, i, j, k, ndim)
    bf2 = d.b_floor * d.b_floor
    if has_b0(fluid.phys)
        plo = AMReX.prob_lo(fluid.grid, lev)
        smax = _pair_shear_b0(u_arr, fluid.phys, plo, dx, im, j, k, ip, j, k, ibx, iby, ibz, bf2)
        if ndim >= 2
            smax = max(smax, _pair_shear_b0(u_arr, fluid.phys, plo, dx, i, jm, k, i, jp, k, ibx, iby, ibz, bf2))
        end
        if ndim >= 3
            smax = max(smax, _pair_shear_b0(u_arr, fluid.phys, plo, dx, i, j, km, i, j, kp, ibx, iby, ibz, bf2))
        end
    else
        smax = _pair_shear(u_arr, im, j, k, ip, j, k, ibx, iby, ibz, bf2)
        if ndim >= 2
            smax = max(smax, _pair_shear(u_arr, i, jm, k, i, jp, k, ibx, iby, ibz, bf2))
        end
        if ndim >= 3
            smax = max(smax, _pair_shear(u_arr, i, j, km, i, j, kp, ibx, iby, ibz, bf2))
        end
    end
    return smax >= d.threshold
end

@inline function _detect_cell(
        d::PressureGradientDetector,
        fluid::FluidSolver{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        lev::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    _ = fluid, lev
    im, ip, jm, jp, km, kp = _fd_stencil_bounds(u_arr, i, j, k, ndim)
    dp_dx = ip > im ? (_fluid_cell_pressure(u_arr, ip, j, k, Eq) - _fluid_cell_pressure(u_arr, im, j, k, Eq)) / ((ip - im) * dx[1]) : 0.0
    dp_dy = (ndim >= 2 && jp > jm) ? (_fluid_cell_pressure(u_arr, i, jp, k, Eq) - _fluid_cell_pressure(u_arr, i, jm, k, Eq)) / ((jp - jm) * dx[2]) : 0.0
    dp_dz = (ndim >= 3 && kp > km) ? (_fluid_cell_pressure(u_arr, i, j, kp, Eq) - _fluid_cell_pressure(u_arr, i, j, km, Eq)) / ((kp - km) * dx[3]) : 0.0
    gradp = sqrt(dp_dx * dp_dx + dp_dy * dp_dy + dp_dz * dp_dz)
    if d.relative
        p0 = abs(_fluid_cell_pressure(u_arr, i, j, k, Eq))
        dx_eff = ndim == 1 ? dx[1] : (ndim == 2 ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3]))
        return (gradp * dx_eff / (p0 + d.p_floor)) >= d.threshold
    end
    return gradp >= d.threshold
end

function _detect_cell(
        d::CompositeDetector,
        fluid::FluidSolver,
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        lev::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool
    if d.mode === :any
        for sub in d.detectors
            _detect_cell(sub, fluid, u_arr, dx, ndim, lev, i, j, k) && return true
        end
        return false
    end
    for sub in d.detectors
        _detect_cell(sub, fluid, u_arr, dx, ndim, lev, i, j, k) || return false
    end
    return true
end

@inline function _detect_cell(
        d::FunctionDetector,
        fluid::FluidSolver,
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        lev::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool
    _ = u_arr, dx, ndim
    return Bool(d.fn(fluid, lev, i, j, k))
end

# ------------------------------------------------------------------------------
# Bounding-Box Extraction, Merging, & MPI Synchronization
# ------------------------------------------------------------------------------

@inline function _boxes_within_distance(
        a_lo::NTuple{3, Float64}, a_hi::NTuple{3, Float64},
        b_lo::NTuple{3, Float64}, b_hi::NTuple{3, Float64},
        dist::Float64,
    )::Bool
    return (a_lo[1] <= b_hi[1] + dist && b_lo[1] <= a_hi[1] + dist) &&
        (a_lo[2] <= b_hi[2] + dist && b_lo[2] <= a_hi[2] + dist) &&
        (a_lo[3] <= b_hi[3] + dist && b_lo[3] <= a_hi[3] + dist)
end

@inline function _box_volume(lo::NTuple{3, Float64}, hi::NTuple{3, Float64})::Float64
    return max(0.0, hi[1] - lo[1]) * max(0.0, hi[2] - lo[2]) * max(0.0, hi[3] - lo[3])
end

function _merge_and_cap_boxes(
        raw_boxes::Vector{BoxShape{Float64}},
        merge_distance::Float64,
        max_boxes::Int,
    )::Vector{BoxShape{Float64}}
    isempty(raw_boxes) && return BoxShape{Float64}[]
    bounds = Vector{NTuple{2, NTuple{3, Float64}}}(undef, length(raw_boxes))
    for idx in eachindex(raw_boxes)
        lo, hi = _box_bounds(raw_boxes[idx])
        bounds[idx] = ((Float64(lo[1]), Float64(lo[2]), Float64(lo[3])), (Float64(hi[1]), Float64(hi[2]), Float64(hi[3])))
    end
    sort!(bounds; by = x -> (x[1][1], x[1][2], x[1][3], x[2][1], x[2][2], x[2][3]))

    merged = true
    while merged && length(bounds) > 1
        merged = false
        i = 1
        while i <= length(bounds)
            j = i + 1
            while j <= length(bounds)
                if _boxes_within_distance(bounds[i][1], bounds[i][2], bounds[j][1], bounds[j][2], merge_distance)
                    nlo = min.(bounds[i][1], bounds[j][1])
                    nhi = max.(bounds[i][2], bounds[j][2])
                    bounds[i] = (nlo, nhi)
                    deleteat!(bounds, j)
                    merged = true
                else
                    j += 1
                end
            end
            i += 1
        end
    end

    while length(bounds) > max_boxes
        best_i, best_j = 1, 2
        best_added = Inf
        for i in 1:(length(bounds) - 1), j in (i + 1):length(bounds)
            alo, ahi = bounds[i]
            blo, bhi = bounds[j]
            ulo = min.(alo, blo)
            uhi = max.(ahi, bhi)
            added = _box_volume(ulo, uhi) - (_box_volume(alo, ahi) + _box_volume(blo, bhi))
            if added < best_added
                best_added = added
                best_i = i
                best_j = j
            end
        end
        nlo = min.(bounds[best_i][1], bounds[best_j][1])
        nhi = max.(bounds[best_i][2], bounds[best_j][2])
        bounds[best_i] = (nlo, nhi)
        deleteat!(bounds, best_j)
    end

    sort!(bounds; by = x -> (x[1][1], x[1][2], x[1][3], x[2][1], x[2][2], x[2][3]))
    return [_make_box_shape(lo, hi) for (lo, hi) in bounds]
end

"""
    detect_kinetic_boxes(fluid::FluidSolver, detector::AbstractRegionDetector;
                         pad_cells = 1, merge_distance = 0.0, max_boxes = 32,
                         level = nothing) -> Vector{BoxShape{Float64}}

Evaluate `detector` across active leaf cells of `fluid`, group flagged cells into
axis-aligned [`BoxShape{Float64}`](@ref) patches padded by `pad_cells`, merge boxes within
`merge_distance` (greedily capping to `max_boxes`), and synchronize across MPI ranks so every
rank returns the identical global box list.
"""
function detect_kinetic_boxes(
        fluid::FluidSolver,
        detector::AbstractRegionDetector;
        pad_cells::Int = 1,
        merge_distance::Real = 0.0,
        max_boxes::Int = 32,
        level::Union{Nothing, Integer} = nothing,
    )::Vector{BoxShape{Float64}}
    pad_cells >= 0 || throw(ArgumentError("detect_kinetic_boxes: pad_cells must be >= 0, got $pad_cells"))
    mdist = Float64(merge_distance)
    mdist >= 0.0 || throw(ArgumentError("detect_kinetic_boxes: merge_distance must be >= 0, got $mdist"))
    max_boxes >= 1 || throw(ArgumentError("detect_kinetic_boxes: max_boxes must be >= 1, got $max_boxes"))

    fgrid = fluid.grid
    nlev = n_levels(fgrid)
    det_lev = if level !== nothing
        Int(level)
    elseif hasfield(typeof(detector), :level_idx) && getfield(detector, :level_idx) >= 0
        Int(getfield(detector, :level_idx))
    elseif hasfield(typeof(detector), :level) && getfield(detector, :level) !== nothing
        Int(getfield(detector, :level))
    else
        nlev - 1
    end
    0 <= det_lev < nlev || throw(ArgumentError("detect_kinetic_boxes: level $det_lev out of [0, $(nlev - 1)]"))

    fill_ghost_cells!(fluid, fluid.time)

    L = det_lev + 1
    ndim = fgrid.ndim
    mf = fluid.state_new[L]
    cs = fgrid.cell_status[L]
    plo = AMReX.prob_lo(fgrid, det_lev)
    dx = AMReX.cell_size(fgrid, det_lev)
    dom_lo = fgrid.config.prob_lo
    dom_hi = fgrid.config.prob_hi
    check_leaf = det_lev < (nlev - 1)

    local_boxes = BoxShape{Float64}[]
    if _is_gpu_grid(fgrid)
        _gpu_detect_kinetic_boxes_local!(local_boxes, fluid, detector, det_lev, pad_cells)
    else
        AMReX.each_fab(mf) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs, mfi)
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
            if check_leaf && !Bit.is_true_leaf(st)
                continue
            end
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
    end

    merged_local = _merge_and_cap_boxes(local_boxes, mdist, max_boxes)
    nprocs = Int(AMReX.parallel_nprocs())
    nprocs <= 1 && return merged_local

    stride = 6 * max_boxes
    send_buf = fill(NaN, stride)
    for (idx, b) in enumerate(merged_local)
        base = 6 * (idx - 1)
        lo, hi = _box_bounds(b)
        send_buf[base + 1] = Float64(lo[1])
        send_buf[base + 2] = Float64(lo[2])
        send_buf[base + 3] = Float64(lo[3])
        send_buf[base + 4] = Float64(hi[1])
        send_buf[base + 5] = Float64(hi[2])
        send_buf[base + 6] = Float64(hi[3])
    end
    recv_buf = fill(NaN, stride * nprocs)
    AMReX.parallel_allgather!(recv_buf, send_buf; n_per_rank = stride)

    all_boxes = BoxShape{Float64}[]
    for r in 0:(nprocs - 1)
        rbase = r * stride
        for idx in 1:max_boxes
            base = rbase + 6 * (idx - 1)
            lx = recv_buf[base + 1]
            isnan(lx) && break
            push!(
                all_boxes,
                _make_box_shape(
                    (lx, recv_buf[base + 2], recv_buf[base + 3]),
                    (recv_buf[base + 4], recv_buf[base + 5], recv_buf[base + 6]),
                ),
            )
        end
    end
    return _merge_and_cap_boxes(all_boxes, mdist, max_boxes)
end
