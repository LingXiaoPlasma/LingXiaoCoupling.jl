# Only the level count is checked, to keep `extract_pic_coupling_state!` allocation-free;
# regrid, rebalance, and restart must go through `_refresh_adapter_layout!`.
function _ensure_coupling_buffers!(state::MhdPicAdapterState, pgrid::PICGrid, nlev::Int)
    if length(state.coupling_B) != nlev
        state.coupling_B = [allocate_cell_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
        state.coupling_moments = [allocate_cell_mf(pgrid, lev, 5) for lev in 0:(nlev - 1)]
    end
    return state
end

function _ensure_seed_buffers!(state::MhdPicAdapterState, pgrid::PICGrid, nlev::Int)
    if !_matches_grid_layout(state.seed_rho, pgrid)
        state.seed_rho = [allocate_cell_mf(pgrid, lev, 1, 0) for lev in 0:(nlev - 1)]
        state.seed_u = [allocate_cell_mf(pgrid, lev, 3, 0) for lev in 0:(nlev - 1)]
        state.seed_uth = [allocate_cell_mf(pgrid, lev, 3, 0) for lev in 0:(nlev - 1)]
    end
    return state
end

function _refresh_adapter_layout!(state::MhdPicAdapterState, pgrid::PICGrid)
    empty!(state.seed_rho)
    empty!(state.seed_u)
    empty!(state.seed_uth)
    if !isempty(state.coupling_B)
        empty!(state.coupling_B)
        _ensure_coupling_buffers!(state, pgrid, n_levels(pgrid))
    end
    return nothing
end

function _reset_adapter_buffers_after_load!(sim::HybridCoupling)
    return _refresh_adapter_layout!(sim.adapter_state, sim.secondary.grid)
end

# ------------------------------------------------------------------------------
# Boundary Condition & Intrinsic B0 Inheritance from LingXiaoFluid -> LingXiaoPIC
# ------------------------------------------------------------------------------

@inline function _map_fluid_field_bc(b::OuterBCType)::FieldBCType
    b == BC_PERIODIC && return PIC_BC_PERIODIC
    b == BC_FLOAT && return BC_OUTFLOW
    b == BC_FIXED && return PIC_BC_FIXED
    b == BC_INFLOW && return PIC_BC_INFLOW
    b == BC_VARY && return PIC_BC_INFLOW
    b == BC_REFLECT && return BC_CONDUCTING
    return BC_OUTFLOW
end

@inline function _map_fluid_part_bc(b::OuterBCType)::ParticleBCType
    b == BC_PERIODIC && return PBC_PERIODIC
    b == BC_FLOAT && return PBC_OPEN
    b == BC_FIXED && return PBC_OPEN
    b == BC_INFLOW && return PBC_OPEN
    b == BC_VARY && return PBC_OPEN
    b == BC_REFLECT && return PBC_REFLECT
    return PBC_OPEN
end

function _inherit_pic_field_bc(
        bc::BCConfig, grid::FluidGrid, bridge::UnitBridge; use_ionosphere::Bool = false,
    )::FieldBCConfig
    lo = (_map_fluid_field_bc(bc.xlo), _map_fluid_field_bc(bc.ylo), _map_fluid_field_bc(bc.zlo))
    hi = (_map_fluid_field_bc(bc.xhi), _map_fluid_field_bc(bc.yhi), _map_fluid_field_bc(bc.zhi))
    bmode = grid.config.use_body ? (use_ionosphere ? BODY_IONOSPHERE : BODY_LINETIED) : BODY_NONE
    _ = bridge
    return FieldBCConfig(; lo = lo, hi = hi, body_mode = bmode)
end

function _inherit_pic_part_bc(bc::BCConfig, grid::FluidGrid)::ParticleBCConfig
    lo = (_map_fluid_part_bc(bc.xlo), _map_fluid_part_bc(bc.ylo), _map_fluid_part_bc(bc.zlo))
    hi = (_map_fluid_part_bc(bc.xhi), _map_fluid_part_bc(bc.yhi), _map_fluid_part_bc(bc.zhi))
    return ParticleBCConfig(; lo = lo, hi = hi, absorb_at_body = true)
end


function _inherit_pic_b0(phys, bridge::UnitBridge)
    has_b0(phys) || return nothing
    if hasfield(typeof(phys), :b0_field)
        bf = getfield(phys, :b0_field)
        bf !== nothing && return IntrinsicBField(; extra = bridge.s_B * bf)
    end
    if hasfield(typeof(phys), :dipole_center) && hasfield(typeof(phys), :dipole_moment)
        dc = phys.dipole_center
        dm = phys.dipole_moment .* bridge.s_B
        return IntrinsicBField(; dipole = DipoleB0(dc, dm))
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Constructors
# ------------------------------------------------------------------------------


function _build_pic_grid_from_fluid(fgrid::FluidGrid)::PICGrid
    fcfg = fgrid.config
    pic_gcfg = GridConfig(
        n_cells = fcfg.n_cells,
        prob_lo = fcfg.prob_lo,
        prob_hi = fcfg.prob_hi,
        is_periodic = fcfg.is_periodic,
        max_level = fcfg.max_level,
        ref_ratio = fcfg.ref_ratio,
        max_grid_size = fcfg.max_grid_size,
        n_ghost = fcfg.n_ghost,
        use_body = fcfg.use_body,
        body_center = fcfg.body_center,
        body_radius = fcfg.body_radius,
    )
    pic_grid = PICGrid(
        fgrid.amr,
        pic_gcfg;
        refine_shapes = copy(fgrid.refine_shapes),
    )
    verify_shared_grid(fgrid, pic_grid)
    return pic_grid
end

"""
    CoupledMhdPicSimulation(
        fluid::FluidSolver{Eq},
        species_cfgs::Vector{SpeciesConfig};
        pic_shapes = (),
        region = nothing,
        buffer_width::Union{Nothing, Real} = nothing,
        blend_width::Union{Nothing, Real} = nothing,
        feedback_alpha::Union{Nothing, Real} = nothing,
        config::Union{Nothing, CouplingConfig} = nothing,
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        pic_solver_cfg::HybridSolverConfig = HybridSolverConfig(),
        pic_units::Union{Nothing, AbstractUnitSystem} = nothing,
        field_bc::Union{Nothing, FieldBCConfig} = nothing,
        part_bc::Union{Nothing, ParticleBCConfig} = nothing,
        intrinsic_field::Union{Nothing, IntrinsicBField} = nothing,
        init_particles::Bool = true,
    ) -> CoupledSimulation

Wrap an initialized `LingXiaoFluid.FluidSolver` with a `LingXiaoPIC.HybridSimulation`
sharing `fluid.grid.amr`. Marks `Bit.iKineticActive_` / `Bit.iKineticBuffer_` regions
across both grids, inherits domain BCs and intrinsic `b0` from `fluid` unless overridden,
computes the exact [`UnitBridge`](@ref), optionally seeds kinetic particles (either globally
or region-only according to `config.init_region_only`), and pushes initial MHD fields.
"""
function CoupledMhdPicSimulation(
        fluid::FluidSolver{Eq},
        species_cfgs::Vector{SpeciesConfig};
        pic_shapes::Union{Nothing, _RegionShapes} = nothing,
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Union{Nothing, Real} = nothing,
        blend_width::Union{Nothing, Real} = nothing,
        feedback_alpha::Union{Nothing, Real} = nothing,
        config::Union{Nothing, CouplingConfig} = nothing,
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        pic_solver_cfg::HybridSolverConfig = HybridSolverConfig(),
        pic_units::Union{Nothing, AbstractUnitSystem} = nothing,
        field_bc::Union{Nothing, FieldBCConfig} = nothing,
        part_bc::Union{Nothing, ParticleBCConfig} = nothing,
        intrinsic_field::Union{Nothing, IntrinsicBField} = nothing,
        init_particles::Bool = true,
        species_to_fluid::Vector{Int} = Int[],
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    punits = pic_units === nothing ?
        (fluid.units isa MhdUnits ? PhysicalUnits(fluid.units) : fluid.units) :
        pic_units
    bridge = unit_bridge === nothing ?
        build_unit_bridge(fluid.units, punits; primary_phys = fluid.phys, secondary_kind = :pic) :
        unit_bridge

    reg, cfg = _resolve_region_config(
        region, config;
        pic_shapes = pic_shapes, buffer_width = buffer_width,
        blend_width = blend_width, feedback_alpha = feedback_alpha,
    )

    fbc = field_bc === nothing ?
        _inherit_pic_field_bc(fluid.bc_cfg, fluid.grid, bridge; use_ionosphere = fluid.ionosphere !== nothing) :
        field_bc
    pbc = part_bc === nothing ? _inherit_pic_part_bc(fluid.bc_cfg, fluid.grid) : part_bc
    b0_cfg = intrinsic_field === nothing ? _inherit_pic_b0(fluid.phys, bridge) : intrinsic_field

    pic_grid = _build_pic_grid_from_fluid(fluid.grid)
    pic = HybridSimulation(
        pic_grid,
        species_cfgs;
        solver_cfg = pic_solver_cfg,
        field_bc = fbc,
        part_bc = pbc,
        units = punits,
        intrinsic_field = b0_cfg,
    )

    sim = CoupledSimulation(
        fluid, pic;
        region = reg, config = cfg, unit_bridge = bridge,
        species_to_fluid = species_to_fluid, init_fields = false,
    )
    if init_particles
        if cfg.init_region_only && !isempty(reg.shapes)
            sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
        else
            for sp in pic.species
                init_particles_maxwellian!(sp, pic_grid)
            end
        end
    end
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
    return sim
end


function CoupledSimulation(
        fluid::FluidSolver{Eq},
        pic::HybridSimulation;
        pic_shapes::Union{Nothing, _RegionShapes} = nothing,
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Union{Nothing, Real} = nothing,
        blend_width::Union{Nothing, Real} = nothing,
        config::Union{Nothing, CouplingConfig} = nothing,
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        species_to_fluid::Vector{Int} = Int[],
        init_fields::Bool = true,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    verify_shared_grid(fluid.grid, pic.grid)
    reg, cfg = _resolve_region_config(
        region, config;
        pic_shapes = pic_shapes, buffer_width = buffer_width, blend_width = blend_width,
    )
    bridge = unit_bridge === nothing ?
        build_unit_bridge(fluid.units, pic.units; primary_phys = fluid.phys, secondary_kind = :pic) :
        unit_bridge
    state = MhdPicAdapterState{AMReX.JlMultiFabAllocated}()
    append!(state.species_to_fluid, species_to_fluid)
    sim = CoupledSimulation{typeof(fluid), typeof(pic), typeof(reg.shapes), MhdPicAdapterState{AMReX.JlMultiFabAllocated}}(
        fluid, pic, reg, cfg, bridge,
        AMReX.JlMultiFabAllocated[], MhdTimeSnapshot{AMReX.JlMultiFabAllocated}(), state,
        fluid.time, fluid.step, TimerOutput("LingXiaoCoupling"),
    )
    mark_coupling_region!(
        fluid.grid.cell_status, pic.grid.cell_status, fluid.grid, reg;
        levels = active_coupling_levels(fluid.grid, cfg),
    )
    _ensure_sdf_weights!(sim.sdf_weights, fluid.grid, reg)
    if init_fields
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
    end
    return sim
end

"""
    mark_pic_region!(sim) -> CoupledSimulation

Synchronize `Bit.iPicActive_` and `Bit.iPicBuffer_` cell status bits across all AMR
levels of both `sim.fluid.grid.cell_status` and `sim.pic.grid.cell_status`, and
recompute smooth SDF weights if `blend_width > 0`.
"""
function mark_pic_region!(sim::HybridCoupling)
    mark_coupling_region!(
        sim.fluid.grid.cell_status,
        sim.pic.grid.cell_status,
        sim.fluid.grid,
        sim.region;
        levels = active_coupling_levels(sim.fluid.grid, sim.config),
    )
    _ensure_sdf_weights!(sim.sdf_weights, sim.fluid.grid, sim.region)
    return sim
end

"""
    extract_pic_coupling_state!(sim::HybridCoupling, lev::Int)

Extract MHD magnetic field `(Bx, By, Bz)` and bulk moments `(Rho, ux, uy, uz, P)` on level
`lev` from `sim.fluid` into `sim.coupling_B[lev + 1]` and `sim.coupling_moments[lev + 1]`.
"""
function extract_pic_coupling_state!(sim::HybridCoupling, lev::Int)
    _ensure_coupling_buffers!(sim.adapter_state, sim.pic.grid, n_levels(sim.fluid.grid))
    extract_pic_coupling_state!(
        sim.adapter_state.coupling_B[lev + 1],
        sim.adapter_state.coupling_moments[lev + 1],
        sim.fluid,
        lev,
    )
    return nothing
end

"""
    inject_pic_feedback!(sim::HybridCoupling, lev::Int; alpha=sim.feedback_alpha)

Relax or overwrite `Bit.is_pic_active` MHD cells on level `lev` of `sim.fluid` toward
`sim.coupling_B[lev + 1]` and `sim.coupling_moments[lev + 1]` with relaxation factor `alpha`.
"""
function inject_pic_feedback!(
        sim::HybridCoupling, lev::Int;
        alpha::Real = sim.feedback_alpha,
    )
    _ensure_coupling_buffers!(sim.adapter_state, sim.pic.grid, n_levels(sim.fluid.grid))
    inject_pic_feedback!(
        sim.fluid,
        sim.adapter_state.coupling_B[lev + 1],
        sim.adapter_state.coupling_moments[lev + 1],
        lev;
        alpha = Float64(alpha),
    )
    return nothing
end

sync_fluid_to_pic!(sim::HybridCoupling; overwrite_all::Bool = false, t_frac::Real = 1.0) =
    sync_fluid_to_kinetic_fields!(sim, t_frac; overwrite_all = overwrite_all)

sync_pic_to_fluid!(sim::HybridCoupling; alpha::Real = sim.config.feedback_alpha) =
    sync_kinetic_to_fluid!(sim; alpha = alpha)

# ------------------------------------------------------------------------------
# Equation-Agnostic Fluid Extractors (Single-Fluid MHD + MultiIon)
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# Fluid -> Hybrid-PIC Field & State Synchronization (Zero-Alloc Level Kernels)
# ------------------------------------------------------------------------------

function _copy_fluid_B_to_pic_fab!(
        dst_B, u1_arr, u0_arr, cs_arr, b0_arr,
        rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{Eq},
        s_B::Float64, t_frac::Float64,
        has_snap::Bool, has_fluid_b0::Bool, has_pic_b0::Bool, overwrite_all::Bool,
        sponge_rate::Float64 = 0.0,
    ) where {Eq, Phys}
    use_sponge = !overwrite_all && sponge_rate > 0.0
    @inbounds for k in rz, j in ry, i in rx
        st = cs_arr[i, j, k, 1]
        if overwrite_all || !Bit.is_kinetic_active(st)
            b0f = has_fluid_b0 ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
            bx1 = _mhd_val(u0_arr, u1_arr, i, j, k, iBx(Eq), t_frac, has_snap) + b0f[1]
            by1 = _mhd_val(u0_arr, u1_arr, i, j, k, iBy(Eq), t_frac, has_snap) + b0f[2]
            bz1 = _mhd_val(u0_arr, u1_arr, i, j, k, iBz(Eq), t_frac, has_snap) + b0f[3]
            b0p1 = has_pic_b0 ? b0_arr[i, j, k, 1] : 0.0
            b0p2 = has_pic_b0 ? b0_arr[i, j, k, 2] : 0.0
            b0p3 = has_pic_b0 ? b0_arr[i, j, k, 3] : 0.0
            tb1 = bx1 * s_B - b0p1
            tb2 = by1 * s_B - b0p2
            tb3 = bz1 * s_B - b0p3
            if use_sponge && Bit.is_kinetic_buffer(st)
                om = 1.0 - sponge_rate
                dst_B[i, j, k, 1] = om * dst_B[i, j, k, 1] + sponge_rate * tb1
                dst_B[i, j, k, 2] = om * dst_B[i, j, k, 2] + sponge_rate * tb2
                dst_B[i, j, k, 3] = om * dst_B[i, j, k, 3] + sponge_rate * tb3
            else
                dst_B[i, j, k, 1] = tb1
                dst_B[i, j, k, 2] = tb2
                dst_B[i, j, k, 3] = tb3
            end
        end
    end
    return nothing
end

function _copy_fluid_Pe_to_pic_fab!(
        dst_Pe, u1_arr, u0_arr, cs_arr,
        rx, ry, rz,
        ::Type{Eq}, s_P::Float64, te_ti::Float64, t_frac::Float64,
        has_snap::Bool, overwrite_all::Bool, sponge_rate::Float64 = 0.0,
    ) where {Eq}
    use_sponge = !overwrite_all && sponge_rate > 0.0
    @inbounds for k in rz, j in ry, i in rx
        st = cs_arr[i, j, k, 1]
        if overwrite_all || !Bit.is_kinetic_active(st)
            _, _, _, _, _, _, _, p, pe = _mhd_bulk_state(u0_arr, u1_arr, i, j, k, t_frac, has_snap, Eq)
            tpe = _mhd_pe_value(p, pe, Eq, te_ti) * s_P
            if use_sponge && Bit.is_kinetic_buffer(st)
                dst_Pe[i, j, k, 1] = (1.0 - sponge_rate) * dst_Pe[i, j, k, 1] + sponge_rate * tpe
            else
                dst_Pe[i, j, k, 1] = tpe
            end
        end
    end
    return nothing
end

function _sync_fluid_to_hybrid_fields_core!(
        fluid::FluidSolver{Eq},
        pic::HybridSimulation,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        timer::TimerOutput,
        t_frac::Float64,
        overwrite_all::Bool,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    @timeit timer "sync_fluid_to_pic!" begin
        fgrid = fluid.grid
        pgrid = pic.grid
        phys = fluid.phys
        nlev = n_levels(fgrid)
        has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
        has_fluid_b0 = has_b0(phys)
        has_pic_b0 = pic.b0 !== nothing
        s_B = bridge.s_B
        s_P = bridge.s_P
        te_ti = cfg.Te_Ti_ratio
        use_pe_eq = pic.solver_cfg.use_electron_pressure_eq

        fill_ghost_cells!(fluid, fluid.time)

        for lev in 0:(nlev - 1)
            src_u1 = fluid.state_new[lev + 1]
            src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
            cB = pic.center_B[lev + 1]
            cPe = use_pe_eq ? pic.center_Pe_state[lev + 1] : cB
            cs = pgrid.cell_status[lev + 1]
            b0_mf = has_pic_b0 ? pic.b0.center_B0[lev + 1] : cB
            plo = AMReX.prob_lo(fgrid, lev)
            dx = AMReX.cell_size(fgrid, lev)

            if fgrid.is_gpu
                _gpu_copy_fluid_B_Pe_to_hybrid!(
                    cB, cPe, src_u1, src_u0, cs, b0_mf, fluid, lev,
                    s_B, s_P, te_ti, t_frac, has_snap, has_fluid_b0, has_pic_b0,
                    use_pe_eq, overwrite_all, cfg.sponge_rate,
                )
            else
                AMReX.each_fab(cB) do mfi, vbx, dst_B
                    rx, ry, rz = AMReX.bounds(vbx)
                    u1_arr = AMReX.array4(src_u1, mfi)
                    u0_arr = AMReX.array4(src_u0, mfi)
                    cs_arr = AMReX.iarray4(cs, mfi)
                    b0_arr = AMReX.array4(b0_mf, mfi)
                    _copy_fluid_B_to_pic_fab!(
                        dst_B, u1_arr, u0_arr, cs_arr, b0_arr,
                        rx, ry, rz, plo, dx, phys, Eq,
                        s_B, t_frac, has_snap, has_fluid_b0, has_pic_b0, overwrite_all, cfg.sponge_rate,
                    )
                    if use_pe_eq
                        pe_arr = AMReX.array4(cPe, mfi)
                        _copy_fluid_Pe_to_pic_fab!(
                            pe_arr, u1_arr, u0_arr, cs_arr, rx, ry, rz,
                            Eq, s_P, te_ti, t_frac, has_snap, overwrite_all, cfg.sponge_rate,
                        )
                    end
                end
            end

            if lev > 0
                cgeom = AMReX.geometry(pgrid, lev - 1)
                fgeom = AMReX.geometry(pgrid, lev)
                rr = Int32.(AMReX.ref_ratio_tuple(pgrid.amr, lev - 1))
                AMReX.fill_patch_two_levels!(
                    cB, 0.0, pic.center_B[lev], cB,
                    0, 0, 3, cgeom, fgeom, rr, AMReX.CellConservativeLinear,
                )
            end
            apply_center_B_bc!(pgrid, lev, cB, pic.field_bc; clamp_lev_boundary = (lev == 0))
            average_center_to_node!(cB, pic.node_B[lev + 1]; is_fake_2d = pgrid.is_fake_2d)
            apply_node_B_bc!(pic, lev, pic.node_B[lev + 1]; clamp_lev_boundary = (lev == 0))
            if use_pe_eq
                apply_pe_zero_gradient_bc!(pgrid, lev, cPe)
            end
        end

        sum_all_species_moments!(pic)
        if !isempty(pic.grid.cell_status)
            itot = length(pic.species) + 1
            for lev in 0:(nlev - 1)
                _pin_hybrid_exterior_moments!(
                    pic.node_plasma[itot][lev + 1], fluid, pgrid, snapshot, bridge, cfg, lev, t_frac,
                )
            end
        end
        if overwrite_all || fluid.step == 0
            save_current_moments_to_prev!(pic)
        end

        if overwrite_all && use_pe_eq && iszero(te_ti)
            init_electron_pressure!(pic)
        end

        compute_ambipolar_E!(pic)
        for lev in 0:(nlev - 1)
            assemble_ohm_E!(pic, pic.center_B[lev + 1], pic.node_E[lev + 1], lev, 0.0, true)
        end
    end
    return nothing
end

function sync_fluid_to_kinetic_fields!(
        sim::HybridCoupling,
        t_frac::Real = 1.0;
        overwrite_all::Bool = false,
    )
    _sync_fluid_to_hybrid_fields_core!(
        sim.primary, sim.secondary, sim.snapshot, sim.unit_bridge,
        sim.config, sim.timer, Float64(t_frac), overwrite_all,
    )
    return sim
end

# ------------------------------------------------------------------------------
# Fluid -> Hybrid-PIC Particle Seeding & Buffer Refresh
# ------------------------------------------------------------------------------

function _fill_seed_arrays_from_fluid!(
        state::MhdPicAdapterState,
        fluid::FluidSolver{Eq},
        pic::HybridSimulation,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
    ) where {Eq}
    pgrid = pic.grid
    nlev = n_levels(pgrid)
    _ensure_seed_buffers!(state, pgrid, nlev)
    if _is_gpu_grid(fluid.grid)
        _gpu_fill_hybrid_seed_arrays!(state, fluid, pic, snapshot, bridge, cfg, t_frac)
        return state
    end
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    s_rho = bridge.s_rho
    s_v = bridge.s_v
    s_P = bridge.s_P
    te_ti = cfg.Te_Ti_ratio
    scfg = pic.solver_cfg
    has_poly_pe = !scfg.use_electron_pressure_eq && scfg.electron_temperature > 0.0 && !use_pe(Eq)
    p0_e = scfg.electron_density0 * scfg.electron_temperature
    inv_rho0_e = scfg.electron_density0 > 0.0 ? inv(scfg.electron_density0) : 0.0

    for lev in 0:(nlev - 1)
        src_u1 = fluid.state_new[lev + 1]
        src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
        rmf = state.seed_rho[lev + 1]
        umf = state.seed_u[lev + 1]
        uthmf = state.seed_uth[lev + 1]

        AMReX.each_fab(rmf) do mfi, vbx, r_arr
            rx, ry, rz = AMReX.bounds(vbx)
            u1_arr = AMReX.array4(src_u1, mfi)
            u0_arr = AMReX.array4(src_u0, mfi)
            u_arr = AMReX.array4(umf, mfi)
            uth_arr = AMReX.array4(uthmf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                rho, ux, uy, uz, _, _, _, p, _ = _mhd_bulk_state(
                    u0_arr, u1_arr, i, j, k, t_frac, has_snap, Eq,
                )
                rho_p = max(1.0e-30, rho * s_rho)
                pi_p = if has_poly_pe
                    pe_p = polytropic_closure(rho_p, p0_e, inv_rho0_e, scfg.electron_gamma, scfg.electron_temperature)
                    max(0.0, p * s_P - pe_p)
                else
                    _mhd_pi_value(p, Eq, te_ti) * s_P
                end
                vth = sqrt(max(0.0, pi_p / rho_p))
                r_arr[i, j, k, 1] = rho_p
                u_arr[i, j, k, 1] = ux * s_v
                u_arr[i, j, k, 2] = uy * s_v
                u_arr[i, j, k, 3] = uz * s_v
                uth_arr[i, j, k, 1] = vth
                uth_arr[i, j, k, 2] = vth
                uth_arr[i, j, k, 3] = vth
            end
        end
    end
    return state
end

function _sync_fluid_to_hybrid_particles!(
        fluid::FluidSolver,
        pic::HybridSimulation,
        state::MhdPicAdapterState,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
        mode::Symbol,
    )
    pgrid = pic.grid
    _fill_seed_arrays_from_fluid!(state, fluid, pic, snapshot, bridge, cfg, t_frac)
    nspec = length(pic.species)
    total_mass_w = sum(sp -> sp.config.density, pic.species)
    inv_total = total_mass_w > 0.0 ? inv(total_mass_w) : 1.0

    for sp in pic.species
        sp.config.is_neutral && continue
        w_frac = nspec == 1 ? 1.0 : (sp.config.density * inv_total)
        if mode === :init
            populate_cells_from_arrays!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth,
                st -> Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st);
                weight_scale = w_frac,
            )
        elseif mode === :buffer
            prune_and_refresh_buffer_particles!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth;
                prune_exterior = cfg.prune_exterior_particles,
                refresh_buffer = (cfg.buffer_refresh_interval > 0),
                weight_scale = w_frac,
            )
        elseif mode === :newly_active
            prune_and_refresh_buffer_particles!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth;
                prune_exterior = cfg.prune_exterior_particles,
                refresh_buffer = false,
                weight_scale = w_frac,
            )
        else
            throw(ArgumentError("Unknown particle sync mode $(repr(mode)); expected :init, :buffer, or :newly_active."))
        end
    end
    return nothing
end

function sync_fluid_to_kinetic_state!(
        sim::HybridCoupling,
        t_frac::Real = 1.0;
        mode::Symbol = :buffer,
    )
    _sync_fluid_to_hybrid_particles!(
        sim.primary, sim.secondary, sim.adapter_state, sim.snapshot,
        sim.unit_bridge, sim.config, Float64(t_frac), mode,
    )
    return sim
end

# ------------------------------------------------------------------------------
# Stage-Level Boundary Pinning Callback & Hybrid Subcycling Adapter
# ------------------------------------------------------------------------------

function _pin_hybrid_stage_B!(
        mf::AMReX.JlMultiFab,
        fluid::FluidSolver{Eq},
        pgrid::PICGrid,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        has_pic_b0::Bool,
        b0_mf::AMReX.JlMultiFab,
    ) where {Eq}
    nlev = n_levels(fluid.grid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[lev + 1]
    src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
    cs = pgrid.cell_status[lev + 1]
    plo = AMReX.prob_lo(fluid.grid, lev)
    dx = AMReX.cell_size(fluid.grid, lev)
    phys = fluid.phys
    has_fb0 = has_b0(phys)
    s_B = bridge.s_B

    if fluid.grid.is_gpu
        _gpu_copy_fluid_B_Pe_to_hybrid!(
            mf, mf, src_u1, src_u0, cs, b0_mf, fluid, lev,
            s_B, 0.0, 0.0, t_frac, has_snap, has_fb0, has_pic_b0,
            false, false, cfg.sponge_rate,
        )
    else
        AMReX.each_fab(mf) do mfi, vbx, dst_B
            rx, ry, rz = AMReX.bounds(vbx)
            u1_arr = AMReX.array4(src_u1, mfi)
            u0_arr = AMReX.array4(src_u0, mfi)
            cs_arr = AMReX.iarray4(cs, mfi)
            b0_arr = AMReX.array4(b0_mf, mfi)
            _copy_fluid_B_to_pic_fab!(
                dst_B, u1_arr, u0_arr, cs_arr, b0_arr,
                rx, ry, rz, plo, dx, phys, Eq,
                s_B, t_frac, has_snap, has_fb0, has_pic_b0, false, cfg.sponge_rate,
            )
        end
    end
    AMReX.fill_boundary!(mf, AMReX.geometry(pgrid, lev))
    return nothing
end

function _pin_hybrid_exterior_moments!(
        mom_mf::AMReX.JlMultiFab,
        fluid::FluidSolver{Eq},
        pgrid::PICGrid,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
    ) where {Eq}
    if _is_gpu_grid(fluid.grid)
        _gpu_pin_hybrid_exterior_moments!(
            mom_mf, fluid, pgrid, snapshot, bridge, cfg, lev, t_frac,
        )
        return nothing
    end
    nlev = n_levels(fluid.grid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[lev + 1]
    src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
    cs = pgrid.cell_status[lev + 1]
    s_rho = bridge.s_rho
    s_v = bridge.s_v
    s_P = bridge.s_P
    te_ti = cfg.Te_Ti_ratio
    is_f2d = pgrid.is_fake_2d
    k_lo = is_f2d ? 0 : -1

    AMReX.each_fab(mom_mf) do mfi, vbx, arr_m
        rx, ry, rz = AMReX.bounds(vbx)
        u1_arr = AMReX.array4(src_u1, mfi)
        u0_arr = AMReX.array4(src_u0, mfi)
        cs_arr = AMReX.iarray4(cs, mfi)
        crx, cry, crz = axes(cs_arr, 1), axes(cs_arr, 2), axes(cs_arr, 3)
        ix_lo = max(first(crx), first(axes(u1_arr, 1)))
        ix_hi = min(last(crx), last(axes(u1_arr, 1)))
        iy_lo = max(first(cry), first(axes(u1_arr, 2)))
        iy_hi = min(last(cry), last(axes(u1_arr, 2)))
        iz_lo = max(first(crz), first(axes(u1_arr, 3)))
        iz_hi = min(last(crz), last(axes(u1_arr, 3)))

        @inbounds for k in rz, j in ry, i in rx
            any_active = false
            for dk in k_lo:0, dj in -1:0, di in -1:0
                ic = clamp(i + di, ix_lo, ix_hi)
                jc = clamp(j + dj, iy_lo, iy_hi)
                kc = is_f2d ? 0 : clamp(k + dk, iz_lo, iz_hi)
                if Bit.is_kinetic_active(cs_arr[ic, jc, kc, 1])
                    any_active = true
                    break
                end
            end
            any_active && continue

            rho_s = 0.0; mx_s = 0.0; my_s = 0.0; mz_s = 0.0; p_s = 0.0
            cnt = 0.0
            for dk in k_lo:0, dj in -1:0, di in -1:0
                ic = clamp(i + di, ix_lo, ix_hi)
                jc = clamp(j + dj, iy_lo, iy_hi)
                kc = is_f2d ? 0 : clamp(k + dk, iz_lo, iz_hi)
                rho, ux, uy, uz, _, _, _, p, _ = _mhd_bulk_state(
                    u0_arr, u1_arr, ic, jc, kc, t_frac, has_snap, Eq,
                )
                rho_p = rho * s_rho
                pi_p = _mhd_pi_value(p, Eq, te_ti) * s_P
                rho_s += rho_p
                mx_s += rho_p * ux * s_v
                my_s += rho_p * uy * s_v
                mz_s += rho_p * uz * s_v
                p_s += pi_p
                cnt += 1.0
            end
            inv_c = inv(cnt)
            p_avg = p_s * inv_c
            arr_m[i, j, k, iRho_] = rho_s * inv_c
            arr_m[i, j, k, iMx_] = mx_s * inv_c
            arr_m[i, j, k, iMy_] = my_s * inv_c
            arr_m[i, j, k, iMz_] = mz_s * inv_c
            arr_m[i, j, k, iPxx_] = p_avg
            arr_m[i, j, k, iPyy_] = p_avg
            arr_m[i, j, k, iPzz_] = p_avg
            arr_m[i, j, k, iPxy_] = 0.0
            arr_m[i, j, k, iPxz_] = 0.0
            arr_m[i, j, k, iPyz_] = 0.0
        end
    end
    AMReX.fill_boundary!(mom_mf, AMReX.geometry(pgrid, lev))
    return nothing
end

function _pin_hybrid_stage_E!(
        node_E_mf::AMReX.JlMultiFab,
        fluid::FluidSolver{Eq},
        pgrid::PICGrid,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
    ) where {Eq}
    if _is_gpu_grid(fluid.grid)
        _gpu_pin_hybrid_stage_E!(
            node_E_mf, fluid, pgrid, snapshot, bridge, cfg, lev, t_frac,
        )
        return nothing
    end
    nlev = n_levels(fluid.grid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[lev + 1]
    src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
    ns = pgrid.node_status[lev + 1]
    cs = pgrid.cell_status[lev + 1]
    plo = AMReX.prob_lo(fluid.grid, lev)
    dx = AMReX.cell_size(fluid.grid, lev)
    phys = fluid.phys
    has_fb0 = has_b0(phys)
    s_v = bridge.s_v
    s_B = bridge.s_B
    is_f2d = pgrid.is_fake_2d
    k_lo = is_f2d ? 0 : -1

    AMReX.each_fab(node_E_mf) do mfi, vbx, dst_E
        rx, ry, rz = AMReX.bounds(vbx)
        u1_arr = AMReX.array4(src_u1, mfi)
        u0_arr = AMReX.array4(src_u0, mfi)
        cs_arr = AMReX.iarray4(cs, mfi)
        ns_arr = AMReX.iarray4(ns, mfi)
        crx, cry, crz = axes(cs_arr, 1), axes(cs_arr, 2), axes(cs_arr, 3)
        ix_lo = max(first(crx), first(axes(u1_arr, 1)))
        ix_hi = min(last(crx), last(axes(u1_arr, 1)))
        iy_lo = max(first(cry), first(axes(u1_arr, 2)))
        iy_hi = min(last(cry), last(axes(u1_arr, 2)))
        iz_lo = max(first(crz), first(axes(u1_arr, 3)))
        iz_hi = min(last(crz), last(axes(u1_arr, 3)))

        @inbounds for k in rz, j in ry, i in rx
            # Only overwrite nodes that are outside active kinetic cells (all surrounding cells non-active)
            any_active = false
            for dk in k_lo:0, dj in -1:0, di in -1:0
                ic = clamp(i + di, ix_lo, ix_hi)
                jc = clamp(j + dj, iy_lo, iy_hi)
                kc = is_f2d ? 0 : clamp(k + dk, iz_lo, iz_hi)
                if Bit.is_kinetic_active(cs_arr[ic, jc, kc, 1])
                    any_active = true
                    break
                end
            end
            any_active && continue

            # Average surrounding cell-centered MHD u and B to node (i,j,k)
            ux_s = 0.0; uy_s = 0.0; uz_s = 0.0
            bx_s = 0.0; by_s = 0.0; bz_s = 0.0
            cnt = 0.0
            for dk in k_lo:0, dj in -1:0, di in -1:0
                ic = clamp(i + di, ix_lo, ix_hi)
                jc = clamp(j + dj, iy_lo, iy_hi)
                kc = is_f2d ? 0 : clamp(k + dk, iz_lo, iz_hi)
                _, ux, uy, uz, bx1, by1, bz1, _, _ = _mhd_bulk_state(
                    u0_arr, u1_arr, ic, jc, kc, t_frac, has_snap, Eq,
                )
                b0f = has_fb0 ? eval_b0(phys, cell_center(plo, dx, ic, jc, kc)...) : (0.0, 0.0, 0.0)
                ux_s += ux; uy_s += uy; uz_s += uz
                bx_s += bx1 + b0f[1]; by_s += by1 + b0f[2]; bz_s += bz1 + b0f[3]
                cnt += 1.0
            end
            inv_c = inv(cnt)
            ux_p = (ux_s * inv_c) * s_v
            uy_p = (uy_s * inv_c) * s_v
            uz_p = (uz_s * inv_c) * s_v
            bx_p = (bx_s * inv_c) * s_B
            by_p = (by_s * inv_c) * s_B
            bz_p = (bz_s * inv_c) * s_B
            # Ideal MHD E = -u × B (in PIC units, E_pic = -u_pic × B_pic since c = 1)
            dst_E[i, j, k, 1] = -(uy_p * bz_p - uz_p * by_p)
            dst_E[i, j, k, 2] = -(uz_p * bx_p - ux_p * bz_p)
            dst_E[i, j, k, 3] = -(ux_p * by_p - uy_p * bx_p)
        end
    end
    AMReX.fill_boundary!(node_E_mf, AMReX.geometry(pgrid, lev))
    return nothing
end

function compute_kinetic_dt(
        sim::HybridCoupling,
    )::Float64
    pic = secondary_solver(sim)
    dt_pic, _ = calc_hybrid_dt_and_subcycle(pic)
    return dt_pic * unit_bridge(sim).inv_t
end

function advance_kinetic_substep!(
        sim::HybridCoupling,
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    fluid = primary_solver(sim)
    pic = secondary_solver(sim)
    snap = sim.snapshot
    bridge = unit_bridge(sim)
    cfg = coupling_config(sim)
    dt_k = Float64(dt_kin)

    if !cfg.time_interp_mhd || !snap.valid
        step_hybrid!(pic, dt_k)
        return sim
    end

    t0 = snap.t0
    t1 = snap.t1
    span = t1 - t0
    t_start_sub = pic.time
    has_pic_b0 = pic.b0 !== nothing
    sub_span = span > 1.0e-30 ? (dt_k * bridge.inv_t) / span : 1.0

    pin_cb = (psim, mf, lev, t_abs, kind) -> begin
        frac = clamp((t_abs - t_start_sub) / max(dt_k, 1.0e-30), 0.0, 1.0)
        macro_frac = clamp(Float64(t_frac) - (1.0 - frac) * sub_span, 0.0, 1.0)
        if kind === :B
            b0_mf = has_pic_b0 ? psim.b0.center_B0[lev + 1] : mf
            _pin_hybrid_stage_B!(mf, fluid, psim.grid, snap, bridge, cfg, lev, macro_frac, has_pic_b0, b0_mf)
        elseif kind === :moments
            _pin_hybrid_exterior_moments!(mf, fluid, psim.grid, snap, bridge, cfg, lev, macro_frac)
        elseif kind === :E
            # Only overwrite nodes with zero particle/MHD density; active & pinned nodes already use Ohm's law
            nothing
        end
        return nothing
    end

    step_hybrid!(pic, dt_k; boundary_pin_cb = pin_cb)
    return sim
end

# ------------------------------------------------------------------------------
# Kinetic -> Fluid Feedback (Multi-Species, Multi-Equation, UnitBridge, SDF)
# ------------------------------------------------------------------------------


function _inject_pic_to_fluid_fab!(
        u_arr, cs_arr, pic_b, pic_m, pe_arr, b0_arr, w_arr,
        rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{Eq}, k_hi::Int, avg_w::Float64,
        use_pe_eq::Bool, te::Float64, p0_e::Float64, inv_rho0_e::Float64, gamma_e::Float64,
        alpha::Float64, bridge::UnitBridge,
        has_fluid_b0::Bool, has_pic_b0::Bool, has_blend::Bool,
    ) where {Eq, Phys}
    inv_rho = bridge.inv_rho
    inv_v = bridge.inv_v
    inv_P = bridge.inv_P
    inv_B = bridge.inv_B
    inv_m = inv_rho * inv_v

    @inbounds for k in rz, j in ry, i in rx
        st = cs_arr[i, j, k, 1]
        (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue

        rho_p, mx_p, my_p, mz_p, pxx_p, pyy_p, pzz_p, pxy_p, pxz_p, pyz_p =
            _pic_cell_moments_single(pic_m, i, j, k, k_hi, avg_w)
        rho_p > 1.0e-12 || continue

        pe_p = use_pe_eq ? pe_arr[i, j, k, 1] : polytropic_closure(rho_p, p0_e, inv_rho0_e, gamma_e, te)
        p_ion_p = (pxx_p + pyy_p + pzz_p) / 3.0

        b0p1 = has_pic_b0 ? b0_arr[i, j, k, 1] : 0.0
        b0p2 = has_pic_b0 ? b0_arr[i, j, k, 2] : 0.0
        b0p3 = has_pic_b0 ? b0_arr[i, j, k, 3] : 0.0
        bx_tot_p = pic_b[i, j, k, 1] + b0p1
        by_tot_p = pic_b[i, j, k, 2] + b0p2
        bz_tot_p = pic_b[i, j, k, 3] + b0p3

        p_par_p = p_ion_p
        if use_aniso(Eq)
            b2 = bx_tot_p * bx_tot_p + by_tot_p * by_tot_p + bz_tot_p * bz_tot_p
            if b2 > 1.0e-24
                inv_b2 = inv(b2)
                p_par_p = (
                    bx_tot_p * bx_tot_p * pxx_p + by_tot_p * by_tot_p * pyy_p + bz_tot_p * bz_tot_p * pzz_p +
                        2.0 * (bx_tot_p * by_tot_p * pxy_p + bx_tot_p * bz_tot_p * pxz_p + by_tot_p * bz_tot_p * pyz_p)
                ) * inv_b2
            end
        end

        b0f = has_fluid_b0 ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
        bx1_f = bx_tot_p * inv_B - b0f[1]
        by1_f = by_tot_p * inv_B - b0f[2]
        bz1_f = bz_tot_p * inv_B - b0f[3]

        eff_alpha = has_blend ? alpha * w_arr[i, j, k, 1] : alpha
        eff_alpha > 0.0 || continue

        _write_fluid_feedback_cell!(
            u_arr, i, j, k,
            rho_p * inv_rho, mx_p * inv_m, my_p * inv_m, mz_p * inv_m,
            bx1_f, by1_f, bz1_f,
            p_ion_p * inv_P, p_par_p * inv_P, pe_p * inv_P,
            eff_alpha, Eq,
        )
    end
    return nothing
end

function _sync_hybrid_to_fluid_core!(
        fluid::FluidSolver{Eq},
        pic::HybridSimulation,
        sdf_weights::Vector{AMReX.JlMultiFabAllocated},
        bridge::UnitBridge,
        cfg::CouplingConfig,
        timer::TimerOutput,
        alpha_f::Float64;
        species_to_fluid::Vector{Int} = Int[],
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    @timeit timer "sync_pic_to_fluid!" begin
        fgrid = fluid.grid
        pgrid = pic.grid
        phys = fluid.phys
        k_hi = pgrid.is_fake_2d ? 0 : 1
        avg_w = pgrid.is_fake_2d ? 0.25 : 0.125
        scfg = pic.solver_cfg
        use_pe_eq = scfg.use_electron_pressure_eq
        te = scfg.electron_temperature
        p0_e = scfg.electron_density0 * te
        inv_rho0_e = scfg.electron_density0 > 0.0 ? inv(scfg.electron_density0) : 0.0
        gamma_e = scfg.electron_gamma
        has_fluid_b0 = has_b0(phys)
        has_pic_b0 = pic.b0 !== nothing
        has_blend = !isempty(sdf_weights)
        nspec = length(pic.species)
        itot = nspec + 1

        for lev in active_coupling_levels(fgrid, cfg)
            dst_u = fluid.state_new[lev + 1]
            cB = pic.center_B[lev + 1]
            nMom = pic.node_plasma[itot][lev + 1]
            cPe = use_pe_eq ? pic.center_Pe_state[lev + 1] : cB
            cs = pgrid.cell_status[lev + 1]
            b0_mf = has_pic_b0 ? pic.b0.center_B0[lev + 1] : cB
            w_mf = has_blend ? sdf_weights[lev + 1] : cPe
            plo = AMReX.prob_lo(fgrid, lev)
            dx = AMReX.cell_size(fgrid, lev)

            if Eq <: MultiIonEq && !isempty(species_to_fluid) && length(species_to_fluid) == nspec
                if fgrid.is_gpu
                    h_u = AMReX.copy_mf_to_host!(AMReX.pinned_multifab(dst_u), dst_u; nghost = 0, sync = true)
                    h_cs = AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(cs), cs; nghost = 0, sync = true)
                    h_cb = AMReX.copy_mf_to_host!(AMReX.pinned_multifab(cB), cB; nghost = 0, sync = true)
                    h_cpe = use_pe_eq ? AMReX.copy_mf_to_host!(AMReX.pinned_multifab(cPe), cPe; nghost = 0, sync = true) : h_cb
                    h_b0 = has_pic_b0 ? AMReX.copy_mf_to_host!(AMReX.pinned_multifab(b0_mf), b0_mf; nghost = 0, sync = true) : h_cb
                    h_w = has_blend ? AMReX.copy_mf_to_host!(AMReX.pinned_multifab(w_mf), w_mf; nghost = 0, sync = true) : h_cpe
                    h_sp_m = [AMReX.copy_mf_to_host!(AMReX.pinned_multifab(pic.node_plasma[s][lev + 1]), pic.node_plasma[s][lev + 1]; nghost = 1, sync = true) for s in 1:nspec]
                    _inject_multiion_mapped_pic_arrays!(
                        h_u, h_cs, h_cb, h_cpe, h_b0, h_w, h_sp_m, pic,
                        plo, dx, phys, Eq, k_hi, avg_w,
                        use_pe_eq, te, p0_e, inv_rho0_e, gamma_e,
                        alpha_f, bridge, has_fluid_b0, has_pic_b0, has_blend, species_to_fluid,
                    )
                    AMReX.copy_mf_from_host!(dst_u, h_u; nghost = 0)
                else
                    _inject_multiion_mapped_pic_to_fluid_level!(
                        dst_u, cs, cB, cPe, b0_mf, w_mf, pic, lev,
                        plo, dx, phys, Eq, k_hi, avg_w,
                        use_pe_eq, te, p0_e, inv_rho0_e, gamma_e,
                        alpha_f, bridge, has_fluid_b0, has_pic_b0, has_blend, species_to_fluid,
                    )
                end
            elseif fgrid.is_gpu
                _gpu_inject_hybrid_to_fluid!(
                    dst_u, cs, cB, cPe, b0_mf, w_mf, pic, fluid, lev,
                    k_hi, avg_w, use_pe_eq, te, p0_e, inv_rho0_e, gamma_e,
                    alpha_f, bridge, has_fluid_b0, has_pic_b0, has_blend,
                )
            elseif nspec == 1
                AMReX.each_fab(dst_u) do mfi, vbx, u_arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    cs_arr = AMReX.iarray4(cs, mfi)
                    pic_b = AMReX.array4(cB, mfi)
                    pic_m = AMReX.array4(nMom, mfi)
                    pe_arr = use_pe_eq ? AMReX.array4(cPe, mfi) : pic_b
                    b0_arr = AMReX.array4(b0_mf, mfi)
                    w_arr = AMReX.array4(w_mf, mfi)
                    _inject_pic_to_fluid_fab!(
                        u_arr, cs_arr, pic_b, pic_m, pe_arr, b0_arr, w_arr,
                        rx, ry, rz, plo, dx, phys, Eq, k_hi, avg_w,
                        use_pe_eq, te, p0_e, inv_rho0_e, gamma_e,
                        alpha_f, bridge, has_fluid_b0, has_pic_b0, has_blend,
                    )
                end
            else
                # Multi-species: include relative-drift stress Σ_s (P_s + M_s M_s / ρ_s) - M_tot M_tot / ρ_tot
                _inject_multispecies_pic_to_fluid_level!(
                    dst_u, cs, cB, cPe, b0_mf, w_mf, pic, lev,
                    plo, dx, phys, Eq, k_hi, avg_w,
                    use_pe_eq, te, p0_e, inv_rho0_e, gamma_e,
                    alpha_f, bridge, has_fluid_b0, has_pic_b0, has_blend,
                )
            end
        end

        average_down!(fluid)
        fill_ghost_cells!(fluid, fluid.time)
    end
    return nothing
end

function _inject_multiion_mapped_pic_arrays!(
        dst_u, cs, cB, cPe, b0_mf, w_mf, sp_m_mfs, pic::HybridSimulation,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{MultiIonEq{NF, UsePe}}, k_hi::Int, avg_w::Float64,
        use_pe_eq::Bool, te::Float64, p0_e::Float64, inv_rho0_e::Float64, gamma_e::Float64,
        alpha::Float64, bridge::UnitBridge,
        has_fluid_b0::Bool, has_pic_b0::Bool, has_blend::Bool,
        species_to_fluid::Vector{Int},
    ) where {NF, UsePe, Phys}
    Eq = MultiIonEq{NF, UsePe}
    nspec = length(pic.species)
    inv_rho = bridge.inv_rho
    inv_v = bridge.inv_v
    inv_P = bridge.inv_P
    inv_B = bridge.inv_B
    inv_m = inv_rho * inv_v
    pmin = 1.0e-12
    rho_acc = zeros(Float64, NF)
    mx_acc = zeros(Float64, NF)
    my_acc = zeros(Float64, NF)
    mz_acc = zeros(Float64, NF)
    sxx_acc = zeros(Float64, NF)
    syy_acc = zeros(Float64, NF)
    szz_acc = zeros(Float64, NF)
    has_f = zeros(Bool, NF)

    AMReX.each_fab(dst_u) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs, mfi)
        pic_b = AMReX.array4(cB, mfi)
        pe_arr = AMReX.array4(cPe, mfi)
        b0_arr = AMReX.array4(b0_mf, mfi)
        w_arr = AMReX.array4(w_mf, mfi)
        sp_m_arrs = ntuple(s -> AMReX.array4(sp_m_mfs[s], mfi), nspec)

        @inbounds for k in rz, j in ry, i in rx
            st = cs_arr[i, j, k, 1]
            (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue
            eff_alpha = has_blend ? alpha * w_arr[i, j, k, 1] : alpha
            eff_alpha > 0.0 || continue
            om = 1.0 - eff_alpha

            fill!(rho_acc, 0.0); fill!(mx_acc, 0.0); fill!(my_acc, 0.0); fill!(mz_acc, 0.0)
            fill!(sxx_acc, 0.0); fill!(syy_acc, 0.0); fill!(szz_acc, 0.0); fill!(has_f, false)
            rho_tot = 0.0
            for s in 1:nspec
                pic.species[s].config.is_neutral && continue
                f = species_to_fluid[s]
                (1 <= f <= NF) || continue
                rs, mxs, mys, mzs, pxxs, pyys, pzzs, _, _, _ =
                    _pic_cell_moments_single(sp_m_arrs[s], i, j, k, k_hi, avg_w)
                rs > 1.0e-20 || continue
                inv_rs = inv(rs)
                has_f[f] = true
                rho_tot += rs
                rho_acc[f] += rs
                mx_acc[f] += mxs; my_acc[f] += mys; mz_acc[f] += mzs
                sxx_acc[f] += pxxs + mxs * mxs * inv_rs
                syy_acc[f] += pyys + mys * mys * inv_rs
                szz_acc[f] += pzzs + mzs * mzs * inv_rs
            end
            rho_tot > 1.0e-12 || continue

            for f in 1:NF
                has_f[f] || continue
                rf = rho_acc[f]
                inv_rf = inv(rf)
                pxx_f = max(0.0, sxx_acc[f] - mx_acc[f] * mx_acc[f] * inv_rf)
                pyy_f = max(0.0, syy_acc[f] - my_acc[f] * my_acc[f] * inv_rf)
                pzz_f = max(0.0, szz_acc[f] - mz_acc[f] * mz_acc[f] * inv_rf)
                pf = max(pmin, ((pxx_f + pyy_f + pzz_f) / 3.0) * inv_P)
                u_arr[i, j, k, iFluidRho(Eq, f)] = om * u_arr[i, j, k, iFluidRho(Eq, f)] + eff_alpha * (rf * inv_rho)
                u_arr[i, j, k, iFluidMx(Eq, f)] = om * u_arr[i, j, k, iFluidMx(Eq, f)] + eff_alpha * (mx_acc[f] * inv_m)
                u_arr[i, j, k, iFluidMy(Eq, f)] = om * u_arr[i, j, k, iFluidMy(Eq, f)] + eff_alpha * (my_acc[f] * inv_m)
                u_arr[i, j, k, iFluidMz(Eq, f)] = om * u_arr[i, j, k, iFluidMz(Eq, f)] + eff_alpha * (mz_acc[f] * inv_m)
                u_arr[i, j, k, iFluidP(Eq, f)] = om * u_arr[i, j, k, iFluidP(Eq, f)] + eff_alpha * pf
            end

            b0p1 = has_pic_b0 ? b0_arr[i, j, k, 1] : 0.0
            b0p2 = has_pic_b0 ? b0_arr[i, j, k, 2] : 0.0
            b0p3 = has_pic_b0 ? b0_arr[i, j, k, 3] : 0.0
            b0f = has_fluid_b0 ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
            u_arr[i, j, k, iBx(Eq)] = om * u_arr[i, j, k, iBx(Eq)] + eff_alpha * ((pic_b[i, j, k, 1] + b0p1) * inv_B - b0f[1])
            u_arr[i, j, k, iBy(Eq)] = om * u_arr[i, j, k, iBy(Eq)] + eff_alpha * ((pic_b[i, j, k, 2] + b0p2) * inv_B - b0f[2])
            u_arr[i, j, k, iBz(Eq)] = om * u_arr[i, j, k, iBz(Eq)] + eff_alpha * ((pic_b[i, j, k, 3] + b0p3) * inv_B - b0f[3])
            if UsePe
                pe_p = use_pe_eq ? pe_arr[i, j, k, 1] : polytropic_closure(rho_tot, p0_e, inv_rho0_e, gamma_e, te)
                u_arr[i, j, k, iPe(Eq)] = om * u_arr[i, j, k, iPe(Eq)] + eff_alpha * max(pmin, pe_p * inv_P)
            end
        end
    end
    return nothing
end

function _inject_multiion_mapped_pic_to_fluid_level!(
        dst_u, cs, cB, cPe, b0_mf, w_mf, pic::HybridSimulation, lev::Int,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{MultiIonEq{NF, UsePe}}, k_hi::Int, avg_w::Float64,
        use_pe_eq::Bool, te::Float64, p0_e::Float64, inv_rho0_e::Float64, gamma_e::Float64,
        alpha::Float64, bridge::UnitBridge,
        has_fluid_b0::Bool, has_pic_b0::Bool, has_blend::Bool,
        species_to_fluid::Vector{Int},
    ) where {NF, UsePe, Phys}
    Eq = MultiIonEq{NF, UsePe}
    nspec = length(pic.species)
    inv_rho = bridge.inv_rho
    inv_v = bridge.inv_v
    inv_P = bridge.inv_P
    inv_B = bridge.inv_B
    inv_m = inv_rho * inv_v
    pmin = 1.0e-12

    rho_acc = zeros(Float64, NF)
    mx_acc = zeros(Float64, NF)
    my_acc = zeros(Float64, NF)
    mz_acc = zeros(Float64, NF)
    sxx_acc = zeros(Float64, NF)
    syy_acc = zeros(Float64, NF)
    szz_acc = zeros(Float64, NF)
    has_f = zeros(Bool, NF)

    AMReX.each_fab(dst_u) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs, mfi)
        pic_b = AMReX.array4(cB, mfi)
        pe_arr = AMReX.array4(cPe, mfi)
        b0_arr = AMReX.array4(b0_mf, mfi)
        w_arr = AMReX.array4(w_mf, mfi)
        sp_m_arrs = ntuple(s -> AMReX.array4(pic.node_plasma[s][lev + 1], mfi), nspec)

        @inbounds for k in rz, j in ry, i in rx
            st = cs_arr[i, j, k, 1]
            (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue
            eff_alpha = has_blend ? alpha * w_arr[i, j, k, 1] : alpha
            eff_alpha > 0.0 || continue
            om = 1.0 - eff_alpha

            fill!(rho_acc, 0.0); fill!(mx_acc, 0.0); fill!(my_acc, 0.0); fill!(mz_acc, 0.0)
            fill!(sxx_acc, 0.0); fill!(syy_acc, 0.0); fill!(szz_acc, 0.0); fill!(has_f, false)
            rho_tot = 0.0
            for s in 1:nspec
                pic.species[s].config.is_neutral && continue
                f = species_to_fluid[s]
                (1 <= f <= NF) || continue
                rs, mxs, mys, mzs, pxxs, pyys, pzzs, _, _, _ =
                    _pic_cell_moments_single(sp_m_arrs[s], i, j, k, k_hi, avg_w)
                rs > 1.0e-20 || continue
                inv_rs = inv(rs)
                has_f[f] = true
                rho_tot += rs
                rho_acc[f] += rs
                mx_acc[f] += mxs; my_acc[f] += mys; mz_acc[f] += mzs
                sxx_acc[f] += pxxs + mxs * mxs * inv_rs
                syy_acc[f] += pyys + mys * mys * inv_rs
                szz_acc[f] += pzzs + mzs * mzs * inv_rs
            end
            rho_tot > 1.0e-12 || continue

            for f in 1:NF
                has_f[f] || continue
                rf = rho_acc[f]
                inv_rf = inv(rf)
                pxx_f = max(0.0, sxx_acc[f] - mx_acc[f] * mx_acc[f] * inv_rf)
                pyy_f = max(0.0, syy_acc[f] - my_acc[f] * my_acc[f] * inv_rf)
                pzz_f = max(0.0, szz_acc[f] - mz_acc[f] * mz_acc[f] * inv_rf)
                pf = max(pmin, ((pxx_f + pyy_f + pzz_f) / 3.0) * inv_P)
                u_arr[i, j, k, iFluidRho(Eq, f)] = om * u_arr[i, j, k, iFluidRho(Eq, f)] + eff_alpha * (rf * inv_rho)
                u_arr[i, j, k, iFluidMx(Eq, f)] = om * u_arr[i, j, k, iFluidMx(Eq, f)] + eff_alpha * (mx_acc[f] * inv_m)
                u_arr[i, j, k, iFluidMy(Eq, f)] = om * u_arr[i, j, k, iFluidMy(Eq, f)] + eff_alpha * (my_acc[f] * inv_m)
                u_arr[i, j, k, iFluidMz(Eq, f)] = om * u_arr[i, j, k, iFluidMz(Eq, f)] + eff_alpha * (mz_acc[f] * inv_m)
                u_arr[i, j, k, iFluidP(Eq, f)] = om * u_arr[i, j, k, iFluidP(Eq, f)] + eff_alpha * pf
            end

            b0p1 = has_pic_b0 ? b0_arr[i, j, k, 1] : 0.0
            b0p2 = has_pic_b0 ? b0_arr[i, j, k, 2] : 0.0
            b0p3 = has_pic_b0 ? b0_arr[i, j, k, 3] : 0.0
            b0f = has_fluid_b0 ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
            u_arr[i, j, k, iBx(Eq)] = om * u_arr[i, j, k, iBx(Eq)] + eff_alpha * ((pic_b[i, j, k, 1] + b0p1) * inv_B - b0f[1])
            u_arr[i, j, k, iBy(Eq)] = om * u_arr[i, j, k, iBy(Eq)] + eff_alpha * ((pic_b[i, j, k, 2] + b0p2) * inv_B - b0f[2])
            u_arr[i, j, k, iBz(Eq)] = om * u_arr[i, j, k, iBz(Eq)] + eff_alpha * ((pic_b[i, j, k, 3] + b0p3) * inv_B - b0f[3])
            if UsePe
                pe_p = use_pe_eq ? pe_arr[i, j, k, 1] : polytropic_closure(rho_tot, p0_e, inv_rho0_e, gamma_e, te)
                u_arr[i, j, k, iPe(Eq)] = om * u_arr[i, j, k, iPe(Eq)] + eff_alpha * max(pmin, pe_p * inv_P)
            end
        end
    end
    return nothing
end

function _inject_multispecies_pic_to_fluid_level!(
        dst_u, cs, cB, cPe, b0_mf, w_mf, pic::HybridSimulation, lev::Int,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{Eq}, k_hi::Int, avg_w::Float64,
        use_pe_eq::Bool, te::Float64, p0_e::Float64, inv_rho0_e::Float64, gamma_e::Float64,
        alpha::Float64, bridge::UnitBridge,
        has_fluid_b0::Bool, has_pic_b0::Bool, has_blend::Bool,
    ) where {Eq, Phys}
    nspec = length(pic.species)
    inv_rho = bridge.inv_rho
    inv_v = bridge.inv_v
    inv_P = bridge.inv_P
    inv_B = bridge.inv_B
    inv_m = inv_rho * inv_v

    AMReX.each_fab(dst_u) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs, mfi)
        pic_b = AMReX.array4(cB, mfi)
        pe_arr = AMReX.array4(cPe, mfi)
        b0_arr = AMReX.array4(b0_mf, mfi)
        w_arr = AMReX.array4(w_mf, mfi)

        @inbounds for k in rz, j in ry, i in rx
            st = cs_arr[i, j, k, 1]
            (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue

            rho_t = 0.0; mx_t = 0.0; my_t = 0.0; mz_t = 0.0
            sxx = 0.0; syy = 0.0; szz = 0.0
            sxy = 0.0; sxz = 0.0; syz = 0.0

            for s in 1:nspec
                pic.species[s].config.is_neutral && continue
                sp_m = AMReX.array4(pic.node_plasma[s][lev + 1], mfi)
                rs, mxs, mys, mzs, pxxs, pyys, pzzs, pxys, pxzs, pyzs =
                    _pic_cell_moments_single(sp_m, i, j, k, k_hi, avg_w)
                rs > 1.0e-20 || continue
                inv_rs = inv(rs)
                rho_t += rs; mx_t += mxs; my_t += mys; mz_t += mzs
                sxx += pxxs + mxs * mxs * inv_rs
                syy += pyys + mys * mys * inv_rs
                szz += pzzs + mzs * mzs * inv_rs
                sxy += pxys + mxs * mys * inv_rs
                sxz += pxzs + mxs * mzs * inv_rs
                syz += pyzs + mys * mzs * inv_rs
            end

            rho_t > 1.0e-12 || continue
            inv_rt = inv(rho_t)
            pxx_p = max(0.0, sxx - mx_t * mx_t * inv_rt)
            pyy_p = max(0.0, syy - my_t * my_t * inv_rt)
            pzz_p = max(0.0, szz - mz_t * mz_t * inv_rt)
            pxy_p = sxy - mx_t * my_t * inv_rt
            pxz_p = sxz - mx_t * mz_t * inv_rt
            pyz_p = syz - my_t * mz_t * inv_rt

            pe_p = use_pe_eq ? pe_arr[i, j, k, 1] : polytropic_closure(rho_t, p0_e, inv_rho0_e, gamma_e, te)
            p_ion_p = (pxx_p + pyy_p + pzz_p) / 3.0

            b0p1 = has_pic_b0 ? b0_arr[i, j, k, 1] : 0.0
            b0p2 = has_pic_b0 ? b0_arr[i, j, k, 2] : 0.0
            b0p3 = has_pic_b0 ? b0_arr[i, j, k, 3] : 0.0
            bx_tot_p = pic_b[i, j, k, 1] + b0p1
            by_tot_p = pic_b[i, j, k, 2] + b0p2
            bz_tot_p = pic_b[i, j, k, 3] + b0p3

            p_par_p = p_ion_p
            if use_aniso(Eq)
                b2 = bx_tot_p * bx_tot_p + by_tot_p * by_tot_p + bz_tot_p * bz_tot_p
                if b2 > 1.0e-24
                    inv_b2 = inv(b2)
                    p_par_p = (
                        bx_tot_p * bx_tot_p * pxx_p + by_tot_p * by_tot_p * pyy_p + bz_tot_p * bz_tot_p * pzz_p +
                            2.0 * (bx_tot_p * by_tot_p * pxy_p + bx_tot_p * bz_tot_p * pxz_p + by_tot_p * bz_tot_p * pyz_p)
                    ) * inv_b2
                end
            end

            b0f = has_fluid_b0 ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
            eff_alpha = has_blend ? alpha * w_arr[i, j, k, 1] : alpha
            eff_alpha > 0.0 || continue

            _write_fluid_feedback_cell!(
                u_arr, i, j, k,
                rho_t * inv_rho, mx_t * inv_m, my_t * inv_m, mz_t * inv_m,
                bx_tot_p * inv_B - b0f[1], by_tot_p * inv_B - b0f[2], bz_tot_p * inv_B - b0f[3],
                p_ion_p * inv_P, p_par_p * inv_P, pe_p * inv_P,
                eff_alpha, Eq,
            )
        end
    end
    return nothing
end

function sync_kinetic_to_fluid!(
        sim::HybridCoupling;
        alpha::Real = sim.config.feedback_alpha,
    )
    _sync_hybrid_to_fluid_core!(
        sim.primary, sim.secondary, sim.sdf_weights, sim.unit_bridge,
        sim.config, sim.timer, Float64(alpha);
        species_to_fluid = sim.adapter_state.species_to_fluid,
    )
    return sim
end

# ------------------------------------------------------------------------------
# Kinetic-Preserving Regrid
# ------------------------------------------------------------------------------

function _snapshot_cell_mfs(mfs::Vector{AMReX.JlMultiFabAllocated})
    out = Vector{AMReX.JlMultiFabAllocated}(undef, length(mfs))
    for i in eachindex(mfs)
        src = mfs[i]
        nc = Int(AMReX.n_comp(src))
        ng = Int(AMReX.n_grow(src))
        dst = AMReX.MultiFab(AMReX.box_array(src), AMReX.dmap(src), nc, ng)
        AMReX.copy_from!(dst, src, 0, 0, nc, ng)
        out[i] = dst
    end
    return out
end

function _restore_active_cell_mfs!(
        dst_mfs::Vector{AMReX.JlMultiFabAllocated},
        old_mfs::Vector{AMReX.JlMultiFabAllocated},
        old_geoms::Vector{AMReX.JlGeometryAllocated},
        pgrid::PICGrid,
        ncomp::Int,
    )
    nlev = n_levels(pgrid)
    old_nlev = length(old_mfs)
    for lev in 0:(nlev - 1)
        new_geom = AMReX.geometry(pgrid, lev)
        if lev == 0 && old_nlev >= 1
            AMReX.parallel_copy_from!(dst_mfs[1], old_mfs[1], 0, 0, ncomp, 0, 0, new_geom)
        elseif lev < old_nlev
            rr = Int32.(AMReX.ref_ratio_tuple(pgrid.amr, lev - 1))
            AMReX.fill_patch_two_levels!(
                dst_mfs[lev + 1], 0.0,
                old_mfs[lev], old_mfs[lev + 1],
                0, 0, ncomp,
                old_geoms[lev], new_geom, rr, AMReX.CellConservativeLinear,
            )
        elseif old_nlev >= 1
            # Newly created finer level: prolongate from parent coarse level
            rr = Int32.(AMReX.ref_ratio_tuple(pgrid.amr, lev - 1))
            AMReX.interp_from_coarse_to_fine!(
                dst_mfs[lev], dst_mfs[lev + 1], 0, ncomp,
                rr, AMReX.geometry(pgrid, lev - 1), new_geom, AMReX.CellConservativeLinear,
            )
            AMReX.fill_boundary!(dst_mfs[lev + 1], new_geom)
        end
    end
    return nothing
end

function regrid_secondary!(sim::HybridCoupling, time::Real = sim.time)
    fluid, pic, cfg = sim.primary, sim.secondary, sim.config
    preserve = cfg.preserve_kinetic_on_regrid
    preserve_pe = preserve && pic.solver_cfg.use_electron_pressure_eq
    old_cB = preserve ? _snapshot_cell_mfs(pic.center_B) : AMReX.JlMultiFabAllocated[]
    old_cPe = preserve_pe ? _snapshot_cell_mfs(pic.center_Pe_state) : AMReX.JlMultiFabAllocated[]
    old_geoms = preserve ? copy(pic.grid.geoms) : AMReX.JlGeometryAllocated[]

    rebuild_status_masks!(pic.grid)
    reallocate_fields!(pic)
    _refresh_adapter_layout!(sim.adapter_state, pic.grid)

    mark_coupling_region!(
        coupling_region_mask(sim), pic.grid.cell_status, fluid.grid, sim.region;
        levels = active_coupling_levels(fluid.grid, cfg),
    )

    preserve && _restore_active_cell_mfs!(pic.center_B, old_cB, old_geoms, pic.grid, 3)
    preserve_pe && _restore_active_cell_mfs!(pic.center_Pe_state, old_cPe, old_geoms, pic.grid, 1)

    for sp in pic.species
        empty!(sp.backups)
        AMReX.redistribute!(sp.pc)
    end

    if cfg.prune_exterior_particles
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :newly_active)
    end
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = !preserve)
    return sim
end

