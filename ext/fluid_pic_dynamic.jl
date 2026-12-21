function _sync_newly_activated_hybrid_fields!(
        fluid::FluidSolver{Eq},
        pic::HybridSimulation,
        bridge::UnitBridge,
        cfg::CouplingConfig,
    ) where {Eq}
    if _is_gpu_grid(fluid.grid)
        _gpu_sync_newly_activated_hybrid_fields!(fluid, pic, bridge, cfg)
        return nothing
    end
    _ = cfg
    nlev = n_levels(fluid.grid)
    phys = fluid.phys
    has_fb0 = has_b0(phys)
    has_pb0 = pic.b0 !== nothing
    s_B = bridge.s_B
    s_P = bridge.s_P
    use_pe_eq = pic.solver_cfg.use_electron_pressure_eq
    te_ti = cfg.Te_Ti_ratio

    for lev in 0:(nlev - 1)
        src = fluid.state_new[lev + 1]
        cs = pic.grid.cell_status[lev + 1]
        cB = pic.center_B[lev + 1]
        cPe = use_pe_eq ? pic.center_Pe_state[lev + 1] : cB
        pb0 = has_pb0 ? pic.b0.center_B0[lev + 1] : cB
        plo = AMReX.prob_lo(fluid.grid, lev)
        dx = AMReX.cell_size(fluid.grid, lev)
        AMReX.each_fab(cB) do mfi, vbx, b_arr
            u_arr = AMReX.array4(src, mfi)
            cs_arr = AMReX.iarray4(cs, mfi)
            pe_arr = use_pe_eq ? AMReX.array4(cPe, mfi) : b_arr
            b0_arr = AMReX.array4(pb0, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st = cs_arr[i, j, k, 1]
                Bit.check_bit(st, _DYN_NEW_CELL_BIT) || continue
                _, _, _, _, bx, by, bz, p, pe_mhd = _mhd_bulk_state(u_arr, u_arr, i, j, k, 1.0, false, Eq)
                if has_fb0
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    bx0, by0, bz0 = eval_b0(phys, xc, yc, zc)
                    bx += bx0
                    by += by0
                    bz += bz0
                end
                bxp = bx * s_B - (has_pb0 ? b0_arr[i, j, k, 1] : 0.0)
                byp = by * s_B - (has_pb0 ? b0_arr[i, j, k, 2] : 0.0)
                bzp = bz * s_B - (has_pb0 ? b0_arr[i, j, k, 3] : 0.0)
                b_arr[i, j, k, 1] = bxp
                b_arr[i, j, k, 2] = byp
                b_arr[i, j, k, 3] = bzp
                if use_pe_eq
                    pe_arr[i, j, k, 1] = _mhd_pe_value(p, pe_mhd, Eq, te_ti) * s_P
                end
            end
        end
    end
    return nothing
end

function _update_pic_dynamic_delta!(
        sim::Union{CoupledMhdPicSimulation, CoupledSimulation{<:FluidSolver, HybridSimulation}},
        old_occ::Vector{AMReX.JliMultiFabAllocated};
        reseed_new_cells::Bool,
        prune_deactivated::Bool,
    )
    fluid = primary_solver(sim)
    pic = secondary_solver(sim)
    _tag_new_cells_bit!(pic.grid.cell_status, old_occ)
    try
        if reseed_new_cells
            _fill_seed_arrays_from_fluid!(sim.adapter_state, fluid, pic, sim.snapshot, sim.unit_bridge, sim.config, 1.0)
            nspec = length(pic.species)
            total_mass_w = sum(sp -> sp.config.density, pic.species)
            inv_total = total_mass_w > 0.0 ? inv(total_mass_w) : 1.0
            for sp in pic.species
                sp.config.is_neutral && continue
                w_frac = nspec == 1 ? 1.0 : (sp.config.density * inv_total)
                populate_cells_from_arrays!(
                    sp, pic.grid,
                    sim.adapter_state.seed_rho, sim.adapter_state.seed_u, sim.adapter_state.seed_uth,
                    st -> !Bit.is_refined(st) && !Bit.is_body(st) && Bit.check_bit(st, _DYN_NEW_CELL_BIT);
                    weight_scale = w_frac,
                )
            end
            _sync_newly_activated_hybrid_fields!(fluid, pic, sim.unit_bridge, sim.config)
        end
    finally
        _clear_new_cells_bit!(pic.grid.cell_status)
    end
    if prune_deactivated
        _fill_seed_arrays_from_fluid!(sim.adapter_state, fluid, pic, sim.snapshot, sim.unit_bridge, sim.config, 1.0)
        for sp in pic.species
            sp.config.is_neutral && continue
            prune_and_refresh_buffer_particles!(
                sp, pic.grid,
                sim.adapter_state.seed_rho, sim.adapter_state.seed_u, sim.adapter_state.seed_uth;
                prune_exterior = true, refresh_buffer = false, weight_scale = 1.0,
            )
        end
    end
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = false)
    return nothing
end

function _sync_newly_activated_fullpic_fields!(
        fluid::FluidSolver{Eq},
        pic::FullPICSimulation,
        bridge::UnitBridge,
        cfg::CouplingConfig,
    ) where {Eq}
    _ = cfg
    nlev = n_levels(fluid.grid)
    phys = fluid.phys
    has_fb0 = has_b0(phys)
    has_pb0 = pic.b0 !== nothing
    s_B = bridge.s_B
    s_E = bridge.s_E
    for lev in 0:(nlev - 1)
        src = fluid.state_new[lev + 1]
        cs = pic.grid.cell_status[lev + 1]
        cB = pic.center_B[lev + 1]
        pb0 = has_pb0 ? pic.b0.center_B0[lev + 1] : cB
        plo = AMReX.prob_lo(fluid.grid, lev)
        dx = AMReX.cell_size(fluid.grid, lev)
        AMReX.each_fab(cB) do mfi, vbx, b_arr
            u_arr = AMReX.array4(src, mfi)
            cs_arr = AMReX.iarray4(cs, mfi)
            b0_arr = AMReX.array4(pb0, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st = cs_arr[i, j, k, 1]
                Bit.check_bit(st, _DYN_NEW_CELL_BIT) || continue
                bx = Float64(u_arr[i, j, k, iBx(Eq)])
                by = Float64(u_arr[i, j, k, iBy(Eq)])
                bz = Float64(u_arr[i, j, k, iBz(Eq)])
                if has_fb0
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    bx0, by0, bz0 = eval_b0(phys, xc, yc, zc)
                    bx += Float64(bx0)
                    by += Float64(by0)
                    bz += Float64(bz0)
                end
                b_arr[i, j, k, 1] = bx * s_B - (has_pb0 ? Float64(b0_arr[i, j, k, 1]) : 0.0)
                b_arr[i, j, k, 2] = by * s_B - (has_pb0 ? Float64(b0_arr[i, j, k, 2]) : 0.0)
                b_arr[i, j, k, 3] = bz * s_B - (has_pb0 ? Float64(b0_arr[i, j, k, 3]) : 0.0)
            end
        end
        average_center_to_node!(pic.node_B[lev + 1], cB; is_fake_2d = pic.grid.is_fake_2d)
        apply_node_B_bc!(pic, lev)
    end
    _ = s_E
    return nothing
end

function _update_pic_dynamic_delta!(
        sim::CoupledSimulation{<:FluidSolver, <:FullPICSimulation},
        old_occ::Vector{AMReX.JliMultiFabAllocated};
        reseed_new_cells::Bool,
        prune_deactivated::Bool,
    )
    fluid = primary_solver(sim)
    pic = secondary_solver(sim)
    _tag_new_cells_bit!(pic.grid.cell_status, old_occ)
    try
        if reseed_new_cells
            for (s, sp) in enumerate(pic.species)
                sp.config.is_neutral && continue
                _fill_fullpic_species_seed!(sim.adapter_state, fluid, pic, sim.snapshot, sim.unit_bridge, sim.config, 1.0, s)
                populate_cells_from_arrays!(
                    sp, pic.grid,
                    sim.adapter_state.seed_rho, sim.adapter_state.seed_u, sim.adapter_state.seed_uth,
                    st -> !Bit.is_refined(st) && !Bit.is_body(st) && Bit.check_bit(st, _DYN_NEW_CELL_BIT);
                    weight_scale = 1.0,
                )
            end
            if !_is_gpu_grid(fluid.grid)
                _sync_newly_activated_fullpic_fields!(fluid, pic, sim.unit_bridge, sim.config)
            end
        end
    finally
        _clear_new_cells_bit!(pic.grid.cell_status)
    end
    if prune_deactivated
        for (s, sp) in enumerate(pic.species)
            sp.config.is_neutral && continue
            _fill_fullpic_species_seed!(sim.adapter_state, fluid, pic, sim.snapshot, sim.unit_bridge, sim.config, 1.0, s)
            prune_and_refresh_buffer_particles!(
                sp, pic.grid,
                sim.adapter_state.seed_rho, sim.adapter_state.seed_u, sim.adapter_state.seed_uth;
                prune_exterior = true, refresh_buffer = false, weight_scale = 1.0,
            )
        end
    end
    if pic isa ImplicitPICSimulation
        sum_implicit_species_moments!(pic)
    elseif pic isa ExplicitPICSimulation
        sum_explicit_species_moments!(pic)
    end
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = false)
    return nothing
end
