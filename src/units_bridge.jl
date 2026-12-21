"""
    UnitBridge

Zero-allocation `isbits` container of scalar conversion factors mapping quantities from a
primary solver to a secondary solver and back (`inv_*`).

All fields convert `value_secondary = s_X * value_primary` and
`value_primary = inv_X * value_secondary`.
"""
struct UnitBridge
    s_t::Float64
    s_rho::Float64
    s_v::Float64
    s_P::Float64
    s_B::Float64
    s_E::Float64
    s_J::Float64
    inv_t::Float64
    inv_rho::Float64
    inv_v::Float64
    inv_P::Float64
    inv_B::Float64
    inv_E::Float64
    inv_J::Float64
end

function UnitBridge(;
        s_t::Real = 1.0,
        s_rho::Real = 1.0,
        s_v::Real = 1.0,
        s_P::Real = 1.0,
        s_B::Real = 1.0,
        s_E::Real = 1.0,
        s_J::Real = 1.0,
    )
    st = Float64(s_t)
    sr = Float64(s_rho)
    sv = Float64(s_v)
    sp = Float64(s_P)
    sb = Float64(s_B)
    se = Float64(s_E)
    sj = Float64(s_J)
    (st > 0 && sr > 0 && sv > 0 && sp > 0 && sb > 0 && se > 0 && sj > 0) ||
        throw(ArgumentError("UnitBridge: all scale factors must be positive"))
    return UnitBridge(
        st, sr, sv, sp, sb, se, sj,
        inv(st), inv(sr), inv(sv), inv(sp), inv(sb), inv(se), inv(sj),
    )
end

"""
    identity_unit_bridge() -> UnitBridge

Return the identity `UnitBridge` where all conversion ratios equal `1.0`.
"""
@inline identity_unit_bridge() = UnitBridge()

@inline function Base.inv(b::UnitBridge)
    return UnitBridge(
        b.inv_t, b.inv_rho, b.inv_v, b.inv_P, b.inv_B, b.inv_E, b.inv_J,
        b.s_t, b.s_rho, b.s_v, b.s_P, b.s_B, b.s_E, b.s_J,
    )
end

@inline function _compose_bridge(b1::UnitBridge, b2::UnitBridge)
    return UnitBridge(;
        s_t = b1.s_t * b2.s_t,
        s_rho = b1.s_rho * b2.s_rho,
        s_v = b1.s_v * b2.s_v,
        s_P = b1.s_P * b2.s_P,
        s_B = b1.s_B * b2.s_B,
        s_E = b1.s_E * b2.s_E,
        s_J = b1.s_J * b2.s_J,
    )
end

function _default_pic_physical_units(u::MhdUnits)::PhysicalUnits
    # Construct PhysicalUnits sharing L0 = u.L0 and c = C_SI (matching LingXiaoBase.PhysicalUnits)
    L0 = u.L0
    U0 = 299792458.0
    T0 = L0 / U0
    mp_e_ratio = 1.67262192369e-27 / 1.602176634e-19
    M0 = 1.0e7 * L0 * mp_e_ratio * mp_e_ratio
    rho0 = M0 / (L0 * L0 * L0)
    n0 = rho0 / 1.67262192369e-27
    B0 = sqrt(1.0e-7 * rho0) * U0
    E0 = U0 * B0
    P0 = rho0 * U0 * U0
    Lcgs = 100.0 * L0
    Ucgs = 100.0 * U0
    Mcgs = 1000.0 * M0
    Qcgs = sqrt(Mcgs * Lcgs) * Ucgs
    Jcgs = Qcgs * Ucgs / (Lcgs * Lcgs * Lcgs)
    J0 = Jcgs / (1.0e-5 * Ucgs)
    return PhysicalUnits(L0, U0, T0, M0, rho0, n0, B0, E0, P0, J0, 1.0)
end

"""
    build_unit_bridge(u_primary, u_secondary; primary_kind=:fluid, secondary_kind=:pic,
                      primary_phys=nothing, secondary_phys=nothing,
                      wpe_wce=1.0, mass_ratio=1836.15267343, rho_includes_electrons=false) -> UnitBridge

Construct an exact [`UnitBridge`](@ref) between `u_primary` and `u_secondary`:
- Any two physical unit systems (`MhdUnits`, `PhysicalUnits`, `HybridUnits`, `HermiteUnits`):
  exact ratio `unit_scale(u_p, kind) / unit_scale(u_s, kind)` with uniform `L0` compatibility check.
- `(NormalizedUnits, NormalizedUnits)`:
  - `primary_kind === :fluid`, `secondary_kind === :fluid`: exact conversion accounting for
    `c_light` whenever either solver is `Five/Six/TenMomentPhysics`.
  - `secondary_kind === :pic` with single-fluid MHD: `s_B = s_E = √(4π)`, `s_J = 1/√(4π)`.
  - `secondary_kind === :pic` with `Five/Six/TenMomentPhysics` (`c_light = c_F`):
    `s_t = c_F, s_v = 1/c_F, s_P = 1/c_F^2, s_B = √(4π)/c_F, s_E = √(4π)/c_F^2`.
  - `secondary_kind === :boltzx` (from `:fluid`): identity bridge (`1.0`).
  - `secondary_kind === :hermite`: electron-inertial Alfvénic bridge parameterized by
    `wpe_wce` and `mass_ratio` (also composed with `c_light` when `primary_phys` is a
    `Five/Six/TenMomentPhysics` solver).
  - Kinetic-to-kinetic pairs (`:pic ↔ :pic`, `:boltzx ↔ :pic`, `:boltzx ↔ :hermite`) are exact
    and symmetric (`inv`).
"""
function build_unit_bridge(
        ::NormalizedUnits,
        ::NormalizedUnits;
        primary_kind::Symbol = :fluid,
        secondary_kind::Symbol = :pic,
        primary_phys = nothing,
        secondary_phys = nothing,
        wpe_wce::Real = 1.0,
        mass_ratio::Real = 1836.15267343,
        rho_includes_electrons::Bool = false,
    )
    sqrt4pi = sqrt(4.0 * π)

    # Fluid <-> Fluid
    if primary_kind === :fluid && secondary_kind === :fluid
        p_mm = is_moment_maxwell_physics(primary_phys)
        s_mm = is_moment_maxwell_physics(secondary_phys)
        if !p_mm && !s_mm
            return identity_unit_bridge()
        elseif p_mm && s_mm
            c_ratio = Float64(primary_phys.c_light) / Float64(secondary_phys.c_light)
            inv_cr = inv(c_ratio)
            inv_cr2 = inv_cr * inv_cr
            return UnitBridge(;
                s_t = c_ratio, s_rho = 1.0, s_v = inv_cr, s_P = inv_cr2,
                s_B = inv_cr, s_E = inv_cr2, s_J = inv_cr,
            )
        elseif !p_mm && s_mm
            return identity_unit_bridge()
        else
            return identity_unit_bridge()
        end
    end

    # Kinetic <-> Kinetic
    if primary_kind === :pic && secondary_kind === :pic
        return identity_unit_bridge()
    elseif primary_kind === :boltzx && secondary_kind === :pic
        return UnitBridge(;
            s_t = 1.0, s_rho = 1.0, s_v = 1.0, s_P = 1.0,
            s_B = sqrt4pi, s_E = sqrt4pi, s_J = inv(sqrt4pi),
        )
    elseif primary_kind === :pic && secondary_kind === :boltzx
        return inv(build_unit_bridge(
            NormalizedUnits(), NormalizedUnits();
            primary_kind = :boltzx, secondary_kind = :pic,
        ))
    elseif primary_kind === :boltzx && secondary_kind === :hermite
        return build_unit_bridge(
            NormalizedUnits(), NormalizedUnits();
            primary_kind = :fluid, secondary_kind = :hermite,
            wpe_wce = wpe_wce, mass_ratio = mass_ratio,
            rho_includes_electrons = rho_includes_electrons,
        )
    elseif primary_kind === :hermite && secondary_kind === :boltzx
        return inv(build_unit_bridge(
            NormalizedUnits(), NormalizedUnits();
            primary_kind = :boltzx, secondary_kind = :hermite,
            wpe_wce = wpe_wce, mass_ratio = mass_ratio,
            rho_includes_electrons = rho_includes_electrons,
        ))
    end

    # Fluid / default -> secondary
    if secondary_kind === :pic
        if is_moment_maxwell_physics(primary_phys)
            c_F = Float64(primary_phys.c_light)
            inv_c = inv(c_F)
            inv_c2 = inv_c * inv_c
            return UnitBridge(;
                s_t = c_F,
                s_rho = 1.0,
                s_v = inv_c,
                s_P = inv_c2,
                s_B = sqrt4pi * inv_c,
                s_E = sqrt4pi * inv_c2,
                s_J = inv(sqrt4pi * c_F),
            )
        else
            return UnitBridge(;
                s_t = 1.0,
                s_rho = 1.0,
                s_v = 1.0,
                s_P = 1.0,
                s_B = sqrt4pi,
                s_E = sqrt4pi,
                s_J = inv(sqrt4pi),
            )
        end
    elseif secondary_kind === :boltzx
        return identity_unit_bridge()
    elseif secondary_kind === :hermite
        om = Float64(wpe_wce)
        mu = Float64(mass_ratio)
        (om > 0 && mu > 0) || throw(ArgumentError("wpe_wce and mass_ratio must be positive"))
        if is_moment_maxwell_physics(primary_phys)
            c_F = Float64(primary_phys.c_light)
            inv_c = inv(c_F)
            inv_c2 = inv_c * inv_c
            return UnitBridge(;
                s_t = c_F,
                s_rho = 1.0,
                s_v = inv_c,
                s_P = inv_c2,
                s_B = inv_c,
                s_E = inv_c2,
                s_J = inv_c,
            )
        end
        inv_om = inv(om)
        inv_om_smu = inv(om * sqrt(mu))
        return UnitBridge(;
            s_t = om * sqrt(mu),
            s_rho = rho_includes_electrons ? (mu + 1.0) : mu,
            s_v = inv_om_smu,
            s_P = inv_om * inv_om,
            s_B = 1.0,
            s_E = inv_om_smu,
            s_J = inv_om,
        )
    end
    throw(ArgumentError("Unknown secondary_kind $(repr(secondary_kind)) for UnitBridge"))
end

function build_unit_bridge(
        u_p::AbstractPlasmaUnits,
        u_s::AbstractPlasmaUnits;
        primary_kind::Symbol = :fluid,
        secondary_kind::Symbol = :pic,
        primary_phys = nothing,
        secondary_phys = nothing,
        wpe_wce::Real = 1.0,
        mass_ratio::Real = 1836.15267343,
        rho_includes_electrons::Bool = false,
    )
    _ = primary_kind, secondary_kind, primary_phys, secondary_phys, wpe_wce, mass_ratio, rho_includes_electrons
    if u_p isa NormalizedUnits || u_s isa NormalizedUnits
        throw(
            ArgumentError(
                "Incompatible unit systems for shared-grid coupling: $(typeof(u_p)) vs $(typeof(u_s)). " *
                    "Both solvers must use physical units with matching L0 or both use NormalizedUnits."
            )
        )
    end
    L_p = LingXiaoBase.unit_scale(u_p, :length)
    L_s = LingXiaoBase.unit_scale(u_s, :length)
    isapprox(L_p, L_s; rtol = 1.0e-6) || throw(
        ArgumentError(
            "Shared-grid coupling requires matching code length units L0: " *
                "got primary L0=$(L_p) m vs secondary L0=$(L_s) m."
        )
    )
    return UnitBridge(;
        s_t = LingXiaoBase.unit_scale(u_p, :time) / LingXiaoBase.unit_scale(u_s, :time),
        s_rho = LingXiaoBase.unit_scale(u_p, :mass_density) / LingXiaoBase.unit_scale(u_s, :mass_density),
        s_v = LingXiaoBase.unit_scale(u_p, :velocity) / LingXiaoBase.unit_scale(u_s, :velocity),
        s_P = LingXiaoBase.unit_scale(u_p, :pressure) / LingXiaoBase.unit_scale(u_s, :pressure),
        s_B = LingXiaoBase.unit_scale(u_p, :magnetic_field) / LingXiaoBase.unit_scale(u_s, :magnetic_field),
        s_E = LingXiaoBase.unit_scale(u_p, :electric_field) / LingXiaoBase.unit_scale(u_s, :electric_field),
        s_J = LingXiaoBase.unit_scale(u_p, :current_density) / LingXiaoBase.unit_scale(u_s, :current_density),
    )
end
