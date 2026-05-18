using OrdinaryDiffEqLowStorageRK
using Trixi
using Random
using Printf

equations = CompressibleEulerEquations2D(1.4)

function initial_condition_constant(x, t, equations::CompressibleEulerEquations2D)
    return SVector(1.0, 0.1, -0.2, 10.0)
end
initial_condition = initial_condition_constant

polydeg = 3
basis = LobattoLegendreBasis(polydeg)
surface_flux = flux_lax_friedrichs
volume_flux = flux_ranocha
Np = polydeg + 1

struct IndicatorRandomAlpha{RealT, Cache} <: Trixi.AbstractIndicator
    alpha_range::Tuple{RealT, RealT}
    alpha_elem_threshold::RealT
    cache::Cache
end

function IndicatorRandomAlpha(equations, basis; alpha_range=(0.1, 0.9))
    Np = Trixi.nnodes(basis)
    RealT = real(basis)
    cache = (;
        alpha_elem = Vector{RealT}(),
        alpha_if_x = Vector{Matrix{RealT}}(),
        alpha_if_y = Vector{Matrix{RealT}}(),
        alpha_interfaces = Vector{Vector{RealT}}())
    IndicatorRandomAlpha{RealT, typeof(cache)}(alpha_range, zero(RealT), cache)
end

function (indicator::IndicatorRandomAlpha)(u, mesh::Union{Trixi.TreeMesh{2}, Trixi.P4estMesh{2}},
                                           equations, dg, cache)
    Np = Trixi.nnodes(dg)
    nelems = Trixi.nelements(dg, cache)
    lo, hi = indicator.alpha_range
    resize!(indicator.cache.alpha_elem, nelems)
    resize!(indicator.cache.alpha_if_x, nelems)
    resize!(indicator.cache.alpha_if_y, nelems)
    for e in 1:nelems
        indicator.cache.alpha_elem[e] = 1.0
        ax = zeros(eltype(lo), Np, Np + 1)
        ay = zeros(eltype(lo), Np, Np + 1)
        for j in 1:Np
            for i in 2:Np; ax[j, i] = lo + (hi - lo) * rand(); end
            for i in 2:Np; ay[i, j] = lo + (hi - lo) * rand(); end
        end
        indicator.cache.alpha_if_x[e] = ax
        indicator.cache.alpha_if_y[e] = ay
    end
    return indicator.cache.alpha_elem
end

@inline function Trixi.get_alpha_interfaces_x(indicator::IndicatorRandomAlpha, element)
    return indicator.cache.alpha_if_x[element]
end
@inline function Trixi.get_alpha_interfaces_y(indicator::IndicatorRandomAlpha, element)
    return indicator.cache.alpha_if_y[element]
end

function mapping_curved(xi, eta)
    x = xi + 0.1 * sinpi(2 * xi) * sinpi(2 * eta)
    y = eta + 0.1 * sinpi(2 * xi) * sinpi(2 * eta)
    return SVector(x, y)
end

mesh = Trixi.P4estMesh((4, 4), polydeg = polydeg, mapping = mapping_curved,
                       periodicity = (true, true), initial_refinement_level = 3)

Random.seed!(42)
indicator = IndicatorRandomAlpha(equations, basis; alpha_range=(0.1, 0.9))

vi = VolumeIntegralClosedFormSubcellBlendC2D(
    volume_flux, surface_flux, indicator; use_consistency = false)

solver = DGSEM(basis, surface_flux, vi)
semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver)

ode = semidiscretize(semi, (0.0, 10))

save_solution = SaveSolutionCallback(dt = 10, save_initial_solution = true,
    save_final_solution = true, solution_variables = cons2prim,
    output_directory = joinpath(@__DIR__, "sec_out"))

summary_callback = SummaryCallback()
analysis_callback = AnalysisCallback(semi; interval = 5_000)
stepsize_callback = StepsizeCallback(cfl = 0.5)
callbacks = CallbackSet(summary_callback, analysis_callback, stepsize_callback, save_solution)

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1e-10, ode_default_options()..., callback = callbacks,
            save_everystep = false)

l2_err, linf_err = analysis_callback(sol)
println("="^70)
@printf("  SEC (entropy constraint, no consistency)\n")
@printf("  L2 errors: [%.3e, %.3e, %.3e, %.3e]\n", l2_err[1], l2_err[2], l2_err[3], l2_err[4])
@printf("  Linf errors: [%.3e, %.3e, %.3e, %.3e]\n", linf_err[1], linf_err[2], linf_err[3], linf_err[4])
@printf("  max(Linf) = %.3e (expect ~eps=%.1e for FSP)\n", maximum(linf_err), eps(Float64))
println("="^70)
