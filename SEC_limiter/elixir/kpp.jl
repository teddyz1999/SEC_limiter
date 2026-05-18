using Trixi
using OrdinaryDiffEqSSPRK
using LinearAlgebra
using Plots

struct KPPEquation2D <: Trixi.AbstractEquations{2, 1} end

@inline function Trixi.flux(u, orientation::Integer, ::KPPEquation2D)
    if orientation == 1
        return SVector(sin(u[1]))
    else
        return SVector(cos(u[1]))
    end
end

@inline function Trixi.flux_ec(u_ll, u_rr, orientation::Integer, ::KPPEquation2D)
    RealT = eltype(u_ll)
    if abs(u_ll[1] - u_rr[1]) < RealT(1e-12)
        return 0.5f0 * (flux(u_ll, orientation, KPPEquation2D()) +
                flux(u_rr, orientation, KPPEquation2D()))
    else
        factor = 1 / (u_rr[1] - u_ll[1])
        if orientation == 1
            return SVector(factor * (-cos(u_rr[1]) + cos(u_ll[1])))
        else
            return SVector(factor * (sin(u_rr[1]) - sin(u_ll[1])))
        end
    end
end

@inline wavespeed(::KPPEquation2D) = 1.0
@inline Trixi.max_abs_speeds(u, equation::KPPEquation2D) = (wavespeed(equation), wavespeed(equation))
@inline Trixi.max_abs_speed_naive(u_ll, u_rr, orientation, equation::KPPEquation2D) = wavespeed(equation)
@inline Trixi.max_abs_speed_naive(u_ll, u_rr, normal_direction::AbstractVector, equation::KPPEquation2D) = wavespeed(equation) * norm(normal_direction)

@inline Trixi.entropy(u::Real, ::KPPEquation2D) = 0.5f0 * u^2
@inline Trixi.entropy(u, ::KPPEquation2D) = entropy(u[1], equation)
@inline Trixi.cons2prim(u, ::KPPEquation2D) = u
@inline Trixi.cons2entropy(u, ::KPPEquation2D) = u
Trixi.varnames(::Any, ::KPPEquation2D) = ("u",)

function initial_condition_kpp(x, t, ::KPPEquation2D)
    RealT = eltype(x)
    if x[1]^2 + x[2]^2 < 1
        return SVector(0.25f0 * 14 * convert(RealT, pi))
    else
        return SVector(0.25f0 * convert(RealT, pi))
    end
end

equation = KPPEquation2D()
surface_flux = flux_lax_friedrichs
volume_flux = flux_ec
polydeg = 3
basis = LobattoLegendreBasis(polydeg)

indicator = IndicatorModalEnergySubcell(equation, basis;
    variable = first, oscillation_mode = :derivative_integral,
    c2_weight = 1, alpha_min_internal = 0.0,
    alpha_elem_threshold = 0.001)

volume_integral = VolumeIntegralClosedFormSubcellBlendC2D(
    volume_flux, surface_flux, indicator;
    use_consistency = true, psi_mode = :ec_identity)

solver = DGSEM(polydeg = polydeg, surface_flux = surface_flux,
               volume_integral = volume_integral)

coordinates_min = (-2.0, -2.0); coordinates_max = (2.0, 2.0)
mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level = 8, periodicity = true,
                n_cells_max = 500_000)

semi = SemidiscretizationHyperbolic(mesh, equation, initial_condition_kpp, solver)
tspan = (0.0, 1.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()
analysis_callback = AnalysisCallback(semi, interval = 200)
alive_callback = AliveCallback(analysis_interval = 200)

save_solution = SaveSolutionCallback(dt=0.2, save_initial_solution = true,
    save_final_solution = true, solution_variables = cons2cons)

visualization = VisualizationCallback(interval = 100,
    solution_variables = cons2cons, variable_names = ["u"],
    show_mesh = false, plot_creator = Trixi.save_plot)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        save_solution, visualization)

sol = solve(ode, SSPRK43(); ode_default_options()..., callback = callbacks)
