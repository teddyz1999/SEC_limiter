using OrdinaryDiffEqLowStorageRK
using OrdinaryDiffEqSSPRK
using Trixi
using Plots

gamma = 1.4
equations = CompressibleEulerEquations2D(gamma)

function initial_condition_kelvin_helmholtz_instability(x, t,
                                                        equations::CompressibleEulerEquations2D)
    RealT = eltype(x)
    slope = 15
    B = tanh(slope * x[2] + 7.5f0) - tanh(slope * x[2] - 7.5f0)
    rho = 0.5f0 + 0.75f0 * B
    v1 = 0.5f0 * (B - 1)
    v2 = convert(RealT, 0.1) * sinpi(2 * x[1])
    p = 1
    return prim2cons(SVector(rho, v1, v2, p), equations)
end
initial_condition = initial_condition_kelvin_helmholtz_instability

surface_flux = flux_lax_friedrichs
volume_flux = flux_ranocha
polydeg = 6
basis = LobattoLegendreBasis(polydeg)

indicator = IndicatorModalEnergySubcell(equations, basis;
    variable = density_pressure, oscillation_mode = :derivative_integral,
    c2_weight = 1, alpha_min_internal = 0.00001,
    alpha_elem_threshold = 0.001)

volume_integral = VolumeIntegralClosedFormSubcellBlendC2D(
    volume_flux, surface_flux, indicator;
    use_consistency = true)

solver = DGSEM(basis, surface_flux, volume_integral)

coordinates_min = (-1.0, -1.0); coordinates_max = (1.0, 1.0)
trees_per_dimension = (1, 1)
mesh = P4estMesh(trees_per_dimension; polydeg = polydeg,
                 initial_refinement_level = 5,
                 coordinates_min = coordinates_min,
                 coordinates_max = coordinates_max,
                 periodicity = true)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver)

tspan = (0.0, 10)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()
analysis_interval = 200
analysis_callback = AnalysisCallback(semi, interval = analysis_interval,
    save_analysis = true,
    extra_analysis_integrals = (energy_total, entropy))
alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(dt=0.5, save_initial_solution = true,
    save_final_solution = true, solution_variables = cons2prim)

stepsize_callback = StepsizeCallback(cfl = 0.2)

vis2d = VisualizationCallback(interval = 2000,
    solution_variables = cons2prim, variable_names = ["rho"],
    show_mesh = false, plot_creator = Trixi.save_plot)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        save_solution, stepsize_callback, vis2d)

sol = solve(ode, SSPRK33(); dt = 0.00001,
            ode_default_options()..., callback = callbacks)
