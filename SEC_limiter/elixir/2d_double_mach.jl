using OrdinaryDiffEqSSPRK
using Trixi
using Plots

const gamma = 1.4
equations = CompressibleEulerEquations2D(gamma)

@inline function initial_condition_double_mach_reflection(x, t,
                                                          equations::CompressibleEulerEquations2D)
    if x[1] < 1 / 6 + (x[2] + 20 * t) / sqrt(3)
        phi = pi / 6
        sin_phi, cos_phi = sincos(phi)
        return prim2cons(SVector(8.0, 8.25 * cos_phi, -8.25 * sin_phi, 116.5), equations)
    else
        return prim2cons(SVector(1.4, 0.0, 0.0, 1.0), equations)
    end
end
initial_condition = initial_condition_double_mach_reflection

boundary_condition_inflow = BoundaryConditionDirichlet(initial_condition_double_mach_reflection)

@inline function boundary_condition_outflow(u_inner, normal_direction, x, t,
                                            surface_flux_function, equations)
    return flux(u_inner, normal_direction, equations)
end

@inline function boundary_condition_mixed_dirichlet_wall(u_inner, normal_direction,
                                                         x, t, surface_flux_function, equations)
    if x[1] < 1 / 6
        u_boundary = initial_condition_double_mach_reflection(x, t, equations)
        return surface_flux_function(u_inner, u_boundary, normal_direction, equations)
    else
        return boundary_condition_slip_wall(u_inner, normal_direction, x, t,
                                            surface_flux_function, equations)
    end
end

boundary_conditions = Dict(
    :y_neg => boundary_condition_mixed_dirichlet_wall,
    :y_pos => boundary_condition_inflow,
    :x_pos => boundary_condition_outflow,
    :x_neg => boundary_condition_inflow)

polydeg = 4
basis = LobattoLegendreBasis(polydeg)
volume_flux = flux_ranocha
surface_flux = flux_lax_friedrichs

shock_indicator = IndicatorHennemannGassner(equations, basis;
    alpha_max = 1, alpha_min = 0.001, alpha_smooth = false,
    variable = density_pressure)

volume_integral = VolumeIntegralShockCapturingHG(shock_indicator;
    volume_flux_dg = volume_flux, volume_flux_fv = surface_flux)

solver = DGSEM(polydeg = polydeg, surface_flux = surface_flux,
               volume_integral = volume_integral)

coordinates_min = (0.0, 0.0); coordinates_max = (4.0, 1.0)
trees_per_dimension = (60, 15)
mesh = P4estMesh(trees_per_dimension; polydeg = polydeg,
                 initial_refinement_level = 4,
                 coordinates_min = coordinates_min,
                 coordinates_max = coordinates_max,
                 periodicity = false)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_conditions)

Tfinal = 0.002
ode = semidiscretize(semi, (0.0, Tfinal))

summary_callback = SummaryCallback()
analysis_interval = 100
analysis_callback = AnalysisCallback(semi; interval = analysis_interval,
                                    extra_analysis_integrals = (entropy,))
alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(dt=0.02, save_initial_solution = true,
                                    save_final_solution = true,
                                    solution_variables = cons2prim)

visualization = VisualizationCallback(interval = 1000,
    solution_variables = cons2prim, variable_names = ["rho", "p"],
    show_mesh = false, plot_creator = Trixi.save_plot)

stepsize_callback = StepsizeCallback(cfl = 0.2)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        save_solution, visualization, stepsize_callback)

sol = solve(ode, SSPRK43(); ode_default_options()..., dt = 1.0,
            adaptive = false, callback = callbacks)
