using OrdinaryDiffEqLowStorageRK
using Trixi
using Plots

gamma_gas = 1.4
equations = CompressibleEulerEquations1D(gamma_gas)

function initial_shu_osher(x, t, equations::CompressibleEulerEquations1D)
    x0 = -4
    rho_left = 3.857143
    v_left = 2.629369
    p_left = 10.33333
    v_right = 0.0
    p_right = 1.0
    rho = ifelse(x[1] > x0, 1 + 0.2 * sin(5 * x[1]), rho_left)
    v   = ifelse(x[1] > x0, v_right, v_left)
    p   = ifelse(x[1] > x0, p_right, p_left)
    return prim2cons(SVector(rho, v, p), equations)
end
initial_condition = initial_shu_osher

surface_flux = flux_lax_friedrichs
volume_flux = flux_ranocha
basis = LobattoLegendreBasis(3)

indicator = IndicatorModalEnergySubcell(equations, basis;
                                        variable  = density_pressure,
                                        oscillation_mode = :derivative_integral,
                                        c2_weight = 1.0,
                                        alpha_elem_threshold = 0.001)
#SEC(EC+CC)
volume_integral = VolumeIntegralClosedFormSubcellBlendC(
    volume_flux, surface_flux, indicator;
    use_consistency = true)

solver = DGSEM(basis, surface_flux, volume_integral)

coordinates_min = (-5.0,)
coordinates_max = (5.0,)
mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level =7,
                n_cells_max = 30_000,
                periodicity = false)

boundary_conditions = BoundaryConditionDirichlet(initial_condition)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions)

tspan = (0.0, 3)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()
analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)
alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(dt=0.5,
                                     save_initial_solution = true,
                                     save_final_solution = true,
                                     solution_variables = cons2prim)

stepsize_callback = StepsizeCallback(cfl = 0.1)

visualization = VisualizationCallback(interval = 3000,
                                      plot_data_creator = PlotData1D,
                                      variable_names = ("p", "rho"),
                                      show_mesh = false,
                                      plot_creator = Trixi.save_plot,
                                      ylim = (0.0, 5.0),
                                      title = "Shu–Osher",
                                      xlabel = "x",
                                      ylabel = ["p", "rho"])

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        save_solution, stepsize_callback, visualization)

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1.0, ode_default_options()..., callback = callbacks)
