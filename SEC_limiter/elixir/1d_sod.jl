using OrdinaryDiffEqLowStorageRK
using Trixi
using Plots

equations = CompressibleEulerEquations1D(1.4)

function initial_condition_sod_shock_tube(x, t, equations::CompressibleEulerEquations1D)
    if x[1] < 0
        return prim2cons(SVector(1.0, 0.0, 1.0), equations)
    else
        return prim2cons(SVector(0.125, 0.0, 0.1), equations)
    end
end
initial_condition = initial_condition_sod_shock_tube

surface_flux = flux_lax_friedrichs
volume_flux = flux_ranocha
basis = LobattoLegendreBasis(6)

indicator = IndicatorModalEnergySubcell(equations, basis;
                                        variable  = density_pressure,
                                        oscillation_mode = :derivative_integral,
                                        c2_weight = 1.0,
                                        alpha_elem_threshold = 0.001)

volume_integral = VolumeIntegralClosedFormSubcellBlendC(
                                        volume_flux, surface_flux, indicator)

solver = DGSEM(basis, surface_flux, volume_integral)

coordinates_min = (-2.0,)
coordinates_max = (2.0,)
mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level = 5,
                n_cells_max = 10_000,
                periodicity = false)

left_state  = (x, t, eq) -> prim2cons(SVector(1.0,   0.0, 1.0),   eq)
right_state = (x, t, eq) -> prim2cons(SVector(0.125, 0.0, 0.1),  eq)
bcs = (; x_neg = BoundaryConditionDirichlet(left_state),
        x_pos = BoundaryConditionDirichlet(right_state))

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = bcs)

tspan = (0.0, 0.6)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()
analysis_interval = 50
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)
alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(dt=0.2,
                                     save_initial_solution = true,
                                     save_final_solution = true,
                                     solution_variables = cons2prim)

stepsize_callback = StepsizeCallback(cfl = 0.05)

visualization = VisualizationCallback(interval = 200,
                                      plot_data_creator = PlotData1D,
                                      variable_names = ("p", "rho"),
                                      show_mesh = true,
                                      plot_creator = Trixi.save_plot,
                                      ylim = (-0.5, 1.5),
                                      title = "Sod shock tube",
                                      xlabel = "x",
                                      ylabel = ["p", "rho"])

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        save_solution, stepsize_callback, visualization)

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1.0, ode_default_options()..., callback = callbacks)
