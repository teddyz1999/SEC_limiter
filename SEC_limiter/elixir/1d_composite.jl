using Revise
using OrdinaryDiffEqLowStorageRK
using Trixi
using Plots

advection_velocity = 1.0

function initial_condition_composite(x, t, equations::LinearScalarAdvectionEquation1D)
    xmin, xmax = -1.0, 1.0
    x_trans = x[1] - t
    L = xmax - xmin
    if x_trans > xmax
        x_ = x_trans - L * floor((x_trans + xmin) / L)
    elseif x_trans < xmin
        x_ = x_trans + L * floor((xmax - x_trans) / L)
    else
        x_ = x_trans
    end
    if x_ > -0.8 && x_ < -0.6
        value = exp(-log(2.0) * (x_ + 0.7)^2 / 0.0009)
    elseif x_ > -0.4 && x_ < -0.2
        value = 1.0
    elseif x_ > 0.0 && x_ < 0.2
        value = 1.0 - abs(10.0 * (x_ - 0.1))
    elseif x_ > 0.4 && x_ < 0.6
        value = sqrt(1.0 - 100.0 * (x_ - 0.5)^2)
    else
        value = 0.0
    end
    return SVector(value)
end
initial_condition = initial_condition_composite

equations = LinearScalarAdvectionEquation1D(advection_velocity)
Tfinal = 2.0

surface_flux = flux_lax_friedrichs
volume_flux = flux_central
pdeg = 6
basis = LobattoLegendreBasis(pdeg)

indicator = IndicatorModalEnergySubcell(equations, basis;
                                        variable  = first,
                                        oscillation_mode = :derivative_integral,
                                        c2_weight = 1.0,
                                        alpha_elem_threshold = 0.005)

volume_integral = VolumeIntegralClosedFormSubcellBlendC(
    volume_flux, surface_flux, indicator;
    use_consistency = true,
    save_c = true)

solver = DGSEM(basis, surface_flux, volume_integral)

coordinates_min = (-1.0,)
coordinates_max = (1.0,)
mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level = 5,
                n_cells_max = 30_000,
                periodicity = true)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver)

tspan = (0.0, Tfinal)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()
analysis_callback = AnalysisCallback(semi, interval = 100)
alive_callback = AliveCallback(analysis_interval = 50)

save_solution = SaveSolutionCallback(dt = Tfinal,
                                    save_initial_solution = true,
                                    save_final_solution = true,
                                    solution_variables = cons2prim)

stepsize_callback = StepsizeCallback(cfl = 0.1)

visualization = VisualizationCallback(interval = 200,
                                      solution_variables = cons2prim,
                                      variable_names = "scalar",
                                      plot_data_creator = PlotData1D,
                                      show_mesh = false,
                                      plot_creator = Trixi.save_plot,
                                      title = "SEC+CC composite wave")

callbacks = CallbackSet(summary_callback, analysis_callback, save_solution,
                        stepsize_callback, alive_callback, visualization)

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1.0, ode_default_options()..., callback = callbacks)

save_cweights_stats_1d(semi, joinpath(@__DIR__, "out", "cweights_stats.txt"))
