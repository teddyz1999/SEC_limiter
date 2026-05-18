@muladd begin

using Printf  # For formatted output in debug prints


"""
IndicatorModalEnergySubcell for subcell limiters: modal energy + oscillation detection.
"""


struct IndicatorModalEnergySubcell{RealT <: Real, Variable, Cache} <: AbstractIndicator
    s::RealT
    samples::Int
    alpha_elem_threshold::RealT
    variable::Variable
    cache::Cache
    smooth_iters::Int
    smooth_lambda::RealT
    alpha_min_internal::RealT
    lowpass_degree::Int
    oscillation_mode::Symbol
    c2_weight::RealT
    refresh_interval::Int
end


function create_cache(::Type{IndicatorModalEnergySubcell}, equations::AbstractEquations{1},
                      basis::LobattoLegendreBasis)
    alpha_elem = Vector{real(basis)}()
    alpha_interfaces = Vector{Vector{real(basis)}}()
    omega_subcells = Vector{Vector{real(basis)}}()
    node_values = Vector{Vector{real(basis)}}()

    A = Array{real(basis), ndims(equations)}
    indicator_work = A(undef, nnodes(basis))
    modal_work = A(undef, nnodes(basis))

    Np = nnodes(basis)
    RealT = real(basis)
    nodes = basis.nodes
    
    
    phi_nodes = Matrix{RealT}(undef, Np, Np)
    @inbounds for j in 1:Np
        vals = _legendre_values_normalized_1d(RealT, Np - 1, nodes[j])
        for i in 1:Np
            phi_nodes[i, j] = vals[i]
        end
    end
    
    phi_mid   = Matrix{RealT}(undef, Np, Np - 1)
    @inbounds for m in 1:(Np - 1)
        xi_c = (nodes[m] + nodes[m + 1]) * RealT(0.5)
        vals = _legendre_values_normalized_1d(RealT, Np - 1, xi_c)
        for i in 1:Np
            phi_mid[i, m] = vals[i]
        end
    end

    ja_lin_work = Vector{RealT}()
    segments_left_work = Vector{Int}()
    segments_right_work = Vector{Int}()

    N = Np - 1
    M = Np
    n_quad = 3
    
    gl_nodes = Vector{RealT}(undef, n_quad)
    gl_weights = Vector{RealT}(undef, n_quad)
    _gauss_legendre_nodes_weights!(gl_nodes, gl_weights, n_quad)
    
    lobatto_weights = basis.weights
    
    subcell_boundaries_1d = Vector{RealT}(undef, Np + 1)
    subcell_boundaries_1d[1] = -one(RealT)
    @inbounds for m in 1:Np
        subcell_boundaries_1d[m + 1] = subcell_boundaries_1d[m] + lobatto_weights[m]
    end
    
    subcell_centers_1d = Vector{RealT}(undef, M)
    subcell_scales_1d = Vector{RealT}(undef, M)
    
    @inbounds for m in 1:M
        ξ_left = subcell_boundaries_1d[m]
        ξ_right = subcell_boundaries_1d[m + 1]
        subcell_centers_1d[m] = (ξ_left + ξ_right) * RealT(0.5)
        subcell_scales_1d[m] = lobatto_weights[m] * RealT(0.5)
    end
    
    dP_subcell = Array{RealT, 3}(undef, M, n_quad, Np)
    ddP_subcell = Array{RealT, 3}(undef, M, n_quad, Np)
        
    @inbounds for m in 1:M
        ξ_center = subcell_centers_1d[m]
        ξ_scale = subcell_scales_1d[m]
        
        for q in 1:n_quad
            s_q = gl_nodes[q]
            ξ_q = ξ_center + ξ_scale * s_q
                
            P_vals = Vector{RealT}(undef, N+1)
            dP_vals = Vector{RealT}(undef, N+1)
            ddP_vals = Vector{RealT}(undef, N+1)
            
            P_vals[1] = one(RealT)
            dP_vals[1] = zero(RealT)
            ddP_vals[1] = zero(RealT)
            
            if N >= 1
                P_vals[2] = ξ_q
                dP_vals[2] = one(RealT)
                ddP_vals[2] = zero(RealT)
            end
            
            for k in 2:N
                P_vals[k+1] = ((2k - 1) * ξ_q * P_vals[k] - (k - 1) * P_vals[k-1]) / k
                dP_vals[k+1] = ((2k - 1) * (P_vals[k] + ξ_q * dP_vals[k]) - (k - 1) * dP_vals[k-1]) / k
                ddP_vals[k+1] = ((2k - 1) * (2 * dP_vals[k] + ξ_q * ddP_vals[k]) - (k - 1) * ddP_vals[k-1]) / k
            end
            
            for k in 0:N
                norm = sqrt(RealT(k) + RealT(0.5))
                dP_subcell[m, q, k+1] = norm * dP_vals[k+1]
                ddP_subcell[m, q, k+1] = norm * ddP_vals[k+1]
            end
        end
    end

    return (; alpha_elem, alpha_interfaces, omega_subcells, node_values, indicator_work, modal_work,
            phi_nodes, phi_mid, ja_lin_work, segments_left_work, segments_right_work,
            gl_nodes, gl_weights, dP_subcell, ddP_subcell,
            subcell_centers_1d, subcell_scales_1d, subcell_boundaries_1d)
end

function create_cache(typ::Type{IndicatorModalEnergySubcell}, semi::AbstractSemidiscretization)
    create_cache(typ, mesh_equations_solver_cache(semi)...)
end

function IndicatorModalEnergySubcell(equations::AbstractEquations, basis;
                                     s = log((1 - 1.0e-4) / 1.0e-4),
                                     samples::Int = 8,
                                     alpha_elem_threshold = 0.0,
                                     variable,
                                     smooth_iters::Int = 0,
                                     smooth_lambda = 0.5,
                                     alpha_min_internal = 0.0,
                                     lowpass_degree::Int = -1,
                                     oscillation_mode::Symbol = :modal_residual,
                                     c2_weight = 1.0,
                                     refresh_interval::Int = 1)
    cache = create_cache(IndicatorModalEnergySubcell, equations, basis)
    s = convert(real(basis), s)
    thr = convert(real(basis), alpha_elem_threshold)
    lam = convert(real(basis), smooth_lambda)
    αmin = convert(real(basis), alpha_min_internal)
    c2 = convert(real(basis), c2_weight)
    IndicatorModalEnergySubcell{typeof(s), typeof(variable), typeof(cache)}(s, samples,
                                                                            thr,
                                                                            variable,
                                                                            cache,
                                                                            smooth_iters,
                                                                            lam,
                                                                            αmin,
                                                                            lowpass_degree,
                                                                            oscillation_mode,
                                                                            c2,
                                                                            refresh_interval)
end

function IndicatorModalEnergySubcell(semi::AbstractSemidiscretization;
                                     s = log((1 - 1.0e-4) / 1.0e-4),
                                     samples::Int = 8,
                                     alpha_elem_threshold = 0.0,
                                     variable,
                                     smooth_iters::Int = 0,
                                     smooth_lambda = 0.5,
                                     alpha_min_internal = 0.0,
                                     lowpass_degree::Int = -1,
                                     oscillation_mode::Symbol = :modal_residual,
                                     c2_weight = 1.0,
                                     refresh_interval::Int = 1)
    cache = create_cache(IndicatorModalEnergySubcell, semi)
    RealT = real(semi)
    s = convert(RealT, s)
    thr = convert(RealT, alpha_elem_threshold)
    lam = convert(RealT, smooth_lambda)
    αmin = convert(RealT, alpha_min_internal)
    c2 = convert(RealT, c2_weight)
    IndicatorModalEnergySubcell{typeof(s), typeof(variable), typeof(cache)}(s, samples,
                                                                            thr,
                                                                            variable,
                                                                            cache,
                                                                            smooth_iters,
                                                                            lam,
                                                                            αmin,
                                                                            lowpass_degree,
                                                                            oscillation_mode,
                                                                            c2,
                                                                            refresh_interval)
end

function Base.show(io::IO, ind::IndicatorModalEnergySubcell)
    print(io, "IndicatorModalEnergySubcell(")
    print(io, ind.variable)
    print(io, ", s=", ind.s)
    print(io, ", samples=", ind.samples)
    print(io, ", alpha_elem_threshold=", ind.alpha_elem_threshold)
    print(io, ", smooth_iters=", ind.smooth_iters)
    print(io, ", smooth_lambda=", ind.smooth_lambda)
    print(io, ", alpha_min_internal=", ind.alpha_min_internal)
    print(io, ", lowpass_degree=", ind.lowpass_degree)
    print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", ind::IndicatorModalEnergySubcell)
    setup = [
        "indicator variable" => ind.variable,
        "logistic steepness s" => ind.s,
        "subcell samples" => ind.samples,
    ]
    summary_box(io, "IndicatorModalEnergySubcell", setup)
end



function _gauss_legendre_nodes_weights!(nodes::AbstractVector{T}, weights::AbstractVector{T}, n::Int) where {T}
    m = div(n + 1, 2)
    @inbounds for i in 1:m
        x = cos(T(π) * (i - T(0.25)) / (n + T(0.5)))
        for _ in 1:50
            P_im1 = one(T)
            P_i = x
            for k in 2:n
                P_ip1 = ((2k - 1) * x * P_i - (k - 1) * P_im1) / k
                P_im1 = P_i
                P_i = P_ip1
            end
            P_n = P_i
            dP_n = n * (x * P_n - P_im1) / (x * x - one(T))
            dx = -P_n / dP_n
            x += dx
            if abs(dx) < eps(T) * 10
                break
            end
        end
        P_im1 = one(T)
        P_i = x
        for k in 2:n
            P_ip1 = ((2k - 1) * x * P_i - (k - 1) * P_im1) / k
            P_im1 = P_i
            P_i = P_ip1
        end
        dP_n = n * (x * P_i - P_im1) / (x * x - one(T))
        w = T(2) / ((one(T) - x * x) * dP_n * dP_n)
        nodes[i] = -x
        nodes[n + 1 - i] = x
        weights[i] = w
        weights[n + 1 - i] = w
    end
    return nothing
end

@inline function _legendre_derivs_normalized_1d_cached(modal::AbstractVector{T},
                                                        P::AbstractVector{T}, 
                                                        dP::AbstractVector{T}, 
                                                        ddP::AbstractVector{T}) where {T}
    
    Np = length(modal)
    N = Np - 1
    
    u_prime = zero(T)
    u_double = zero(T)
    
    @inbounds @simd for k in 0:N
        coef = modal[k + 1]
        u_prime += coef * dP[k + 1]
        u_double += coef * ddP[k + 1]
    end
    
    return u_prime, u_double
end


@inline function _legendre_derivs_normalized_2d_cached(modal::AbstractMatrix{T},
                                                        Px::AbstractVector{T}, dPx::AbstractVector{T}, ddPx::AbstractVector{T},
                                                        Py::AbstractVector{T}, dPy::AbstractVector{T}, ddPy::AbstractVector{T}) where {T}
    
    Np = size(modal, 1)
    N_x = Np - 1
    N_y = Np - 1
    
    u_xi = zero(T)
    u_eta = zero(T)
    u_xixi = zero(T)
    u_etaeta = zero(T)
    u_xieta = zero(T)
    
    @inbounds for l in 0:N_y
        Py_l = Py[l + 1]
        dPy_l = dPy[l + 1]
        
        ddPy_l_term = zero(T)
        
        @simd for k in 0:N_x
            coef = modal[k + 1, l + 1]
            Px_k = Px[k + 1]
            dPx_k = dPx[k + 1]
            ddPx_k = ddPx[k + 1]
            
            u_xi += coef * dPx_k * Py_l
            
            u_eta += coef * Px_k * dPy_l
            
            u_xixi += coef * ddPx_k * Py_l
            
            u_xieta += coef * dPx_k * dPy_l
            
            ddPy_l_term += coef * Px_k
        end
        
        u_etaeta += ddPy_l_term * ddPy[l + 1]
    end
    
    return u_xi, u_eta, u_xixi, u_etaeta, u_xieta
end


@inline function _logistic_alpha(energy, s_over_threshold, threshold)
    α = inv(one(energy) + exp(-s_over_threshold * (energy - threshold)))
    return clamp(α, zero(α), one(α))
end

@inline function _eval_modal_legendre(modal::AbstractVector{T}, xi) where {T}
    Np = length(modal)
    N = Np - 1
    xT = convert(T, xi)
    P_im1 = one(T)
    s = modal[1] * (P_im1 * sqrt(T(0.5)))
    if N == 0
        return s
    end
    P_i = xT
    s += modal[2] * (P_i * sqrt(T(1.5)))
    for n in 2:N
        P_ip1 = ((2n - 1) * xT * P_i - (n - 1) * P_im1) / n
        s += modal[n + 1] * (P_ip1 * sqrt(T(n) + T(0.5)))
        P_im1, P_i = P_i, P_ip1
    end
    return s
end


@inline function _legendre_values_normalized_1d(::Type{T}, N::Int, x) where {T}
    vals = Vector{T}(undef, N + 1)
    xT = convert(T, x)
    P_im1 = one(T)
    vals[1] = P_im1 * sqrt(T(0.5))
    if N == 0
        return vals
    end
    P_i = xT
    vals[2] = P_i * sqrt(T(1.5))
    for n in 2:N
        P_ip1 = ((2n - 1) * xT * P_i - (n - 1) * P_im1) / n
        vals[n + 1] = P_ip1 * sqrt(T(n) + T(0.5))
        P_im1, P_i = P_i, P_ip1
    end
    return vals
end

@inline function _eval_modal_legendre_highpass(modal::AbstractVector{T}, xi, m_lp::Int) where {T}
    Np = length(modal)
    N = Np - 1
    m_use = max(-1, min(m_lp, N))
    if m_use >= N
        return zero(T)
    end
    xT = convert(T, xi)
    P_im1 = one(T)
    s = (0 <= m_use) ? zero(T) : modal[1] * (P_im1 * sqrt(T(0.5)))
    if N == 0
        return s
    end
    P_i = xT
    s += (1 <= m_use) ? zero(T) : modal[2] * (P_i * sqrt(T(1.5)))
    for n in 2:N
        P_ip1 = ((2n - 1) * xT * P_i - (n - 1) * P_im1) / n
        if n > m_use
            s += modal[n + 1] * (P_ip1 * sqrt(T(n) + T(0.5)))
        end
        P_im1, P_i = P_i, P_ip1
    end
    return s
end

function _compute_JA_lin_and_segments!(JA_lin::AbstractVector{T}, segL::Vector{Int}, segR::Vector{Int},
                                       modal::AbstractVector{T}, nsamples::Int, m_lp_in::Int) where {T}
    ns = max(11, nsamples)
    if length(JA_lin) != ns
        resize!(JA_lin, ns)
    end
    N = length(modal) - 1
    m_lp = m_lp_in < 0 ? fld(N, 2) : clamp(m_lp_in, 0, N)

    mx = zero(T)
    @inbounds for i in 1:ns
        xi = -one(T) + (T(2) * (i - 1)) / (ns - 1)
        u  = _eval_modal_legendre(modal, xi)
        uhp = _eval_modal_legendre_highpass(modal, xi, m_lp)
        r = abs(uhp)
        denom = abs(u) + eps(T)
        v = r / denom
        JA_lin[i] = v
        mx = ifelse(v > mx, v, mx)
    end
    if mx <= eps(T)
        fill!(JA_lin, zero(T))
    else
        @inbounds for i in 1:ns
            JA_lin[i] = JA_lin[i] / mx
        end
    end

    empty!(segL); empty!(segR)
    eps_tr = T(1e-12)
    start = 1
    trend = 0
    i0 = 1
    for i in 1:(ns - 1)
        d = JA_lin[i + 1] - JA_lin[i]
        if abs(d) > eps_tr
            trend = ifelse(d > 0, 1, -1)
            i0 = i + 1
            break
        end
    end
    i = i0
    while i <= ns - 1
        d = JA_lin[i + 1] - JA_lin[i]
        sgn = (abs(d) > eps_tr) ? (d > 0 ? 1 : -1) : trend
        if trend != 0 && sgn != trend
            push!(segL, start); push!(segR, i)
            start = i
            trend = sgn
        else
            trend = sgn
        end
        i += 1
    end
    push!(segL, start); push!(segR, ns)
    return nothing
end

function _segment_max_at_nodes!(out_vals::AbstractVector{T}, JA_lin::AbstractVector{T},
                                segL::Vector{Int}, segR::Vector{Int},
                                lobatto_nodes::AbstractVector, nsamples::Int) where {T}
    ns = length(JA_lin)
    @inbounds for j in 1:length(lobatto_nodes)
        xi = lobatto_nodes[j]
        idx = Int(round(((xi + one(T)) * (nsamples - 1)) * T(0.5))) + 1
        idx = clamp(idx, 1, ns)
        seg_idx = 1
        for s in 1:length(segL)
            a = segL[s]; b = segR[s]
            if idx >= a && idx <= b
                seg_idx = s
                break
            end
        end
        a = segL[seg_idx]; b = segR[seg_idx]
        ymax = zero(T)
        for i in a:b
            v = JA_lin[i]
            ymax = ifelse(v > ymax, v, ymax)
        end
        out_vals[j] = ymax
    end
    return nothing
end

function _compute_subcell_oscillation_derivative!(Ω::AbstractVector{T}, modal::AbstractVector{T},
                                                   subcell_scales::AbstractVector{T}, c2::T,
                                                   gl_weights::AbstractVector{T},
                                                   dP_subcell::Array{T,3}, ddP_subcell::Array{T,3}) where {T}
    Np = length(modal)
    N = Np - 1
    M = Np
    n_quad = length(gl_weights)
    
    @inbounds for m in 1:M
        ξ_scale = subcell_scales[m]
        Δξ = T(2) * ξ_scale
        Δξ_sq = Δξ * Δξ
        
        sum_total = zero(T)
        for q in 1:n_quad
            @views dP_q = dP_subcell[m, q, :]
            @views ddP_q = ddP_subcell[m, q, :]
            
            u_prime, u_double = _legendre_derivs_normalized_1d_cached(modal, dP_q, dP_q, ddP_q)
            
            integrand = u_prime * u_prime + c2 * Δξ_sq * u_double * u_double
            
            sum_total += gl_weights[q] * integrand
        end
        
        integral_result = ξ_scale * sum_total
        ρ_m = integral_result / Δξ
        Ω[m] = ρ_m
    end
    
    β_max = zero(T)
    @inbounds for m in 1:M
        v = Ω[m]
        β_max = ifelse(v > β_max, v, β_max)
    end
    if β_max <= eps(T)
        fill!(Ω, zero(T))
    else
        @inbounds for m in 1:M
            Ω[m] = Ω[m] / β_max
        end
    end
    
    return nothing
end

function _compute_subcell_oscillation_derivative_2d!(Ω::AbstractMatrix{T}, modal::AbstractMatrix{T},
                                                      c2::T, w_prod::AbstractMatrix{T},
                                                      c2_h2_subcell::AbstractMatrix{T},
                                                      P_1d::AbstractMatrix{T}, dP_1d::AbstractMatrix{T},
                                                      ddP_1d::AbstractMatrix{T}) where {T}
    Np = size(modal, 1)
    N = Np - 1
    M = Np
    n_quad = size(w_prod, 1)

    @inbounds for jcell in 1:M
        for icell in 1:M
            c2h2 = c2 * c2_h2_subcell[icell, jcell]
            sum_total = zero(T)

            for qx in 1:n_quad
                idx_x = (icell - 1) * n_quad + qx

                for qy in 1:n_quad
                    idx_y = (jcell - 1) * n_quad + qy

                    u_xi = zero(T);      u_eta = zero(T)
                    u_xixi = zero(T);    u_etaeta = zero(T)
                    u_xieta = zero(T)

                    for l in 0:N
                        Py_l   = P_1d[idx_y, l + 1]
                        dPy_l  = dP_1d[idx_y, l + 1]
                        ddPy_l = ddP_1d[idx_y, l + 1]

                        A_l = zero(T)
                        B_l = zero(T)
                        C_l = zero(T)
                        @simd for k in 0:N
                            coef = modal[k + 1, l + 1]
                            A_l += coef * dP_1d[idx_x, k + 1]
                            B_l += coef * P_1d[idx_x, k + 1]
                            C_l += coef * ddP_1d[idx_x, k + 1]
                        end

                        u_xi     += A_l * Py_l
                        u_eta    += B_l * dPy_l
                        u_xixi   += C_l * Py_l
                        u_xieta  += A_l * dPy_l
                        u_etaeta += B_l * ddPy_l
                    end

                    integrand = u_xi * u_xi + u_eta * u_eta +
                                c2h2 * (u_xixi * u_xixi + u_etaeta * u_etaeta + u_xieta * u_xieta)
                    sum_total += w_prod[qx, qy] * integrand
                end
            end

            Ω[icell, jcell] = sum_total * T(0.25)
        end
    end

    β_max = maximum(Ω)
    if β_max > eps(T)
        Ω .*= inv(β_max)
    else
        fill!(Ω, zero(T))
    end

    return nothing
end



function (indicator::IndicatorModalEnergySubcell)(u, mesh, equations, dg::DGSEM, cache;
                                                  kwargs...)
    @unpack s, samples, alpha_elem_threshold, variable = indicator
    @unpack smooth_iters, smooth_lambda, alpha_min_internal = indicator
    @unpack oscillation_mode, c2_weight = indicator
    @unpack alpha_elem, alpha_interfaces, omega_subcells, node_values, indicator_work, modal_work,
            ja_lin_work, segments_left_work, segments_right_work, gl_nodes, gl_weights,
            dP_subcell, ddP_subcell, subcell_centers_1d, subcell_scales_1d = indicator.cache
    m_lp_param = indicator.lowpass_degree
    
    
    should_print_1d = false

    nelems = nelements(dg, cache)
    Np = nnodes(dg)

    RealT = real(dg)
    threshold = convert(RealT, 0.5f0) * 10^(convert(RealT, -1.8) * Np^convert(RealT, 0.25))
    s_over_threshold = s / threshold

    resize!(alpha_elem, nelems)
    resize!(alpha_interfaces, nelems)

    if length(indicator_work) != Np
        resize!(indicator_work, Np)
    end
    if length(modal_work) != Np
        resize!(modal_work, Np)
    end
    indicator_vec = indicator_work
    modal_vec = modal_work

    V_inv = dg.basis.inverse_vandermonde_legendre
    lobatto_nodes = dg.basis.nodes

    for element in eachelement(dg, cache)
        for i in eachnode(dg)
            u_local = get_node_vars(u, equations, dg, i, element)
            indicator_vec[i] = variable(u_local, equations)
        end

        multiply_scalar_dimensionwise!(modal_vec, V_inv, indicator_vec)

        total = zero(RealT)
        @inbounds for i in 1:Np
            total += modal_vec[i]^2
        end
        total_clip1 = zero(RealT)
        @inbounds for i in 1:(Np - 1)
            total_clip1 += modal_vec[i]^2
        end
        total_clip2 = zero(RealT)
        @inbounds for i in 1:(Np - 2)
            total_clip2 += modal_vec[i]^2
        end

        frac_1 = iszero(total) ? zero(RealT) : (total - total_clip1) / total
        frac_2 = iszero(total_clip1) ? zero(RealT) : (total_clip1 - total_clip2) / total_clip1
        energy = max(frac_1, frac_2)

        α_elem = _logistic_alpha(energy, s_over_threshold, threshold)
        alpha_elem[element] = α_elem

        α_if = Vector{RealT}(undef, Np + 1)
        if α_elem < alpha_elem_threshold
            @inbounds for k in 1:(Np + 1)
                α_if[k] = zero(RealT)
            end
            Ω = Vector{RealT}(undef, 0)
            φ_nodes = Vector{RealT}(undef, Np)
            @inbounds for j in 1:Np
                φ_nodes[j] = zero(RealT)
            end
        else
             if oscillation_mode == :derivative_integral
                 M = Np
                 Ω = Vector{RealT}(undef, M)
                 _compute_subcell_oscillation_derivative!(Ω, modal_vec, subcell_scales_1d,
                                                          c2_weight, gl_weights, dP_subcell, ddP_subcell)
                 
                 if should_print_1d
                     if !@isdefined(_trixi_debug_elem_count_1d)
                         global _trixi_debug_elem_count_1d = 0
                     end
                     global _trixi_debug_elem_count_1d += 1
                     
                     if _trixi_debug_elem_count_1d <= 5  # Only print first 5 problem elements
                         println("Step $_trixi_debug_step_1d, Element $element (1D): α_elem = $(round(α_elem, digits=6))")
                         
                         n_quad_use = length(gl_weights)
                         
                         ρ_1st = Vector{RealT}(undef, M)
                         ρ_2nd = Vector{RealT}(undef, M)
                         
                         @inbounds for m in 1:M
                             ξ_scale = subcell_scales_1d[m]
                             Δξ = RealT(2) * ξ_scale
                             Δξ_sq = Δξ * Δξ
                             
                             sum_1st = zero(RealT)
                             sum_2nd = zero(RealT)
                             for q in 1:n_quad_use
                                 @views dP_q = dP_subcell[m, q, :]
                                 @views ddP_q = ddP_subcell[m, q, :]
                                 u_prime, u_double = _legendre_derivs_normalized_1d_cached(modal_vec, dP_q, dP_q, ddP_q)
                                 
                                 sum_1st += gl_weights[q] * (u_prime * u_prime)
                                 sum_2nd += gl_weights[q] * (u_double * u_double)
                             end
                             
                             ρ_1st[m] = RealT(0.5) * sum_1st
                             ρ_2nd[m] = RealT(0.5) * sum_2nd * c2_weight * Δξ_sq
                         end
                         
                         max_1st = maximum(ρ_1st)
                         max_2nd = maximum(ρ_2nd)
                         if max_1st > eps(RealT)
                             ρ_1st ./= max_1st
                         end
                         if max_2nd > eps(RealT)
                             ρ_2nd ./= max_2nd
                         end
                         
                         print("  1st deriv: ")
                         for m in 1:M
                             if ρ_1st[m] < 0.0001
                                 @printf("%.2e ", ρ_1st[m])
                             else
                                 @printf("%.4f ", ρ_1st[m])
                             end
                         end
                         println()
                         
                         print("  2nd deriv: ")
                         for m in 1:M
                             if ρ_2nd[m] < 0.0001
                                 @printf("%.2e ", ρ_2nd[m])
                             else
                                 @printf("%.4f ", ρ_2nd[m])
                             end
                         end
                         println()
                         
                         print("  Total ρ:   ")
                         for m in 1:M
                             if Ω[m] < 0.0001
                                 @printf("%.2e ", Ω[m])
                             else
                                 @printf("%.4f ", Ω[m])
                             end
                         end
                         println()
                     elseif _trixi_debug_elem_count_1d == 6
                         println("  ... (more problem elements)")
                     end
                 end
                 
                α_if[1] = zero(RealT)
                @inbounds for k in 2:Np
                    il = k - 1
                    ir = k
                    val = (Ω[il] + Ω[ir]) * RealT(0.5)
                    α_if[k] = clamp(α_elem * val, zero(RealT), one(RealT))
                end
                α_if[Np + 1] = zero(RealT)
                
                φ_nodes = Vector{RealT}(undef, Np)
                fill!(φ_nodes, zero(RealT))
            else
                M = Np - 1
                
                _compute_JA_lin_and_segments!(ja_lin_work, segments_left_work, segments_right_work,
                                              modal_vec, samples, m_lp_param)
                φ_nodes = (length(node_values) >= element && isassigned(node_values, element) && !isempty(node_values[element]) && length(node_values[element]) == Np) ? node_values[element] : Vector{RealT}(undef, Np)
                _segment_max_at_nodes!(φ_nodes, ja_lin_work, segments_left_work, segments_right_work,
                                       lobatto_nodes, samples)
                Ω = Vector{RealT}(undef, M)
                @inbounds for m in 1:M
                    Ω[m] = (φ_nodes[m] + φ_nodes[m + 1]) * RealT(0.5)
                end
                
                if should_print_1d
                    if !@isdefined(_trixi_debug_elem_count_1d)
                        global _trixi_debug_elem_count_1d = 0
                    end
                    global _trixi_debug_elem_count_1d += 1
                    
                    if _trixi_debug_elem_count_1d <= 5  # Only print first 5 problem elements
                        println("Step $_trixi_debug_step_1d, Element $element (1D, modal_residual): α_elem = $(round(α_elem, digits=6))")
                        print("  Subcell Ω: ")
                        for m in 1:M
                            if Ω[m] < 0.0001
                                @printf("%.2e ", Ω[m])
                            else
                                @printf("%.4f ", Ω[m])
                            end
                        end
                        println()
                    elseif _trixi_debug_elem_count_1d == 6
                        println("  ... (more problem elements)")
                    end
                end
                
                α_if[1] = zero(RealT)
                @inbounds for k in 2:Np
                    α_if[k] = clamp(α_elem * Ω[k - 1], zero(RealT), one(RealT))
                end
                α_if[Np + 1] = zero(RealT)
            end

            if alpha_min_internal > zero(RealT)
                @inbounds for k in 2:Np
                    α_if[k] = max(α_if[k], alpha_min_internal)
                end
            end
        end

        if element > length(alpha_interfaces)
            resize!(alpha_interfaces, element)
        end
        alpha_interfaces[element] = α_if

        if element > length(omega_subcells)
            resize!(omega_subcells, element)
        end
        omega_subcells[element] = Ω

        if element > length(node_values)
            resize!(node_values, element)
        end
        node_values[element] = φ_nodes
    end

    return alpha_elem
end

"""
    get_alpha_interfaces(indicator::IndicatorModalEnergySubcell, element) -> Vector

Return the cached per-interface alphas for `element` (length `nnodes(dg)+1`).
"""
@inline function get_alpha_interfaces(indicator::IndicatorModalEnergySubcell, element::Integer)
    return indicator.cache.alpha_interfaces[element]
end

"""
    get_alpha_element(indicator::IndicatorModalEnergySubcell, element) -> Real

Return the element-level alpha (modal energy logistic mapping) for `element`.
"""
@inline function get_alpha_element(indicator::IndicatorModalEnergySubcell, element::Integer)
    return indicator.cache.alpha_elem[element]
end

"""
    get_omega_subcells(indicator::IndicatorModalEnergySubcell, element) -> Vector

Return the subcell Ω values (length `nnodes(dg)-1`) for `element`.
"""
@inline function get_omega_subcells(indicator::IndicatorModalEnergySubcell, element::Integer)
    return indicator.cache.omega_subcells[element]
end


function create_cache(::Type{IndicatorModalEnergySubcell}, equations::AbstractEquations{2},
                      basis::LobattoLegendreBasis)
    alpha_elem = Vector{real(basis)}()
    alpha_if_x = Vector{Matrix{real(basis)}}()
    alpha_if_y = Vector{Matrix{real(basis)}}()
    omega_subcells_x = Vector{Matrix{real(basis)}}()
    omega_subcells_y = Vector{Matrix{real(basis)}}()
    alpha_subcells = Vector{Matrix{real(basis)}}()
    node_values = Vector{Matrix{real(basis)}}()

    A = Array{real(basis), ndims(equations)}
    nthreads = max(1, Base.Threads.nthreads())
    indicator_work = [A(undef, nnodes(basis), nnodes(basis)) for _ in 1:nthreads]
    modal_work = [A(undef, nnodes(basis), nnodes(basis)) for _ in 1:nthreads]
    modal_tmp1 = [A(undef, nnodes(basis), nnodes(basis)) for _ in 1:nthreads]
    line_indicator = [Vector{real(basis)}(undef, nnodes(basis)) for _ in 1:nthreads]
    line_modal = [Vector{real(basis)}(undef, nnodes(basis)) for _ in 1:nthreads]

    Np = nnodes(basis)
    RealT = real(basis)
    nodes = basis.nodes
    
    phi_nodes = Matrix{RealT}(undef, Np, Np)
    @inbounds for j in 1:Np
        vals = _legendre_values_normalized_1d(RealT, Np - 1, nodes[j])
        for i in 1:Np
            phi_nodes[i, j] = vals[i]
        end
    end
    
    phi_mid   = Matrix{RealT}(undef, Np, Np - 1)
    @inbounds for m in 1:(Np - 1)
        xc = (nodes[m] + nodes[m + 1]) * RealT(0.5)
        vals = _legendre_values_normalized_1d(RealT, Np - 1, xc)
        for i in 1:Np
            phi_mid[i, m] = vals[i]
        end
    end

    alpha_cell_raw_work = [Array{RealT}(undef, Np, Np) for _ in 1:nthreads]

    hp_nodes_work = [Matrix{RealT}(undef, Np, Np) for _ in 1:nthreads]
    hp_mid_tmp = [Matrix{RealT}(undef, Np - 1, Np) for _ in 1:nthreads]
    hp_mid_work = [Matrix{RealT}(undef, Np - 1, Np - 1) for _ in 1:nthreads]

    empty_mat00 = Matrix{RealT}(undef, 0, 0)

    N = Np - 1
    n_quad = 3
    
    gl_nodes = Vector{RealT}(undef, n_quad)
    gl_weights = Vector{RealT}(undef, n_quad)
    _gauss_legendre_nodes_weights!(gl_nodes, gl_weights, n_quad)
    
    M = Np
    
    lobatto_weights = basis.weights
    
    subcell_boundaries = Vector{RealT}(undef, Np + 1)
    subcell_boundaries[1] = -one(RealT)
    @inbounds for m in 1:Np
        subcell_boundaries[m + 1] = subcell_boundaries[m] + lobatto_weights[m]
    end
    
    subcell_centers = Matrix{RealT}(undef, M, 2)
    subcell_scales = Matrix{RealT}(undef, M, 2)
    subcell_deltas = Matrix{RealT}(undef, M, 2)
    
    @inbounds for m in 1:M
        ξ_left = subcell_boundaries[m]
        ξ_right = subcell_boundaries[m + 1]
        Δξ = lobatto_weights[m]
        subcell_centers[m, 1] = (ξ_left + ξ_right) * RealT(0.5)
        subcell_scales[m, 1] = Δξ * RealT(0.5)
        subcell_deltas[m, 1] = Δξ
        
        η_left = subcell_boundaries[m]
        η_right = subcell_boundaries[m + 1]
        Δη = lobatto_weights[m]
        subcell_centers[m, 2] = (η_left + η_right) * RealT(0.5)
        subcell_scales[m, 2] = Δη * RealT(0.5)
        subcell_deltas[m, 2] = Δη
    end
    
        
    P_1d = Matrix{RealT}(undef, M * n_quad, Np)
    dP_1d = Matrix{RealT}(undef, M * n_quad, Np)
    ddP_1d = Matrix{RealT}(undef, M * n_quad, Np)
    
    @inbounds for m in 1:M
        ξ_center = subcell_centers[m, 1]
        ξ_scale = subcell_scales[m, 1]
        
        for q in 1:n_quad
            s_q = gl_nodes[q]
            ξ_q = ξ_center + ξ_scale * s_q
                
            P_vals = Vector{RealT}(undef, N+1)
            dP_vals = Vector{RealT}(undef, N+1)
            ddP_vals = Vector{RealT}(undef, N+1)
            
            P_vals[1] = one(RealT)
            dP_vals[1] = zero(RealT)
            ddP_vals[1] = zero(RealT)
            
            if N >= 1
                P_vals[2] = ξ_q
                dP_vals[2] = one(RealT)
                ddP_vals[2] = zero(RealT)
            end
            
            for k in 2:N
                P_vals[k+1] = ((2k - 1) * ξ_q * P_vals[k] - (k - 1) * P_vals[k-1]) / k
                dP_vals[k+1] = ((2k - 1) * (P_vals[k] + ξ_q * dP_vals[k]) - (k - 1) * dP_vals[k-1]) / k
                ddP_vals[k+1] = ((2k - 1) * (2 * dP_vals[k] + ξ_q * ddP_vals[k]) - (k - 1) * ddP_vals[k-1]) / k
            end
            
            idx = (m - 1) * n_quad + q
            for k in 0:N
                norm = sqrt(RealT(k) + RealT(0.5))
                P_1d[idx, k+1] = norm * P_vals[k+1]
                dP_1d[idx, k+1] = norm * dP_vals[k+1]
                ddP_1d[idx, k+1] = norm * ddP_vals[k+1]
            end
        end
    end
    
    Px_subcell = Array{RealT, 5}(undef, M, M, n_quad, n_quad, Np)
    dPx_subcell = Array{RealT, 5}(undef, M, M, n_quad, n_quad, Np)
    ddPx_subcell = Array{RealT, 5}(undef, M, M, n_quad, n_quad, Np)
    Py_subcell = Array{RealT, 5}(undef, M, M, n_quad, n_quad, Np)
    dPy_subcell = Array{RealT, 5}(undef, M, M, n_quad, n_quad, Np)
    ddPy_subcell = Array{RealT, 5}(undef, M, M, n_quad, n_quad, Np)
    
    @inbounds for jcell in 1:M
        for icell in 1:M
            for qy in 1:n_quad
                idx_y = (jcell - 1) * n_quad + qy
                for qx in 1:n_quad
                    idx_x = (icell - 1) * n_quad + qx
                    
                    @views Px_subcell[icell, jcell, qx, qy, :] = P_1d[idx_x, :]
                    @views dPx_subcell[icell, jcell, qx, qy, :] = dP_1d[idx_x, :]
                    @views ddPx_subcell[icell, jcell, qx, qy, :] = ddP_1d[idx_x, :]
                    @views Py_subcell[icell, jcell, qx, qy, :] = P_1d[idx_y, :]
                    @views dPy_subcell[icell, jcell, qx, qy, :] = dP_1d[idx_y, :]
                    @views ddPy_subcell[icell, jcell, qx, qy, :] = ddP_1d[idx_y, :]
                end
            end
        end
    end

    c2_h2_subcell = Matrix{RealT}(undef, M, M)
    @inbounds for jcell in 1:M, icell in 1:M
        Δξ = subcell_deltas[icell, 1]
        Δη = subcell_deltas[jcell, 2]
        c2_h2_subcell[icell, jcell] = Δξ * Δη
    end
    w_prod = Matrix{RealT}(undef, n_quad, n_quad)
    @inbounds for qy in 1:n_quad, qx in 1:n_quad
        w_prod[qx, qy] = gl_weights[qx] * gl_weights[qy]
    end

    _nelems_allocated = UInt64[0]
    _indicator_calls = Int[0]

    return (; alpha_elem, alpha_if_x, alpha_if_y, omega_subcells_x, omega_subcells_y,
            alpha_subcells, node_values, indicator_work, modal_work, modal_tmp1, line_indicator, line_modal,
            phi_nodes, phi_mid, alpha_cell_raw_work, hp_nodes_work, hp_mid_tmp, hp_mid_work,
            empty_mat00, gl_nodes, gl_weights,
            Px_subcell, dPx_subcell, ddPx_subcell, Py_subcell, dPy_subcell, ddPy_subcell,
            P_1d, dP_1d, ddP_1d, c2_h2_subcell, w_prod,
            subcell_centers, subcell_scales, subcell_deltas, subcell_boundaries,
            _nelems_allocated, _indicator_calls)
end

function create_cache(typ::Type{IndicatorModalEnergySubcell}, semi::AbstractSemidiscretization,
                      equations::AbstractEquations{2}, dg::DGSEM, cache)
    create_cache(typ, equations, dg.basis)
end

function (indicator::IndicatorModalEnergySubcell)(u::AbstractArray{<:Any, 4},
                                                  mesh, equations::AbstractEquations{2},
                                                  dg::DGSEM, cache; kwargs...)
    @unpack alpha_elem, alpha_if_x, alpha_if_y, omega_subcells_x, omega_subcells_y,
            alpha_subcells, node_values = indicator.cache

    nelems = nelements(dg, cache)
    Np = nnodes(dg)
    RealT = real(dg)

    resize!(alpha_elem, nelems)
    resize!(alpha_if_x, nelems)
    resize!(alpha_if_y, nelems)
    resize!(omega_subcells_x, nelems)
    resize!(omega_subcells_y, nelems)
    resize!(node_values, nelems)
    resize!(alpha_subcells, nelems)

    if indicator.cache._nelems_allocated[1] != nelems
        @inbounds for e in 1:nelems
            if !isassigned(alpha_if_x, e) || size(alpha_if_x[e]) != (Np, Np + 1)
                alpha_if_x[e] = Matrix{RealT}(undef, Np, Np + 1)
            end
            if !isassigned(alpha_if_y, e) || size(alpha_if_y[e]) != (Np, Np + 1)
                alpha_if_y[e] = Matrix{RealT}(undef, Np, Np + 1)
            end
            if !isassigned(omega_subcells_x, e) || size(omega_subcells_x[e]) != (Np, Np)
                omega_subcells_x[e] = Matrix{RealT}(undef, Np, Np)
            end
            if !isassigned(omega_subcells_y, e) || size(omega_subcells_y[e]) != (Np, Np)
                omega_subcells_y[e] = Matrix{RealT}(undef, Np, Np)
            end
            if !isassigned(node_values, e) || size(node_values[e]) != (Np, Np)
                node_values[e] = Matrix{RealT}(undef, Np, Np)
            end
            if !isassigned(alpha_subcells, e) || size(alpha_subcells[e]) != (Np, Np)
                alpha_subcells[e] = Matrix{RealT}(undef, Np, Np)
            end
        end
        indicator.cache._nelems_allocated[1] = nelems
    end

    if indicator.alpha_elem_threshold >= one(real(dg)) && indicator.alpha_min_internal == zero(real(dg))
        @inbounds for e in 1:nelems
            alpha_elem[e] = zero(real(dg))
            fill!(alpha_if_x[e], zero(RealT))
            fill!(alpha_if_y[e], zero(RealT))
            fill!(omega_subcells_x[e], zero(RealT))
            fill!(omega_subcells_y[e], zero(RealT))
            fill!(node_values[e], zero(RealT))
            fill!(alpha_subcells[e], zero(RealT))
        end
        return alpha_elem
    end

    if indicator.refresh_interval > 1
        indicator.cache._indicator_calls[1] += 1
        if mod(indicator.cache._indicator_calls[1], indicator.refresh_interval) != 1
            return alpha_elem  # return cached α without recomputing
        end
    end

    Threads.@threads for element in eachelement(dg, cache)
        _indicator_2d_element_kernel!(element, u, equations, dg, cache, indicator)
    end

    return alpha_elem
end

function _indicator_2d_element_kernel!(element, u, equations, dg, cache, indicator)
    @unpack s, alpha_elem_threshold, variable = indicator
    @unpack alpha_min_internal, oscillation_mode, c2_weight = indicator

    Np = nnodes(dg)
    RealT = real(dg)
    threshold = convert(RealT, 0.5f0) * 10^(convert(RealT, -1.8) * Np^convert(RealT, 0.25))
    s_over_threshold = s / threshold
    V_inv = dg.basis.inverse_vandermonde_legendre

    tid = Base.Threads.threadid()
    ind = indicator.cache.indicator_work[tid]
    modal = indicator.cache.modal_work[tid]
    modal_tmp = indicator.cache.modal_tmp1[tid]
    αcell_raw = indicator.cache.alpha_cell_raw_work[tid]

    @inbounds for j in eachnode(dg), i in eachnode(dg)
        u_local = get_node_vars(u, equations, dg, i, j, element)
        ind[i, j] = variable(u_local, equations)
    end

    multiply_scalar_dimensionwise!(modal, V_inv, ind, modal_tmp)

    total = zero(RealT)
    @inbounds for j in 1:Np, i in 1:Np
        total += modal[i, j]^2
    end
    total_clip1 = zero(RealT)
    @inbounds for j in 1:(Np - 1), i in 1:(Np - 1)
        total_clip1 += modal[i, j]^2
    end
    total_clip2 = zero(RealT)
    @inbounds for j in 1:(Np - 2), i in 1:(Np - 2)
        total_clip2 += modal[i, j]^2
    end
    frac_1 = iszero(total) ? zero(RealT) : (total - total_clip1) / total
    frac_2 = iszero(total_clip1) ? zero(RealT) : (total_clip1 - total_clip2) / total_clip1
    energy = max(frac_1, frac_2)

    α_elem = _logistic_alpha(energy, s_over_threshold, threshold)
    indicator.cache.alpha_elem[element] = α_elem

    αx = indicator.cache.alpha_if_x[element]
    αy = indicator.cache.alpha_if_y[element]
    Ωx = indicator.cache.omega_subcells_x[element]
    Ωy = indicator.cache.omega_subcells_y[element]
    φ = indicator.cache.node_values[element]
    α_sub = indicator.cache.alpha_subcells[element]

    if α_elem < alpha_elem_threshold
        fill!(αx, zero(RealT))
        fill!(αy, zero(RealT))
        fill!(Ωx, zero(RealT))
        fill!(Ωy, zero(RealT))
        fill!(φ, zero(RealT))
        fill!(α_sub, zero(RealT))
    else
        N = Np - 1
        m_lp = indicator.lowpass_degree < 0 ? fld(N, 2) : clamp(indicator.lowpass_degree, 0, N)

        if oscillation_mode == :derivative_integral
                _compute_subcell_oscillation_derivative_2d!(αcell_raw, modal,
                    c2_weight, indicator.cache.w_prod, indicator.cache.c2_h2_subcell,
                    indicator.cache.P_1d, indicator.cache.dP_1d, indicator.cache.ddP_1d)
        else
            @inbounds for j in 1:Np, i in 1:Np
                modal_tmp[i, j] = ((i - 1 > m_lp) || (j - 1 > m_lp)) ? modal[i, j] : zero(RealT)
            end
            LinearAlgebra.mul!(φ, transpose(indicator.cache.phi_nodes), modal_tmp)
            LinearAlgebra.mul!(indicator.cache.hp_nodes_work[tid], φ, indicator.cache.phi_nodes)
            LinearAlgebra.mul!(indicator.cache.hp_mid_tmp[tid], transpose(indicator.cache.phi_mid), modal_tmp)
            LinearAlgebra.mul!(indicator.cache.hp_mid_work[tid], indicator.cache.hp_mid_tmp[tid], indicator.cache.phi_mid)

            r_min = typemax(RealT)
            r_max = zero(RealT)
            hp_nw = indicator.cache.hp_nodes_work[tid]
            hp_mw = indicator.cache.hp_mid_work[tid]
            @inbounds for jsub in 1:N, isub in 1:N
                rmax_loc = abs(hp_mw[isub, jsub])
                v = abs(hp_nw[isub, jsub]);         rmax_loc = ifelse(v > rmax_loc, v, rmax_loc)
                v = abs(hp_nw[isub + 1, jsub]);     rmax_loc = ifelse(v > rmax_loc, v, rmax_loc)
                v = abs(hp_nw[isub, jsub + 1]);     rmax_loc = ifelse(v > rmax_loc, v, rmax_loc)
                v = abs(hp_nw[isub + 1, jsub + 1]); rmax_loc = ifelse(v > rmax_loc, v, rmax_loc)
                αcell_raw[isub, jsub] = rmax_loc
                r_min = ifelse(rmax_loc < r_min, rmax_loc, r_min)
                r_max = ifelse(rmax_loc > r_max, rmax_loc, r_max)
            end
            den = r_max - r_min
            if den <= eps(RealT)
                fill!(αcell_raw, zero(RealT))
            else
                @inbounds for jsub in 1:N, isub in 1:N
                    αcell_raw[isub, jsub] = (αcell_raw[isub, jsub] - r_min) / den
                end
                @inbounds for jsub in 1:Np
                    αcell_raw[Np, jsub] = zero(RealT)
                end
                @inbounds for isub in 1:N
                    αcell_raw[isub, Np] = zero(RealT)
                end
            end
        end
        @inbounds for jsub in 1:Np, isub in 1:Np
            α_sub[isub, jsub] = αcell_raw[isub, jsub]
        end

        @inbounds for jrow in 1:Np
            αx[jrow, 1] = one(RealT)
            for h in 2:Np
                val = (αcell_raw[h - 1, jrow] + αcell_raw[h, jrow]) * RealT(0.5)
                αx[jrow, h] = clamp(α_elem * val, zero(RealT), one(RealT))
            end
            αx[jrow, Np + 1] = one(RealT)
            for m in 1:Np
                Ωx[jrow, m] = αcell_raw[m, jrow]
            end
        end

        @inbounds for icol in 1:Np
            αy[icol, 1] = one(RealT)
            for h in 2:Np
                val = (αcell_raw[icol, h - 1] + αcell_raw[icol, h]) * RealT(0.5)
                αy[icol, h] = clamp(α_elem * val, zero(RealT), one(RealT))
            end
            αy[icol, Np + 1] = one(RealT)
            for m in 1:Np
                Ωy[icol, m] = αcell_raw[icol, m]
            end
        end

        if alpha_min_internal > 0
            @inbounds for row in 1:Np, h in 2:Np
                αx[row, h] = max(αx[row, h], convert(RealT, alpha_min_internal))
            end
            @inbounds for col in 1:Np, h in 2:Np
                αy[col, h] = max(αy[col, h], convert(RealT, alpha_min_internal))
            end
        end
    end

    return nothing
end

"""
    get_alpha_interfaces_x(indicator::IndicatorModalEnergySubcell, element) -> Matrix

Return the cached per-interface alphas along x-lines for `element` (size `Np × (Np+1)`).
"""
@inline function get_alpha_interfaces_x(indicator::IndicatorModalEnergySubcell, element::Integer)
    return indicator.cache.alpha_if_x[element]
end

"""
    get_alpha_interfaces_y(indicator::IndicatorModalEnergySubcell, element) -> Matrix

Return the cached per-interface alphas along y-lines for `element` (size `Np × (Np+1)`).
"""
@inline function get_alpha_interfaces_y(indicator::IndicatorModalEnergySubcell, element::Integer)
    return indicator.cache.alpha_if_y[element]
end

end # @muladd


