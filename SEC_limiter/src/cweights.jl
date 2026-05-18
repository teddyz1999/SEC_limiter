
function build_pairs(Np::Integer)
    L = Int[]; K = Int[]
    sizehint!(L, Np*(Np-1)÷2); sizehint!(K, Np*(Np-1)÷2)
    @inbounds for l in 1:(Np-1), k in (l+1):Np
        push!(L, l); push!(K, k)
    end
    return L, K
end

@inline entropy_potential_explicit(u, dir::Int, equations) = u[1 + dir]

@inline function entropy_potential_explicit(u, dir::Int,
                                            equations::AbstractLinearScalarAdvectionEquation)
    a = equations.advection_velocity[dir]
    return 0.5 * a * u[1]^2
end

function assemble_ab_line(U_line, w_if, Q2, vol_flux_ec, equations; dir::Int=1, psi_mode::Symbol=:explicit)
    Np = length(U_line)
    @assert length(w_if) == Np-1 "w_if must have Np-1 entries for internal interfaces"

    L, K = build_pairs(Np)
    M = length(L)

    w_nodes = Vector{typeof(vol_flux_ec(U_line[1], U_line[2], dir, equations))}(undef, Np)
    @inbounds for j in 1:Np
        w_nodes[j] = cons2entropy(U_line[j], equations)
    end

    dv_if = Vector{eltype(w_nodes)}(undef, Np-1)
    @inbounds for i in 1:(Np-1)
        dv_if[i] = w_nodes[i+1] - w_nodes[i]
    end

    b = zero(eltype(Q2[1]))
    if psi_mode === :explicit
        @inbounds for i in 1:(Np-1)
            psi_jump = entropy_potential_explicit(U_line[i+1], dir, equations) -
                       entropy_potential_explicit(U_line[i], dir, equations)
            b -= w_if[i] * psi_jump
        end
    else  # :ec_identity
        @inbounds for i in 1:(Np-1)
            f_ec_edge = vol_flux_ec(U_line[i], U_line[i+1], dir, equations)
            psi_jump = dot(dv_if[i], f_ec_edge)
            b -= w_if[i] * psi_jump
        end
    end

    a = similar(w_if, eltype(b), M)
    @inbounds for m in 1:M
        l = L[m]; k = K[m]
        f_ec_pair = vol_flux_ec(U_line[l], U_line[k], dir, equations)
        S_pair = Q2[l, k] .* f_ec_pair
        acc = zero(eltype(b))
        for i in l:(k-1)
            acc += w_if[i] * dot(dv_if[i], S_pair)
        end
        a[m] = acc
    end

    return a, b, L, K
end

function assemble_ab_line_from_alpha(U_line, alpha_if, Q2, vol_flux_ec, equations;
                                    dir::Int=1, clamp_box=(0.0, 1.0), psi_mode::Symbol=:explicit)
    Np = length(U_line)
    lenα = length(alpha_if)
    α_used = if lenα == Np-1
        alpha_if
    elseif lenα == Np+1
        @view alpha_if[2:Np]
    else
        throw(ArgumentError("alpha_if must have length Np-1 or Np+1; got $(lenα) for Np=$(Np)"))
    end
    lo, hi = clamp_box
    w_if = 1 .- clamp.(collect(α_used), lo, hi)
    return assemble_ab_line(U_line, w_if, Q2, vol_flux_ec, equations; dir=dir, psi_mode=psi_mode)
end

function solve_c_min_change(a::AbstractVector, b; tol=1e-12)
    M = length(a)
    na2 = sum(abs2, a)
    if na2 <= tol
        return ones(eltype(a), M)
    end
    alpha = (sum(a) + b) / na2
    c = Vector{eltype(a)}(undef, M)
    @inbounds for i in 1:M
        c[i] = 1.0 - alpha * a[i]
    end
    return c
end

function build_projection_matrix(Q2, Np)
    H = Np * (Np - 1) ÷ 2
    N_if = Np - 1

    pair_idx = fill(0, Np, Np)
    m = 0
    @inbounds for l in 1:(Np - 1)
        for k in (l + 1):Np
            m += 1
            pair_idx[l, k] = m
        end
    end

    RealT = eltype(Q2)
    M_mat = zeros(RealT, N_if, H)
    @inbounds for j in 1:N_if
        for k in (j + 1):Np
            for l in 1:j
                M_mat[j, pair_idx[l, k]] = Q2[l, k]
            end
        end
    end

    MMt_inv = inv(M_mat * M_mat')
    MtMMtinvM = M_mat' * MMt_inv * M_mat
    P = Matrix{RealT}(undef, H, H)
    @inbounds for i in 1:H
        for j in 1:H
            P[i, j] = -MtMMtinvM[i, j]
        end
        P[i, i] += one(RealT)
    end

    return P
end

function solve_c_consistent(a, b, P; tol=1e-12)
    H = length(a)
    Pa = P * a
    aPa = dot(a, Pa)
    s = zero(eltype(a))
    @inbounds for i in 1:H
        s += a[i]
    end
    s += b

    na2 = sum(abs2, a)

    if abs(aPa) <= tol
        return ones(eltype(a), H)
    end

    lambda = s / aPa
    c = Vector{eltype(a)}(undef, H)
    @inbounds for i in 1:H
        c[i] = one(eltype(a)) - lambda * Pa[i]
    end

    return c
end
