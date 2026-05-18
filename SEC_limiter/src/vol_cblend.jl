
struct VolumeIntegralClosedFormSubcellBlendC{FluxDG, FluxFV, Indicator} <: Trixi.AbstractVolumeIntegral
    volume_flux_dg::FluxDG
    volume_flux_fv::FluxFV
    indicator::Indicator
    use_consistency::Bool
    psi_mode::Symbol
    save_c::Bool
end

function VolumeIntegralClosedFormSubcellBlendC(volume_flux_dg, volume_flux_fv, indicator;
                                               use_consistency::Bool=false,
                                               psi_mode::Symbol=:explicit,
                                               save_c::Bool=false)
    VolumeIntegralClosedFormSubcellBlendC(volume_flux_dg, volume_flux_fv, indicator, use_consistency, psi_mode, save_c)
end

function create_cache(mesh::Union{Trixi.TreeMesh{1}, Trixi.StructuredMesh{1}}, equations,
                      vi::VolumeIntegralClosedFormSubcellBlendC, dg::Trixi.DG, uEltype)
    Np = Trixi.nnodes(dg)
    RealT = eltype(dg.basis.weights)
    entries = NamedTuple()

    if vi.use_consistency
        D = dg.basis.derivative_matrix
        w = dg.basis.weights
        Q2_tmp = Matrix{RealT}(undef, Np, Np)
        @inbounds for l in 1:Np, k in 1:Np
            Q2_tmp[l, k] = 2 * w[l] * D[l, k]
        end
        P_mat = build_projection_matrix(Q2_tmp, Np)
        entries = (; P_consistency = P_mat)
        @info "SEC: consistency constraint enabled (1D), P matrix ($(size(P_mat))) precomputed"
        display(P_mat)
    end

    if vi.save_c
        cstore = Vector{Vector{RealT}}(undef, 0)
        c_path = Vector{Int}(undef, 0)
        c_r = Vector{RealT}(undef, 0)
        c_info = (; cweights_store = cstore, cweights_path = c_path, cweights_r = c_r)
        entries = isempty(entries) ? c_info : merge(entries, c_info)
    end

    return entries
end

@inline function _build_pair_index(Np::Int)
    idx = fill(0, Np, Np)
    m = 0
    @inbounds for l in 1:(Np-1), k in (l+1):Np
        m += 1; idx[l, k] = m
    end
    return idx
end

function Trixi.calc_volume_integral!(du, u,
                                     mesh::Union{Trixi.TreeMesh{1}, Trixi.StructuredMesh{1}},
                                     nonconservative_terms::Trixi.False, equations,
                                     volume_integral::VolumeIntegralClosedFormSubcellBlendC,
                                     dg::Trixi.DGSEM, cache)
    Np = Trixi.nnodes(dg)
    D = dg.basis.derivative_matrix
    w = dg.basis.weights
    inverse_weights = dg.basis.inverse_weights

    Q2 = Matrix{eltype(w)}(undef, Np, Np)
    @inbounds for l in 1:Np, k in 1:Np
        Q2[l, k] = 2 * w[l] * D[l, k]
    end

    vol_flux_dg = volume_integral.volume_flux_dg
    vol_flux_fv = volume_integral.volume_flux_fv
    nvars = Trixi.nvariables(equations)

    _ = volume_integral.indicator(u, mesh, equations, dg, cache)
    pair_idx = _build_pair_index(Np)
    P_consistency = volume_integral.use_consistency && haskey(cache, :P_consistency) ? cache.P_consistency : nothing

    if volume_integral.save_c
        ne = Trixi.nelements(dg, cache)
        cstore = cache.cweights_store
        cpath = cache.cweights_path
        cr = cache.cweights_r
        if length(cstore) < ne; resize!(cstore, ne); end
        if length(cpath) < ne; resize!(cpath, ne); end
        if length(cr) < ne; resize!(cr, ne); end
    end

    @trixi_timeit Trixi.timer() "volume integral (closed-form c-blend)" begin
        @threaded for element in Trixi.eachelement(dg, cache)
            local alpha_interfaces_element
            alpha_store = volume_integral.indicator.cache.alpha_interfaces
            if element <= length(alpha_store) && Base.isassigned(alpha_store, element)
                alpha_interfaces_element = alpha_store[element]
            else
                alpha_interfaces_element = nothing
            end

            U_line = Vector{typeof(Trixi.get_node_vars(u, equations, dg, 1, 1))}(undef, Np)
            @inbounds for j in 1:Np
                U_line[j] = Trixi.get_node_vars(u, equations, dg, j, element)
            end

            c_path_step = 0
            if alpha_interfaces_element === nothing ||
               (length(alpha_interfaces_element) >= Np &&
                all(x -> x == zero(eltype(alpha_interfaces_element)), @view(alpha_interfaces_element[2:Np])))
                c_vec = ones(eltype(w), (Np * (Np - 1)) ÷ 2)
                c_path_step = (alpha_interfaces_element === nothing) ? 1 : 2
                r = zero(eltype(w))
            else
                a, b, _, _ = assemble_ab_line_from_alpha(U_line, alpha_interfaces_element,
                                                         Q2, vol_flux_dg, equations; dir=1, psi_mode=volume_integral.psi_mode)
                r = zero(eltype(a))
                @inbounds for kk in 1:length(a); r += a[kk]; end
                r += b
                tol = oftype(r, 1e-14)
                if r > tol
                    c_vec = if P_consistency !== nothing
                        solve_c_consistent(a, b, P_consistency)
                    else
                        solve_c_min_change(a, b)
                    end
                    c_path_step = 4
                else
                    c_vec = ones(eltype(w), (Np * (Np - 1)) ÷ 2)
                    c_path_step = 3
                end
            end

            if volume_integral.save_c
                cache.cweights_path[element] = c_path_step
                cache.cweights_r[element] = r
                cache.cweights_store[element] = copy(c_vec)
            end

            barf_dg_c = zeros(eltype(u), nvars, Np - 1)
            barf_fv   = zeros(eltype(u), nvars, Np - 1)

            @inbounds for j in 1:(Np - 1)
                for k in (j + 1):Np
                    uk = U_line[k]
                    for l in 1:j
                        ul = U_line[l]
                        flux = vol_flux_dg(ul, uk, 1, equations)
                        coef = Q2[l, k]
                        m = pair_idx[l, k]
                        scale = c_vec[m]
                        for v in Trixi.eachvariable(equations)
                            barf_dg_c[v, j] += (coef * scale) * flux[v]
                        end
                    end
                end
            end

            @inbounds for j in 1:(Np - 1)
                ul = U_line[j]; ur = U_line[j + 1]
                flux = vol_flux_fv(ul, ur, 1, equations)
                for v in Trixi.eachvariable(equations)
                    barf_fv[v, j] = flux[v]
                end
            end

            @inbounds begin
                let j = 1
                    local α = 0.0
                    if alpha_interfaces_element !== nothing && length(alpha_interfaces_element) >= 2
                        α = alpha_interfaces_element[j + 1]
                    end
                    local invw = inverse_weights[1]
                    for v in Trixi.eachvariable(equations)
                        local barf_mix = (1 - α) * barf_dg_c[v, j] + α * barf_fv[v, j]
                        du[v, 1, element] += invw * barf_mix
                    end
                end
                for i in 2:(Np - 1)
                    local αL = 0.0; local αR = 0.0
                    if alpha_interfaces_element !== nothing
                        if length(alpha_interfaces_element) >= i; αL = alpha_interfaces_element[i]; end
                        if length(alpha_interfaces_element) >= i + 1; αR = alpha_interfaces_element[i + 1]; end
                    end
                    local invw = inverse_weights[i]
                    for v in Trixi.eachvariable(equations)
                        local barf_mix_R = (1 - αR) * barf_dg_c[v, i]     + αR * barf_fv[v, i]
                        local barf_mix_L = (1 - αL) * barf_dg_c[v, i - 1] + αL * barf_fv[v, i - 1]
                        du[v, i, element] += invw * (barf_mix_R - barf_mix_L)
                    end
                end
                let j = Np - 1
                    local α = 0.0
                    if alpha_interfaces_element !== nothing && length(alpha_interfaces_element) >= Np
                        α = alpha_interfaces_element[Np]
                    end
                    local invw = inverse_weights[Np]
                    for v in Trixi.eachvariable(equations)
                        local barf_mix = (1 - α) * barf_dg_c[v, j] + α * barf_fv[v, j]
                        du[v, Np, element] += invw * (-barf_mix)
                    end
                end
            end
        end
    end
    return nothing
end

struct VolumeIntegralClosedFormSubcellBlendC2D{FluxDG, FluxFV, Indicator} <: Trixi.AbstractVolumeIntegral
    volume_flux_dg::FluxDG
    volume_flux_fv::FluxFV
    indicator::Indicator
    use_consistency::Bool
    psi_mode::Symbol
end

function VolumeIntegralClosedFormSubcellBlendC2D(volume_flux_dg, volume_flux_fv, indicator;
                                                  use_consistency::Bool=false,
                                                  psi_mode::Symbol=:explicit)
    VolumeIntegralClosedFormSubcellBlendC2D(volume_flux_dg, volume_flux_fv, indicator, use_consistency, psi_mode)
end

function create_cache(mesh::Trixi.TreeMesh{2}, equations,
                      vi::VolumeIntegralClosedFormSubcellBlendC2D, dg::Trixi.DG, uEltype)
    Np = Trixi.nnodes(dg)
    nvars = Trixi.nvariables(equations)
    D = dg.basis.derivative_matrix; w = dg.basis.weights
    Q2 = Matrix{eltype(w)}(undef, Np, Np)
    @inbounds for l in 1:Np, k in 1:Np; Q2[l, k] = 2 * w[l] * D[l, k]; end
    pair_idx = _build_pair_index(Np)

    nthreads = Base.Threads.nthreads()
    buffers = Vector{NTuple{4, Array{uEltype, 3}}}(undef, nthreads)
    for t in 1:nthreads
        dim = (nvars, Np, Np - 1)
        b1d = Array{uEltype}(undef, dim...); b2d = Array{uEltype}(undef, dim...)
        b1f = Array{uEltype}(undef, dim...); b2f = Array{uEltype}(undef, dim...)
        fill!(b1d, 0); fill!(b2d, 0); fill!(b1f, 0); fill!(b2f, 0)
        buffers[t] = (b1d, b2d, b1f, b2f)
    end

    M = (Np * (Np - 1)) ÷ 2
    c_ones_threads = [fill(one(eltype(w)), M) for _ in 1:nthreads]
    Lp_cblend2d, Kp_cblend2d = build_pairs(Np)

    line_bufs = [(
        U_line_row = Vector{SVector{nvars, uEltype}}(undef, Np),
        U_line_col = Vector{SVector{nvars, uEltype}}(undef, Np),
    ) for _ in 1:nthreads]

    P_consistency = vi.use_consistency ? build_projection_matrix(Q2, Np) : nothing
    if P_consistency !== nothing
        @info "SEC: consistency constraint enabled (2D), P matrix ($(size(P_consistency))) precomputed"
        display(P_consistency)
    end

    return (; Q2_cblend2d = Q2, pair_idx_cblend2d = pair_idx,
             buffers_cblend2d = buffers, c_ones_cblend2d = c_ones_threads,
             Lp_cblend2d = Lp_cblend2d, Kp_cblend2d = Kp_cblend2d,
             line_bufs_cblend2d = line_bufs, P_consistency_cblend2d = P_consistency)
end

function create_cache(mesh::Trixi.P4estMesh{2}, equations,
                      vi::VolumeIntegralClosedFormSubcellBlendC2D, dg::Trixi.DG, uEltype)
    Np = Trixi.nnodes(dg)
    nvars = Trixi.nvariables(equations)
    D = dg.basis.derivative_matrix; w = dg.basis.weights
    Q2 = Matrix{eltype(w)}(undef, Np, Np)
    @inbounds for l in 1:Np, k in 1:Np; Q2[l, k] = 2 * w[l] * D[l, k]; end
    pair_idx = _build_pair_index(Np)

    nthreads = Base.Threads.nthreads()
    buffers = Vector{NTuple{4, Array{uEltype, 3}}}(undef, nthreads)
    for t in 1:nthreads
        b1d = Array{uEltype}(undef, nvars, Np, Np - 1)
        b2d = Array{uEltype}(undef, nvars, Np, Np - 1)
        b1f = Array{uEltype}(undef, nvars, Np, Np - 1)
        b2f = Array{uEltype}(undef, nvars, Np, Np - 1)
        fill!(b1d, 0); fill!(b2d, 0); fill!(b1f, 0); fill!(b2f, 0)
        buffers[t] = (b1d, b2d, b1f, b2f)
    end

    M = (Np * (Np - 1)) ÷ 2
    c_ones_threads = [fill(one(eltype(w)), M) for _ in 1:nthreads]
    Lp_cblend2d, Kp_cblend2d = build_pairs(Np)

    SV = SVector{nvars, uEltype}
    CV = SVector{2, uEltype}
    line_bufs = [(
        U_line_row = Vector{SV}(undef, Np), U_line_col = Vector{SV}(undef, Np),
        v_nodes_buf = Vector{SV}(undef, Np), dv_if_buf = Vector{SV}(undef, Np - 1),
        f_ec_buf = Vector{SV}(undef, M), Ja_line_buf = Vector{CV}(undef, Np),
        w_if_buf = Vector{uEltype}(undef, Np - 1), a_buf = Vector{uEltype}(undef, M),
        fstar1_L = Array{uEltype}(undef, nvars, Np + 1, Np),
        fstar1_R = Array{uEltype}(undef, nvars, Np + 1, Np),
        fstar2_L = Array{uEltype}(undef, nvars, Np, Np + 1),
        fstar2_R = Array{uEltype}(undef, nvars, Np, Np + 1),
    ) for _ in 1:nthreads]

    P_consistency = vi.use_consistency ? build_projection_matrix(Q2, Np) : nothing
    if P_consistency !== nothing
        @info "SEC: consistency constraint enabled (2D), P matrix ($(size(P_consistency))) precomputed"
        display(P_consistency)
    end

    return (; Q2_cblend2d = Q2, pair_idx_cblend2d = pair_idx,
             buffers_cblend2d = buffers, c_ones_cblend2d = c_ones_threads,
             Lp_cblend2d = Lp_cblend2d, Kp_cblend2d = Kp_cblend2d,
             line_bufs_cblend2d = line_bufs, P_consistency_cblend2d = P_consistency)
end

function Trixi.calc_volume_integral!(du, u,
                                     mesh::Trixi.TreeMesh{2},
                                     nonconservative_terms::Trixi.False, equations,
                                     volume_integral::VolumeIntegralClosedFormSubcellBlendC2D,
                                     dg::Trixi.DGSEM, cache)
    Np = Trixi.nnodes(dg)
    w = dg.basis.weights
    inverse_weights = dg.basis.inverse_weights
    Q2 = cache.Q2_cblend2d
    P_consistency = volume_integral.use_consistency && haskey(cache, :P_consistency_cblend2d) ? cache.P_consistency_cblend2d : nothing
    vol_flux_dg = volume_integral.volume_flux_dg
    vol_flux_fv = volume_integral.volume_flux_fv
    nvars = Trixi.nvariables(equations)

    _ = volume_integral.indicator(u, mesh, equations, dg, cache)

    pair_idx = cache.pair_idx_cblend2d
    buffers = cache.buffers_cblend2d
    c_ones_threads = cache.c_ones_cblend2d
    line_bufs_tree = haskey(cache, :line_bufs_cblend2d) ? cache.line_bufs_cblend2d : nothing

    @trixi_timeit Trixi.timer() "volume integral (closed-form c-blend 2D)" begin
        @threaded for element in Trixi.eachelement(dg, cache)
            alpha_x = Trixi.get_alpha_interfaces_x(volume_integral.indicator, element)
            alpha_y = Trixi.get_alpha_interfaces_y(volume_integral.indicator, element)
            tid = Base.Threads.threadid()
            c_ones = c_ones_threads === nothing ? nothing : c_ones_threads[tid]

            element_smooth = (volume_integral.indicator.cache.alpha_elem[element] <
                              volume_integral.indicator.alpha_elem_threshold)

            if element_smooth
                Trixi.flux_differencing_kernel!(du, u, element, mesh, nonconservative_terms,
                                               equations, vol_flux_dg, dg, cache)
                continue
            else
                local barf1_dg_c; local barf2_dg_c; local barf1_fv; local barf2_fv
                barf1_dg_c, barf2_dg_c, barf1_fv, barf2_fv = buffers[tid]
                fill!(barf1_dg_c, 0); fill!(barf2_dg_c, 0)
                fill!(barf1_fv, 0); fill!(barf2_fv, 0)

                local U_line_row; local U_line_col
                if line_bufs_tree !== nothing
                    U_line_row = line_bufs_tree[tid].U_line_row
                    U_line_col = line_bufs_tree[tid].U_line_col
                else
                    U_line_row = Vector{typeof(Trixi.get_node_vars(u, equations, dg, 1, 1, 1))}(undef, Np)
                    U_line_col = Vector{typeof(Trixi.get_node_vars(u, equations, dg, 1, 1, 1))}(undef, Np)
                end

                @inbounds for j in 1:Np
                    for i in 1:Np
                        U_line_row[i] = Trixi.get_node_vars(u, equations, dg, i, j, element)
                    end
                    α_row = alpha_x === nothing ? nothing : @view(alpha_x[j, 2:Np])
                    c_vec = if α_row === nothing || all(x -> x == zero(eltype(α_row)), α_row)
                        c_ones === nothing ? fill(one(eltype(w)), (Np * (Np - 1)) ÷ 2) : c_ones
                    else
                        a, b, _, _ = assemble_ab_line_from_alpha(U_line_row, α_row, Q2, vol_flux_dg, equations; dir=1, psi_mode=volume_integral.psi_mode)
                        r = zero(eltype(a))
                        @inbounds for kk in 1:length(a); r += a[kk]; end
                        r += b
                        r > oftype(r, 1e-14) ?
                            (P_consistency !== nothing ? solve_c_consistent(a, b, P_consistency) : solve_c_min_change(a, b)) :
                            (c_ones === nothing ? fill(one(eltype(w)), (Np * (Np - 1)) ÷ 2) : c_ones)
                    end
                    for h in 1:(Np - 1)
                        for k in (h + 1):Np
                            uk = U_line_row[k]
                            for l in 1:h
                                ul = U_line_row[l]
                                flux = vol_flux_dg(ul, uk, 1, equations)
                                coef = Q2[l, k]; m = pair_idx[l, k]; scale = c_vec[m]
                                for v in Trixi.eachvariable(equations)
                                    barf1_dg_c[v, j, h] += (coef * scale) * flux[v]
                                end
                            end
                        end
                    end
                    if !(α_row === nothing || all(x -> x == zero(eltype(α_row)), α_row))
                        @inbounds for h in 1:(Np - 1)
                            ul = U_line_row[h]; ur = U_line_row[h + 1]
                            flux = vol_flux_fv(ul, ur, 1, equations)
                            for v in Trixi.eachvariable(equations)
                                barf1_fv[v, j, h] = flux[v]
                            end
                        end
                    end
                end
            end

            if element_smooth
                continue
            else
                @inbounds for i in 1:Np
                    for j in 1:Np
                        U_line_col[j] = Trixi.get_node_vars(u, equations, dg, i, j, element)
                    end
                    α_col = alpha_y === nothing ? nothing : @view(alpha_y[i, 2:Np])
                    c_vec = if α_col === nothing || all(x -> x == zero(eltype(α_col)), α_col)
                        c_ones === nothing ? fill(one(eltype(w)), (Np * (Np - 1)) ÷ 2) : c_ones
                    else
                        a, b, _, _ = assemble_ab_line_from_alpha(U_line_col, α_col, Q2, vol_flux_dg, equations; dir=2, psi_mode=volume_integral.psi_mode)
                        r = zero(eltype(a))
                        @inbounds for kk in 1:length(a); r += a[kk]; end
                        r += b
                        r > oftype(r, 1e-14) ?
                            (P_consistency !== nothing ? solve_c_consistent(a, b, P_consistency) : solve_c_min_change(a, b)) :
                            (c_ones === nothing ? fill(one(eltype(w)), (Np * (Np - 1)) ÷ 2) : c_ones)
                    end
                    for h in 1:(Np - 1)
                        for k in (h + 1):Np
                            uk = U_line_col[k]
                            for l in 1:h
                                ul = U_line_col[l]
                                flux = vol_flux_dg(ul, uk, 2, equations)
                                coef = Q2[l, k]; m = pair_idx[l, k]; scale = c_vec[m]
                                for v in Trixi.eachvariable(equations)
                                    barf2_dg_c[v, i, h] += (coef * scale) * flux[v]
                                end
                            end
                        end
                    end
                    if !(α_col === nothing || all(x -> x == zero(eltype(α_col)), α_col))
                        @inbounds for h in 1:(Np - 1)
                            ul = U_line_col[h]; ur = U_line_col[h + 1]
                            flux = vol_flux_fv(ul, ur, 2, equations)
                            for v in Trixi.eachvariable(equations)
                                barf2_fv[v, i, h] = flux[v]
                            end
                        end
                    end
                end
            end

            if element_smooth
                continue
            else
                @inbounds for j in 1:Np
                    begin
                        local α = 0.0
                        if alpha_x !== nothing && size(alpha_x, 2) >= 2; α = alpha_x[j, 2]; end
                        local invw = inverse_weights[1]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix = (1 - α) * barf1_dg_c[v, j, 1] + α * barf1_fv[v, j, 1]
                            du[v, 1, j, element] += invw * barf_mix
                        end
                    end
                    for i in 2:(Np - 1)
                        local αL = 0.0; local αR = 0.0
                        if alpha_x !== nothing
                            if size(alpha_x, 2) >= i; αL = alpha_x[j, i]; end
                            if size(alpha_x, 2) >= i + 1; αR = alpha_x[j, i + 1]; end
                        end
                        local invw = inverse_weights[i]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix_R = (1 - αR) * barf1_dg_c[v, j, i]     + αR * barf1_fv[v, j, i]
                            local barf_mix_L = (1 - αL) * barf1_dg_c[v, j, i - 1] + αL * barf1_fv[v, j, i - 1]
                            du[v, i, j, element] += invw * (barf_mix_R - barf_mix_L)
                        end
                    end
                    begin
                        local α = 0.0
                        if alpha_x !== nothing && size(alpha_x, 2) >= Np; α = alpha_x[j, Np]; end
                        local invw = inverse_weights[Np]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix = (1 - α) * barf1_dg_c[v, j, Np - 1] + α * barf1_fv[v, j, Np - 1]
                            du[v, Np, j, element] += invw * (-barf_mix)
                        end
                    end
                end
                @inbounds for i in 1:Np
                    begin
                        local α = 0.0
                        if alpha_y !== nothing && size(alpha_y, 2) >= 2; α = alpha_y[i, 2]; end
                        local invw = inverse_weights[1]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix = (1 - α) * barf2_dg_c[v, i, 1] + α * barf2_fv[v, i, 1]
                            du[v, i, 1, element] += invw * barf_mix
                        end
                    end
                    for j in 2:(Np - 1)
                        local αL = 0.0; local αU = 0.0
                        if alpha_y !== nothing
                            if size(alpha_y, 2) >= j; αL = alpha_y[i, j]; end
                            if size(alpha_y, 2) >= j + 1; αU = alpha_y[i, j + 1]; end
                        end
                        local invw = inverse_weights[j]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix_U = (1 - αU) * barf2_dg_c[v, i, j]     + αU * barf2_fv[v, i, j]
                            local barf_mix_L = (1 - αL) * barf2_dg_c[v, i, j - 1] + αL * barf2_fv[v, i, j - 1]
                            du[v, i, j, element] += invw * (barf_mix_U - barf_mix_L)
                        end
                    end
                    begin
                        local α = 0.0
                        if alpha_y !== nothing && size(alpha_y, 2) >= Np; α = alpha_y[i, Np]; end
                        local invw = inverse_weights[Np]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix = (1 - α) * barf2_dg_c[v, i, Np - 1] + α * barf2_fv[v, i, Np - 1]
                            du[v, i, Np, element] += invw * (-barf_mix)
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function Trixi.calc_volume_integral!(du, u,
                                     mesh::Trixi.P4estMesh{2},
                                     nonconservative_terms::Trixi.False, equations,
                                     volume_integral::VolumeIntegralClosedFormSubcellBlendC2D,
                                     dg::Trixi.DGSEM, cache)
    Np = Trixi.nnodes(dg)
    w = dg.basis.weights
    inverse_weights = dg.basis.inverse_weights
    Q2 = cache.Q2_cblend2d
    P_consistency = volume_integral.use_consistency && haskey(cache, :P_consistency_cblend2d) ? cache.P_consistency_cblend2d : nothing
    vol_flux_dg = volume_integral.volume_flux_dg
    vol_flux_fv = volume_integral.volume_flux_fv
    nvars = Trixi.nvariables(equations)
    contravariant_vectors = cache.elements.contravariant_vectors

    _ = volume_integral.indicator(u, mesh, equations, dg, cache)

    pair_idx = cache.pair_idx_cblend2d
    buffers = cache.buffers_cblend2d
    c_ones_threads = cache.c_ones_cblend2d
    Lp_pre = cache.Lp_cblend2d; Kp_pre = cache.Kp_cblend2d
    M_pairs = length(Lp_pre)
    line_bufs = cache.line_bufs_cblend2d

    @trixi_timeit Trixi.timer() "volume integral (closed-form c-blend 2D P4est)" begin
        @threaded for element in Trixi.eachelement(dg, cache)
            alpha_x = Trixi.get_alpha_interfaces_x(volume_integral.indicator, element)
            alpha_y = Trixi.get_alpha_interfaces_y(volume_integral.indicator, element)
            tid = Base.Threads.threadid()
            c_ones = c_ones_threads[tid]

            element_smooth = (volume_integral.indicator.cache.alpha_elem[element] <
                              volume_integral.indicator.alpha_elem_threshold)

            if element_smooth
                Trixi.flux_differencing_kernel!(du, u, element, mesh, nonconservative_terms,
                                               equations, vol_flux_dg, dg, cache)
                continue
            else
                local barf1_dg_c; local barf2_dg_c; local barf1_fv; local barf2_fv
                barf1_dg_c, barf2_dg_c, barf1_fv, barf2_fv = buffers[tid]
                fill!(barf1_dg_c, 0); fill!(barf2_dg_c, 0)
                fill!(barf1_fv, 0); fill!(barf2_fv, 0)

                lb = line_bufs[tid]
                U_line_row = lb.U_line_row; U_line_col = lb.U_line_col
                v_nodes_buf = lb.v_nodes_buf; dv_if_buf = lb.dv_if_buf
                f_ec_buf = lb.f_ec_buf; Ja_line_buf = lb.Ja_line_buf
                w_if_buf = lb.w_if_buf; a_buf = lb.a_buf
                fstar1_L = lb.fstar1_L; fstar1_R = lb.fstar1_R
                fstar2_L = lb.fstar2_L; fstar2_R = lb.fstar2_R

                Trixi.calcflux_fv!(fstar1_L, fstar1_R, fstar2_L, fstar2_R, u, mesh,
                                   nonconservative_terms, equations, vol_flux_fv,
                                   dg, element, cache)

                @inbounds for j in 1:Np
                    for i in 1:Np
                        U_line_row[i] = Trixi.get_node_vars(u, equations, dg, i, j, element)
                    end
                    for i in 1:Np
                        v_nodes_buf[i] = Trixi.cons2entropy(U_line_row[i], equations)
                    end
                    for i in 1:(Np - 1)
                        dv_if_buf[i] = v_nodes_buf[i + 1] - v_nodes_buf[i]
                    end
                    for i in 1:Np
                        Ja_line_buf[i] = Trixi.get_contravariant_vector(1, contravariant_vectors, i, j, element)
                    end
                    for m in 1:M_pairs
                        l = Lp_pre[m]; k = Kp_pre[m]
                        Ja1_avg = 0.5f0 * (Ja_line_buf[l] + Ja_line_buf[k])
                        f_ec_buf[m] = vol_flux_dg(U_line_row[l], U_line_row[k], Ja1_avg, equations)
                    end
                    α_row = alpha_x === nothing ? nothing : @view(alpha_x[j, 2:Np])
                    c_vec = if α_row === nothing || all(x -> x == zero(eltype(α_row)), α_row)
                        c_ones === nothing ? fill(one(eltype(w)), (Np * (Np - 1)) ÷ 2) : c_ones
                    else
                        @inbounds for i in 1:(Np - 1)
                            ai = α_row[i]
                            w_if_buf[i] = one(eltype(w)) - (ai < 0 ? zero(eltype(w)) : (ai > 1 ? one(eltype(w)) : ai))
                        end
                        b = zero(eltype(w))
                        if volume_integral.psi_mode === :explicit
                            @inbounds for i in 1:(Np - 1)
                                Ja_avg_i = 0.5f0 * (Ja_line_buf[i] + Ja_line_buf[i + 1])
                                psi_jump = Ja_avg_i[1] * (U_line_row[i+1][2] - U_line_row[i][2]) +
                                           Ja_avg_i[2] * (U_line_row[i+1][3] - U_line_row[i][3])
                                b -= w_if_buf[i] * psi_jump
                            end
                        else
                            @inbounds for i in 1:(Np - 1)
                                b -= w_if_buf[i] * dot(dv_if_buf[i], f_ec_buf[pair_idx[i, i + 1]])
                            end
                        end
                        @inbounds for m in 1:M_pairs
                            l = Lp_pre[m]; k = Kp_pre[m]
                            S_pair = Q2[l, k] .* f_ec_buf[m]
                            acc = zero(eltype(w))
                            for i in l:(k - 1)
                                acc += w_if_buf[i] * dot(dv_if_buf[i], S_pair)
                            end
                            a_buf[m] = acc
                        end
                        r = zero(eltype(w))
                        @inbounds for kk in 1:M_pairs; r += a_buf[kk]; end
                        r += b
                        r > oftype(r, 1e-14) ?
                            (P_consistency !== nothing ? solve_c_consistent(a_buf, b, P_consistency) : solve_c_min_change(a_buf, b)) :
                            (c_ones === nothing ? fill(one(eltype(w)), (Np * (Np - 1)) ÷ 2) : c_ones)
                    end
                    for h in 1:(Np - 1)
                        for k in (h + 1):Np
                            for l in 1:h
                                m = pair_idx[l, k]
                                flux = f_ec_buf[m]
                                coef = Q2[l, k]; scale = c_vec[m]
                                for v in Trixi.eachvariable(equations)
                                    barf1_dg_c[v, j, h] += (coef * scale) * flux[v]
                                end
                            end
                        end
                    end
                    if !(α_row === nothing || all(x -> x == zero(eltype(α_row)), α_row))
                        @inbounds for h in 1:(Np - 1)
                            for v in Trixi.eachvariable(equations)
                                barf1_fv[v, j, h] = fstar1_L[v, h + 1, j]
                            end
                        end
                    end
                end
            end

            if element_smooth
                continue
            else
                @inbounds for i in 1:Np
                    for j in 1:Np
                        U_line_col[j] = Trixi.get_node_vars(u, equations, dg, i, j, element)
                    end
                    for j in 1:Np
                        v_nodes_buf[j] = Trixi.cons2entropy(U_line_col[j], equations)
                    end
                    for j in 1:(Np - 1)
                        dv_if_buf[j] = v_nodes_buf[j + 1] - v_nodes_buf[j]
                    end
                    for j in 1:Np
                        Ja_line_buf[j] = Trixi.get_contravariant_vector(2, contravariant_vectors, i, j, element)
                    end
                    for m in 1:M_pairs
                        l = Lp_pre[m]; k = Kp_pre[m]
                        Ja2_avg = 0.5f0 * (Ja_line_buf[l] + Ja_line_buf[k])
                        f_ec_buf[m] = vol_flux_dg(U_line_col[l], U_line_col[k], Ja2_avg, equations)
                    end
                    α_col = alpha_y === nothing ? nothing : @view(alpha_y[i, 2:Np])
                    c_vec = if α_col === nothing || all(x -> x == zero(eltype(α_col)), α_col)
                        c_ones === nothing ? fill(one(eltype(w)), (Np * (Np - 1)) ÷ 2) : c_ones
                    else
                        @inbounds for jh in 1:(Np - 1)
                            aj = α_col[jh]
                            w_if_buf[jh] = one(eltype(w)) - (aj < 0 ? zero(eltype(w)) : (aj > 1 ? one(eltype(w)) : aj))
                        end
                        b = zero(eltype(w))
                        if volume_integral.psi_mode === :explicit
                            @inbounds for jh in 1:(Np - 1)
                                Ja_avg_jh = 0.5f0 * (Ja_line_buf[jh] + Ja_line_buf[jh + 1])
                                psi_jump = Ja_avg_jh[1] * (U_line_col[jh+1][2] - U_line_col[jh][2]) +
                                           Ja_avg_jh[2] * (U_line_col[jh+1][3] - U_line_col[jh][3])
                                b -= w_if_buf[jh] * psi_jump
                            end
                        else
                            @inbounds for jh in 1:(Np - 1)
                                b -= w_if_buf[jh] * dot(dv_if_buf[jh], f_ec_buf[pair_idx[jh, jh + 1]])
                            end
                        end
                        @inbounds for m in 1:M_pairs
                            l = Lp_pre[m]; k = Kp_pre[m]
                            S_pair = Q2[l, k] .* f_ec_buf[m]
                            acc = zero(eltype(w))
                            for jh in l:(k - 1)
                                acc += w_if_buf[jh] * dot(dv_if_buf[jh], S_pair)
                            end
                            a_buf[m] = acc
                        end
                        r = zero(eltype(w))
                        @inbounds for kk in 1:M_pairs; r += a_buf[kk]; end
                        r += b
                        r > oftype(r, 1e-14) ?
                            (P_consistency !== nothing ? solve_c_consistent(a_buf, b, P_consistency) : solve_c_min_change(a_buf, b)) :
                            (c_ones === nothing ? fill(one(eltype(w)), (Np * (Np - 1)) ÷ 2) : c_ones)
                    end
                    for h in 1:(Np - 1)
                        for k in (h + 1):Np
                            for l in 1:h
                                m = pair_idx[l, k]; flux = f_ec_buf[m]
                                coef = Q2[l, k]; scale = c_vec[m]
                                for v in Trixi.eachvariable(equations)
                                    barf2_dg_c[v, i, h] += (coef * scale) * flux[v]
                                end
                            end
                        end
                    end
                    if !(α_col === nothing || all(x -> x == zero(eltype(α_col)), α_col))
                        @inbounds for h in 1:(Np - 1)
                            for v in Trixi.eachvariable(equations)
                                barf2_fv[v, i, h] = fstar2_L[v, i, h + 1]
                            end
                        end
                    end
                end
            end

            if element_smooth
                continue
            else
                @inbounds for j in 1:Np
                    begin
                        local α = 0.0
                        if alpha_x !== nothing && size(alpha_x, 2) >= 2; α = alpha_x[j, 2]; end
                        local invw = inverse_weights[1]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix = (1 - α) * barf1_dg_c[v, j, 1] + α * barf1_fv[v, j, 1]
                            du[v, 1, j, element] += invw * barf_mix
                        end
                    end
                    for i in 2:(Np - 1)
                        local αL = 0.0; local αR = 0.0
                        if alpha_x !== nothing
                            if size(alpha_x, 2) >= i; αL = alpha_x[j, i]; end
                            if size(alpha_x, 2) >= i + 1; αR = alpha_x[j, i + 1]; end
                        end
                        local invw = inverse_weights[i]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix_R = (1 - αR) * barf1_dg_c[v, j, i]     + αR * barf1_fv[v, j, i]
                            local barf_mix_L = (1 - αL) * barf1_dg_c[v, j, i - 1] + αL * barf1_fv[v, j, i - 1]
                            du[v, i, j, element] += invw * (barf_mix_R - barf_mix_L)
                        end
                    end
                    begin
                        local α = 0.0
                        if alpha_x !== nothing && size(alpha_x, 2) >= Np; α = alpha_x[j, Np]; end
                        local invw = inverse_weights[Np]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix = (1 - α) * barf1_dg_c[v, j, Np - 1] + α * barf1_fv[v, j, Np - 1]
                            du[v, Np, j, element] += invw * (-barf_mix)
                        end
                    end
                end
                @inbounds for i in 1:Np
                    begin
                        local α = 0.0
                        if alpha_y !== nothing && size(alpha_y, 2) >= 2; α = alpha_y[i, 2]; end
                        local invw = inverse_weights[1]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix = (1 - α) * barf2_dg_c[v, i, 1] + α * barf2_fv[v, i, 1]
                            du[v, i, 1, element] += invw * barf_mix
                        end
                    end
                    for j in 2:(Np - 1)
                        local αL = 0.0; local αU = 0.0
                        if alpha_y !== nothing
                            if size(alpha_y, 2) >= j; αL = alpha_y[i, j]; end
                            if size(alpha_y, 2) >= j + 1; αU = alpha_y[i, j + 1]; end
                        end
                        local invw = inverse_weights[j]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix_U = (1 - αU) * barf2_dg_c[v, i, j]     + αU * barf2_fv[v, i, j]
                            local barf_mix_L = (1 - αL) * barf2_dg_c[v, i, j - 1] + αL * barf2_fv[v, i, j - 1]
                            du[v, i, j, element] += invw * (barf_mix_U - barf_mix_L)
                        end
                    end
                    begin
                        local α = 0.0
                        if alpha_y !== nothing && size(alpha_y, 2) >= Np; α = alpha_y[i, Np]; end
                        local invw = inverse_weights[Np]
                        for v in Trixi.eachvariable(equations)
                            local barf_mix = (1 - α) * barf2_dg_c[v, i, Np - 1] + α * barf2_fv[v, i, Np - 1]
                            du[v, i, Np, element] += invw * (-barf_mix)
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function save_cweights_stats_1d(semi, output_file::AbstractString)
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)

    if !hasproperty(cache, :cweights_store)
        error("cweights_store not found in cache. Set save_c=true in VolumeIntegralClosedFormSubcellBlendC.")
    end

    cstore = cache.cweights_store
    ne = length(cstore)
    ind = solver.volume_integral.indicator
    alpha_elem_cache = hasproperty(ind.cache, :alpha_elem) ? ind.cache.alpha_elem : nothing

    x_centers = zeros(ne)
    for e in 1:ne
        cell_id = cache.elements.cell_ids[e]
        x_centers[e] = mesh.tree.coordinates[1, cell_id]
    end
    perm = sortperm(x_centers)

    open(output_file, "w") do io
        println(io, "element  x_center  alpha_elem  max_delta_c  mean_delta_c  entropy_residual_r")
        has_r = hasproperty(cache, :cweights_r)
        for idx in 1:ne
            e = perm[idx]
            alpha_e = 0.0
            if alpha_elem_cache !== nothing && e <= length(alpha_elem_cache) && isassigned(alpha_elem_cache, e)
                alpha_e = alpha_elem_cache[e]
            end
            max_dc = 0.0; mean_dc = 0.0
            if isassigned(cstore, e) && cstore[e] !== nothing
                delta = abs.(1 .- cstore[e])
                max_dc = maximum(delta); mean_dc = sum(delta) / length(delta)
            end
            r_val = 0.0
            if has_r && e <= length(cache.cweights_r) && isassigned(cache.cweights_r, e)
                r_val = cache.cweights_r[e]
            end
            @printf(io, "%4d  %+15.10e  %15.10e  %15.10e  %15.10e  %+15.10e\n",
                    e, x_centers[e], alpha_e, max_dc, mean_dc, r_val)
        end
    end
    println("c-weights stats saved to: ", output_file)
    return nothing
end
