# Run with julia --project=. transition.jl
include(joinpath(@__DIR__, "CKmodelSS.jl"))
using Printf, Serialization, Plots

# ---------------------------------------
# Household problem along a price path
# ---------------------------------------

function solve_period!(V, policy, V_next, m, p, tax)
    # solve all ages at t using values at age j+1 in t+1
    (; a_grid, Π, β, γ, N, J_R) = m
    (; r, w, b) = p
    EV = zeros(length(a_grid))

    @inbounds for j in N:-1:1, i in eachindex(m.z)
        if j == N
            fill!(EV, 0.0)
        else
            for k in eachindex(a_grid)
                EV[k] = β * (Π[i,1] * V_next[k,1,j+1] + Π[i,2] * V_next[k,2,j+1])
            end
        end

        pension = j < J_R ? 0.0 : b
        y = (1 - tax) * w * efficiency(m, i, j)
        start = 1
        for k in eachindex(a_grid)
            best = -Inf
            choice = start
            for h in start:length(a_grid)
                x = (1 + r) * a_grid[k] + pension - a_grid[h]
                l = y > 0 ? clamp(γ - (1 - γ) * x / y, 0, 1) : 0.0
                c = y * l + x
                c > 0 || break
                value = utility(m, c, l) + EV[h]
                value < best && break
                best, choice = value, h
            end
            V[k,i,j] = best
            policy[k,i,j] = choice
            start = choice
        end
    end
end

function advance!(F_next, F, policy, m, p, tax, newborn)
    # update the distribution and aggregate current labor and next period assets
    fill!(F_next, 0.0)
    F_next[1,:,1] .= newborn
    K_next, L = 0.0, 0.0
    @inbounds for j in 1:m.N, i in eachindex(m.z)
        e = efficiency(m, i, j)
        y = (1 - tax) * p.w * e
        for k in eachindex(m.a_grid)
            mass = F[k,i,j]
            mass == 0 && continue
            h = policy[k,i,j]
            if j < m.J_R
                x = (1 + p.r) * m.a_grid[k] - m.a_grid[h]
                l = clamp(m.γ - (1 - m.γ) * x / y, 0, 1)
                L += mass * e * l
            end
            if j < m.N
                mass /= 1 + m.n
                K_next += mass * m.a_grid[h]
                for z in eachindex(m.z)
                    F_next[h,z,j+1] += mass * m.Π[i,z]
                end
            end
        end
    end
    return K_next, L
end

# ---------------------------------------
# Transition path iteration
# ---------------------------------------

function solve_transition(m, initial, final; reform=0, T=reform+60, tol=5e-4, step=0.5, max_iter=100)
    # index 1 corresponds to the announcement date t = 0
    @assert 0 <= reform < T
    years = 0:T-1
    tax = [t < reform ? m.θ : 0.0 for t in years]
    μ = cohort_sizes(m)
    newborn = μ[1] .* m.z_newborn
    retired = sum(μ[m.J_R:end])
    K0 = sum(initial.F .* m.a_grid)

    # initial guess only, with inherited capital fixed
    weight = exp.(-0.09 .* max.(years .- reform, 0))
    K = final.K .+ (K0 - final.K) .* weight
    L = final.L .+ (initial.L - final.L) .* weight
    K_new, L_new, cv = copy(K), copy(L), similar(K)
    policy = Array{Int32}(undef, size(initial.F)..., T)
    V, V_next = similar(final.V), similar(final.V)
    F, F_next = similar(initial.F), similar(initial.F)

    for iter in 1:max_iter
        # balance the pension budget at each date
        path = map(eachindex(K)) do t
            (; r, w) = prices(m, K[t], L[t])
            (; r, w, b=tax[t] * w * L[t] / retired)
        end

        # backward induction from the no-SS value function at T
        V_next .= final.V
        for t in T:-1:1
            solve_period!(V, view(policy,:,:,:,t), V_next, m, path[t], tax[t])
            V, V_next = V_next, V
        end

        # forward iteration from the initial steady-state distribution
        F .= initial.F
        KT = 0.0
        for t in 1:T
            KT, L_new[t] = advance!(F_next, F, view(policy,:,:,:,t), m, path[t], tax[t], newborn)
            t < T && (K_new[t+1] = KT)
            cv[t] = wealth_cv(m, F)
            F, F_next = F_next, F
        end
        @assert abs(sum(F) - 1) < 1e-9
        gap = max(maximum(abs.(K_new ./ K .- 1)), maximum(abs.(L_new ./ L .- 1)))
        @printf("Reform %d, iteration %d: gap %.6g, terminal K gap %+.5f\n", reform, iter, gap, KT/final.K-1)
        flush(stdout)
        if gap < tol
            return (; years, tax, K, L, path, cv, V0=V_next, gap, KT, reform, iter)
        end
        K .+= step .* (K_new .- K)
        L .+= step .* (L_new .- L)
    end
    error("Transition did not converge in $max_iter iterations.")
end

# ---------------------------------------
# Welfare of agents alive at t = 0
# ---------------------------------------

function reform_welfare(m, initial, V0)
    # compute consumption equivalents before averaging across households
    EV, support = zeros(m.N), zeros(m.N)
    zero_mass = 0.0
    for j in 1:m.N, i in eachindex(m.z), k in eachindex(m.a_grid)
        mass = initial.F[k,i,j]
        mass == 0 && continue
        before, after = initial.V[k,i,j], V0[k,i,j]
        # zero assets and no pension imply zero consumption in retirement
        if after == -Inf
            zero_mass += mass
        else
            EV[j] += mass * (after / before)^(1 / (m.γ * (1 - m.σ)))
        end
        support[j] += mass * (after > before)
    end
    μ = cohort_sizes(m)
    return (; EV, gain=100 .* (EV ./ μ .- 1), share=support ./ μ,
            total=sum(support), zero_mass)
end

function save_transition(dir, label, m, initial, final, res)
    (; years, K, L, path, tax, cv, V0) = res
    w = reform_welfare(m, initial, V0)
    serialize(joinpath(dir, label * "_V0.jls"), V0)

    open(joinpath(dir, label * "_path.csv"), "w") do io
        println(io, "t,tax,K,L,r,w,b,Y,wealth_cv")
        for t in eachindex(K)
            p = path[t]
            Y = K[t]^m.α * L[t]^(1 - m.α)
            println(io, join((years[t], tax[t], K[t], L[t], p.r, p.w, p.b, Y, cv[t]), ","))
        end
    end
    open(joinpath(dir, label * "_welfare.csv"), "w") do io
        println(io, "model_age,age,mass,EV_weighted,CE_gain_pct,support_share")
        for (j, mass) in enumerate(cohort_sizes(m))
            println(io, join((j, j+19, mass, w.EV[j], w.gain[j], w.share[j]), ","))
        end
    end

    # plot inherited steady state at t = -1 and long-run level as a dashed line
    panels = []
    for (key, title) in ((:K,"Capital"), (:L,"Effective labor"), (:r,"Interest rate"), (:w,"Wage"))
        series = key in (:K, :L) ? getproperty(res, key) : getproperty.(path, key)
        p = plot(-1:last(years), [getproperty(initial,key); series];
                 title, xlabel="Year", color=:black, linewidth=2, legend=false)
        hline!(p, [getproperty(final,key)]; color=:gray, linestyle=:dash)
        vline!(p, [res.reform]; color=:gray, linestyle=:dot)
        push!(panels, p)
    end
    savefig(plot(panels...; layout=(2,2), size=(900,650)), joinpath(dir, label * "_path.pdf"))

    p1 = plot(1:m.N, w.EV; ylabel="EV (population weighted)", color=:black, linewidth=2)
    p2 = plot(1:m.N, w.gain; ylabel="Consumption gain (%)", color=:black, linewidth=2)
    hline!(p2, [0]; color=:gray, linestyle=:dash)
    fig = plot(p1, p2; layout=(2,1), xlabel="Model age at announcement", legend=false, size=(760,650))
    savefig(fig, joinpath(dir, label * "_welfare.pdf"))

    open(joinpath(dir, label * "_results.txt"), "w") do io
        println(io, "First year without social security: ", res.reform)
        println(io, "Initial and final steady-state gaps: ", (initial.gap, final.gap))
        println(io, "Maximum relative market gap: ", res.gap)
        println(io, "Terminal capital relative error: ", res.KT/final.K - 1)
        println(io, "Initial and final K: ", (initial.K, final.K))
        println(io, "Initial and final L: ", (initial.L, final.L))
        println(io, "Initial welfare: ", welfare(initial.F, initial.V))
        println(io, "Reform welfare at announcement: ", welfare(initial.F, V0))
        @printf(io, "Share with zero consumption: %.4f%%\n", 100*w.zero_mass)
        @printf(io, "Support for repeal: %.4f%%\n", 100*w.total)
        @printf(io, "Mean consumption equivalent gain: %.4f%%\n", 100*(sum(w.EV)-1))
    end
    @printf("%s: %.3f%% support repeal\n", label, 100*w.total)
end

# ---------------------------------------
# Policy experiments
# ---------------------------------------

function run_transitions()
    dir = joinpath(@__DIR__, "output", "transitions")
    mkpath(dir)
    gr()

    # use the same order and initial guesses as Exercise 3
    experiments = [
        ("benchmark", Model(), Model(θ=0.0)),
        ("no_risk", Model(z=[0.5,0.5]), Model(z=[0.5,0.5], θ=0.0)),
        ("exogenous", Model(γ=1.0), Model(γ=1.0, θ=0.0))
    ]
    K, L = 3.0, 0.3
    for (label, m, m_no) in experiments
        println("\nSolving: ", label)
        initial = solve_equilibrium(m; K, L)
        final = solve_equilibrium(m_no; K=initial.K, L=initial.L)
        K, L = final.K, final.L
        if max(initial.gap, final.gap) > 1e-4
            @warn "Steady-state gap above 1e-4 on the PS5 asset grid" initial.gap final.gap
        end

        # unexpected repeal in all three economies
        tol = label == "benchmark" ? 5e-4 : 1e-3
        res = solve_transition(m, initial, final; tol)
        save_transition(dir, label, m, initial, final, res)

        # announce repeal at t = 0 and implement at t = 21
        if label == "benchmark"
            delayed = solve_transition(m, initial, final; reform=21)
            save_transition(dir, "anticipated", m, initial, final, delayed)
        end
    end
    println("\nSaved results in ", dir)
end

abspath(PROGRAM_FILE) == (@__FILE__) && run_transitions()
