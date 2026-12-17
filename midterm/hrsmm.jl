using LinearAlgebra, Random, Statistics, Printf

# Question 1
function tauchen(θ, ρ)
    h = (1 - θ) * log(5)
    σ = (1 - θ) * sqrt(0.53)
    y = collect(-3:3) .* h
    Φ(z) = 0.5 * ccall((:erfc, Base.Math.libm), Float64, (Float64,), -z / sqrt(2))
    F = zeros(7, 7)

    for i in 1:7, j in 1:7
        z = y[j] - ρ * y[i]
        hi = j == 7 ? 1.0 : Φ((z + h/2) / σ)
        lo = j == 1 ? 0.0 : Φ((z - h/2) / σ)
        F[i,j] = hi - lo
    end

    # impose that entrant probabilities sum to one
    ν = (I - F' + ones(7, 7)) \ ones(7)
    return exp.(y), F, ν
end

const β, θ, ρ = 0.8, 0.64, 0.93
const s_grid, F, ν = tauchen(θ, ρ)
const γ_E = 0.5772156649015329
softplus(x) = max(0.0, x) + log1p(exp(-abs(x)))

# Question 2
function solve_firm!(val_func, profits, EV, α)
    # α = Inf corresponds to no shocks
    for iter in 1:1000
        mul!(EV, F, val_func)
        err = 0.0
        for i in eachindex(EV)
            z = β * EV[i]
            v = profits[i] + (isinf(α) ? max(0, z) : (γ_E + softplus(α*z)) / α)
            err = max(err, abs(v - val_func[i]))
            val_func[i] = v
        end
        err < 1e-10 && return
    end
    error("Firm problem did not converge.")
end

function equilibrium(b, α)
    c_e, c_f, A = b
    val_func, profits, EV, labor_pol = [zeros(7) for i in 1:4]

    function entry_value(p)
        labor_pol .= (p * θ .* s_grid) .^ (1 / (1 - θ))
        profits .= (1/θ - 1) .* labor_pol .- p * c_f
        solve_firm!(val_func, profits, EV, α)
        return dot(ν, val_func) / p - c_e
    end

    # bisect on the entry condition
    lo, hi = 0.5, 20.0
    entry_value(lo) <= 0 <= entry_value(hi) || return nothing
    while hi - lo > 1e-11
        p = (lo + hi) / 2
        if entry_value(p) > 0
            hi = p
        else
            lo = p
        end
    end
    p = (lo + hi) / 2
    entry_value(p)
    z = β .* (F * val_func)
    exit_pol = isinf(α) ? Float64.(z .< 0) : exp.(-softplus.(α .* z))
    maximum(exit_pol) == 0 && return nothing

    # stationary incumbent distribution per unit of entry
    T = F' * Diagonal(1 .- exit_pol)
    μ_unit = (I - T) \ (T * ν)
    firms_unit = μ_unit + ν
    M = 1 / (A * dot(firms_unit, labor_pol + profits))
    M > 0 && minimum(μ_unit) >= 0 || return nothing
    μ = M * μ_unit
    firms = μ + M * ν

    # Q is taken over incumbents only
    Q = val_func / (p * c_e)
    L = dot(firms, labor_pol)
    m = [L, dot(firms, exit_pol)/sum(firms), L/sum(firms), dot(μ,Q)/sum(μ)]
    return (; p, M, μ, profits, exit_pol, labor_pol, Q, m)
end

# Questions 3, 4 and 6
const target = [0.6, 0.37, 61.7, 1.5]
const starts = [[ce, cf, A] for ce in (3., 15., 32.) for cf in (2., 8., 17.) for A in (0.8, 1.8)]

function smm_objective(b, α, selected, m_data, W)
    ce, cf, A = b
    0 < ce <= 40 && 0.5 <= cf <= 20 && 0.5 <= A <= 2.5 || return 1e10
    res = equilibrium(b, α)
    isnothing(res) && return 1e10
    g = res.m[selected] - m_data
    return dot(g, W*g)
end

function nelder_mead(f, b)
    # initial simplex
    x = [copy(b) for i in 1:4]
    for j in 1:3
        x[j+1][j] *= 1.1
    end
    y = f.(x)
    for iter in 1:800
        idx = sortperm(y)
        x, y = x[idx], y[idx]
        maximum(norm(v - x[1]) for v in x) < 1e-7 && break
        c = (x[1] + x[2] + x[3])/3
        r = 2c - x[4]
        yr = f(r)
        if yr < y[1]
            e = 2r - c
            ye = f(e)
            x[4], y[4] = ye < yr ? (e, ye) : (r, yr)
        elseif yr < y[3]
            x[4], y[4] = r, yr
        else
            # contract or shrink
            v = (c + (yr < y[4] ? r : x[4]))/2
            yv = f(v)
            if yv < min(yr, y[4])
                x[4], y[4] = v, yv
            else
                for j in 2:4
                    x[j] = (x[1] + x[j])/2
                    y[j] = f(x[j])
                end
            end
        end
    end
    return x[argmin(y)], minimum(y)
end

function estimate_smm(α; selected=1:3, m_data=target[selected], W=Diagonal(m_data.^(-2)))
    f(b) = smm_objective(b, α, selected, m_data, W)
    fits = Vector{Tuple{Vector{Float64},Float64}}(undef, length(starts))
    Threads.@threads for i in eachindex(starts)
        fits[i] = nelder_mead(f, starts[i])
    end
    b, J = argmin(last, fits)
    J < 1e10 || error("No equilibrium")
    hits = count(t -> last(t) < J + 1e-9, fits)
    return (; b, J, hits, fits, res=equilibrium(b, α))
end

# Question 5
function simulate(res; H=1000, N=10_000, rng=MersenneTwister(880))
    (; μ, M, labor_pol, exit_pol, Q, m) = res
    # first seven cells are incumbents, last seven are entrants
    weights = [μ; M * ν]
    cdf = cumsum(weights / sum(weights))
    cdf[end] = 1
    draws = zeros(H, 4)
    for h in 1:H
        L = count(<(m[1]), rand(rng, N))
        exits = incumbents = 0
        size_sum = Q_sum = 0.0
        for i in 1:N
            j = searchsortedfirst(cdf, rand(rng))
            s = mod1(j, 7)
            exits += rand(rng) < exit_pol[s]
            size_sum += labor_pol[s]
            if j <= 7
                Q_sum += Q[s]
                incumbents += 1
            end
        end
        draws[h,:] = [L/N, exits/N, size_sum/N, Q_sum/incumbents]
    end
    return cov(draws)
end

function jacobian(b, h=1e-4)
    G = zeros(3, 3)
    for j in 1:3
        Δ = zeros(3)
        Δ[j] = h
        G[:,j] = (equilibrium(b + Δ, 1.).m[1:3] - equilibrium(b - Δ, 1.).m[1:3]) / (2h)
    end
    return G
end

# ---------------------------------------
# Generate output
# ---------------------------------------

const output_dir = joinpath(@__DIR__, "output")
if Base.find_package("Plots") !== nothing
    import Plots
end

function exit_plot()
    # hold c_e fixed at 10
    grid = 1:0.05:25
    rates = zeros(length(grid), 2)
    for (i, cf) in enumerate(grid), (j, α) in enumerate((Inf, 1.))
        res = equilibrium([10., cf, 0.005], α)
        rates[i,j] = isnothing(res) ? NaN : res.m[2]
    end
    open(joinpath(output_dir, "exit.csv"), "w") do io
        println(io, "cf,no_shocks,shocks")
        for i in eachindex(grid)
            println(io, grid[i], ",", rates[i,1], ",", rates[i,2])
        end
    end
    if isdefined(@__MODULE__, :Plots)
        fig = Plots.plot(grid, rates, label=["No shocks" "α = 1"],
            xlabel="Fixed cost", ylabel="Five-year exit rate",
            linestyle=[:dash :solid], linewidth=2, legend=:topleft)
        Plots.savefig(fig, joinpath(output_dir, "exit.pdf"))
    else
        @warn "Load the PS4 project for the PDF plot. Exit rates saved to exit.csv."
    end
end

function report(io, label, res)
    println(io, "\n", label)
    @printf(io, "p = %.8f   M = %.8f\n", res.p, res.M)
    @printf(io, "L = %.8f   exit = %.8f   size = %.8f   Q = %.8f\n", res.m...)
    println(io, "       s            μ       profit         exit        labor            Q")
    for i in eachindex(s_grid)
        @printf(io, "%8.4f %12.5g %12.5f %12.7f %12.5f %12.5f\n",
            s_grid[i], res.μ[i], res.profits[i], res.exit_pol[i], res.labor_pol[i], res.Q[i])
    end
end

function main()
    mkpath(output_dir)
    open(joinpath(output_dir, "results.txt"), "w") do io
        println(io, "1. Productivity")
        y = log.(s_grid)
        σ = (1 - θ) * sqrt(0.53 / (1 - ρ^2))
        println(io, "F = ")
        for row in eachrow(F)
            println(io, join(round.(row, digits=7), "  "))
        end
        println(io, "ν = ", ν)
        @printf(io, "AR(1): mean = 0, sd = %.7f, corr = %.7f\n", σ, ρ)
        @printf(io, "Tauchen: mean = %.7f, sd = %.7f, corr = %.7f\n",
            dot(ν,y), sqrt(dot(ν,y.^2)), dot(ν .* y,F*y)/dot(ν,y.^2))
        @assert maximum(abs.(F' * ν - ν)) < 1e-12

        for α in (Inf, 1.)
            report(io, "2. α = $α", equilibrium([5.,10.,0.005], α))
        end

        standard = estimate_smm(Inf)
        base = estimate_smm(1.)
        small = estimate_smm(4.)
        industry = estimate_smm(1.; m_data=[0.6, 0.32, 61.7])
        tobin = estimate_smm(1.; selected=[1,3,4])

        # sample covariance already accounts for N
        Σ = simulate(base.res)
        G = jacobian(base.b)
        se = sqrt.(diag(inv(G' * (Σ[1:3,1:3] \ G))))
        @assert maximum(abs.(G - jacobian(base.b, 5e-5))) < 1e-4

        pct = estimate_smm(1.; selected=1:4)
        efficient = estimate_smm(1.; selected=1:4, W=inv(Σ))
        labels = ["3. No shocks", "3. α = 1", "3. α = 4", "4i. Exit = 0.32",
                  "4ii. Target Q", "6i. Percentage deviations", "6ii. Inverse covariance"]
        fits = (standard, base, small, industry, tobin, pct, efficient)
        open(joinpath(output_dir, "starts.csv"), "w") do csv
            println(csv, "question,ce0,cf0,A0,ce,cf,A,J,hit")
            for (label, t) in zip(labels, fits)
                if t === pct
                    println(io, "\n5. Sampling results (H = 1000, N = 10000)")
                    for (name, mat) in (("Σ", Σ), ("G", G))
                        println(io, name, " = ")
                        for row in eachrow(mat)
                            println(io, join(row, "  "))
                        end
                    end
                    println(io, "SE (ce, cf, A) = ", se)
                end
                report(io, label, t.res)
                println(io, "(ce, cf, A) = ", t.b, "   J = ", t.J,
                    "   hits = ", t.hits, "/", length(starts), " (tolerance 1e-9)")
                for (x, (b, J)) in zip(starts, t.fits)
                    println(csv, join((label, x..., b..., J, J < t.J + 1e-9), ","))
                end
            end
        end
        println(io, "Reject at 5% (J > 3.84): ", efficient.J > 3.84)
    end
    exit_plot()
    println("Results saved to ", output_dir)
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
