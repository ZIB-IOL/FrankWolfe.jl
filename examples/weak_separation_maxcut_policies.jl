# Benchmark of weak separation policies on the cut polytope (Max-Cut).
#
# Feasible set: cut polytope of the complete graph K_n,
#   conv{y ∈ {0,1}^E : y_ij = 1 iff i and j are on different sides of a cut}, E = n(n-1)/2.
# Objective: f(y) = ½‖y - r‖² for a random r ∈ [0,1]^E.
# Linear minimization is a weighted Max-Cut with weights of arbitrary sign (NP-hard).
#
# Exact oracle: MIP with node variables x ∈ {0,1}^n (x_1 = 0 to break symmetry) and the standard
# linearization of y_ij = x_i XOR x_j, solved by HiGHS with zero absolute and relative gap.
# Its LP relaxation is weak (y = 1/2... is feasible), so the solve time grows steeply with n.
#
# Weak oracle policies (c0 = g0 / 2, g0 the FW gap at y0):
#   exact          no weak separation
#   fixed          MIP with MOI.AbsoluteGapTolerance τ = c0
#   adaptive       MIP, τ halved after a miss, doubled (≤ c0) after a success
#   openloop_inv   MIP, τ_t = c0 * 2 / (t + 2)
#   openloop_sqrt  MIP, τ_t = c0 / sqrt(t + 1)
#   gap_05         MIP, τ = 0.5 * g, g the last finite dual gap reported by the algorithm
#   gap_01         MIP, τ = 0.1 * g
#   localsearch    1-flip best-improvement local search started from a pool of recently
#                  returned vertices (gap = Inf), exact MIP if the threshold is not met
#   ls_fixed       local search, then MIP with τ = c0, then exact MIP
# For the MIP policies, the gap is incumbent - best bound; any vertex missing the threshold
# leads to an exact solve.
#
# Usage: julia --project=<env with FrankWolfe, HiGHS, MathOptInterface, StableRNGs>
#        weak_separation_maxcut_policies.jl <algorithm> <output_dir> [time_budget] [n] [seeds...]
# with <algorithm> one of AFW, lazyAFW, BPCG, lazyBPCG, LCG.
# Writes <output_dir>/<algorithm>_trajectories.csv and <output_dir>/<algorithm>_summary.csv.

using FrankWolfe
using LinearAlgebra
using StableRNGs
import HiGHS
import MathOptInterface as MOI

const MIP_POLICIES = (:fixed, :adaptive, :openloop_inv, :openloop_sqrt, :gap_05, :gap_01)

"""
    edge_index(n)

Matrix `idx` with `idx[i, j]` the index of edge `{i, j}` in the cut vector, upper-triangular order.
"""
function edge_index(n)
    idx = zeros(Int, n, n)
    e = 0
    for i in 1:n-1, j in i+1:n
        e += 1
        idx[i, j] = idx[j, i] = e
    end
    return idx
end

# cut vector from node sides, and node sides from a cut vector (with side 1 of node 1 fixed to 0)
cut_vector(s, n) = [Float64(s[i] != s[j]) for i in 1:n-1 for j in i+1:n]
sides_from_cut(y, idx, n) = [j == 1 ? false : y[idx[1, j]] > 0.5 for j in 1:n]

mutable struct MaxCutLMO <: FrankWolfe.LinearMinimizationOracle
    o::HiGHS.Optimizer
    yvars::Vector{MOI.VariableIndex}
    n::Int
    idx::Matrix{Int}
    policy::Symbol
    c0::Float64
    tau::Float64            # current tolerance of the adaptive policy
    t::Int                  # current iteration, set by the callback
    last_gap::Float64       # last finite dual gap reported, set by the callback
    pool::Vector{BitVector} # recently returned vertices, as node sides, seeds of the local search
    pool_size::Int
    nexact::Int
    nweak::Int
    nfallback::Int
    nls_success::Int
    nmip_weak_success::Int
    time_exact::Float64
    time_weak::Float64
end

function MaxCutLMO(n, policy, c0; pool_size=20)
    o = HiGHS.Optimizer()
    MOI.set(o, MOI.Silent(), true)
    MOI.set(o, MOI.RelativeGapTolerance(), 0.0)
    MOI.set(o, MOI.AbsoluteGapTolerance(), 0.0)
    x = MOI.add_variables(o, n)
    for xi in x
        MOI.add_constraint(o, xi, MOI.ZeroOne())
    end
    MOI.add_constraint(o, x[1], MOI.EqualTo(0.0))
    aff(terms...) = MOI.ScalarAffineFunction([MOI.ScalarAffineTerm(a, v) for (a, v) in terms], 0.0)
    yvars = MOI.VariableIndex[]
    for i in 1:n-1, j in i+1:n
        y = MOI.add_variable(o)
        push!(yvars, y)
        MOI.add_constraint(o, y, MOI.Interval(0.0, 1.0))
        MOI.add_constraint(o, aff((1.0, y), (-1.0, x[i]), (-1.0, x[j])), MOI.LessThan(0.0))
        MOI.add_constraint(o, aff((1.0, y), (1.0, x[i]), (1.0, x[j])), MOI.LessThan(2.0))
        MOI.add_constraint(o, aff((1.0, y), (-1.0, x[i]), (1.0, x[j])), MOI.GreaterThan(0.0))
        MOI.add_constraint(o, aff((1.0, y), (1.0, x[i]), (-1.0, x[j])), MOI.GreaterThan(0.0))
    end
    MOI.set(o, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    return MaxCutLMO(
        o,
        yvars,
        n,
        edge_index(n),
        policy,
        c0,
        c0,
        0,
        2c0,
        BitVector[],
        pool_size,
        0,
        0,
        0,
        0,
        0,
        0.0,
        0.0,
    )
end

function remember!(lmo::MaxCutLMO, y)
    s = BitVector(sides_from_cut(y, lmo.idx, lmo.n))
    if s ∉ lmo.pool
        push!(lmo.pool, s)
        length(lmo.pool) > lmo.pool_size && popfirst!(lmo.pool)
    end
    return y
end

# MIP solve with absolute gap tolerance τ, returns (vertex, incumbent - bound)
function mip_solve(lmo::MaxCutLMO, direction, tau)
    MOI.set(lmo.o, MOI.AbsoluteGapTolerance(), tau)
    obj = MOI.ScalarAffineFunction(MOI.ScalarAffineTerm.(direction, lmo.yvars), 0.0)
    MOI.set(lmo.o, MOI.ObjectiveFunction{typeof(obj)}(), obj)
    MOI.optimize!(lmo.o)
    st = MOI.get(lmo.o, MOI.TerminationStatus())
    st == MOI.OPTIMAL || error("unexpected MIP status $st")
    y = round.(MOI.get(lmo.o, MOI.VariablePrimal(), lmo.yvars))
    value = dot(y, direction)
    gap = max(value - MOI.get(lmo.o, MOI.ObjectiveBound()), zero(value))
    return y, gap
end

function exact_solve(lmo::MaxCutLMO, direction)
    lmo.nexact += 1
    lmo.time_exact += @elapsed (y, _) = mip_solve(lmo, direction, 0.0)
    return remember!(lmo, y)
end

FrankWolfe.compute_extreme_point(lmo::MaxCutLMO, direction; kwargs...) = exact_solve(lmo, direction)

"""
    local_search(lmo, direction, max_value)

1-flip best-improvement local search for `min Σ_{i<j} d_ij [s_i ≠ s_j]`, started from each vertex
of the pool. Stops as soon as a cut with value ≤ `max_value` is found.
Returns the best cut vector found and its value.
"""
function local_search(lmo::MaxCutLMO, direction, max_value)
    n, idx = lmo.n, lmo.idx
    W = zeros(n, n)
    for i in 1:n-1, j in i+1:n
        W[i, j] = W[j, i] = direction[idx[i, j]]
    end
    seeds = isempty(lmo.pool) ? [falses(n)] : reverse(lmo.pool)
    best_s, best_val = copy(first(seeds)), Inf
    delta = zeros(n)
    for seed in seeds
        s = copy(seed)
        val = 0.0
        for i in 1:n-1, j in i+1:n
            val += s[i] != s[j] ? W[i, j] : 0.0
        end
        while true
            val ≤ max_value && break
            # delta[i]: change of the objective when flipping node i (node 1 stays fixed)
            for i in 2:n
                acc = 0.0
                for j in 1:n
                    j == i && continue
                    acc += s[i] != s[j] ? -W[i, j] : W[i, j]
                end
                delta[i] = acc
            end
            delta[1] = Inf
            dmin, imin = findmin(delta)
            dmin ≥ -1e-12 && break
            s[imin] = !s[imin]
            val += dmin
        end
        if val < best_val
            best_s, best_val = s, val
        end
        best_val ≤ max_value && break
    end
    y = cut_vector(best_s, n)
    return y, dot(y, direction)
end

function current_tolerance(lmo::MaxCutLMO)
    p = lmo.policy
    p === :fixed && return lmo.c0
    p === :ls_fixed && return lmo.c0
    p === :adaptive && return lmo.tau
    p === :openloop_inv && return lmo.c0 * 2 / (lmo.t + 2)
    p === :openloop_sqrt && return lmo.c0 / sqrt(lmo.t + 1)
    p === :gap_05 && return 0.5 * lmo.last_gap
    p === :gap_01 && return 0.1 * lmo.last_gap
    return error("no tolerance for policy $p")
end

function FrankWolfe.compute_weak_separation_point(lmo::MaxCutLMO, direction, max_value; kwargs...)
    lmo.nweak += 1
    if lmo.policy in (:localsearch, :ls_fixed)
        lmo.time_weak += @elapsed (y, value) = local_search(lmo, direction, max_value)
        if value ≤ max_value
            lmo.nls_success += 1
            return remember!(lmo, y), Inf
        end
    end
    if lmo.policy in MIP_POLICIES || lmo.policy === :ls_fixed
        tau = max(current_tolerance(lmo), 0.0)
        lmo.time_weak += @elapsed (y, gap) = mip_solve(lmo, direction, tau)
        if dot(y, direction) ≤ max_value || iszero(gap)
            lmo.tau = min(2 * lmo.tau, lmo.c0)
            lmo.nmip_weak_success += 1
            return remember!(lmo, y), gap
        end
        lmo.tau /= 2
    end
    lmo.nfallback += 1
    return exact_solve(lmo, direction), 0.0
end

function make_instance(seed, n)
    rng = StableRNG(seed)
    E = n * (n - 1) ÷ 2
    r = rand(rng, E)
    f(y) = 1 / 2 * norm(y - r)^2
    function grad!(storage, y)
        @. storage = y - r
        return storage
    end
    return f, grad!
end

const ALGORITHMS = Dict(
    "AFW" => (FrankWolfe.away_frank_wolfe, (lazy=false,)),
    "lazyAFW" => (FrankWolfe.away_frank_wolfe, (lazy=true,)),
    "BPCG" => (FrankWolfe.blended_pairwise_conditional_gradient, (lazy=false,)),
    "lazyBPCG" => (FrankWolfe.blended_pairwise_conditional_gradient, (lazy=true,)),
    "LCG" => (FrankWolfe.lazified_conditional_gradient, NamedTuple()),
)
const POLICIES = [
    :exact,
    :fixed,
    :adaptive,
    :openloop_inv,
    :openloop_sqrt,
    :gap_05,
    :gap_01,
    :localsearch,
    :ls_fixed,
]

function run_one(algname, seed, policy, time_budget, n, traj_io)
    alg, kw = ALGORITHMS[algname]
    f, grad! = make_instance(seed, n)
    # starting vertex and initial FW gap g0, computed with a separate exact oracle
    setup_lmo = MaxCutLMO(n, :fixed, 1.0)
    y0 = FrankWolfe.compute_extreme_point(setup_lmo, -ones(n * (n - 1) ÷ 2))
    g = similar(y0)
    grad!(g, y0)
    g0 = dot(g, y0) - dot(g, FrankWolfe.compute_extreme_point(setup_lmo, g))
    lmo = MaxCutLMO(n, policy === :exact ? :fixed : policy, g0 / 2)
    last_logged = Ref(-Inf)
    callback = function (state, args...)
        lmo.t = state.t
        if isfinite(state.dual_gap) && state.dual_gap > 0
            lmo.last_gap = state.dual_gap
        end
        if state.t ≤ 50 || state.time - last_logged[] ≥ 0.05
            last_logged[] = state.time
            println(
                traj_io,
                join(
                    (
                        algname,
                        seed,
                        policy,
                        state.t,
                        state.time,
                        state.primal,
                        FrankWolfe.steptype_string[Symbol(state.step_type)],
                    ),
                    ",",
                ),
            )
        end
        return true
    end
    wall = @elapsed res = alg(
        f,
        grad!,
        lmo,
        copy(y0);
        epsilon=1e-6,
        max_iteration=10^6,
        timeout=time_budget,
        weak_separation=policy !== :exact,
        callback=callback,
        kw...,
    )
    return (
        alg=algname,
        seed=seed,
        policy=policy,
        wall=wall,
        primal=res.primal,
        dual_gap=res.dual_gap,
        status=res.status,
        iterations=lmo.t,
        nexact=lmo.nexact,
        nweak=lmo.nweak,
        nfallback=lmo.nfallback,
        nls_success=lmo.nls_success,
        nmip_weak_success=lmo.nmip_weak_success,
        time_exact=lmo.time_exact,
        time_weak=lmo.time_weak,
        g0=g0,
    )
end

function main(args)
    algname = args[1]
    outdir = args[2]
    time_budget = length(args) ≥ 3 ? parse(Float64, args[3]) : 60.0
    n = length(args) ≥ 4 ? parse(Int, args[4]) : 22
    seeds = length(args) ≥ 5 ? parse.(Int, args[5:end]) : [1, 2, 3]
    mkpath(outdir)
    # warm-up on a small instance to exclude compilation from the timings
    for policy in (:exact, :adaptive, :localsearch, :ls_fixed)
        run_one(algname, 1, policy, 2.0, 8, devnull)
    end
    open(joinpath(outdir, "$(algname)_trajectories.csv"), "w") do traj_io
        println(traj_io, "alg,seed,policy,t,time,primal,step")
        open(joinpath(outdir, "$(algname)_summary.csv"), "w") do sum_io
            header = nothing
            for seed in seeds, policy in POLICIES
                s = run_one(algname, seed, policy, time_budget, n, traj_io)
                if header === nothing
                    header = join(keys(s), ",")
                    println(sum_io, header)
                end
                println(sum_io, join(values(s), ","))
                flush(sum_io)
                flush(traj_io)
                println(s)
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
