# Benchmark of gap tolerance policies for a MIP-based weak separation oracle.
#
# Feasible set: multidimensional knapsack polytope conv{x ∈ {0,1}^n : A x ≤ b}.
# Objective: f(x) = ½‖x - r‖² for a random r ∈ [0,1]^n.
# Exact oracle: HiGHS with zero absolute and relative MIP gap.
# Weak oracle: HiGHS with a positive MOI.AbsoluteGapTolerance τ; the incumbent v is returned
# with gap = ⟨v, d⟩ - (best bound) if it meets the threshold, otherwise an exact solve follows.
#
# Policies for τ (c0 = g0 / 2, g0 the FW gap at x0):
#   exact          no weak separation
#   fixed          τ = c0
#   adaptive       τ halved after a miss, doubled (≤ c0) after a success
#   openloop_inv   τ_t = c0 * 2 / (t + 2)
#   openloop_sqrt  τ_t = c0 / sqrt(t + 1)
#   gap_0.5        τ = 0.5 * g, g the last finite dual gap reported by the algorithm
#   gap_0.1        τ = 0.1 * g
#
# Usage: julia --project=<env with FrankWolfe, HiGHS, MathOptInterface, StableRNGs>
#        weak_separation_tolerance_policies.jl <algorithm> <output_dir> [time_budget] [seeds...]
# with <algorithm> one of AFW, lazyAFW, BPCG, lazyBPCG, LCG.
# Writes <output_dir>/<algorithm>_trajectories.csv and <output_dir>/<algorithm>_summary.csv.

using FrankWolfe
using LinearAlgebra
using StableRNGs
import HiGHS
import MathOptInterface as MOI

mutable struct PolicyKnapsackLMO <: FrankWolfe.LinearMinimizationOracle
    inner::FrankWolfe.MathOptLMO
    policy::Symbol
    c0::Float64
    tau::Float64          # current tolerance for the adaptive policy
    t::Int                # current iteration, set by the callback
    last_gap::Float64     # last finite dual gap reported, set by the callback
    nexact::Int
    nweak::Int
    nfallback::Int
    time_exact::Float64
    time_weak::Float64
end

function PolicyKnapsackLMO(A, b, policy, c0)
    o = HiGHS.Optimizer()
    MOI.set(o, MOI.Silent(), true)
    MOI.set(o, MOI.RelativeGapTolerance(), 0.0)
    MOI.set(o, MOI.AbsoluteGapTolerance(), 0.0)
    m, n = size(A)
    x = MOI.add_variables(o, n)
    for xi in x
        MOI.add_constraint(o, xi, MOI.ZeroOne())
    end
    for i in 1:m
        f = MOI.ScalarAffineFunction(MOI.ScalarAffineTerm.(A[i, :], x), 0.0)
        MOI.add_constraint(o, f, MOI.LessThan(b[i]))
    end
    obj = MOI.ScalarAffineFunction(MOI.ScalarAffineTerm.(zeros(n), x), 0.0)
    MOI.set(o, MOI.ObjectiveFunction{typeof(obj)}(), obj)
    return PolicyKnapsackLMO(FrankWolfe.MathOptLMO(o), policy, c0, c0, 0, 2c0, 0, 0, 0, 0.0, 0.0)
end

function current_tolerance(lmo::PolicyKnapsackLMO)
    p = lmo.policy
    p === :fixed && return lmo.c0
    p === :adaptive && return lmo.tau
    p === :openloop_inv && return lmo.c0 * 2 / (lmo.t + 2)
    p === :openloop_sqrt && return lmo.c0 / sqrt(lmo.t + 1)
    p === :gap_05 && return 0.5 * lmo.last_gap
    p === :gap_01 && return 0.1 * lmo.last_gap
    return error("unknown policy $p")
end

function _solve(lmo::PolicyKnapsackLMO, direction, abs_gap)
    MOI.set(lmo.inner.o, MOI.AbsoluteGapTolerance(), abs_gap)
    return round.(FrankWolfe.compute_extreme_point(lmo.inner, direction))
end

function FrankWolfe.compute_extreme_point(lmo::PolicyKnapsackLMO, direction; kwargs...)
    lmo.nexact += 1
    lmo.time_exact += @elapsed v = _solve(lmo, direction, 0.0)
    return v
end

function FrankWolfe.compute_weak_separation_point(
    lmo::PolicyKnapsackLMO,
    direction,
    max_value;
    kwargs...,
)
    lmo.nweak += 1
    tau = max(current_tolerance(lmo), 0.0)
    lmo.time_weak += @elapsed v = _solve(lmo, direction, tau)
    value = dot(v, direction)
    bound = MOI.get(lmo.inner.o, MOI.ObjectiveBound())
    gap = max(value - bound, zero(value))
    if value ≤ max_value || iszero(gap)
        lmo.tau = min(2 * lmo.tau, lmo.c0)
        return v, gap
    end
    lmo.tau /= 2
    lmo.nfallback += 1
    lmo.nexact += 1
    lmo.time_exact += @elapsed v = _solve(lmo, direction, 0.0)
    return v, zero(gap)
end

function make_instance(seed; n=30, m=5)
    rng = StableRNG(seed)
    A = rand(rng, 1:20, m, n) * 1.0
    b = vec(sum(A, dims=2)) / 3
    r = rand(rng, n)
    f(x) = 1 / 2 * norm(x - r)^2
    function grad!(storage, x)
        @. storage = x - r
        return storage
    end
    return A, b, f, grad!
end

const ALGORITHMS = Dict(
    "AFW" => (FrankWolfe.away_frank_wolfe, (lazy=false,)),
    "lazyAFW" => (FrankWolfe.away_frank_wolfe, (lazy=true,)),
    "BPCG" => (FrankWolfe.blended_pairwise_conditional_gradient, (lazy=false,)),
    "lazyBPCG" => (FrankWolfe.blended_pairwise_conditional_gradient, (lazy=true,)),
    "LCG" => (FrankWolfe.lazified_conditional_gradient, NamedTuple()),
)
const POLICIES = [:exact, :fixed, :adaptive, :openloop_inv, :openloop_sqrt, :gap_05, :gap_01]

function run_one(algname, seed, policy, time_budget, traj_io)
    alg, kw = ALGORITHMS[algname]
    A, b, f, grad! = make_instance(seed)
    n = size(A, 2)
    # starting vertex and initial FW gap g0, computed with a separate exact oracle
    setup_lmo = PolicyKnapsackLMO(A, b, :fixed, 1.0)
    x0 = FrankWolfe.compute_extreme_point(setup_lmo, -ones(n))
    g = similar(x0)
    grad!(g, x0)
    g0 = dot(g, x0) - dot(g, FrankWolfe.compute_extreme_point(setup_lmo, g))
    lmo = PolicyKnapsackLMO(A, b, policy === :exact ? :fixed : policy, g0 / 2)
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
        copy(x0);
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
        time_exact=lmo.time_exact,
        time_weak=lmo.time_weak,
        g0=g0,
    )
end

function main(args)
    algname = args[1]
    outdir = args[2]
    time_budget = length(args) ≥ 3 ? parse(Float64, args[3]) : 40.0
    seeds = length(args) ≥ 4 ? parse.(Int, args[4:end]) : [1, 2, 3]
    mkpath(outdir)
    # warm-up to exclude compilation from the timings
    run_one(algname, 1, :adaptive, 2.0, devnull)
    run_one(algname, 1, :exact, 2.0, devnull)
    open(joinpath(outdir, "$(algname)_trajectories.csv"), "w") do traj_io
        println(traj_io, "alg,seed,policy,t,time,primal,step")
        open(joinpath(outdir, "$(algname)_summary.csv"), "w") do sum_io
            header = nothing
            for seed in seeds, policy in POLICIES
                s = run_one(algname, seed, policy, time_budget, traj_io)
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
