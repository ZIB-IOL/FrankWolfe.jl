module Test_weak_separation_mip

# Weak separation with a MIP-based LMO over a multidimensional knapsack polytope
#   conv{x ∈ {0,1}^n : A x ≤ b},
# where linear minimization is NP-hard.
# The exact oracle solves the MIP with zero optimality gap.
# The weak oracle solves the same MIP with a positive absolute gap tolerance,
# returning a vertex with a valid, finite gap (incumbent value minus best bound).
# The incumbent meets the threshold `max_value` whenever the tolerance is at most
# `max_value - opt`, which shrinks as the algorithms converge: the tolerance is thus
# adapted, halved when the incumbent misses the threshold, doubled (up to its initial value) otherwise.

using FrankWolfe
using LinearAlgebra
using Test
using StableRNGs
import HiGHS
import MathOptInterface as MOI

"""
    MIPKnapsackLMO

Test LMO wrapping a `MathOptLMO` over a multidimensional knapsack.
`weak_abs_gap` is the current absolute gap tolerance used in weak separation calls,
adapted between calls and bounded by `max_abs_gap`.
The counters track exact solves, weak solves, and weak solves for which
the inexact vertex did not meet `max_value` and an exact solve followed.
"""
mutable struct MIPKnapsackLMO <: FrankWolfe.LinearMinimizationOracle
    inner::FrankWolfe.MathOptLMO
    weak_abs_gap::Float64
    max_abs_gap::Float64
    nexact::Int
    nweak::Int
    nfallback::Int
end

function MIPKnapsackLMO(A, b; weak_abs_gap=1e-2)
    o = HiGHS.Optimizer()
    MOI.set(o, MOI.Silent(), true)
    # HiGHS defaults to a 1e-4 relative gap: exactness requires setting it to zero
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
    return MIPKnapsackLMO(FrankWolfe.MathOptLMO(o), weak_abs_gap, weak_abs_gap, 0, 0, 0)
end

function _solve(lmo::MIPKnapsackLMO, direction, abs_gap)
    MOI.set(lmo.inner.o, MOI.AbsoluteGapTolerance(), abs_gap)
    v = FrankWolfe.compute_extreme_point(lmo.inner, direction)
    # remove solver noise on binary values
    return round.(v)
end

function FrankWolfe.compute_extreme_point(lmo::MIPKnapsackLMO, direction; kwargs...)
    lmo.nexact += 1
    return _solve(lmo, direction, 0.0)
end

function FrankWolfe.compute_weak_separation_point(
    lmo::MIPKnapsackLMO,
    direction,
    max_value;
    kwargs...,
)
    lmo.nweak += 1
    v = _solve(lmo, direction, lmo.weak_abs_gap)
    value = dot(v, direction)
    bound = MOI.get(lmo.inner.o, MOI.ObjectiveBound())
    gap = max(value - bound, zero(value))
    if value ≤ max_value || iszero(gap)
        lmo.weak_abs_gap = min(2 * lmo.weak_abs_gap, lmo.max_abs_gap)
        return v, gap
    end
    # the inexact vertex does not achieve the required progress: solve exactly
    lmo.weak_abs_gap /= 2
    lmo.nfallback += 1
    lmo.nexact += 1
    return _solve(lmo, direction, 0.0), zero(gap)
end

const n = 20
const m = 4
const rng = StableRNG(42)
const A = rand(rng, 1:20, m, n) * 1.0
const b = vec(sum(A, dims=2)) / 3
# reference point inside [0,1]^n, the optimum is its projection onto the knapsack polytope
const ref_point = rand(rng, n)
f(x) = 1 / 2 * norm(x - ref_point)^2
function grad!(storage, x)
    @. storage = x - ref_point
    return storage
end

is_feasible_vertex(v) = all(v .∈ Ref((0.0, 1.0))) && all(A * v .≤ b .+ 1e-9)

@testset "MIP weak separation oracle" begin
    lmo = MIPKnapsackLMO(A, b, weak_abs_gap=0.5)
    # keep the tolerance fixed for the oracle tests
    lmo.max_abs_gap = 0.0
    direction = randn(StableRNG(1), n)
    v_exact = FrankWolfe.compute_extreme_point(lmo, direction)
    @test is_feasible_vertex(v_exact)
    opt = dot(v_exact, direction)
    # a loose threshold is met by the inexact vertex, with a valid gap below the tolerance
    lmo.weak_abs_gap = 0.5
    (v, gap) = FrankWolfe.compute_weak_separation_point(lmo, direction, opt + 1.0)
    @test is_feasible_vertex(v)
    @test dot(v, direction) ≤ opt + 1.0
    @test 0 ≤ gap ≤ 0.5 + 1e-6
    @test dot(v, direction) - opt ≤ gap + 1e-6
    # a threshold below the optimum cannot be met: exact vertex with zero gap
    lmo.weak_abs_gap = 0.5
    (w, gap2) = FrankWolfe.compute_weak_separation_point(lmo, direction, opt - 1.0)
    @test gap2 == 0
    @test dot(w, direction) ≈ opt atol = 1e-6
    # gap validity over random directions
    for seed in 2:20
        d = randn(StableRNG(seed), n)
        opt_d = dot(FrankWolfe.compute_extreme_point(lmo, d), d)
        lmo.weak_abs_gap = 0.5
        (v, gap) = FrankWolfe.compute_weak_separation_point(lmo, d, opt_d + 0.5)
        @test gap ≤ 0.5 + 1e-6
        @test is_feasible_vertex(v)
        @test opt_d - 1e-6 ≤ dot(v, d) ≤ opt_d + gap + 1e-6
    end
end

@testset "Algorithms with MIP weak separation" begin
    x0 = FrankWolfe.compute_extreme_point(MIPKnapsackLMO(A, b), -ones(n))
    # the runs are not expected to converge to epsilon within max_iteration,
    # the tests check consistency properties instead
    epsilon = 1e-5
    runs = [
        # non-lazy variants solve one MIP per iteration, fewer iterations keep the test fast
        ("AFW", FrankWolfe.away_frank_wolfe, (lazy=false, max_iteration=30)),
        ("lazy AFW", FrankWolfe.away_frank_wolfe, (lazy=true, max_iteration=100)),
        ("BPCG", FrankWolfe.blended_pairwise_conditional_gradient, (lazy=false, max_iteration=30)),
        (
            "lazy BPCG",
            FrankWolfe.blended_pairwise_conditional_gradient,
            (lazy=true, max_iteration=100),
        ),
        ("LCG", FrankWolfe.lazified_conditional_gradient, (max_iteration=100,)),
    ]
    for (name, alg, kw) in runs
        @testset "$name" begin
            results = map((false, true)) do weak_separation
                lmo = MIPKnapsackLMO(A, b, weak_abs_gap=0.1)
                steps = Dict{FrankWolfe.StepType,Int}()
                callback = function (state, args...)
                    steps[state.step_type] = get(steps, state.step_type, 0) + 1
                    return true
                end
                res = alg(
                    f,
                    grad!,
                    lmo,
                    copy(x0);
                    epsilon=epsilon,
                    weak_separation=weak_separation,
                    callback=callback,
                    kw...,
                )
                return (res=res, lmo=lmo, steps=steps)
            end
            exact, weak = results
            @test exact.lmo.nweak == 0
            @test weak.lmo.nweak > 0
            @test get(weak.steps, FrankWolfe.ST_WEAKSEP, 0) > 0
            @test get(exact.steps, FrankWolfe.ST_WEAKSEP, 0) == 0
            @test is_feasible_vertex(weak.res.v)
            for r in (exact, weak)
                @test r.res.primal < f(x0)
                # the final dual gap is computed with the exact oracle
                @test 0 ≤ r.res.dual_gap < Inf
            end
            # each run yields a valid lower bound on the optimum, below the other run's primal value
            @test weak.res.primal - weak.res.dual_gap ≤ exact.res.primal + 1e-8
            @test exact.res.primal - exact.res.dual_gap ≤ weak.res.primal + 1e-8
        end
    end
end

end # module
