module Test_weak_separation_maxcut

# Correctness of the Max-Cut weak separation oracles of
# examples/weak_separation_maxcut_policies.jl on small instances, against brute force.

using FrankWolfe
using LinearAlgebra
using Test
using StableRNGs

include(joinpath(@__DIR__, "..", "examples", "weak_separation_maxcut_policies.jl"))

function brute_force(d, n)
    best = Inf
    for mask in 0:(2^(n-1)-1)
        s = vcat(false, [(mask >> k) & 1 == 1 for k in 0:(n-2)])
        best = min(best, dot(cut_vector(s, n), d))
    end
    return best
end

is_cut(y, lmo) = y == cut_vector(sides_from_cut(y, lmo.idx, lmo.n), lmo.n)

@testset "Max-Cut oracles against brute force" begin
    for n in (5, 7), trial in 1:5
        E = n * (n - 1) ÷ 2
        d = randn(StableRNG(100n + trial), E)
        lmo = MaxCutLMO(n, :localsearch, 1.0)
        y = FrankWolfe.compute_extreme_point(lmo, d)
        @test is_cut(y, lmo)
        @test dot(y, d) ≈ brute_force(d, n) atol = 1e-8
        d2 = d .+ 0.3 .* randn(StableRNG(trial), E)
        opt2 = brute_force(d2, n)
        for policy in (:localsearch, :ls_fixed, :fixed), max_value in (opt2 + 0.5, opt2 - 0.1)
            weak_lmo = MaxCutLMO(n, policy, 1.0)
            push!(weak_lmo.pool, BitVector(sides_from_cut(y, lmo.idx, n)))
            (v, gap) = FrankWolfe.compute_weak_separation_point(weak_lmo, d2, max_value)
            @test is_cut(v, weak_lmo)
            @test gap ≥ 0
            # either the threshold is met, or the vertex is exact with a zero gap
            @test dot(v, d2) ≤ max_value || (gap == 0 && dot(v, d2) ≈ opt2)
            @test dot(v, d2) - opt2 ≤ gap + 1e-8
        end
    end
end

@testset "Algorithms with Max-Cut local search" begin
    n = 7
    f, grad! = make_instance(1, n)
    y0 = FrankWolfe.compute_extreme_point(MaxCutLMO(n, :fixed, 1.0), -ones(n * (n - 1) ÷ 2))
    for (alg, kw) in values(ALGORITHMS)
        exact_lmo = MaxCutLMO(n, :fixed, 1.0)
        res_exact = alg(f, grad!, exact_lmo, copy(y0); max_iteration=50, kw...)
        weak_lmo = MaxCutLMO(n, :localsearch, 1.0)
        res_weak = alg(f, grad!, weak_lmo, copy(y0); max_iteration=50, weak_separation=true, kw...)
        @test weak_lmo.nls_success > 0
        @test is_cut(res_weak.v, weak_lmo)
        @test res_weak.primal - res_weak.dual_gap ≤ res_exact.primal + 1e-8
        @test res_exact.primal - res_exact.dual_gap ≤ res_weak.primal + 1e-8
    end
end

end # module
