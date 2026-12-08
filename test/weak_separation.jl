module Test_weak_separation

using FrankWolfe
using LinearAlgebra
using Test

"""
A test LMO representing the feasible set [0,1]^n.
`nops` tracks the number of operations performed.
"""
mutable struct Hypercube <: FrankWolfe.LinearMinimizationOracle
    nops::Int
end

Hypercube() = Hypercube(0)

function FrankWolfe.compute_extreme_point(
    lmo::Hypercube,
    direction::AbstractArray{T};
    kwargs...,
) where {T}
    v = similar(direction, T)
    v .= 0
    for idx in eachindex(v)
        if direction[idx] < 0
            v[idx] = 1
        end
    end
    lmo.nops += length(v)
    return v
end

# a very naive implementation of a weak separation oracle without a gap (a heuristic)
# we stop iterating through the indices whenever we obtain sufficient progress
function FrankWolfe.compute_weak_separation_point(
    lmo::Hypercube,
    direction::AbstractArray{T},
    max_value;
    kwargs...,
) where {T}
    v = similar(direction, T)
    v .= 0
    res = zero(T)
    gap = zero(T)
    nops = 0
    for idx in eachindex(v)
        nops += 1
        if direction[idx] < 0
            v[idx] = 1
            res += direction[idx]
        end
        if res <= max_value && idx != lastindex(v)
            gap = T(Inf)
            break
        end
    end
    lmo.nops += nops
    return v, gap
end

@testset "Basic behaviour" begin
    lmo = Hypercube()
    direction = rand(4, 2)
    v = FrankWolfe.compute_extreme_point(lmo, direction)
    @test size(v) == size(direction)
    @test norm(v) == 0
    (w, _) = FrankWolfe.compute_weak_separation_point(lmo, direction, -1)
    @test norm(w) == 0
    direction .*= -1
    direction[end] -= 1
    v = FrankWolfe.compute_extreme_point(lmo, direction)
    @test v == ones(size(direction))
    (w, gap0) = FrankWolfe.compute_weak_separation_point(lmo, direction, -1)
    @test dot(w, direction) <= -1
    @test gap0 == Inf
    (w, gap1) = FrankWolfe.compute_weak_separation_point(lmo, direction, -1.5)
    @test dot(w, direction) <= -1.5
    @test gap1 == Inf
    # asking for too much progress results in exact LMO call
    (w, gap3) = FrankWolfe.compute_weak_separation_point(lmo, direction, -1000)
    @test gap3 == 0.0
    @test w == v
end

@testset "Default and cache implementations" begin
    # default: exact vertex with zero gap
    lmo = FrankWolfe.ProbabilitySimplexLMO(1.0)
    direction = [0.3, -0.2, 0.5]
    (v, gap) = FrankWolfe.compute_weak_separation_point(lmo, direction, 0.0)
    @test v == FrankWolfe.compute_extreme_point(lmo, direction)
    @test gap == 0
    # vector cache: a cached vertex meeting the threshold is returned with infinite gap
    cache = FrankWolfe.VectorCacheLMO{typeof(lmo),typeof(v)}(lmo)
    (v1, gap1) = FrankWolfe.compute_weak_separation_point(cache, direction, -Inf)
    @test gap1 == 0
    @test length(cache) == 1
    direction2 = [0.3, -0.1, -0.15]
    (v2, gap2) = FrankWolfe.compute_weak_separation_point(cache, direction2, 0.0)
    @test v2 == v1
    @test gap2 == Inf
    @test length(cache) == 1
    # no cached vertex meets the threshold: exact call
    (v3, gap3) = FrankWolfe.compute_weak_separation_point(cache, direction2, -0.12)
    @test gap3 == 0
    @test v3 == FrankWolfe.compute_extreme_point(lmo, direction2)
    @test length(cache) == 2
    # single-vertex cache
    single = FrankWolfe.SingleLastCachedLMO(lmo)
    (w1, g1) = FrankWolfe.compute_weak_separation_point(single, direction, 0.0)
    @test g1 == 0
    (w2, g2) = FrankWolfe.compute_weak_separation_point(single, direction2, 0.0)
    @test w2 == w1
    @test g2 == Inf
end

const n = 1000
# reference point to get an optimum with many vertices
const ref_point = [0.4 + idx / n * mod(idx, 2) for idx in 1:n]
f(x) = 1 / 2 / n * sum((x[i] - ref_point[i])^2 for i in eachindex(x))
function grad!(storage, x)
    storage .= x
    storage .-= ref_point
    return storage ./= n
end

@testset "AFW and BPCG with weak separation" begin
    x0 = FrankWolfe.compute_extreme_point(Hypercube(), -ones(n))
    for lazy in (false, true)
        tracking_lmo = FrankWolfe.TrackingLMO(Hypercube())
        res_exact = FrankWolfe.away_frank_wolfe(
            f,
            grad!,
            tracking_lmo,
            x0,
            verbose=false,
            weak_separation=false,
            lazy=lazy,
        )
        tracking_weak = FrankWolfe.TrackingLMO(Hypercube())
        res_weak = FrankWolfe.away_frank_wolfe(
            f,
            grad!,
            tracking_weak,
            x0,
            verbose=false,
            weak_separation=true,
            lazy=lazy,
        )
        @test tracking_lmo.counter < tracking_weak.counter
        @test res_weak.primal ≈ res_exact.primal atol = 1e-6

        tracking_lmo = FrankWolfe.TrackingLMO(Hypercube())
        res_exact = FrankWolfe.blended_pairwise_conditional_gradient(
            f,
            grad!,
            tracking_lmo,
            x0,
            verbose=false,
            weak_separation=false,
            lazy=lazy,
        )
        tracking_weak = FrankWolfe.TrackingLMO(Hypercube())
        res_weak = FrankWolfe.blended_pairwise_conditional_gradient(
            f,
            grad!,
            tracking_weak,
            x0,
            verbose=false,
            weak_separation=true,
            lazy=lazy,
        )
        @test tracking_lmo.counter < tracking_weak.counter
        @test res_weak.primal ≈ res_exact.primal atol = 1e-6
    end
end

@testset "Lazy-FW with weak separation" begin
    x0 = FrankWolfe.compute_extreme_point(Hypercube(), -ones(n))
    tracking_lmo = FrankWolfe.TrackingLMO(Hypercube())
    res_exact = FrankWolfe.lazified_conditional_gradient(
        f,
        grad!,
        tracking_lmo,
        x0,
        verbose=false,
        weak_separation=false,
    )
    tracking_weak = FrankWolfe.TrackingLMO(Hypercube())
    res_weak = FrankWolfe.lazified_conditional_gradient(
        f,
        grad!,
        tracking_weak,
        x0,
        verbose=false,
        weak_separation=true,
    )
    @test tracking_lmo.counter < tracking_weak.counter
    # neither run reaches epsilon within max_iteration on this instance
    @test res_weak.primal ≈ res_exact.primal atol = 1e-4
end

end # module
