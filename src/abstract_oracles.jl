
"""
    LinearMinimizationOracle

Supertype for linear minimization oracles.

All LMOs must implement `compute_extreme_point(lmo::LMO, direction)`
and return a vector `v` of the appropriate type.

See also: [`compute_extreme_point`](@ref).
"""
abstract type LinearMinimizationOracle end

"""
    compute_extreme_point(lmo::LinearMinimizationOracle, direction; kwargs...)

Computes the point `argmin_{v ∈ C} v ⋅ direction`
with `C` the set represented by the LMO.
Most LMOs feature `v` as a keyword argument that allows for an in-place computation whenever `v` is dense.
All LMOs should accept keyword arguments that they can ignore.
"""
function compute_extreme_point end

"""
    compute_weak_separation_point(lmo, direction, max_value; kwargs...) -> (vertex, gap)

Weak separation oracle for a given LMO.
Unlike [`compute_extreme_point`](@ref), `compute_weak_separation_point` may return a suboptimal `vertex`,
which must still be a valid extreme point of the feasible set.

If an inexact vertex is returned:
- `⟨vertex, direction⟩ ≤ max_value`, i.e., the vertex achieves the required improvement;
- `⟨vertex, direction⟩ ≤ ⟨v_opt, direction⟩ + gap` with `v_opt` an exact minimizer.
  If the algorithm computing the vertex provides an optimality bound, `gap` must be valid;
  otherwise (e.g., the vertex comes from a heuristic) `gap = Inf`.

Otherwise, the oracle returns an exact minimizer, in which case `⟨vertex, direction⟩`
may be greater than `max_value` and `gap` must be zero.

The default implementation calls [`compute_extreme_point`](@ref) and returns a zero gap.
"""
function compute_weak_separation_point(lmo, direction, max_value; kwargs...)
    v = compute_extreme_point(lmo, direction; kwargs...)
    gap = zero(eltype(v)) * zero(eltype(direction))
    return v, gap
end

"""
    weak_separation_or_exact_vertex(lmo, direction, dot_x, required_progress)

Internal helper calling the weak separation oracle of `lmo` to find a vertex `v` with
`dot_x - ⟨v, direction⟩ ≥ required_progress`, where `dot_x = ⟨x, direction⟩`.
If the oracle returns an inexact vertex that does not achieve the required progress
(e.g., because of floating-point errors), the exact LMO is called instead.
Returns `(v, gap)` as [`compute_weak_separation_point`](@ref).
"""
function weak_separation_or_exact_vertex(lmo, direction, dot_x, required_progress)
    (v, gap) = compute_weak_separation_point(lmo, direction, dot_x - required_progress)
    if !iszero(gap) && dot_x - dot(v, direction) < required_progress
        v = compute_extreme_point(lmo, direction)
        gap = zero(gap)
    end
    return v, gap
end

"""
    CachedLMO{LMO}

Oracle wrapping another one of type `LMO`.
Subtypes of `CachedLMO` contain a cache of
previous solutions.

By convention, the inner oracle is named `inner`.
Cached optimizers are expected to implement `Base.empty!` and `Base.length`.
"""
abstract type CachedLMO{LMO<:LinearMinimizationOracle} <: LinearMinimizationOracle end

# by default do nothing and return the LMO itself
Base.empty!(lmo::CachedLMO) = lmo
Base.length(::CachedLMO) = 0

"""
    SingleLastCachedLMO{LMO, VT}

Caches only the last result from an LMO and stores it in `last_vertex`.
Vertices of `LMO` have to be of type `VT` if provided.
"""
mutable struct SingleLastCachedLMO{LMO,A} <: CachedLMO{LMO}
    last_vertex::Union{Nothing,A}
    inner::LMO
end

# initializes with no cache by default
SingleLastCachedLMO(lmo::LMO) where {LMO<:LinearMinimizationOracle} =
    SingleLastCachedLMO{LMO,AbstractVector}(nothing, lmo)

function compute_extreme_point(
    lmo::SingleLastCachedLMO,
    direction;
    v=nothing,
    threshold=-Inf,
    store_cache=true,
    kwargs...,
)
    if lmo.last_vertex !== nothing && isfinite(threshold)
        if dot(lmo.last_vertex, direction) ≤ threshold # cache is a sufficiently-decreasing direction
            return lmo.last_vertex
        end
    end
    v = compute_extreme_point(lmo.inner, direction, kwargs...)
    if store_cache
        lmo.last_vertex = v
    end
    return v
end

# the gap is zero if the inner oracle is called, infinite if the cached vertex is returned
function compute_weak_separation_point(
    lmo::SingleLastCachedLMO,
    direction,
    max_value;
    store_cache=true,
    kwargs...,
)
    if lmo.last_vertex !== nothing && isfinite(max_value)
        # cache is a sufficiently-decreasing direction
        if dot(lmo.last_vertex, direction) ≤ max_value
            T = promote_type(eltype(lmo.last_vertex), eltype(direction))
            return lmo.last_vertex, T(Inf)
        end
    end
    v = compute_extreme_point(lmo.inner, direction; kwargs...)
    if store_cache
        lmo.last_vertex = v
    end
    T = promote_type(eltype(v), eltype(direction))
    return v, zero(T)
end

function Base.empty!(lmo::SingleLastCachedLMO)
    lmo.last_vertex = nothing
    return lmo
end

Base.length(lmo::SingleLastCachedLMO) = Int(lmo.last_vertex !== nothing)

"""
    MultiCacheLMO{N, LMO, A}

Cache for an LMO storing up to `N` vertices in the cache, removed in FIFO style.
`oldest_idx` keeps track of the oldest index in the tuple, i.e. to replace next.
`VT`, if provided, must be the type of vertices returned by `LMO`
"""
mutable struct MultiCacheLMO{N,LMO<:LinearMinimizationOracle,A} <: CachedLMO{LMO}
    vertices::NTuple{N,Union{A,Nothing}}
    inner::LMO
    oldest_idx::Int
end

function MultiCacheLMO{N,LMO,A}(lmo::LMO) where {N,LMO<:LinearMinimizationOracle,A}
    return MultiCacheLMO{N,LMO,A}(ntuple(_ -> nothing, Val{N}()), lmo, 1)
end

function MultiCacheLMO{N}(lmo::LMO) where {N,LMO<:LinearMinimizationOracle}
    return MultiCacheLMO{N,LMO,AbstractVector}(ntuple(_ -> nothing, Val{N}()), lmo, 1)
end

# arbitrary default to 10 points
function MultiCacheLMO(lmo::LMO) where {LMO<:LinearMinimizationOracle}
    return MultiCacheLMO{10}(lmo)
end

# type-unstable
function MultiCacheLMO(n::Integer, lmo::LMO) where {LMO<:LinearMinimizationOracle}
    return MultiCacheLMO{n}(lmo)
end

function Base.empty!(lmo::MultiCacheLMO{N}) where {N}
    lmo.vertices = ntuple(_ -> nothing, Val{N}())
    lmo.oldest_idx = 1
    return lmo
end

Base.length(lmo::MultiCacheLMO) = count(!isnothing, lmo.vertices)

"""
Compute the extreme point with a multi-vertex cache.
`store_cache` indicates whether the newly-computed point should be stored in cache.
`greedy` determines if we should return the first point with dot-product
below `threshold` or look for the best one.
"""
function compute_extreme_point(
    lmo::MultiCacheLMO{N},
    direction;
    v=nothing,
    threshold=-Inf,
    store_cache=true,
    greedy=false,
    kwargs...,
) where {N}
    if isfinite(threshold)
        best_idx = -1
        best_val = Inf
        best_v = nothing
        # create an iteration order to visit most recent vertices first
        iter_order = if lmo.oldest_idx > 1
            Iterators.flatten((lmo.oldest_idx-1:-1:1, N:-1:lmo.oldest_idx))
        else
            N:-1:1
        end
        for idx in iter_order
            if lmo.vertices[idx] !== nothing
                v = lmo.vertices[idx]
                new_val = dot(v, direction)
                if new_val ≤ threshold # cache is a sufficiently-decreasing direction
                    # if greedy, stop and return point
                    if greedy
                        return v
                    end
                    # otherwise, keep the index only if better than incumbent
                    if new_val < best_val
                        best_idx = idx
                        best_val = new_val
                        best_v = v
                    end
                end
            end
        end
        if best_idx > 0
            return best_v
        end
    end
    # no interesting point found, computing new
    v = compute_extreme_point(lmo.inner, direction, kwargs...)
    if store_cache
        tup = Base.setindex(lmo.vertices, v, lmo.oldest_idx)
        lmo.vertices = tup
        # if oldest_idx was last, we get back to 1, otherwise we increment oldest index
        lmo.oldest_idx = lmo.oldest_idx < N ? lmo.oldest_idx + 1 : 1
    end
    return v
end


"""
    VectorCacheLMO{LMO, VT}

Cache for an LMO storing an unbounded number of vertices of type `VT` in the cache.
`VT`, if provided, must be the type of vertices returned by `LMO`
"""
mutable struct VectorCacheLMO{LMO<:LinearMinimizationOracle,VT} <: CachedLMO{LMO}
    vertices::Vector{VT}
    inner::LMO
end

function VectorCacheLMO{LMO,VT}(lmo::LMO) where {VT,LMO<:LinearMinimizationOracle}
    return VectorCacheLMO{LMO,VT}(VT[], lmo)
end

function VectorCacheLMO(lmo::LMO) where {LMO<:LinearMinimizationOracle}
    return VectorCacheLMO{LMO,Vector{Float64}}(AbstractVector[], lmo)
end

function Base.empty!(lmo::VectorCacheLMO)
    empty!(lmo.vertices)
    return lmo
end

Base.length(lmo::VectorCacheLMO) = length(lmo.vertices)

function compute_extreme_point(
    lmo::VectorCacheLMO,
    direction;
    v=nothing,
    threshold=-Inf,
    store_cache=true,
    greedy=false,
    kwargs...,
)
    if isempty(lmo.vertices)
        v = compute_extreme_point(lmo.inner, direction)
        if store_cache
            push!(lmo.vertices, v)
        end
        return v
    end
    best_idx = -1
    best_val = Inf
    best_v = nothing
    for idx in reverse(eachindex(lmo.vertices))
        @inbounds v = lmo.vertices[idx]
        new_val = dot(v, direction)
        if new_val ≤ threshold
            # stop, store and return
            if greedy
                return v
            end
            # otherwise, compare to incumbent
            if new_val < best_val
                best_v = v
                best_val = new_val
                best_idx = idx
            end
        end
    end
    v = best_v
    if best_idx < 0
        v = compute_extreme_point(lmo.inner, direction)
        if store_cache
            # note: we do not check for duplicates. hence you might end up with more vertices,
            # in fact up to number of dual steps many, that might be already in the cache
            # in order to reach this point, if v was already in the cache is must not meet the threshold (otherwise we would have returned it)
            # and it is the best possible, hence we will perform a dual step on the outside.
            #
            # note: another possibility could be to test against that in the if statement but then you might end you recalculating the same vertex a few times.
            # as such this might be a better tradeoff, i.e., to not check the set for duplicates and potentially accept #dualSteps many duplicates.
            push!(lmo.vertices, v)
        end
    end
    return v
end

"""
    compute_weak_separation_point(lmo::VectorCacheLMO, direction, max_value; store_cache=true, greedy=false, weak_separation=false, kwargs...)

Looks up the cache for a vertex `v` with `⟨v, direction⟩ ≤ max_value`, returned with an infinite gap.
If `greedy`, the first such vertex found is returned, otherwise the best one in the cache.
If no cached vertex satisfies the condition, the inner oracle is called:
its weak separation oracle if `weak_separation` is `true`, its exact LMO otherwise.
"""
function compute_weak_separation_point(
    lmo::VectorCacheLMO,
    direction,
    max_value;
    store_cache=true,
    greedy=false,
    weak_separation=false,
    kwargs...,
)
    best_idx = -1
    best_val = Inf
    best_v = nothing
    for idx in reverse(eachindex(lmo.vertices))
        @inbounds v = lmo.vertices[idx]
        new_val = dot(v, direction)
        if new_val ≤ max_value
            if greedy
                T = promote_type(eltype(v), eltype(direction))
                return v, T(Inf)
            end
            # otherwise, compare to incumbent
            if new_val < best_val
                best_v = v
                best_val = new_val
                best_idx = idx
            end
        end
    end
    if best_idx > 0
        T = promote_type(eltype(best_v), eltype(direction))
        return best_v, T(Inf)
    end
    # no satisfactory vertex found in the cache, call the inner oracle
    v, gap = if weak_separation
        compute_weak_separation_point(lmo.inner, direction, max_value; kwargs...)
    else
        v = compute_extreme_point(lmo.inner, direction; kwargs...)
        v, zero(eltype(v))
    end
    if store_cache
        # see the note on duplicates in compute_extreme_point(::VectorCacheLMO, ...)
        push!(lmo.vertices, v)
    end
    T = promote_type(eltype(v), eltype(direction))
    return v, T(gap)
end

"""
    SubspaceLMO{LMO, TD, TI}

Subspace LMO for the deflation operator defined by `TD`
and the inflation operator defined by `TI`.
Computations are performed in the deflated subspace, and the
effective call of the LMO first inflates the gradient, then
uses the full LMO, and finally deflates the output.

Deflation operators typically project onto symmetric subspaces
or select relevant elements of a full tensor.
Scalar products should be treated carefully to ensure correctness
of the results; see also the companion `SubspaceVector` structure.
"""
struct SubspaceLMO{LMO<:LinearMinimizationOracle,TD,TI} <: LinearMinimizationOracle
    lmo::LMO
    deflate::TD
    inflate::TI
    function SubspaceLMO(
        lmo::LMO,
        deflate,
        inflate=(x, lmo) -> x,
    ) where {LMO<:LinearMinimizationOracle}
        return new{typeof(lmo),typeof(deflate),typeof(inflate)}(lmo, deflate, inflate)
    end
end

function compute_extreme_point(sym::SubspaceLMO, direction; kwargs...)
    return sym.deflate(compute_extreme_point(sym.lmo, sym.inflate(direction, sym.lmo)), sym.lmo)
end
