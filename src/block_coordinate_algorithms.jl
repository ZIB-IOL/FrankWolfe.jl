"""
Update order for a block-coordinate method.
A `BlockCoordinateUpdateOrder` must implement
```
select_update_indices(::BlockCoordinateUpdateOrder, s::CallbackState, dual_gaps)
```
"""
abstract type BlockCoordinateUpdateOrder end

"""
    select_update_indices(::BlockCoordinateUpdateOrder, s::CallbackState, dual_gaps)

Returns a list of lists of the block indices.
Each sublist represents one round of updates in an iteration. The indices in a list show which blocks should be updated in parallel in one round.
For example, a full update is given by `[1:l]` and a blockwise update by `[[i] for i=1:l]`, where `l` is the number of blocks.
"""
function select_update_indices end

"""
The full update initiates a parallel update of all blocks in one single round.
"""
struct FullUpdate <: BlockCoordinateUpdateOrder end

"""
The cyclic update initiates a sequence of update rounds.
In each round only one block is updated. The order of the blocks is determined by the given order of the LMOs.
"""
struct CyclicUpdate <: BlockCoordinateUpdateOrder
    limit::Int
end

CyclicUpdate() = CyclicUpdate(-1)

"""
The stochastic update initiates a sequence of update rounds.
In each round only one block is updated. The order of the blocks is a random permutation.
"""
struct StochasticUpdate <: BlockCoordinateUpdateOrder
    limit::Int
end

StochasticUpdate() = StochasticUpdate(-1)

"""
The dual gap order initiates one round of `limit` many updates.
The corresponding blocks are sampled with probabilities proportional to their respective dual gaps.
"""
struct DualGapOrder <: BlockCoordinateUpdateOrder
    limit::Int
end

DualGapOrder() = DualGapOrder(-1)

"""
The dual progress order initiates one round of `limit` many updates.
The corresponding blocks are sampled with probabilities proportional to their respective dual progress.
"""
mutable struct DualProgressOrder <: BlockCoordinateUpdateOrder
    limit::Int
    previous_dual_gaps::Vector{Float64}
    dual_progress::Vector{Float64}
    last_indices::Vector{Int}
end

DualProgressOrder() = DualProgressOrder(-1, [], [], [])
DualProgressOrder(i::Int64) = DualProgressOrder(i, [], [], [])

"""
The Lazy update order is discussed in "Flexible block-iterative
analysis for the Frank-Wolfe algorithm," by Braun, Pokutta, &
Woodstock (2024).
`lazy_block` is an index of a computationally expensive block to
update;
`refresh_rate` describes the frequency at which we perform
a full activation; and
`block_size` describes the number of "faster" blocks
(i.e., those excluding `lazy_block`) activated (chosen
uniformly at random) during each
of the "faster" iterations; for more detail, see the
article. If `block_size` is unspecified, this defaults to 1.

Note: This methodology is currently only proven to work
with `FrankWolfe.Shortstep` line searches and a (not-yet
implemented) adaptive method; see the article for details.
"""
struct LazyUpdate <: BlockCoordinateUpdateOrder
    lazy_block::Int
    refresh_rate::Int
    block_size::Int
end

function LazyUpdate(lazy_block::Int, refresh_rate::Int)
    return LazyUpdate(lazy_block, refresh_rate, 1)
end

function select_update_indices(::FullUpdate, s::CallbackState, _)
    return [1:length(s.lmo.lmos)]
end

function select_update_indices(u::CyclicUpdate, s::CallbackState, _)

    l = length(s.lmo.lmos)

    @assert u.limit <= l
    @assert u.limit > 0 || u.limit == -1

    if u.limit in [-1, l]
        return [[i] for i in 1:l]
    end

    start = (s.t * u.limit % l) + 1
    if start + u.limit - 1 ≤ l
        return [[i] for i in start:start+u.limit-1]
    else
        a = [[i] for i in start:l]
        append!(a, [[i] for i in 1:u.limit-length(a)])
        return a
    end
end

function select_update_indices(u::StochasticUpdate, s::CallbackState, _)

    l = length(s.lmo.lmos)

    @assert u.limit <= l
    @assert u.limit > 0 || u.limit == -1

    perm = Random.randperm(l)

    if u.limit == -1
        return [[perm[i]] for i in 1:l]
    end
    return [[perm[i]] for i in 1:u.limit]
end

function sample_without_replacement(n::Int, weights::Vector{Float64})
    weights = weights ./ sum(weights)
    cumsum_weights = cumsum(weights)
    indices = zeros(Int, n)
    for i in 1:n
        indices[i] = findfirst(cumsum_weights .> rand())
        weights[indices[i]] = 0
        weights = weights ./ sum(weights)
        cumsum_weights = cumsum(weights)
    end
    return indices
end

function select_update_indices(u::DualProgressOrder, s::CallbackState, dual_gaps)

    l = length(s.lmo.lmos)

    @assert u.limit <= l
    @assert u.limit > 0 || u.limit == -1

    # In the first two iterations update every block so we get finite dual progress
    if s.t < 2
        u.dual_progress = ones(l)
        indices = [[i for i in 1:l]]
    else
        # Update dual progress only on updated blocks
        for i in u.last_indices
            d = u.previous_dual_gaps[i] - dual_gaps[i]
            if d < 0
                u.dual_progress[i] = 0
            else
                u.dual_progress[i] = d
            end
        end
        n = u.limit == -1 ? l : u.limit

        # If less than n blocks have non-zero dual progress, update all of them
        if sum(u.dual_progress .!= 0) < n
            indices = [[i for i in 1:l]]
        else
            indices = [sample_without_replacement(n, u.dual_progress)]
        end
    end
    u.previous_dual_gaps = copy(dual_gaps)
    u.last_indices = vcat(indices...)
    return indices
end

function select_update_indices(u::DualGapOrder, s::CallbackState, dual_gaps)

    l = length(s.lmo.lmos)

    @assert u.limit <= l
    @assert u.limit > 0 || u.limit == -1

    # In the first iteration update every block so we get finite dual gaps
    if s.t < 1
        return [[i for i in 1:l]]
    end

    n = u.limit == -1 ? l : u.limit
    return [sample_without_replacement(n, dual_gaps)]
end

function select_update_indices(update::LazyUpdate, s::CallbackState, dual_gaps)
    #Returns a sequence of randomized cheap indices by 
    #excluding update.lazy_block until "refresh_rate" updates
    #occur, then adds an update of everything while mainting
    #randomized order.
    l = length(s.lmo.lmos)
    return push!(
        [
            [rand(range(1, l)[1:l.!=update.lazy_block]) for _ in range(1, update.block_size)] for
            _ in 1:(update.refresh_rate-1)
        ],
        range(1, l),
    )
end

"""
Update step for block-coordinate Frank-Wolfe.
These are implementations of different FW-algorithms to be used in a blockwise manner.
Each update step must implement [`FrankWolfe.update_block_iterate`](@ref).
"""
abstract type UpdateStep end

"""
    update_block_iterate(
        step::UpdateStep,
        x,
        lmo,
        f,
        gradient,
        grad!,
        dual_gap,
        t,
        line_search,
        linesearch_workspace,
        memory_mode,
        epsilon,
        d,
    )
    
Executes one iteration of the defined [`FrankWolfe.UpdateStep`](@ref) and updates the iterate `x` implicitly.
The function returns a tuple `(dual_gap, v, d, gamma, step_type)`:
- `dual_gap` is the updated Frank-Wolfe gap
- `v` is the used vertex
- `d` is the update direction
- `gamma` is the applied step-size
- `step_type` is the applied step-type

The `d` passed as argument is used as a container to avoid allocating `d` inside the function
"""
function update_block_iterate end

"""
Implementation of the vanilla Frank-Wolfe algorithm as an update step for block-coordinate Frank-Wolfe.
"""
struct FrankWolfeStep <: UpdateStep end

"""
Implementation of the blended pairwise conditional gradient (BPCG) method as an update step for block-coordinate Frank-Wolfe.
"""
mutable struct BPCGStep <: UpdateStep
    lazy::Bool
    active_set::Union{FrankWolfe.AbstractActiveSet,Nothing}
    renorm_interval::Int
    sparsity_control::Float64
    phi_value::Float64
end

Base.copy(::FrankWolfeStep) = FrankWolfeStep()

function Base.copy(obj::BPCGStep)
    active_set = if obj.active_set !== nothing
        copy(obj.active_set)
    else
        nothing
    end
    return BPCGStep(obj.lazy, active_set, obj.renorm_interval, obj.sparsity_control, obj.phi_value)
end

BPCGStep(lazy::Bool) = BPCGStep(lazy, nothing, 1000, 2.0, Inf)
BPCGStep() = BPCGStep(false)

function update_block_iterate(
    ::FrankWolfeStep,
    x,
    lmo,
    f,
    gradient,
    grad!,
    dual_gap,
    t,
    line_search,
    linesearch_workspace,
    memory_mode,
    epsilon,
    d,
)
    v = compute_extreme_point(lmo, gradient)
    dual_gap = dot(gradient, x) - dot(gradient, v)

    d = muladd_memory_mode(memory_mode, d, x, v)

    gamma = perform_line_search(
        line_search,
        t,
        f,
        grad!,
        gradient,
        x,
        d,
        1.0,
        linesearch_workspace,
        memory_mode,
    )

    x = muladd_memory_mode(memory_mode, x, gamma, d)

    step_type = ST_REGULAR

    return (dual_gap, v, d, gamma, step_type)
end

function update_block_iterate(
    s::BPCGStep,
    x,
    lmo,
    f,
    gradient,
    grad!,
    dual_gap,
    t,
    line_search,
    linesearch_workspace,
    memory_mode,
    epsilon,
    d_container,
)

    step_type = ST_REGULAR

    _, v_local, v_local_loc, v_local_value, a_lambda, a, a_loc, _, _ =
        active_set_argminmax(s.active_set, gradient)

    dot_forward_vertex = dot(gradient, v_local)
    dot_away_vertex = dot(gradient, a)
    local_gap = dot_away_vertex - dot_forward_vertex

    if !s.lazy
        v = compute_extreme_point(lmo, gradient)
        dual_gap = dot(gradient, x) - dot(gradient, v)
        s.phi_value = dual_gap
    end

    # minor modification from original paper for improved sparsity
    # (proof follows with minor modification when estimating the step)
    if local_gap > s.phi_value / s.sparsity_control && local_gap ≥ epsilon
        d = muladd_memory_mode(memory_mode, d_container, a, v_local)
        vertex_taken = v_local
        gamma_max = a_lambda
        gamma = perform_line_search(
            line_search,
            t,
            f,
            grad!,
            gradient,
            x,
            d,
            gamma_max,
            linesearch_workspace,
            memory_mode,
        )
        gamma = min(gamma_max, gamma)
        step_type = gamma ≈ gamma_max ? ST_DROP : ST_PAIRWISE

        # reached maximum of lambda -> dropping away vertex
        if gamma ≈ gamma_max
            s.active_set.weights[v_local_loc] += gamma
            deleteat!(s.active_set, a_loc)
        else # transfer weight from away to local FW
            s.active_set.weights[a_loc] -= gamma
            s.active_set.weights[v_local_loc] += gamma
            @assert active_set_validate(s.active_set)
        end
        active_set_update_iterate_pairwise!(s.active_set.x, gamma, v_local, a)
    else # add to active set
        if s.lazy
            v = compute_extreme_point(lmo, gradient)
            step_type = ST_REGULAR
        end
        vertex_taken = v
        d = muladd_memory_mode(memory_mode, d_container, x, v)
        dual_gap = dot(gradient, x) - dot(gradient, v)
        # if we are about to exit, compute dual_gap with the cleaned-up x
        if dual_gap ≤ epsilon
            active_set_renormalize!(s.active_set)
            active_set_cleanup!(s.active_set)
            compute_active_set_iterate!(s.active_set)
            x = get_active_set_iterate(s.active_set)
            grad!(gradient, x)
            dual_gap = dot(gradient, x) - dot(gradient, v)
            # the cleanup and the recomputed gradient invalidate the minimum found above
            v_local_loc, v_local_value = -1, typemin(typeof(v_local_value))
        end

        if !s.lazy || dual_gap ≥ s.phi_value / s.sparsity_control

            d = muladd_memory_mode(memory_mode, d_container, x, v)

            gamma = perform_line_search(
                line_search,
                t,
                f,
                grad!,
                gradient,
                x,
                d,
                one(eltype(x)),
                linesearch_workspace,
                memory_mode,
            )

            # dropping active set and restarting from singleton
            if gamma ≈ 1.0
                active_set_initialize!(s.active_set, v)
            else
                renorm = mod(t, s.renorm_interval) == 0
                v_index = find_atom(s.active_set, v, gradient, v_local_loc, v_local_value)
                active_set_update!(s.active_set, gamma, v, renorm, v_index)
            end
        else # dual step
            if step_type != ST_LAZYSTORAGE
                s.phi_value = dual_gap
                @debug begin
                    @assert step_type == ST_REGULAR
                    v2 = compute_extreme_point(lmo, gradient)
                    g = dot(gradient, x - v2)
                    if abs(g - dual_gap) > 100 * sqrt(eps())
                        error("dual gap estimation error $g $dual_gap")
                    end
                end
            else
                @info "useless step"
            end
            step_type = ST_DUALSTEP
            gamma = 0.0
        end
    end
    if mod(t, s.renorm_interval) == 0
        active_set_renormalize!(s.active_set)
    end

    x .= get_active_set_iterate(s.active_set)

    return (dual_gap, vertex_taken, d, gamma, step_type)
end

"""
    block_coordinate_frank_wolfe(f, grad!, lmo::ProductLMO{N}, x0; kwargs...) where {N}

Block-coordinate version of the Frank-Wolfe algorithm.
Minimizes objective `f` over the product of feasible domains specified by the `lmo`.
The optional argument the `update_order` is of type [`FrankWolfe.BlockCoordinateUpdateOrder`](@ref) and controls the order in which the blocks are updated.
The argument `update_step` is a single instance or tuple of [`FrankWolfe.UpdateStep`](@ref) and defines which FW-algorithms to use to update the iterates in the different blocks.

See [S. Lacoste-Julien, M. Jaggi, M. Schmidt, and P. Pletscher 2013](https://arxiv.org/abs/1207.4747)
and [A. Beck, E. Pauwels and S. Sabach 2015](https://arxiv.org/abs/1502.03716) for more details about Block-Coordinate Frank-Wolfe.

$COMMON_ARGS

$COMMON_KWARGS

# Return

The method returns a named tuple `(; x, v, primal, dual_gap, status, traj_data)` with:
- `x` Cartesian product of final iterates
- `v` Cartesian product of last vertices of the LMOs
- `primal` primal value `f(x)`
- `dual_gap` final Frank-Wolfe gap
- `status` the termination status
- `traj_data` vector of trajectory information.
"""
function block_coordinate_frank_wolfe(
    f,
    grad!,
    lmo::ProductLMO{N},
    x0::BlockVector;
    update_order::BlockCoordinateUpdateOrder=CyclicUpdate(),
    update_step::US=FrankWolfeStep(),
    momentum=nothing,
    epsilon=1e-7,
    line_search::LS=Secant(tol=epsilon / 10),
    max_iteration=10000,
    print_iter=1000,
    trajectory=false,
    verbose=false,
    memory_mode=InplaceEmphasis(),
    gradient=nothing,
    callback=nothing,
    traj_data=[],
    timeout=Inf,
    linesearch_workspace=nothing,
    d_container=nothing,
) where {
    N,
    US<:Union{UpdateStep,NTuple{N,UpdateStep}},
    LS<:Union{LineSearchMethod,NTuple{N,LineSearchMethod}},
}

    # header and format string for output of the algorithm
    headers = ["Type", "Iteration", "Primal", "Dual", "Dual Gap", "Time", "It/sec"]
    format_string = "%6s %13s %14e %14e %14e %14e %14e\n"
    function format_state(state, args...)
        rep = (
            steptype_string[Symbol(state.step_type)],
            string(state.t),
            Float64(state.primal),
            Float64(state.primal - state.dual_gap),
            Float64(state.dual_gap),
            state.time,
            state.t / state.time,
        )
        return rep
    end

    #ndim = ndims(x0)
    t = 0
    dual_gap = Inf
    dual_gaps = fill(Inf, N)
    primal = Inf
    x = copy(x0)
    step_type = ST_REGULAR
    execution_status = STATUS_RUNNING

    if trajectory
        callback = make_trajectory_callback(callback, traj_data)
    end

    if verbose
        callback = make_print_callback(callback, print_iter, headers, format_string, format_state)
    end

    if update_step isa UpdateStep
        update_step = [copy(update_step) for _ in 1:N]
    end

    for (i, s) in enumerate(update_step)
        if s isa BPCGStep && s.active_set === nothing
            s.active_set = ActiveSet([(1.0, copy(x0.blocks[i]))])
        end
    end

    if line_search isa LineSearchMethod
        line_search = [line_search for _ in 1:N]
    end

    gamma = nothing
    v = copy(x0)

    time_start = time_ns()

    if (momentum !== nothing && line_search isa Union{Shortstep,Adaptive,Backtracking})
        @warn("Momentum-averaged gradients should usually be used with agnostic stepsize rules.",)
    end

    # instanciating container for gradient
    if gradient === nothing
        gradient = similar(x)
    end

    if verbose
        println("\nBlock coordinate Frank-Wolfe (BCFW).")
        num_type = eltype(x0[1])
        line_search_type = join(line_search, ", ")
        println(
            "MEMORY_MODE: $memory_mode STEPSIZE: $line_search_type EPSILON: $epsilon MAXITERATION: $max_iteration TYPE: $num_type",
        )
        grad_type = typeof(gradient)
        update_step_type = join((nameof(typeof(s)) for s in update_step), ", ")
        println(
            "MOMENTUM: $momentum GRADIENT_TYPE: $grad_type UPDATE_ORDER: $update_order UPDATE_STEP: $update_step_type",
        )
    end

    first_iter = true
    if linesearch_workspace === nothing
        linesearch_workspace = [
            build_linesearch_workspace(line_search[i], x.blocks[i], gradient.blocks[i]) for i in 1:N
        ] # TODO: might not be really needed - hence hack
    end

    # container for direction
    d = similar(x)
    if d_container === nothing
        d_container = similar(d)
    end
    gtemp = if momentum === nothing
        d
    else
        similar(x)
    end

    # container for state
    state = CallbackState(
        t,
        primal,
        primal - dual_gap,
        dual_gap,
        0.0,
        x,
        v,
        d,
        gamma,
        f,
        grad!,
        lmo,
        gradient,
        step_type,
    )

    while t <= max_iteration && dual_gap >= max(epsilon, eps(float(typeof(dual_gap))))

        #####################
        # time management
        #####################
        time_at_loop = time_ns()
        if t == 0
            time_start = time_at_loop
        end
        # time is measured at beginning of loop for consistency throughout all algorithms
        tot_time = (time_at_loop - time_start) / 1e9

        if timeout < Inf
            if tot_time ≥ timeout
                if verbose
                    @info "Time limit reached"
                end
                execution_status = STATUS_TIMEOUT
                break
            end
        end

        #####################

        for update_indices in select_update_indices(update_order, state, dual_gaps)

            # Update gradients
            if momentum === nothing || first_iter
                grad!(gradient, x)
                if momentum !== nothing
                    gtemp .= gradient
                end
            else
                grad!(gtemp, x)
                @memory_mode(memory_mode, gradient = (momentum * gradient) + (1 - momentum) * gtemp)
            end

            first_iter = false

            xold = copy(x)
            Threads.@threads for i in update_indices

                function extend(y)
                    bv = copy(xold)
                    bv.blocks[i] = y
                    return bv
                end

                function temp_grad!(storage, y, i)
                    z = extend(y)
                    big_storage = similar(z)
                    grad!(big_storage, z)
                    @. storage = big_storage.blocks[i]
                end

                dual_gaps[i], v.blocks[i], d.blocks[i], gamma, step_type = update_block_iterate(
                    update_step[i],
                    x.blocks[i],
                    lmo.lmos[i],
                    y -> f(extend(y)),
                    gradient.blocks[i],
                    (storage, y) -> temp_grad!(storage, y, i),
                    dual_gaps[i],
                    t,
                    line_search[i],
                    linesearch_workspace[i],
                    memory_mode,
                    epsilon / N, # smaller tolerance s.t. the total gap is smaller than epsilon
                    d_container.blocks[i],
                )
            end

            dual_gap = sum(dual_gaps)
        end

        # go easy on the memory - only compute if really needed
        if (
            (mod(t, print_iter) == 0 && verbose) ||
            callback !== nothing ||
            line_search isa Shortstep
        )
            primal = f(x)
        end


        t += 1
        if callback !== nothing || update_order isa CyclicUpdate
            state = CallbackState(
                t,
                primal,
                primal - dual_gap,
                dual_gap,
                tot_time,
                x,
                v,
                d,
                gamma,
                f,
                grad!,
                lmo,
                gradient,
                step_type,
            )
            if callback !== nothing
                if callback(state, dual_gaps) === false
                    execution_status = STATUS_INTERRUPTED
                    break
                end
            end
        end
    end
    # recompute everything once for final verfication / do not record to trajectory though for now!
    # this is important as some variants do not recompute f(x) and the dual_gap regularly but only when reporting
    # hence the final computation.
    step_type = ST_LAST

    if t >= max_iteration
        execution_status = STATUS_MAXITER
    elseif dual_gap < max(eps(float(typeof(dual_gap))), epsilon)
        execution_status = STATUS_OPTIMAL
    end
    if execution_status === STATUS_RUNNING
        @warn "Status not set"
        execution_status = STATUS_OPTIMAL
    end


    grad!(gradient, x)
    v = compute_extreme_point(lmo, gradient)

    primal = f(x)
    dual_gap = dot(gradient, x) - dot(gradient, v)

    tot_time = (time_ns() - time_start) / 1.0e9

    if callback !== nothing
        state = CallbackState(
            t,
            primal,
            primal - dual_gap,
            dual_gap,
            tot_time,
            x,
            v,
            d,
            gamma,
            f,
            grad!,
            lmo,
            gradient,
            step_type,
        )
        callback(state, dual_gaps)
    end

    return (
        x=x,
        v=v,
        primal=primal,
        dual_gap=dual_gap,
        status=execution_status,
        traj_data=traj_data,
    )
end




"""
    adaptive_block_coordinate_frank_wolfe(f, grad!, lmos, x0; kwargs...)

Adaptive block coordinate Frank-Wolfe.

# Arguments
- `f::Function`: The objective function to minimize.
- `grad!`: The gradient of the objective function.
- `lmos::NTuple{N, FrankWolfe.LinearMinimizationOracle}`: The linear minimization oracles to use.
- `x0::FrankWolfe.BlockVector`: The initial point.
- `initial_blocks::Vector{Int}`: The initial blocks to update.
- `update_order::FrankWolfe.BlockCoordinateUpdateOrder`: The update order to use.
- `callback::Union{Nothing, Function}`: A callback function to call after each iteration. Returning `false` stops the algorithm.
- `line_search::Union{Nothing, BlockAdaptive}`: The line search to use.
- `eta::Real`: The eta parameter for the line search.
- `tau::Real`: The tau parameter for the line search.
- `L_max::Real`: The maximum value of the Lipschitz constant.
- `L_est::Real`: The estimated value of the Lipschitz constant.
- `kwargs...`: Additional keyword arguments to pass to the `FrankWolfe.frank_wolfe` function.
"""
function adaptive_block_coordinate_frank_wolfe(f, grad!, lmo::FrankWolfe.ProductLMO, x0; kwargs...)
    return adaptive_block_coordinate_frank_wolfe(f, grad!, lmo.lmos, x0; kwargs...)
end

function adaptive_block_coordinate_frank_wolfe(
    f,
    grad!,
    lmos::LT,
    x0::FrankWolfe.BlockVector;
    initial_blocks::Vector{Int}=collect(1:length(x0.blocks)), # compute a full update in the first iteration (the block selection callback is first called at the end of the first iteration)
    update_order::FrankWolfe.BlockCoordinateUpdateOrder=FrankWolfe.CyclicUpdate(),
    callback=nothing,
    line_search=nothing, # Listed here so we don't pass it in kwargs...
    eta::Real=0.9,
    tau::Real=2.0,
    L_max::Real=1e10,
    L_est::Real=1.0,
    max_iteration=10000,
    epsilon::Real=1e-7,
    kwargs...,
) where {
    LT<:Union{
        AbstractVector{FrankWolfe.LinearMinimizationOracle},
        Tuple{Vararg{FrankWolfe.LinearMinimizationOracle}},
    },
}


    # Callback-wrapper for block selection
    function make_block_selection_callback(
        callback::Union{Nothing,Function},
        ls::BlockAdaptive,
        lmo::BlockSelectionLMO,
        update_order::FrankWolfe.BlockCoordinateUpdateOrder,
        x0::FrankWolfe.BlockVector,
        epsilon::Real,
        max_iteration,
    )

        cached_list_of_blocks = []
        cached_extreme_point = copy(x0)

        return function new_callback(state, args...)

            last_block = ls.blocks

            for i in last_block
                cached_extreme_point.blocks[i] = state.v.blocks[i]
            end

            # If we areabout to terminate, select all blocks to compute the final dual gap in the post-processing step.
            if state.t >= max_iteration || state.dual_gap < epsilon
                blocks = collect(1:length(state.x.blocks))
            else
                # UpdateOrders can return multiple rounds of lists of blocks to update.
                # We cache the list of blocks to update and return the next round of blocks to update.
                if isempty(cached_list_of_blocks)
                    cached_list_of_blocks =
                        select_update_indices(update_order, state, zeros(length(state.x.blocks)))
                end
                blocks = pop!(cached_list_of_blocks)
            end

            lmo.blocks = blocks
            ls.blocks = blocks
            lmo.x = state.x # Needed for the dual gap computation.

            if callback === nothing
                return true
            end

            return callback(state, args...)
        end
    end

    ls = BlockAdaptive(initial_blocks, eta, tau, L_est, L_max)
    block_lmo = BlockSelectionLMO(initial_blocks, lmos, x0)

    return frank_wolfe(
        f,
        grad!,
        block_lmo,
        x0;
        line_search=ls,
        epsilon=epsilon,
        max_iteration=max_iteration,
        callback=make_block_selection_callback(
            callback,
            ls,
            block_lmo,
            update_order,
            x0,
            epsilon,
            max_iteration,
        ),
        kwargs...,
    )
end
