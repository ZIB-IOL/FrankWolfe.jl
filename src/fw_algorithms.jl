
"""
    frank_wolfe(f, grad!, lmo, x0; kwargs...)

Simplest form of the Frank-Wolfe algorithm.

$COMMON_ARGS

$COMMON_KWARGS

$RETURN
"""
function frank_wolfe(
    f,
    grad!,
    lmo,
    x0;
    momentum=nothing,
    epsilon=1e-7,
    line_search::LineSearchMethod=Secant(tol=epsilon / 10),
    max_iteration=10000,
    print_iter=1000,
    trajectory=false,
    verbose=false,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    gradient=nothing,
    callback=nothing,
    traj_data=[],
    timeout=Inf,
    linesearch_workspace=nothing,
    dual_gap_compute_frequency=1,
    x_container=nothing,
    d_container=nothing,
)

    # header and format string for output of the algorithm
    headers = ["Type", "Iteration", "Primal", "Dual", "Dual Gap", "Time", "It/sec"]
    format_string = "%6s %13s %14e %14e %14e %14e %14e\n"
    function format_state(state)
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

    t = 0
    dual_gap = Inf
    primal = Inf
    v = []
    x = x0
    if memory_mode isa InplaceEmphasis
        # we don't want to overwrite x0
        if x_container !== nothing
            x = x_container
            copyto!(x, x0)
        else
            # if integer, convert element type to most appropriate float
            if eltype(x) <: Integer
                x = copyto!(similar(x, float(eltype(x))), x)
            else
                x = copyto!(similar(x), x)
            end
        end
    end

    step_type = ST_REGULAR
    execution_status = STATUS_RUNNING

    if trajectory
        callback = make_trajectory_callback(callback, traj_data)
    end

    if verbose
        callback = make_print_callback(callback, print_iter, headers, format_string, format_state)
    end

    time_start = time_ns()

    if (momentum !== nothing && line_search isa Union{Shortstep,Adaptive,Backtracking})
        @warn("Momentum-averaged gradients should usually be used with agnostic stepsize rules.",)
    end

    # instanciating container for gradient
    if gradient === nothing
        gradient = collect(x)
    end

    if verbose
        println("\nVanilla Frank-Wolfe Algorithm.")
        NumType = eltype(x0)
        println(
            "MEMORY_MODE: $memory_mode STEPSIZE: $line_search EPSILON: $epsilon MAXITERATION: $max_iteration TYPE: $NumType",
        )
        grad_type = typeof(gradient)
        println("MOMENTUM: $momentum GRADIENT_TYPE: $grad_type")
        println("LMO: $(typeof(lmo))")
    end

    first_iter = true
    if linesearch_workspace === nothing
        linesearch_workspace = build_linesearch_workspace(line_search, x, gradient)
    end

    # container for direction
    d = d_container !== nothing ? d_container : similar(x)

    gtemp = momentum === nothing ? d : similar(x)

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
                    execution_status = STATUS_TIMEOUT
                end
                break
            end
        end

        #####################


        if momentum === nothing || first_iter
            grad!(gradient, x)
            if momentum !== nothing
                gtemp .= gradient
            end
        else
            grad!(gtemp, x)
            @memory_mode(memory_mode, gradient = (momentum * gradient) + (1 - momentum) * gtemp)
        end

        v = if first_iter
            compute_extreme_point(lmo, gradient)
        else
            compute_extreme_point(lmo, gradient, v=v)
        end

        first_iter = false
        # go easy on runtime - only compute primal and dual if needed
        compute_iter = (
            (mod(t, print_iter) == 0 && verbose) ||
            callback !== nothing ||
            line_search isa Shortstep
        )
        if compute_iter
            primal = f(x)
        end
        if t % dual_gap_compute_frequency == 0 || compute_iter
            dual_gap = dot(gradient, x) - dot(gradient, v)
            # x is epsilon-optimal, stop before stepping away from it
            if dual_gap < max(epsilon, eps(float(typeof(dual_gap))))
                # this iteration still counts, as in the variants that increment t first
                t += 1
                break
            end
        end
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
        t += 1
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
            if callback(state) === false
                execution_status = STATUS_INTERRUPTED
                break
            end
        end

        x = muladd_memory_mode(memory_mode, x, gamma, d)
    end

    if execution_status === STATUS_RUNNING
        if dual_gap < max(epsilon, eps(float(typeof(dual_gap))))
            execution_status = STATUS_OPTIMAL
        elseif t >= max_iteration
            execution_status = STATUS_MAXITER
        end
    end
    if execution_status === STATUS_RUNNING
        @warn "Status not set"
        execution_status = STATUS_OPTIMAL
    end

    # recompute everything once for final verfication / do not record to trajectory though for now!
    # this is important as some variants do not recompute f(x) and the dual_gap regularly but only when reporting
    # hence the final computation.
    step_type = ST_LAST
    grad!(gradient, x)
    v = compute_extreme_point(lmo, gradient, v=v)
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
            nothing,
            zero(dual_gap),
            f,
            grad!,
            lmo,
            gradient,
            step_type,
        )
        callback(state)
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
    lazified_conditional_gradient(f, grad!, lmo_base, x0; kwargs...)

Similar to [`FrankWolfe.frank_wolfe`](@ref) but lazifying the LMO:
each call is stored in a cache, which is looked up first for a good-enough direction.
The cache used is a [`FrankWolfe.MultiCacheLMO`](@ref) or a [`FrankWolfe.VectorCacheLMO`](@ref)
depending on whether the provided `cache_size` option is finite.

$COMMON_ARGS

$COMMON_KWARGS

$RETURN
"""
function lazified_conditional_gradient(
    f,
    grad!,
    lmo_base,
    x0;
    sparsity_control=2.0,
    cache_size=Inf,
    greedy_lazy=false,
    epsilon=1e-7,
    line_search::LineSearchMethod=Secant(tol=epsilon / 10),
    max_iteration=10000,
    print_iter=1000,
    trajectory=false,
    verbose=false,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    gradient=nothing,
    callback=nothing,
    traj_data=[],
    VType=typeof(x0),
    timeout=Inf,
    linesearch_workspace=nothing,
    x_container=nothing,
    d_container=nothing,
    weak_separation=false,
)

    # format string for output of the algorithm
    format_string = "%6s %13s %14e %14e %14e %14e %14e %14i\n"
    headers = ["Type", "Iteration", "Primal", "Dual", "Dual Gap", "Time", "It/sec", "Cache Size"]
    function format_state(state, args...)
        rep = (
            steptype_string[Symbol(state.step_type)],
            string(state.t),
            Float64(state.primal),
            Float64(state.primal - state.dual_gap),
            Float64(state.dual_gap),
            state.time,
            state.t / state.time,
            length(state.lmo),
        )
        return rep
    end

    sparsity_control < 1 && throw(ArgumentError("sparsity_control cannot be smaller than one"))

    if trajectory
        callback = make_trajectory_callback(callback, traj_data)
    end

    if verbose
        callback = make_print_callback(callback, print_iter, headers, format_string, format_state)
    end

    lmo = VectorCacheLMO{typeof(lmo_base),VType}(lmo_base)
    if isfinite(cache_size)
        Base.sizehint!(lmo.vertices, cache_size)
    end

    t = 0
    dual_gap = Inf
    primal = Inf
    v = x0
    x = x0
    phi_value = Inf
    step_type = ST_REGULAR
    execution_status = STATUS_RUNNING

    time_start = time_ns()

    if line_search isa Agnostic || line_search isa Nonconvex
        @warn("Lazification is not known to converge with open-loop step size strategies.")
    end

    if gradient === nothing
        gradient = collect(x)
    end

    if memory_mode isa InplaceEmphasis
        if x_container !== nothing
            x = x_container
            copyto!(x, x0)
        else
            if eltype(x) <: Integer
                x = copyto!(similar(x, float(eltype(x))), x)
            else
                x = copyto!(similar(x), x)
            end
        end
    end

    if verbose
        println("\nLazified Conditional Gradient (Frank-Wolfe + Lazification).")
        NumType = eltype(x0)
        println(
            "MEMORY_MODE: $memory_mode STEPSIZE: $line_search EPSILON: $epsilon MAXITERATION: $max_iteration sparsity_control: $sparsity_control TYPE: $NumType",
        )
        grad_type = typeof(gradient)
        println(
            "GRADIENT_TYPE: $grad_type CACHESIZE $cache_size GREEDYCACHE: $greedy_lazy WEAK_SEPARATION: $weak_separation",
        )
        println("LMO: $(typeof(lmo))")
    end

    # container for direction
    d = d_container !== nothing ? d_container : similar(x)
    if linesearch_workspace === nothing
        linesearch_workspace = build_linesearch_workspace(line_search, x, gradient)
    end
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

        grad!(gradient, x)

        threshold = dot(gradient, x) - phi_value / sparsity_control

        # go easy on the memory - only compute if really needed
        if ((mod(t, print_iter) == 0 && verbose) || callback !== nothing)
            primal = f(x)
        end

        step_type = ST_LAZY
        if weak_separation
            # if no cached vertex meets the threshold, the weak separation oracle of lmo_base is called
            cache_length = length(lmo)
            v, weak_gap = compute_weak_separation_point(
                lmo,
                gradient,
                threshold;
                greedy=greedy_lazy,
                weak_separation=true,
            )
            if length(lmo) > cache_length && !iszero(weak_gap)
                step_type = ST_WEAKSEP
                if dot(gradient, v) > threshold
                    # inexact vertex not meeting the threshold (e.g. floating-point errors),
                    # call the exact oracle instead
                    v = compute_extreme_point(lmo_base, gradient)
                    push!(lmo.vertices, v)
                    step_type = ST_LAZY
                end
            end
        else
            v = compute_extreme_point(lmo, gradient, threshold=threshold, greedy=greedy_lazy)
        end
        if dot(gradient, v) > threshold
            step_type = ST_DUALSTEP
            dual_gap = dot(gradient, x) - dot(gradient, v)
            phi_value = min(dual_gap, phi_value / 2)
            # x is epsilon-optimal, stop before stepping away from it
            if dual_gap < max(epsilon, eps(float(typeof(dual_gap))))
                # this iteration still counts, as in the variants that increment t first
                t += 1
                break
            end
        end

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

        t += 1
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
            if callback(state) === false
                execution_status = STATUS_INTERRUPTED
                break
            end
        end

        x = muladd_memory_mode(memory_mode, x, gamma, d)
    end
    if execution_status === STATUS_RUNNING
        if dual_gap <= max(epsilon, eps(float(typeof(dual_gap))))
            execution_status = STATUS_OPTIMAL
        elseif t >= max_iteration
            execution_status = STATUS_MAXITER
        end
    end
    if execution_status === STATUS_RUNNING
        @warn "Status not set"
        execution_status = STATUS_OPTIMAL
    end

    # recompute everything once for final verfication / do not record to trajectory though for now!
    # this is important as some variants do not recompute f(x) and the dual_gap regularly but only when reporting
    # hence the final computation.
    step_type = ST_LAST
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
            nothing,
            zero(dual_gap),
            f,
            grad!,
            lmo,
            gradient,
            step_type,
        )
        callback(state)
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
