
"""
    away_frank_wolfe(f, grad!, lmo, x0; kwargs...)

Frank-Wolfe with away steps.
The algorithm maintains the current iterate as a convex combination of vertices in the
[`FrankWolfe.ActiveSet`](@ref) data structure.
See [M. Besançon, A. Carderera and S. Pokutta 2021](https://arxiv.org/abs/2104.06675) for illustrations of away steps.

$COMMON_ARGS

$COMMON_KWARGS

$RETURN_ACTIVESET
"""
function away_frank_wolfe(
    f,
    grad!,
    lmo,
    x0;
    lazy_tolerance=2.0,
    epsilon=1e-7,
    line_search::LineSearchMethod=Secant(tol=epsilon / 10),
    away_steps=true,
    lazy=false,
    momentum=nothing,
    max_iteration=10000,
    print_iter=1000,
    trajectory=false,
    verbose=false,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    gradient=nothing,
    renorm_interval=1000,
    callback=nothing,
    traj_data=[],
    timeout=Inf,
    weight_purge_threshold=weight_purge_threshold_default(eltype(x0)),
    extra_vertex_storage=nothing,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    linesearch_workspace=nothing,
    recompute_last_vertex=true,
    d_container=nothing,
    weak_separation=false,
)
    # add the first vertex to active set from initialization
    active_set = ActiveSet([(1.0, x0)])

    # Call the method using an ActiveSet as input
    return away_frank_wolfe(
        f,
        grad!,
        lmo,
        active_set,
        line_search=line_search,
        lazy_tolerance=lazy_tolerance,
        epsilon=epsilon,
        away_steps=away_steps,
        lazy=lazy,
        momentum=momentum,
        max_iteration=max_iteration,
        print_iter=print_iter,
        trajectory=trajectory,
        verbose=verbose,
        memory_mode=memory_mode,
        gradient=gradient,
        renorm_interval=renorm_interval,
        callback=callback,
        traj_data=traj_data,
        timeout=timeout,
        weight_purge_threshold=weight_purge_threshold,
        extra_vertex_storage=extra_vertex_storage,
        add_dropped_vertices=add_dropped_vertices,
        use_extra_vertex_storage=use_extra_vertex_storage,
        linesearch_workspace=linesearch_workspace,
        recompute_last_vertex=recompute_last_vertex,
        d_container=d_container,
        weak_separation=weak_separation,
    )
end

# step away FrankWolfe with the active set given as parameter
# note: in this case I don't need x0 as it is given by the active set and might otherwise lead to confusion
function away_frank_wolfe(
    f,
    grad!,
    lmo,
    active_set::AbstractActiveSet{AT,R};
    lazy_tolerance=2.0,
    epsilon=1e-7,
    line_search::LineSearchMethod=Secant(tol=epsilon / 10),
    away_steps=true,
    lazy=false,
    momentum=nothing,
    max_iteration=10000,
    print_iter=1000,
    trajectory=false,
    verbose=false,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    gradient=nothing,
    renorm_interval=1000,
    callback=nothing,
    traj_data=[],
    timeout=Inf,
    weight_purge_threshold=weight_purge_threshold_default(R),
    extra_vertex_storage=nothing,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    linesearch_workspace=nothing,
    recompute_last_vertex=true,
    d_container=nothing,
    weak_separation=false,
) where {AT,R}
    # format string for output of the algorithm
    format_string = "%6s %13s %14e %14e %14e %14e %14e %14i\n"
    headers = ("Type", "Iteration", "Primal", "Dual", "Dual Gap", "Time", "It/sec", "#ActiveSet")
    function format_state(state, active_set)
        rep = (
            steptype_string[Symbol(state.step_type)],
            string(state.t),
            Float64(state.primal),
            Float64(state.primal - state.dual_gap),
            Float64(state.dual_gap),
            state.time,
            state.t / state.time,
            length(active_set),
        )
        return rep
    end

    isempty(active_set) && throw(ArgumentError("Empty active set"))
    lazy_tolerance < 1 && throw(ArgumentError("lazy_tolerance cannot be smaller than one"))

    if trajectory
        callback = make_trajectory_callback(callback, traj_data)
    end

    if verbose
        callback = make_print_callback(callback, print_iter, headers, format_string, format_state)
    end

    t = 0
    dual_gap = Inf
    primal = Inf
    x = get_active_set_iterate(active_set)
    step_type = ST_REGULAR
    execution_status = STATUS_RUNNING

    time_start = time_ns()

    d = d_container !== nothing ? d_container : similar(x)

    if gradient === nothing
        gradient = collect(x)
    end
    gtemp = if momentum !== nothing
        similar(gradient)
    else
        nothing
    end

    if verbose
        println("\nAway-step Frank-Wolfe Algorithm.")
        NumType = eltype(x)
        println(
            "MEMORY_MODE: $memory_mode STEPSIZE: $line_search EPSILON: $epsilon MAXITERATION: $max_iteration TYPE: $NumType",
        )
        grad_type = typeof(gradient)
        println(
            "GRADIENT_TYPE: $grad_type LAZY: $lazy lazy_tolerance: $lazy_tolerance WEAK_SEPARATION: $weak_separation MOMENTUM: $momentum AWAYSTEPS: $away_steps",
        )
        println("LMO: $(typeof(lmo))")
        if (use_extra_vertex_storage || add_dropped_vertices) && extra_vertex_storage === nothing
            @warn(
                "use_extra_vertex_storage and add_dropped_vertices options are only usable with a extra_vertex_storage storage"
            )
        end
    end

    x = get_active_set_iterate(active_set)
    primal = f(x)
    v = active_set.atoms[1]
    phi_value = convert(eltype(x), Inf)
    gamma = one(phi_value)

    if linesearch_workspace === nothing
        linesearch_workspace = build_linesearch_workspace(line_search, x, gradient)
    end
    if extra_vertex_storage === nothing
        use_extra_vertex_storage = add_dropped_vertices = false
    end

    while t <= max_iteration && phi_value >= max(eps(float(typeof(phi_value))), epsilon)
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
        t += 1

        # compute current iterate from active set
        x = get_active_set_iterate(active_set)
        if momentum === nothing
            grad!(gradient, x)
        else
            grad!(gtemp, x)
            @memory_mode(memory_mode, gradient = (momentum * gradient) + (1 - momentum) * gtemp)
        end

        if away_steps
            if lazy
                d, vertex, index, gamma_max, phi_value, away_step_taken, fw_step_taken, step_type =
                    lazy_afw_step(
                        x,
                        gradient,
                        lmo,
                        active_set,
                        phi_value,
                        epsilon,
                        d;
                        use_extra_vertex_storage=use_extra_vertex_storage,
                        extra_vertex_storage=extra_vertex_storage,
                        lazy_tolerance=lazy_tolerance,
                        memory_mode=memory_mode,
                        weak_separation=weak_separation,
                    )
            else
                d, vertex, index, gamma_max, phi_value, away_step_taken, fw_step_taken, step_type =
                    afw_step(
                        x,
                        gradient,
                        lmo,
                        active_set,
                        epsilon,
                        d;
                        memory_mode=memory_mode,
                        weak_separation=weak_separation,
                        lazy_tolerance=lazy_tolerance,
                    )
            end
        else
            d, vertex, index, gamma_max, phi_value, away_step_taken, fw_step_taken, step_type =
                fw_step(x, gradient, lmo, epsilon, d, memory_mode=memory_mode)
        end

        gamma = 0.0
        if fw_step_taken || away_step_taken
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
            step_type = gamma ≈ gamma_max ? ST_DROP : step_type
        end
        dual_gap = phi_value

        if callback !== nothing
            state = CallbackState(
                t,
                primal,
                primal - dual_gap,
                dual_gap,
                tot_time,
                x,
                vertex,
                fw_step_taken || away_step_taken ? d : nothing,
                gamma,
                f,
                grad!,
                lmo,
                gradient,
                step_type,
            )
            if callback(state, active_set) === false
                execution_status = STATUS_INTERRUPTED
                break
            end
        end

        if fw_step_taken || away_step_taken
            # cleanup and renormalize every x iterations. Only for the fw steps.
            renorm = mod(t, renorm_interval) == 0
            if away_step_taken
                active_set_update!(
                    active_set,
                    -gamma,
                    vertex,
                    true,
                    index,
                    add_dropped_vertices=use_extra_vertex_storage,
                    vertex_storage=extra_vertex_storage,
                )
            else
                if add_dropped_vertices && gamma == gamma_max
                    for vtx in active_set.atoms
                        if vtx != v
                            push!(extra_vertex_storage, vtx)
                        end
                    end
                end
                active_set_update!(active_set, gamma, vertex, renorm, index)
                # returned if recompute_last_vertex = false
                v = vertex
            end
        end

        if mod(t, renorm_interval) == 0
            active_set_renormalize!(active_set)
            x = compute_active_set_iterate!(active_set)
        end

        if (
            (mod(t, print_iter) == 0 && verbose) ||
            callback !== nothing ||
            !(line_search isa Agnostic || line_search isa Nonconvex || line_search isa FixedStep)
        )
            primal = f(x)
        end
    end

    if execution_status === STATUS_RUNNING
        if t >= max_iteration
            execution_status = STATUS_MAXITER
        elseif phi_value < max(eps(float(typeof(phi_value))), epsilon)
            execution_status = STATUS_OPTIMAL
        end
    end
    if execution_status === STATUS_RUNNING
        @warn "Status not set"
        execution_status = STATUS_OPTIMAL
    end

    # recompute everything once more for final verfication / do not record to trajectory though for now!
    # this is important as some variants do not recompute f(x) and the dual_gap regularly but only when reporting
    # hence the final computation.
    # do also cleanup of active_set due to many operations on the same set

    if recompute_last_vertex && callback !== nothing
        x = get_active_set_iterate(active_set)
        grad!(gradient, x)
        v = compute_extreme_point(lmo, gradient)
        primal = f(x)
        dual_gap = dot(x, gradient) - dot(v, gradient)
        step_type = ST_LAST
        tot_time = (time_ns() - time_start) / 1e9
        state = CallbackState(
            t,
            primal,
            primal - dual_gap,
            dual_gap,
            tot_time,
            x,
            v,
            nothing,
            zero(gamma),
            f,
            grad!,
            lmo,
            gradient,
            step_type,
        )
        callback(state, active_set)
    end

    active_set_renormalize!(active_set)
    active_set_cleanup!(
        active_set;
        weight_purge_threshold=weight_purge_threshold,
        add_dropped_vertices=use_extra_vertex_storage,
        vertex_storage=extra_vertex_storage,
    )
    x = get_active_set_iterate(active_set)
    if recompute_last_vertex
        grad!(gradient, x)
        v = compute_extreme_point(lmo, gradient)
        primal = f(x)
        dual_gap = dot(x, gradient) - dot(v, gradient)
        step_type = ST_POSTPROCESS
        tot_time = (time_ns() - time_start) / 1e9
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
                zero(gamma),
                f,
                grad!,
                lmo,
                gradient,
                step_type,
            )
            callback(state, active_set)
        end
    end

    return (
        x=x,
        v=v,
        primal=primal,
        dual_gap=dual_gap,
        status=execution_status,
        traj_data=traj_data,
        active_set=active_set,
    )
end

# JUSTIFICATION for using the standard FW-gap in the dual update `phi_value = min(dual_gap, phi_value / 2.0)` below.
# Note: usually we would use the strong FW gap for phi_value to scale over, however it suffices to use _standard_ FW gap instead
# To this end observe that we take a "lazy step", i.e., one using already stored vertices if in the below it holds:
#  grad_dot_x - grad_dot_lazy_fw_vertex + grad_dot_a - grad_dot_x >= phi_value / lazy_tolerance
# <=>  grad_dot_a - grad_dot_lazy_fw_vertex >= phi_value / lazy_tolerance
# now phi_value is at least dual_gap / 2 where dual_gap = grad_dot_x - grad_dot_fw_vertex, until we cannot find a vertex from the "lazy" (already seen) set
# => 2 * lazy_tolerance * grad_dot_a - grad_dot_lazy_fw_vertex >= (grad_dot_x - grad_dot_fw_vertex)
# via https://hackmd.io/@spokutta/B14MTMsLF / see also https://arxiv.org/pdf/2110.12650.pdf Lemma 3.7 and (3.30)
# we have that: 
# (2 * lazy_tolerance + 1.0 ) * < nabla f(x_t), d_t > >= grad_dot_a - grad_dot_fw_vertex (the strong FW gap),
# where "d_t = away_vertex - x_t" (away step) or "d_t = x_t - lazy_fw_vertex" (lazy FW step)
# as such the < nabla f(x_t), d_t > >= strong_FW_gap / (2 * lazy_tolerance + 1.0 ) (which is required for enough primal progress per original proof)
# usually we have lazy_tolerance = 1.0, and hence we have:
# < nabla f(x_t), d_t > >= strong_FW_gap / 3.0
#
# a more complete derivation can be found in https://hackmd.io/@spokutta/B14MTMsLF

function lazy_afw_step(
    x,
    gradient,
    lmo,
    active_set,
    phi_value,
    epsilon,
    d;
    use_extra_vertex_storage=false,
    extra_vertex_storage=nothing,
    lazy_tolerance=2.0,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    weak_separation=false,
)
    _, v, v_loc, _, a_lambda, a, a_loc, _, _ = active_set_argminmax(active_set, gradient)
    #Do lazy FW step
    grad_dot_lazy_fw_vertex = dot(v, gradient)
    grad_dot_x = dot(x, gradient)
    grad_dot_a = dot(a, gradient)
    if grad_dot_x - grad_dot_lazy_fw_vertex >= grad_dot_a - grad_dot_x &&
       grad_dot_x - grad_dot_lazy_fw_vertex >= phi_value / lazy_tolerance &&
       grad_dot_x - grad_dot_lazy_fw_vertex >= epsilon
        step_type = ST_LAZY
        gamma_max = one(a_lambda)
        d = muladd_memory_mode(memory_mode, d, x, v)
        vertex = v
        away_step_taken = false
        fw_step_taken = true
        index = v_loc
    else
        #Do away step, as it promises enough progress.
        if grad_dot_a - grad_dot_x > grad_dot_x - grad_dot_lazy_fw_vertex &&
           grad_dot_a - grad_dot_x >= phi_value / lazy_tolerance
            step_type = ST_AWAY
            gamma_max = a_lambda / (1 - a_lambda)
            d = muladd_memory_mode(memory_mode, d, a, x)
            vertex = a
            away_step_taken = true
            fw_step_taken = false
            index = a_loc
            #Resort to calling the LMO
        else
            lazy_threshold = grad_dot_x - phi_value / lazy_tolerance
            # optionally: try vertex storage
            found_better_vertex = false
            if use_extra_vertex_storage
                (found_better_vertex, new_forward_vertex) =
                    storage_find_argmin_vertex(extra_vertex_storage, gradient, lazy_threshold)
                if found_better_vertex
                    @debug("Found acceptable lazy vertex in storage")
                    v = new_forward_vertex
                    step_type = ST_LAZYSTORAGE
                end
            end
            if !found_better_vertex
                # compute a new vertex with the exact or weak separation oracle
                if weak_separation
                    # an inexact vertex guarantees ⟨∇f(x), x - v⟩ ≥ phi_value / lazy_tolerance
                    (v, weak_gap) = weak_separation_or_exact_vertex(
                        lmo,
                        gradient,
                        grad_dot_x,
                        phi_value / lazy_tolerance,
                    )
                    step_type = iszero(weak_gap) ? ST_REGULAR : ST_WEAKSEP
                else
                    v = compute_extreme_point(lmo, gradient)
                    step_type = ST_REGULAR
                end
            end
            # Real dual gap promises enough progress.
            grad_dot_fw_vertex = dot(v, gradient)
            dual_gap = grad_dot_x - grad_dot_fw_vertex
            if dual_gap >= phi_value / lazy_tolerance
                gamma_max = one(a_lambda)
                d = muladd_memory_mode(memory_mode, d, x, v)
                vertex = v
                away_step_taken = false
                fw_step_taken = true
                index = -1
            else # Lower our expectation for progress.
                # note: an inexact weak separation vertex always meets the lazy threshold
                step_type = ST_DUALSTEP
                phi_value = min(dual_gap, phi_value / 2.0)
                gamma_max = zero(a_lambda)
                vertex = v
                away_step_taken = false
                fw_step_taken = false
                index = -1
            end
        end
    end
    return d, vertex, index, gamma_max, phi_value, away_step_taken, fw_step_taken, step_type
end

function afw_step(
    x,
    gradient,
    lmo,
    active_set,
    epsilon,
    d;
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    weak_separation=false,
    lazy_tolerance=2.0,
)
    _, _, _, _, a_lambda, a, a_loc = active_set_argminmax(active_set, gradient)
    grad_dot_x = dot(x, gradient)
    away_gap = dot(a, gradient) - grad_dot_x
    (v, weak_gap) = if weak_separation
        # A FW step is taken if ⟨∇f(x), x - v⟩ ≥ away_gap, i.e., ⟨∇f(x), v⟩ ≤ ⟨∇f(x), x⟩ - away_gap.
        # We require lazy_tolerance times more progress from an inexact vertex
        # to promote away steps when possible (and therefore sparsity),
        # and at least epsilon progress so that an inexact vertex always yields a FW step.
        weak_separation_or_exact_vertex(
            lmo,
            gradient,
            grad_dot_x,
            max(lazy_tolerance * away_gap, epsilon),
        )
    else
        (compute_extreme_point(lmo, gradient), zero(away_gap))
    end
    dual_gap = grad_dot_x - dot(v, gradient)
    if dual_gap >= away_gap && dual_gap >= epsilon
        step_type = iszero(weak_gap) ? ST_REGULAR : ST_WEAKSEP
        gamma_max = one(a_lambda)
        d = muladd_memory_mode(memory_mode, d, x, v)
        vertex = v
        away_step_taken = false
        fw_step_taken = true
        index = -1
    elseif dual_gap >= epsilon # and away_gap > dual_gap
        step_type = ST_AWAY
        gamma_max = a_lambda / (1 - a_lambda)
        d = muladd_memory_mode(memory_mode, d, a, x)
        vertex = a
        away_step_taken = true
        fw_step_taken = false
        index = a_loc
    else
        # x is epsilon-optimal, no step is taken
        step_type = ST_DUALSTEP
        gamma_max = zero(a_lambda)
        vertex = v
        away_step_taken = false
        fw_step_taken = false
        index = -1
    end
    # dual_gap + weak_gap is an upper bound on the FW gap
    return d,
    vertex,
    index,
    gamma_max,
    dual_gap + weak_gap,
    away_step_taken,
    fw_step_taken,
    step_type
end

function fw_step(x, gradient, lmo, epsilon, d; memory_mode::MemoryEmphasis=InplaceEmphasis())
    v = compute_extreme_point(lmo, gradient)
    dual_gap = dot(x, gradient) - dot(v, gradient)
    if dual_gap < epsilon
        # x is epsilon-optimal, no step is taken
        return (d, v, nothing, 0, dual_gap, false, false, ST_DUALSTEP)
    end
    d = muladd_memory_mode(memory_mode, d, x, v)
    return (d, v, nothing, 1, dual_gap, false, true, ST_REGULAR)
end
