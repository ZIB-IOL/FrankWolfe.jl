"""
    blended_pairwise_conditional_gradient(f, grad!, lmo, x0; kwargs...)

Implements the BPCG algorithm from [Tsuji, Tanaka, Pokutta (2021)](https://arxiv.org/abs/2110.12650).
The method uses an active set of current vertices.
Unlike away-step, it transfers weight from an away vertex to another vertex of the active set.

$COMMON_ARGS

$COMMON_KWARGS

$RETURN_ACTIVESET
"""
function blended_pairwise_conditional_gradient(
    f,
    grad!,
    lmo,
    x0;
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
    renorm_interval=1000,
    lazy=false,
    linesearch_workspace=nothing,
    sparsity_control=2.0,
    weight_purge_threshold=weight_purge_threshold_default(eltype(x0)),
    extra_vertex_storage=nothing,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    recompute_last_vertex=true,
    weak_separation=false,
)
    # add the first vertex to active set from initialization
    active_set = ActiveSet([(1.0, x0)])

    return blended_pairwise_conditional_gradient(
        f,
        grad!,
        lmo,
        active_set,
        line_search=line_search,
        epsilon=epsilon,
        max_iteration=max_iteration,
        print_iter=print_iter,
        trajectory=trajectory,
        verbose=verbose,
        memory_mode=memory_mode,
        gradient=gradient,
        callback=callback,
        traj_data=traj_data,
        timeout=timeout,
        renorm_interval=renorm_interval,
        lazy=lazy,
        linesearch_workspace=linesearch_workspace,
        sparsity_control=sparsity_control,
        weight_purge_threshold=weight_purge_threshold,
        extra_vertex_storage=extra_vertex_storage,
        add_dropped_vertices=add_dropped_vertices,
        use_extra_vertex_storage=use_extra_vertex_storage,
        recompute_last_vertex=recompute_last_vertex,
        weak_separation=weak_separation,
    )
end

"""
    blended_pairwise_conditional_gradient(f, grad!, lmo, active_set::AbstractActiveSet; kwargs...)

Warm-starts BPCG with a pre-defined `active_set`.
"""
function blended_pairwise_conditional_gradient(
    f,
    grad!,
    lmo,
    active_set::AbstractActiveSet{AT,R};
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
    renorm_interval=1000,
    lazy=false,
    linesearch_workspace=nothing,
    sparsity_control=2.0,
    weight_purge_threshold=weight_purge_threshold_default(R),
    extra_vertex_storage=nothing,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    recompute_last_vertex=true,
    d_container=nothing,
    weak_separation=false,
) where {AT,R}

    # format string for output of the algorithm
    format_string = "%6s %13s %14e %14e %14e %14e %14e %14i\n"
    headers = ("Type", "Iteration", "Primal", "Dual", "Dual Gap", "Time", "It/sec", "#ActiveSet")
    function format_state(state, active_set, args...)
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
    sparsity_control < 1 && throw(ArgumentError("sparsity_control cannot be smaller than one"))

    if trajectory
        callback = make_trajectory_callback(callback, traj_data)
    end

    if verbose
        callback = make_print_callback(callback, print_iter, headers, format_string, format_state)
    end

    t = 0
    compute_active_set_iterate!(active_set)
    x = get_active_set_iterate(active_set)
    primal = convert(eltype(x), Inf)
    step_type = ST_REGULAR
    time_start = time_ns()
    execution_status = STATUS_RUNNING

    d = d_container !== nothing ? d_container : similar(x)

    if gradient === nothing
        gradient = collect(x)
    end

    if verbose
        println("\nBlended Pairwise Conditional Gradient Algorithm.")
        NumType = eltype(x)
        println(
            "MEMORY_MODE: $memory_mode STEPSIZE: $line_search EPSILON: $epsilon MAXITERATION: $max_iteration TYPE: $NumType",
        )
        grad_type = typeof(gradient)
        println(
            "GRADIENT_TYPE: $grad_type LAZY: $lazy sparsity_control: $sparsity_control WEAK_SEPARATION: $weak_separation",
        )
        println("LMO: $(typeof(lmo))")
        if use_extra_vertex_storage && !lazy
            @info("vertex storage only used in lazy mode")
        end
        if (use_extra_vertex_storage || add_dropped_vertices) && extra_vertex_storage === nothing
            @warn(
                "use_extra_vertex_storage and add_dropped_vertices options are only usable with a extra_vertex_storage storage"
            )
        end
    end

    grad!(gradient, x)
    v = compute_extreme_point(lmo, gradient)
    # if !lazy, phi_value is maintained as the global dual gap
    phi_value = max(0, dot(gradient, x) - dot(gradient, v))
    local_gap = zero(phi_value)
    dual_gap = phi_value
    # gap of the last weak separation call, zero when the vertex is exact
    weak_gap = zero(phi_value)
    gamma = one(phi_value)

    if linesearch_workspace === nothing
        linesearch_workspace = build_linesearch_workspace(line_search, x, gradient)
    end

    if extra_vertex_storage === nothing
        use_extra_vertex_storage = add_dropped_vertices = false
    end

    while t <= max_iteration && phi_value >= max(epsilon, eps(epsilon))

        # managing time limit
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
        primal = f(x)
        if t > 1
            grad!(gradient, x)
        end

        _, v_local, v_local_loc, v_local_value, a_lambda, a, a_loc, _, _ =
            active_set_argminmax(active_set, gradient)

        dot_forward_vertex = dot(gradient, v_local)
        dot_away_vertex = dot(gradient, a)
        local_gap = dot_away_vertex - dot_forward_vertex
        weak_gap = zero(weak_gap)
        if !lazy
            if t > 1
                dot_x = dot(gradient, x)
                if weak_separation
                    # an inexact vertex v must satisfy ⟨∇f(x), x - v⟩ ≥ sparsity_control * local_gap
                    # so that a FW step is taken instead of a local pairwise step
                    (v, weak_gap) = weak_separation_or_exact_vertex(
                        lmo,
                        gradient,
                        dot_x,
                        max(local_gap * sparsity_control, epsilon),
                    )
                else
                    v = compute_extreme_point(lmo, gradient)
                end
                dual_gap = dot_x - dot(gradient, v)
                # upper bound on the FW gap
                phi_value = dual_gap + weak_gap
                # x is epsilon-optimal, stop before a local step moves away from it
                if phi_value < max(epsilon, eps(epsilon))
                    break
                end
            end
        end
        # minor modification from original paper for improved sparsity
        # (proof follows with minor modification when estimating the step)
        if local_gap ≥ phi_value / sparsity_control && local_gap ≥ epsilon
            d = muladd_memory_mode(memory_mode, d, a, v_local)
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
            if callback !== nothing
                state = CallbackState(
                    t,
                    primal,
                    primal - phi_value,
                    phi_value,
                    tot_time,
                    x,
                    vertex_taken,
                    d,
                    gamma,
                    f,
                    grad!,
                    lmo,
                    gradient,
                    step_type,
                )
                if callback(state, active_set, a) === false
                    execution_status = STATUS_INTERRUPTED
                    break
                end
            end
            active_set_update_pairwise!(
                active_set,
                gamma,
                gamma_max,
                v_local_loc,
                a_loc,
                v_local,
                a,
                add_dropped_vertices,
                extra_vertex_storage,
            )
        else # add to active set
            if lazy # otherwise, v computed above already
                # optionally try to use the storage
                if use_extra_vertex_storage
                    lazy_threshold = dot(gradient, x) - max(epsilon, phi_value / sparsity_control)
                    (found_better_vertex, new_forward_vertex) =
                        storage_find_argmin_vertex(extra_vertex_storage, gradient, lazy_threshold)
                    if found_better_vertex
                        if verbose
                            @debug("Found acceptable lazy vertex in storage")
                        end
                        v = new_forward_vertex
                        step_type = ST_LAZYSTORAGE
                    else
                        (v, weak_gap) = _bpcg_lazy_vertex(
                            lmo,
                            gradient,
                            dot(gradient, x),
                            max(epsilon, phi_value / sparsity_control),
                            weak_separation,
                            weak_gap,
                        )
                        step_type = iszero(weak_gap) ? ST_REGULAR : ST_WEAKSEP
                    end
                else
                    # for t == 1, v is already computed before first iteration
                    if t > 1
                        (v, weak_gap) = _bpcg_lazy_vertex(
                            lmo,
                            gradient,
                            dot(gradient, x),
                            max(epsilon, phi_value / sparsity_control),
                            weak_separation,
                            weak_gap,
                        )
                    end
                    step_type = iszero(weak_gap) ? ST_REGULAR : ST_WEAKSEP
                end
            else # Set the correct flag step.
                step_type = iszero(weak_gap) ? ST_REGULAR : ST_WEAKSEP
            end
            vertex_taken = v
            dual_gap = dot(gradient, x) - dot(gradient, v)
            # if we are about to exit, compute dual_gap with the cleaned-up x
            if dual_gap ≤ epsilon
                active_set_renormalize!(active_set)
                active_set_cleanup!(active_set; weight_purge_threshold=weight_purge_threshold)
                compute_active_set_iterate!(active_set)
                x = get_active_set_iterate(active_set)
                grad!(gradient, x)
                dual_gap = dot(gradient, x) - dot(gradient, v)
                # the cleanup and the recomputed gradient invalidate the minimum found above
                v_local_loc, v_local_value = -1, typemin(typeof(v_local_value))
            end
            # Note: In the following, we differentiate between lazy and non-lazy updates.
            # The reason is that only the lazy version depends on the phi_value.
            # It is important that the phi_value is only updated after dropping
            # below phi_value / sparsity_control, as otherwise we simply have a "lagging" dual_gap estimate that just slows down convergence.
            # The logic is as follows:
            # - for non-lazy: we accept everything and there are no dual steps
            # - for lazy: we also accept slightly weaker vertices, those satisfying phi_value / sparsity_control
            # this should simplify the criterion.
            # DO NOT CHANGE without good reason and talk to Sebastian first for the logic behind this.
            if (dual_gap ≥ epsilon) && (!lazy || dual_gap ≥ phi_value / sparsity_control)
                d = muladd_memory_mode(memory_mode, d, x, v)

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
                if callback !== nothing
                    state = CallbackState(
                        t,
                        primal,
                        primal - phi_value,
                        phi_value,
                        tot_time,
                        x,
                        vertex_taken,
                        d,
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

                # dropping active set and restarting from singleton
                if gamma ≈ 1.0
                    if add_dropped_vertices
                        for vtx in active_set.atoms
                            if vtx != v
                                push!(extra_vertex_storage, vtx)
                            end
                        end
                    end
                    active_set_initialize!(active_set, v)
                else
                    renorm = mod(t, renorm_interval) == 0
                    v_index = find_atom(active_set, v, gradient, v_local_loc, v_local_value)
                    active_set_update!(active_set, gamma, v, renorm, v_index)
                end
            else # dual step
                # we only update the dual gap if the step was regular
                # (not lazy from discarded set, nor from an inexact weak separation vertex,
                # which can only end up here after the cleanup of an epsilon-optimal iterate)
                if step_type == ST_REGULAR
                    phi_value = phi_value / sparsity_control
                    @debug begin
                        @assert step_type == ST_REGULAR
                        v2 = compute_extreme_point(lmo, gradient)
                        g = dot(gradient, x - v2)
                        if abs(g - dual_gap) > 100 * sqrt(eps())
                            error("dual gap estimation error $g $dual_gap")
                        end
                    end
                elseif step_type == ST_LAZYSTORAGE
                    @info "useless step"
                end
                step_type = ST_DUALSTEP
                if callback !== nothing
                    state = CallbackState(
                        t,
                        primal,
                        primal - phi_value,
                        phi_value,
                        tot_time,
                        x,
                        vertex_taken,
                        nothing,
                        zero(gamma),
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
            end
        end
        if mod(t, renorm_interval) == 0
            active_set_renormalize!(active_set)
            x = compute_active_set_iterate!(active_set)
        end
        if (
            ((mod(t, print_iter) == 0 || step_type == ST_DUALSTEP) == 0 && verbose) ||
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

    # the extra LMO call is only needed for the final callback
    if recompute_last_vertex && callback !== nothing
        compute_active_set_iterate!(active_set)
        x = get_active_set_iterate(active_set)
        grad!(gradient, x)
        v = compute_extreme_point(lmo, gradient)
        primal = f(x)
        phi_new = dot(gradient, x) - dot(gradient, v)
        phi_value = min(phi_new, phi_value)
        step_type = ST_LAST
        tot_time = (time_ns() - time_start) / 1e9
        state = CallbackState(
            t,
            primal,
            primal - phi_value,
            phi_value,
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
    active_set_cleanup!(active_set; weight_purge_threshold=weight_purge_threshold)
    compute_active_set_iterate!(active_set)
    x = get_active_set_iterate(active_set)
    # otherwise values are maintained to last iteration
    if recompute_last_vertex
        grad!(gradient, x)
        v = compute_extreme_point(lmo, gradient)
        primal = f(x)
        dual_gap = dot(gradient, x) - dot(gradient, v)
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

# computes a new forward vertex in lazy BPCG, with the weak separation oracle if requested
function _bpcg_lazy_vertex(lmo, gradient, dot_x, required_progress, weak_separation, weak_gap)
    if weak_separation
        return weak_separation_or_exact_vertex(lmo, gradient, dot_x, required_progress)
    end
    return compute_extreme_point(lmo, gradient), zero(weak_gap)
end
