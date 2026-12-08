
"""
    blended_conditional_gradient(f, grad!, lmo, x0; kwargs...)

Entry point for the Blended Conditional Gradient algorithm.
See Braun, Gábor, et al. "Blended conditional gradients" ICML 2019.
The method works on an active set like [`FrankWolfe.away_frank_wolfe`](@ref),
performing gradient descent over the convex hull of active vertices,
removing vertices when their weight drops to 0 and adding new vertices
by calling the linear oracle in a lazy fashion.

$COMMON_ARGS

$COMMON_KWARGS

$RETURN_ACTIVESET
"""
function blended_conditional_gradient(
    f,
    grad!,
    lmo,
    x0;
    hessian=nothing,
    epsilon=1e-7,
    line_search::LineSearchMethod=Secant(tol=epsilon / 10),
    # the tolerance of the inner line search is also the threshold below which simplex descent stops
    line_search_inner::LineSearchMethod=Secant(tol=min(epsilon / 10, 1e-8)),
    max_iteration=10000,
    print_iter=1000,
    trajectory=false,
    verbose=false,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    accelerated=false,
    sparsity_control=2.0,
    gradient=nothing,
    callback=nothing,
    traj_data=[],
    timeout=Inf,
    weight_purge_threshold=weight_purge_threshold_default(eltype(x0)),
    extra_vertex_storage=nothing,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    linesearch_workspace=nothing,
    linesearch_inner_workspace=nothing,
    renorm_interval=1000,
    d_container=nothing,
    lmo_kwargs...,
)
    # add the first vertex to active set from initialization
    active_set = ActiveSet([(1.0, x0)])

    return blended_conditional_gradient(
        f,
        grad!,
        lmo,
        active_set,
        line_search=line_search,
        line_search_inner=line_search_inner,
        hessian=hessian,
        epsilon=epsilon,
        max_iteration=max_iteration,
        print_iter=print_iter,
        trajectory=trajectory,
        verbose=verbose,
        memory_mode=memory_mode,
        accelerated=accelerated,
        sparsity_control=sparsity_control,
        gradient=gradient,
        callback=callback,
        traj_data=traj_data,
        timeout=timeout,
        weight_purge_threshold=weight_purge_threshold,
        extra_vertex_storage=extra_vertex_storage,
        add_dropped_vertices=add_dropped_vertices,
        use_extra_vertex_storage=use_extra_vertex_storage,
        linesearch_workspace=linesearch_workspace,
        linesearch_inner_workspace=linesearch_inner_workspace,
        renorm_interval=renorm_interval,
        d_container=d_container,
        lmo_kwargs=lmo_kwargs,
    )
end

function blended_conditional_gradient(
    f,
    grad!,
    lmo,
    active_set::AbstractActiveSet{AT,R};
    hessian=nothing,
    epsilon=1e-7,
    line_search::LineSearchMethod=Secant(tol=epsilon / 10),
    # the tolerance of the inner line search is also the threshold below which simplex descent stops
    line_search_inner::LineSearchMethod=Secant(tol=min(epsilon / 10, 1e-8)),
    max_iteration=10000,
    print_iter=1000,
    trajectory=false,
    verbose=false,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    accelerated=false,
    sparsity_control=2.0,
    gradient=nothing,
    callback=nothing,
    traj_data=[],
    timeout=Inf,
    weight_purge_threshold=weight_purge_threshold_default(R),
    extra_vertex_storage=nothing,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    linesearch_workspace=nothing,
    linesearch_inner_workspace=nothing,
    renorm_interval=1000,
    d_container=nothing,
    lmo_kwargs...,
) where {AT,R}

    # format string for output of the algorithm
    format_string = "%6s %13s %14e %14e %14e %14e %14e %14i %14i\n"
    headers = (
        "Type",
        "Iteration",
        "Primal",
        "Dual",
        "Dual Gap",
        "Time",
        "It/sec",
        "#ActiveSet",
        "#non-simplex",
    )

    function format_state(state, active_set, non_simplex_iter)
        rep = (
            steptype_string[Symbol(state.step_type)],
            string(state.t),
            Float64(state.primal),
            Float64(state.primal - state.dual_gap),
            Float64(state.dual_gap),
            state.time,
            state.t / state.time,
            length(active_set),
            non_simplex_iter,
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
    primal = Inf
    dual_gap = Inf
    x = active_set.x
    if gradient === nothing
        gradient = collect(x)
    end
    d = d_container !== nothing ? d_container : similar(x)
    primal = f(x)
    grad!(gradient, x)
    # initial gap estimate computation
    vmax = compute_extreme_point(lmo, gradient)
    phi_value = (dot(gradient, x) - dot(gradient, vmax)) / 2
    dual_gap = phi_value
    execution_status = STATUS_RUNNING

    step_type = ST_REGULAR
    time_start = time_ns()
    v = x

    if line_search isa Agnostic || line_search isa Nonconvex
        @error("Lazification is not known to converge with open-loop step size strategies.")
    end

    if verbose
        println("\nBlended Conditional Gradient Algorithm.")
        NumType = eltype(x)
        println(
            "MEMORY_MODE: $memory_mode STEPSIZE: $line_search EPSILON: $epsilon MAXITERATION: $max_iteration TYPE: $NumType",
        )
        grad_type = typeof(gradient)
        println("GRADIENT_TYPE: $grad_type sparsity_control: $sparsity_control")
        println("LMO: $(typeof(lmo))")

        if (use_extra_vertex_storage || add_dropped_vertices) && extra_vertex_storage === nothing
            @warn(
                "use_extra_vertex_storage and add_dropped_vertices options are only usable with a extra_vertex_storage storage"
            )
        end
    end
    non_simplex_iter = 0
    force_fw_step = false

    if linesearch_workspace === nothing
        linesearch_workspace = build_linesearch_workspace(line_search, x, gradient)
    end

    if linesearch_inner_workspace === nothing
        linesearch_inner_workspace = build_linesearch_workspace(line_search_inner, x, gradient)
    end
    if extra_vertex_storage === nothing
        use_extra_vertex_storage = add_dropped_vertices = false
    end


    # this is never used and only defines gamma in the scope outside of the loop
    gamma = NaN

    while t <= max_iteration && (phi_value ≥ epsilon || t == 0) # do at least one iteration for consistency with other algos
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

        # TODO replace with single call interface from function_gradient.jl
        #Mininize over the convex hull until strong Wolfe gap is below a given tolerance.
        num_simplex_descent_steps, should_continue = minimize_over_convex_hull!(
            f,
            grad!,
            gradient,
            active_set::AbstractActiveSet,
            phi_value,
            t,
            time_start,
            non_simplex_iter,
            line_search_inner=line_search_inner,
            verbose=verbose,
            print_iter=print_iter,
            hessian=hessian,
            accelerated=accelerated,
            max_iteration=max_iteration,
            callback=callback,
            timeout=timeout,
            format_string=format_string,
            linesearch_inner_workspace=linesearch_inner_workspace,
            memory_mode=memory_mode,
            renorm_interval=renorm_interval,
            use_extra_vertex_storage=use_extra_vertex_storage,
            extra_vertex_storage=extra_vertex_storage,
        )
        t += num_simplex_descent_steps
        if should_continue === false
            execution_status = STATUS_INTERRUPTED
            break
        end
        #Take a FW step.
        x = get_active_set_iterate(active_set)
        primal = f(x)
        grad!(gradient, x)
        # compute new atom
        (v, value, v_index) = lp_separation_oracle(
            lmo,
            active_set,
            gradient,
            phi_value,
            sparsity_control;
            inplace_loop=(memory_mode isa InplaceEmphasis),
            force_fw_step=force_fw_step,
            use_extra_vertex_storage=use_extra_vertex_storage,
            extra_vertex_storage=extra_vertex_storage,
            phi_value=phi_value,
            lmo_kwargs...,
        )
        force_fw_step = false
        xval = dot(gradient, x)
        if value > xval - phi_value / sparsity_control
            step_type = ST_DUALSTEP
            # setting gap estimate as ∇f(x) (x - v_FW) / 2
            phi_value = (xval - value) / 2
            if callback !== nothing
                state = CallbackState(
                    t,
                    primal,
                    primal - dual_gap,
                    dual_gap,
                    (time_ns() - time_start) / 1e9,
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
                if callback(state, active_set, non_simplex_iter) === false
                    execution_status = STATUS_INTERRUPTED
                    break
                end
            end
        else
            step_type = ST_REGULAR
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

            if callback !== nothing
                state = CallbackState(
                    t,
                    primal,
                    primal - dual_gap,
                    dual_gap,
                    (time_ns() - time_start) / 1e9,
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
                if callback(state, active_set, non_simplex_iter) === false
                    execution_status = STATUS_INTERRUPTED
                    break
                end
            end

            if gamma == 1.0
                if add_dropped_vertices
                    for vtx in active_set.atoms
                        if vtx != v
                            push!(extra_vertex_storage, vtx)
                        end
                    end
                end
                active_set_initialize!(active_set, v)
            else
                active_set_update!(
                    active_set,
                    gamma,
                    v,
                    true,
                    v_index,
                    add_dropped_vertices=use_extra_vertex_storage,
                    vertex_storage=extra_vertex_storage,
                )
            end
        end

        x = get_active_set_iterate(active_set)
        dual_gap = phi_value
        non_simplex_iter += 1
    end

    ## post-processing and cleanup after loop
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

    # report last iteration
    if callback !== nothing
        x = get_active_set_iterate(active_set)
        grad!(gradient, x)
        v = compute_extreme_point(lmo, gradient)
        primal = f(x)
        dual_gap = dot(gradient, x) - dot(gradient, v)
        step_type = ST_LAST
        state = CallbackState(
            t,
            primal,
            primal - dual_gap,
            dual_gap,
            (time_ns() - time_start) / 1e9,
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
        callback(state, active_set, non_simplex_iter)
    end

    # cleanup the active set, renormalize, and recompute values
    active_set_cleanup!(
        active_set,
        weight_purge_threshold=weight_purge_threshold,
        add_dropped_vertices=use_extra_vertex_storage,
        vertex_storage=extra_vertex_storage,
    )
    active_set_renormalize!(active_set)
    x = get_active_set_iterate(active_set)
    grad!(gradient, x)
    v = compute_extreme_point(lmo, gradient)
    primal = f(x)
    dual_gap = dot(gradient, x) - dot(gradient, v)

    # report post-processed iteration
    if callback !== nothing
        step_type = ST_POSTPROCESS
        state = CallbackState(
            t,
            primal,
            primal - dual_gap,
            dual_gap,
            (time_ns() - time_start) / 1e9,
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
        callback(state, active_set, non_simplex_iter)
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


"""
    minimize_over_convex_hull!

Given a function `f` with gradient `grad!` and an active set
`active_set`, this function will minimize the function over
the convex hull of the active set until the strong-Wolfe
gap over the active set is below tolerance.

It will either directly minimize over the convex hull using
simplex gradient descent, or it will transform the problem
to barycentric coordinates and minimize over the unit
probability simplex using gradient descent or Nesterov's
accelerated gradient descent.
"""
function minimize_over_convex_hull!(
    f,
    grad!,
    gradient,
    active_set::AbstractActiveSet{AT,R},
    tolerance,
    t,
    time_start,
    non_simplex_iter;
    line_search_inner=Secant(),
    verbose=false,
    print_iter=1000,
    hessian=nothing,
    weight_purge_threshold=weight_purge_threshold_default(R),
    accelerated=false,
    max_iteration,
    callback,
    timeout=Inf,
    format_string=nothing,
    linesearch_inner_workspace=nothing,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    renorm_interval=1000,
    use_extra_vertex_storage=false,
    extra_vertex_storage=nothing,
) where {AT,R}
    should_continue = true
    #No hessian is known, use simplex gradient descent.
    if hessian === nothing
        number_of_steps, should_continue = simplex_gradient_descent_over_convex_hull(
            f,
            grad!,
            gradient,
            active_set::AbstractActiveSet,
            tolerance,
            t,
            time_start,
            non_simplex_iter,
            memory_mode,
            line_search_inner=line_search_inner,
            verbose=verbose,
            print_iter=print_iter,
            weight_purge_threshold=weight_purge_threshold,
            max_iteration=max_iteration,
            callback=callback,
            timeout=timeout,
            format_string=format_string,
            linesearch_inner_workspace=linesearch_inner_workspace,
            use_extra_vertex_storage=use_extra_vertex_storage,
            extra_vertex_storage=extra_vertex_storage,
        )
    else
        x = get_active_set_iterate(active_set)
        grad!(gradient, x)
        #Rewrite as problem over the simplex
        M, b = build_reduced_problem(
            active_set.atoms,
            hessian,
            active_set.weights,
            gradient,
            tolerance,
        )
        #Early exit if we have detected that the strong-Wolfe gap is below the desired tolerance while building the reduced problem.
        if M === nothing
            return 0, true
        end
        T = eltype(M)
        S = schur(M)
        L_reduced = maximum(real, S.values)::T
        mu_reduced = max(minimum(real, S.values), zero(L_reduced))::T
        reduced_f(y) =
            f(x) - dot(gradient, x) + 0.5 * dot(x, hessian, x) + dot(b, y) + 0.5 * dot(y, M, y)
        function reduced_grad!(storage, x)
            return storage .= b + M * x
        end
        if accelerated && L_reduced / mu_reduced > one(L_reduced)
            #Solve using Nesterov's AGD
            new_weights, number_of_steps, should_continue =
                accelerated_simplex_gradient_descent_over_probability_simplex(
                    active_set.weights,
                    reduced_f,
                    reduced_grad!,
                    tolerance,
                    t,
                    time_start,
                    active_set,
                    verbose=verbose,
                    L=L_reduced,
                    mu=mu_reduced,
                    max_iteration=max_iteration,
                    callback=callback,
                    timeout=timeout,
                    memory_mode=memory_mode,
                    non_simplex_iter=non_simplex_iter,
                )
            @. active_set.weights = new_weights
        else
            #Solve using gradient descent.
            new_weights, number_of_steps, should_continue =
                simplex_gradient_descent_over_probability_simplex(
                    active_set.weights,
                    reduced_f,
                    reduced_grad!,
                    tolerance,
                    t,
                    time_start,
                    non_simplex_iter,
                    active_set,
                    verbose=verbose,
                    print_iter=print_iter,
                    L=L_reduced,
                    max_iteration=max_iteration,
                    callback=callback,
                    timeout=timeout,
                )
            @. active_set.weights = new_weights
        end
    end
    active_set_cleanup!(
        active_set,
        weight_purge_threshold=weight_purge_threshold,
        add_dropped_vertices=use_extra_vertex_storage,
        vertex_storage=extra_vertex_storage,
    )
    # if we reached a renorm interval
    if (t + number_of_steps) ÷ renorm_interval > t ÷ renorm_interval
        active_set_renormalize!(active_set)
        compute_active_set_iterate!(active_set)
    end
    return number_of_steps, should_continue
end

"""
    build_reduced_problem(atoms::AbstractVector{<:AbstractVector}, hessian, weights, gradient, tolerance)

Given an active set formed by vectors, a (constant)
Hessian and a gradient, constructs a quadratic problem
over the unit probability simplex that is equivalent to
minimizing the original function over the convex hull of the
active set. If λ are the barycentric coordinates of dimension
equal to the cardinality of the active set, the objective
function is:

    f(λ) = reduced_linear^T λ + 0.5 * λ^T reduced_hessian λ

In the case where we find that the current iterate has a strong-Wolfe
gap over the convex hull of the active set that is below the tolerance
we return nothing (as there is nothing to do).

"""
function build_reduced_problem(
    atoms::AbstractVector{<:ScaledHotVector},
    hessian,
    weights,
    gradient,
    tolerance,
)
    n = length(atoms[1])
    k = length(atoms)
    reduced_linear = [dot(gradient, a) for a in atoms]
    if strong_frankwolfe_gap(reduced_linear) <= tolerance
        return nothing, nothing
    end
    aux_matrix = zeros(eltype(atoms[1].active_val), n, k)
    #Compute the intermediate matrix.
    for i in 1:k
        aux_matrix[:, i] .= atoms[i].active_val * hessian[atoms[i].val_idx, :]
    end
    #Compute the final matrix.
    reduced_hessian = zeros(eltype(atoms[1].active_val), k, k)
    for i in 1:k
        reduced_hessian[:, i] .= atoms[i].active_val * aux_matrix[atoms[i].val_idx, :]
    end
    reduced_linear .-= reduced_hessian * weights
    return reduced_hessian, reduced_linear
end


function build_reduced_problem(
    atoms::AbstractVector{<:SparseArrays.AbstractSparseArray},
    hessian,
    weights,
    gradient,
    tolerance,
)
    n = length(atoms[1])
    k = length(atoms)

    reduced_linear = [dot(gradient, a) for a in atoms]
    if strong_frankwolfe_gap(reduced_linear) <= tolerance
        return nothing, nothing
    end

    #Construct the matrix of vertices.
    vertex_matrix = spzeros(n, k)
    for i in 1:k
        vertex_matrix[:, i] .= atoms[i]
    end
    reduced_hessian = transpose(vertex_matrix) * hessian * vertex_matrix
    reduced_linear .-= reduced_hessian * weights
    return reduced_hessian, reduced_linear
end


function build_reduced_problem(
    atoms::AbstractVector{<:AbstractVector},
    hessian,
    weights,
    gradient,
    tolerance,
)
    n = length(atoms[1])
    k = length(atoms)

    reduced_linear = [dot(gradient, a) for a in atoms]
    if strong_frankwolfe_gap(reduced_linear) <= tolerance
        return nothing, nothing
    end

    #Construct the matrix of vertices.
    vertex_matrix = zeros(n, k)
    for i in 1:k
        vertex_matrix[:, i] .= atoms[i]
    end
    reduced_hessian = transpose(vertex_matrix) * hessian * vertex_matrix
    reduced_linear .-= reduced_hessian * weights
    return reduced_hessian, reduced_linear
end

"""
Checks the strong Frank-Wolfe gap for the reduced problem.
"""
function strong_frankwolfe_gap(gradient)
    val_min = Inf
    val_max = -Inf
    for i in 1:length(gradient)
        temp_val = gradient[i]
        if temp_val < val_min
            val_min = temp_val
        end
        if temp_val > val_max
            val_max = temp_val
        end
    end
    return val_max - val_min
end

"""
    accelerated_simplex_gradient_descent_over_probability_simplex

Minimizes an objective function over the unit probability simplex
until the Strong-Wolfe gap is below tolerance using Nesterov's
accelerated gradient descent.
"""
function accelerated_simplex_gradient_descent_over_probability_simplex(
    initial_point,
    reduced_f,
    reduced_grad!,
    tolerance,
    t,
    time_start,
    active_set::AbstractActiveSet;
    verbose=false,
    L=1.0,
    mu=1.0,
    max_iteration,
    callback,
    timeout=Inf,
    memory_mode::MemoryEmphasis,
    non_simplex_iter=0,
)
    number_of_steps = 0
    x = deepcopy(initial_point)
    x_old = deepcopy(initial_point)
    y = deepcopy(initial_point)
    gradient_x = similar(x)
    gradient_y = similar(x)
    reduced_grad!(gradient_x, x)
    reduced_grad!(gradient_y, x)
    strong_wolfe_gap = strong_frankwolfe_gap_probability_simplex(gradient_x, x)
    q = mu / L
    # If the problem is close to convex, simply use the accelerated algorithm for convex objective functions.
    if mu < 1.0e-3
        alpha = 1.0
    else
        momentum_gamma = (1 - sqrt(q)) / (1 + sqrt(q))
    end
    should_continue = true
    while strong_wolfe_gap > tolerance && t + number_of_steps <= max_iteration
        reduced_grad!(gradient_y, y)
        x_new = projection_simplex_sort(y .- gradient_y / L)
        if mu < 1.0e-3
            alpha_old = alpha
            alpha = 0.5 * (1 + sqrt(1 + 4 * alpha^2))
            momentum_gamma = (alpha_old - 1.0) / alpha
        end
        if callback !== nothing
            primal = reduced_f(x)
            state = CallbackState(
                t + number_of_steps + 1,
                primal,
                primal - tolerance,
                tolerance,
                (time_ns() - time_start) / 1e9,
                x,
                nothing, # not moving towards a single vertex
                x - x_new,
                1.0,
                reduced_f,
                reduced_grad!,
                nothing,
                gradient_x,
                ST_SIMPLEXDESCENT,
            )
            if callback(state, active_set, non_simplex_iter) === false
                should_continue = false
                break
            end
        end
        @. x_old = x
        x = x_new
        diff = similar(x)
        diff = muladd_memory_mode(memory_mode, diff, x, x_old)
        y = muladd_memory_mode(memory_mode, y, x, -momentum_gamma, diff)
        number_of_steps += 1
        reduced_grad!(gradient_x, x)
        strong_wolfe_gap = strong_frankwolfe_gap_probability_simplex(gradient_x, x)

        if timeout < Inf
            tot_time = (time_ns() - time_start) / 1e9
            if tot_time ≥ timeout
                if verbose
                    @info "Time limit reached"
                end
                break
            end
        end
    end
    return x, number_of_steps, should_continue
end

"""
    simplex_gradient_descent_over_probability_simplex

Minimizes an objective function over the unit probability simplex
until the Strong-Wolfe gap is below tolerance using gradient descent.
"""
function simplex_gradient_descent_over_probability_simplex(
    initial_point,
    reduced_f,
    reduced_grad!,
    tolerance,
    t,
    time_start,
    non_simplex_iter,
    active_set::AbstractActiveSet;
    verbose=verbose,
    print_iter=print_iter,
    L=1.0,
    max_iteration,
    callback,
    timeout=Inf,
)
    number_of_steps = 0
    x = deepcopy(initial_point)
    gradient = collect(x)
    reduced_grad!(gradient, x)
    strong_wolfe_gap = strong_frankwolfe_gap_probability_simplex(gradient, x)
    should_continue = true
    while strong_wolfe_gap > tolerance && t + number_of_steps <= max_iteration
        x_new = projection_simplex_sort(x .- gradient / L)
        if callback !== nothing
            primal = reduced_f(x)
            state = CallbackState(
                t + number_of_steps + 1,
                primal,
                primal - tolerance,
                tolerance,
                (time_ns() - time_start) / 1e9,
                x,
                nothing, # not moving towards a single vertex
                x - x_new,
                1.0,
                reduced_f,
                reduced_grad!,
                nothing,
                gradient,
                ST_SIMPLEXDESCENT,
            )
            if callback(state, active_set, non_simplex_iter) === false
                should_continue = false
                break
            end
        end
        x = x_new
        number_of_steps = number_of_steps + 1
        reduced_grad!(gradient, x)
        strong_wolfe_gap = strong_frankwolfe_gap_probability_simplex(gradient, x)

        if timeout < Inf
            tot_time = (time_ns() - time_start) / 1e9
            if tot_time ≥ timeout
                if verbose
                    @info "Time limit reached"
                end
                break
            end
        end
    end
    return x, number_of_steps, should_continue
end



"""
    projection_simplex_sort(x; s=1.0)

Perform a projection onto the probability simplex of radius `s`
using a sorting algorithm.
"""
function projection_simplex_sort(x; s=1.0)
    n = length(x)
    if sum(x) == s && all(>=(0.0), x)
        return x
    end
    v = x .- maximum(x)
    u = sort(v, rev=true)
    cssv = cumsum(u)
    rho = sum(u .* collect(1:1:n) .> (cssv .- s)) - 1
    theta = (cssv[rho+1] - s) / (rho + 1)
    w = clamp.(v .- theta, 0.0, Inf)
    return w
end

"""
    strong_frankwolfe_gap_probability_simplex

Compute the Strong-Wolfe gap over the unit probability simplex
given a gradient.
"""
function strong_frankwolfe_gap_probability_simplex(gradient, x)
    val_min = Inf
    val_max = -Inf
    for i in 1:length(gradient)
        if x[i] > 0
            temp_val = gradient[i]
            if temp_val < val_min
                val_min = temp_val
            end
            if temp_val > val_max
                val_max = temp_val
            end
        end
    end
    return val_max - val_min
end


"""
    simplex_gradient_descent_over_convex_hull(f, grad!, gradient, active_set, tolerance, t, time_start, non_simplex_iter)

Minimizes an objective function over the convex hull of the active set
until the Strong-Wolfe gap is below tolerance using simplex gradient
descent.

Returns `(number_of_steps, should_continue)`, where `should_continue` is `false`
if the callback interrupted the solving process.
"""
function simplex_gradient_descent_over_convex_hull(
    f,
    grad!,
    gradient,
    active_set::AbstractActiveSet{AT,R},
    tolerance,
    t,
    time_start,
    non_simplex_iter,
    memory_mode::MemoryEmphasis=InplaceEmphasis();
    line_search_inner=Secant(),
    verbose=false,
    print_iter=1000,
    hessian=nothing,
    weight_purge_threshold=weight_purge_threshold_default(R),
    max_iteration,
    callback,
    timeout=Inf,
    format_string=nothing,
    linesearch_inner_workspace=build_linesearch_workspace(
        line_search_inner,
        active_set.x,
        gradient,
    ),
    use_extra_vertex_storage=false,
    extra_vertex_storage=nothing,
) where {AT,R}
    number_of_steps = 0
    x = get_active_set_iterate(active_set)
    if line_search_inner isa Adaptive
        line_search_inner.L_est = Inf
    end
    while t + number_of_steps ≤ max_iteration
        grad!(gradient, x)
        #Check if strong Wolfe gap over the convex hull is small enough.
        c = [dot(gradient, a) for a in active_set.atoms]
        if maximum(c) - minimum(c) <= tolerance || t + number_of_steps ≥ max_iteration
            return number_of_steps, true
        end
        #Otherwise perform simplex steps until we get there.
        k = length(active_set)
        csum = sum(c)
        c .-= (csum / k)
        # name change to stay consistent with the paper, c is actually updated in-place
        d = c
        # NOTE: sometimes the direction is non-improving
        # usual suspects are floating-point errors when multiplying atoms with near-zero weights
        # in that case, inverting the sense of d
        # Computing the quantity below is the same as computing the <-\nabla f(x), direction>.
        # If <-\nabla f(x), direction>  >= 0 the direction is a descent direction.
        descent_direction_product = dot(d, d) + (csum / k) * sum(d)
        @inbounds if descent_direction_product < line_search_inner.tol
            current_iteration = t + number_of_steps
            @debug "Non-improving d ($descent_direction_product) due to numerical instability in iteration $current_iteration. Temporarily upgrading precision to BigFloat for the current iteration."
            # extended warning - we can discuss what to integrate
            # If higher accuracy is required, consider using DoubleFloats.Double64 (still quite fast) and if that does not help BigFloat (slower) as type for the numbers.
            # Alternatively, consider using AFW (with lazy = true) instead."
            bdir = big.(gradient)
            c = [dot(bdir, a) for a in active_set.atoms]
            csum = sum(c)
            c .-= csum / k
            d = c
            descent_direction_product_inner = dot(d, d) + (csum / k) * sum(d)
            if descent_direction_product_inner < line_search_inner.tol
                @debug "d non-improving in large precision, forcing FW. Dot value: $descent_direction_product_inner, iteration $current_iteration"
                return number_of_steps, true
            end
        end

        η = eltype(d)(Inf)
        rem_idx = -1
        @inbounds for idx in eachindex(d)
            if d[idx] > 0
                max_val = active_set.weights[idx] / d[idx]
                if η > max_val
                    η = max_val
                    rem_idx = idx
                end
            end
        end
        η = isfinite(η) ? max(0, η) : 0
        # candidate point y (weights moved by -η d); the active set is restored right away
        # and only updated once the callback accepted the step
        x_prev = copy(active_set.x)
        weights_prev = copy(active_set.weights)
        @. active_set.weights -= η * d
        y = copy(compute_active_set_iterate!(active_set))
        active_set.weights .= weights_prev
        active_set.x .= x_prev
        # the step goes from x_prev to x_prev - gamma * direction
        direction = x_prev - y
        primal = f(x_prev)
        if primal ≥ f(y)
            gamma = 1.0
        else
            if line_search_inner isa Adaptive
                gamma = perform_line_search(
                    line_search_inner,
                    t,
                    f,
                    grad!,
                    gradient,
                    x_prev,
                    direction,
                    1.0,
                    linesearch_inner_workspace,
                    memory_mode,
                )
                #If the stepsize is that small we probably need to increase the accuracy of
                #the types we are using.
                if gamma < eps(float(gamma))
                    # @warn "Upgrading the accuracy of the adaptive line search."
                    gamma = perform_line_search(
                        line_search_inner,
                        t,
                        f,
                        grad!,
                        gradient,
                        x_prev,
                        direction,
                        1.0,
                        linesearch_inner_workspace,
                        memory_mode,
                        should_upgrade=Val{true}(),
                    )
                end
            else
                if dot(gradient, direction) < line_search_inner.tol
                    return number_of_steps, true
                end
                gamma = perform_line_search(
                    line_search_inner,
                    t,
                    f,
                    grad!,
                    gradient,
                    x_prev,
                    direction,
                    1.0,
                    linesearch_inner_workspace,
                    memory_mode,
                )
            end
            gamma = min(1, gamma)
        end
        if callback !== nothing
            state = CallbackState(
                t,
                primal,
                primal - tolerance,
                tolerance,
                (time_ns() - time_start) / 1e9,
                x_prev,
                nothing, # not moving towards a single vertex
                direction,
                gamma,
                f,
                grad!,
                nothing,
                gradient,
                ST_SIMPLEXDESCENT,
            )
            if callback(state, active_set, non_simplex_iter) === false
                return number_of_steps, false
            end
        end
        # new point has weights λ - γ η d
        number_of_steps += 1
        @. active_set.weights -= gamma * η * d
        if gamma == 1
            active_set_cleanup!(
                active_set,
                weight_purge_threshold=weight_purge_threshold,
                add_dropped_vertices=use_extra_vertex_storage,
                vertex_storage=extra_vertex_storage,
            )
        else
            @. active_set.x = x_prev - gamma * direction
        end
        x = get_active_set_iterate(active_set)
        if timeout < Inf
            tot_time = (time_ns() - time_start) / 1e9
            if tot_time ≥ timeout
                if verbose
                    @info "Time limit reached"
                end
                break
            end
        end

    end
    return number_of_steps, true
end

"""
Returns a tuple `(y, val, idx)` with `y` an atom from the active set satisfying
the progress criterion and `val` the corresponding gap `dot(y, direction)`,
or the same tuple with `y` from the LMO. `idx` is the position of `y` in the
active set, -1 if `y` is not an active atom, and `nothing` when the active
set was skipped (`force_fw_step = true`).

`inplace_loop` controls whether the iterate type allows in-place writes.
`kwargs` are passed on to the LMO oracle.
"""
function lp_separation_oracle(
    lmo::LinearMinimizationOracle,
    active_set::AbstractActiveSet,
    direction,
    min_gap,
    sparsity_control;
    inplace_loop=false,
    force_fw_step::Bool=false,
    use_extra_vertex_storage=false,
    extra_vertex_storage=nothing,
    phi_value=Inf,
    kwargs...,
)
    # if FW step forced, ignore active set
    if !force_fw_step
        ybest = active_set.atoms[1]
        idx_best = 1
        x = active_set.weights[1] * active_set.atoms[1]
        if inplace_loop
            if !isa(x, Union{Array,SparseArrays.AbstractSparseArray})
                if x isa AbstractVector
                    x = convert(SparseVector{eltype(x)}, x)
                else
                    x = convert(SparseArrays.SparseMatrixCSC{eltype(x)}, x)
                end
            end
        end
        val_best = dot(direction, ybest)
        for idx in 2:length(active_set)
            y = active_set.atoms[idx]
            if inplace_loop
                x .+= active_set.weights[idx] * y
            else
                x += active_set.weights[idx] * y
            end
            val = dot(direction, y)
            if val < val_best
                val_best = val
                ybest = y
                idx_best = idx
            end
        end
        xval = dot(direction, x)
        if xval - val_best ≥ min_gap / sparsity_control
            return (ybest, val_best, idx_best)
        end
    end
    # optionally: try vertex storage
    if use_extra_vertex_storage && extra_vertex_storage !== nothing
        lazy_threshold = dot(direction, x) - phi_value / sparsity_control
        (found_better_vertex, new_forward_vertex) =
            storage_find_argmin_vertex(extra_vertex_storage, direction, lazy_threshold)
        if found_better_vertex
            @debug("Found acceptable lazy vertex in storage")
            y = new_forward_vertex
        else
            # otherwise, call the LMO
            y = compute_extreme_point(lmo, direction; kwargs...)
        end
    else
        y = compute_extreme_point(lmo, direction; kwargs...)
    end
    val = dot(direction, y)
    idx = if force_fw_step
        nothing
    elseif _unsafe_equal(ybest, y)
        idx_best
    elseif val < val_best
        -1
    else
        find_atom(active_set, y)
    end
    return (y, val, idx)
end
