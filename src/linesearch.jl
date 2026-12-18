
"""
    LineSearchMethod

Line search method to apply once the direction is computed.
A `LineSearchMethod` must implement
```
perform_line_search(ls::LineSearchMethod, t, f, grad!, gradient, x, d, gamma_max, workspace)
```
with `d = x - v`.
It may also implement [`FrankWolfe.build_linesearch_workspace`](@ref).
"""
abstract type LineSearchMethod end

# default printing for LineSearchMethod is just showing the type
Base.print(io::IO, ls::LineSearchMethod) = print(io, split(string(typeof(ls)), ".")[end])

"""
    perform_line_search(ls::LineSearchMethod, t, f, grad!, gradient, x, d, gamma_max, workspace)

Returns the step size `gamma` for step size strategy `ls`.
"""
function perform_line_search end

"""
    build_linesearch_workspace(ls::LS, x, gradient)

Optional method to implement for new line-search methods.
Builds a workspace for the line search `ls` which will be used throughout an algorithm.
A workspace may be any variable that will be passed along to `perform_line_search`,
typically to avoid allocating intermediate structures (e.g., gradient evaluated at new points).
"""
build_linesearch_workspace(::LineSearchMethod, x, gradient) = nothing

"""
Computes step size: `l/(l + t)` at iteration `t`, given `l > 0`.

Using `l > 2` leads to faster convergence rates than `l = 2` over strongly and some uniformly convex sets.
> Accelerated Affine-Invariant Convergence Rates of the Frank-Wolfe Algorithm with Open-Loop Step-Sizes, Wirth, Peña, Pokutta (2023), https://arxiv.org/abs/2310.04096

See also the paper that introduced the study of open-loop step-sizes with `l > 2`:
> Acceleration of Frank-Wolfe Algorithms with Open-Loop Step-Sizes, Wirth, Kerdreux, Pokutta, (2023), https://arxiv.org/abs/2205.12838

Fixing `l = -1` results in the step size `gamma_t = (2 + log(t+1)) / (t + 2 + log(t+1))`
> S. Pokutta "The Frank-Wolfe algorithm: a short introduction" (2023), https://arxiv.org/abs/2311.05313
"""
struct Agnostic{T<:Real} <: LineSearchMethod
    l::Int
end

Agnostic() = Agnostic{Float64}(2)
Agnostic(l::Int) = Agnostic{Float64}(l)

Agnostic{T}() where {T} = Agnostic{T}(2)

perform_line_search(
    ls::Agnostic{<:Rational},
    t,
    f,
    g!,
    gradient,
    x,
    d,
    gamma_max,
    workspace,
    memory_mode::MemoryEmphasis,
) = ls.l // (t + ls.l)

function perform_line_search(
    ls::Agnostic{T},
    t,
    f,
    g!,
    gradient,
    x,
    d,
    gamma_max,
    workspace,
    memory_mode::MemoryEmphasis,
) where {T}
    return if ls.l == -1
        T((2 + log(t + 1)) / (t + 2 + log(t + 1)))
    else
        T(ls.l / (t + ls.l))
    end
end

Base.print(io::IO, ls::Agnostic) = print(io, "Agnostic($(ls.l))")

"""
Computes step size: `g(t)/(t + g(t))` at iteration `t`, given `g: R_{>= 0} -> R_{>= 0}`.

Defaults to the best open-loop step-size `gamma_t = (2 + log(t+1)) / (t + 2 + log(t+1))`
> S. Pokutta "The Frank-Wolfe algorithm: a short introduction" (2023), https://arxiv.org/abs/2311.05313

This step-size is as fast as the step-size `gamma_t = 2 / (t + 2)` up to polylogarithmic factors. Further, over strongly convex and some uniformly convex sets, it is faster than any traditional step-size `gamma_t = l / (t + l)` for any `l ∈ ℕ`.
"""
struct GeneralizedAgnostic{T<:Real,F<:Function} <: LineSearchMethod
    g::F
end

function GeneralizedAgnostic()
    g(x) = 2 + log(x + 1)
    return GeneralizedAgnostic{Float64,typeof(g)}(g)
end

GeneralizedAgnostic(g) = GeneralizedAgnostic{Float64,typeof(g)}(g)

function perform_line_search(
    ls::GeneralizedAgnostic{T,F},
    t,
    f,
    g!,
    gradient,
    x,
    d,
    gamma_max,
    workspace,
    memory_mode::MemoryEmphasis,
) where {T,F}
    gamma = T(ls.g(t) / (t + ls.g(t)))
    return gamma
end

Base.print(io::IO, ls::GeneralizedAgnostic) = print(io, "GeneralizedAgnostic($(ls.g))")

"""
Computes step size: `1/sqrt(t + 1)`.
"""
struct Nonconvex{T} <: LineSearchMethod end
Nonconvex() = Nonconvex{Float64}()

perform_line_search(
    ::Nonconvex{T},
    t,
    f,
    g!,
    gradient,
    x,
    d,
    gamma_max,
    workspace,
    memory_mode,
) where {T} = T(1 / sqrt(t + 1))

Base.print(io::IO, ::Nonconvex) = print(io, "Nonconvex")

"""
Computes the 'Short step' step size:
`dual_gap / (L * norm(x - v)^2)`,
where `L` is the Lipschitz constant of the gradient, `x` is the
current iterate, and `v` is the current Frank-Wolfe vertex.
"""
struct Shortstep{T} <: LineSearchMethod
    L::T
    function Shortstep(L::T) where {T}
        if !isfinite(L)
            @warn("Shortstep with non-finite Lipschitz constant will not move")
        end
        return new{T}(L)
    end
end

function perform_line_search(
    line_search::Shortstep,
    t,
    f,
    grad!,
    gradient,
    x,
    d,
    gamma_max,
    workspace,
    memory_mode,
)
    dd = dot(d, d)
    if dd <= eps(float(dd))
        return dd
    end

    return min(max(dot(gradient, d) * inv(line_search.L * dd), 0), gamma_max)
end

Base.print(io::IO, ::Shortstep) = print(io, "Shortstep")

"""
Fixed step size strategy. The step size can still be truncated by the `gamma_max` argument.
"""
struct FixedStep{T} <: LineSearchMethod
    gamma0::T
end

function perform_line_search(
    line_search::FixedStep,
    t,
    f,
    grad!,
    gradient,
    x,
    d,
    gamma_max,
    workspace,
    memory_mode,
)
    return min(line_search.gamma0, gamma_max)
end

Base.print(io::IO, ::FixedStep) = print(io, "FixedStep")

"""
    UnsafeGoldenratio

Simple golden-ratio based line search.

This is the previous numerically unstable version. Use `Goldenratio` instead.
[Golden Section Search](https://en.wikipedia.org/wiki/Golden-section_search),
based on [Combettes, Pokutta (2020)](http://proceedings.mlr.press/v119/combettes20a/combettes20a.pdf)
code and adapted.
"""
struct UnsafeGoldenratio{T} <: LineSearchMethod
    tol::T
end

UnsafeGoldenratio() = UnsafeGoldenratio(1e-7)

struct GoldenratioWorkspace{XT,GT}
    y::XT
    left::XT
    right::XT
    new_vec::XT
    probe::XT
    gradient::GT
end

function build_linesearch_workspace(::UnsafeGoldenratio, x::XT, gradient::GT) where {XT,GT}
    return GoldenratioWorkspace{XT,GT}(
        similar(x),
        similar(x),
        similar(x),
        similar(x),
        similar(x),
        similar(gradient),
    )
end

function perform_line_search(
    line_search::UnsafeGoldenratio,
    _,
    f,
    grad!,
    gradient,
    x,
    d,
    gamma_max,
    workspace::GoldenratioWorkspace,
    memory_mode,
)
    # restrict segment of search to [x, y]
    @. workspace.y = x - gamma_max * d
    @. workspace.left = x
    @. workspace.right = workspace.y
    dgx = dot(d, gradient)
    grad!(workspace.gradient, workspace.y)
    dgy = dot(d, workspace.gradient)

    # if the minimum is at an endpoint
    if dgx * dgy >= 0
        if f(workspace.y) <= f(x)
            return gamma_max
        else
            return zero(eltype(d))
        end
    end

    # apply golden-section method to segment
    gold = (1 + sqrt(5)) / 2
    improv = Inf
    while improv > line_search.tol
        f_old_left = f(workspace.left)
        f_old_right = f(workspace.right)
        @. workspace.new_vec = workspace.left + (workspace.right - workspace.left) / (1 + gold)
        @. workspace.probe = workspace.new_vec + (workspace.right - workspace.new_vec) / 2
        if f(workspace.probe) <= f(workspace.new_vec)
            workspace.left .= workspace.new_vec
            # right unchanged
        else
            workspace.right .= workspace.probe
            # left unchanged
        end
        improv = norm(f(workspace.right) - f_old_right) + norm(f(workspace.left) - f_old_left)
    end
    # compute step size gamma
    gamma = zero(eltype(d))
    for i in eachindex(d)
        if d[i] != 0
            x_min = (workspace.left[i] + workspace.right[i]) / 2
            gamma = (x[i] - x_min) / d[i]
            break
        end
    end

    return gamma
end

Base.print(io::IO, ::UnsafeGoldenratio) = print(io, "UnsafeGoldenratio")

"""
    Goldenratio(tol=1e-7)

Like `UnsafeGoldenratio` but with numerically safer reconstruction of final step size `γ`.

Why:
- `UnsafeGoldenratio` computes bracket `[left, right]` in primal space, then reconstructs `γ` via a
  single-coordinate division using *1st* nonzero entry of direction `d`.
  When `d[i]` is tiny (structured atoms, sparse directions, etc.), division can be
  ill-conditioned, producing inaccurate `γ` (negative in worst case) and nonmonotone primal gap.

`Goldenratio` computes `γ` using all coordinates via a projection formula and clamps it to
`[0, gamma_max]`.
"""
struct Goldenratio{T} <: LineSearchMethod
    tol::T
end

Goldenratio() = Goldenratio(1e-7)

function build_linesearch_workspace(::Goldenratio, x::XT, gradient::GT) where {XT,GT}
    return GoldenratioWorkspace{XT,GT}(
        similar(x),
        similar(x),
        similar(x),
        similar(x),
        similar(x),
        similar(gradient),
    )
end

function perform_line_search(
    line_search::Goldenratio,
    _,
    f,
    grad!,
    gradient,
    x,
    d,
    gamma_max,
    workspace::GoldenratioWorkspace,
    memory_mode,
)

    # Restrict segment of search to [x, y] where y = x - gamma_max*d
    @. workspace.y = x - gamma_max * d
    @. workspace.left = x
    @. workspace.right = workspace.y

    # Compute directional derivatives along search direction at endpoints.
    # If they do not change sign, minimizer over segment is at an endpoint.
    dgx = dot(d, gradient)
    grad!(workspace.gradient, workspace.y)
    dgy = dot(d, workspace.gradient)
    # If minimum is at an endpoint
    if dgx * dgy >= 0
        return f(workspace.y) <= f(x) ? gamma_max : zero(eltype(d))
    end

    # Apply golden-section method to segment
    gold = (1 + sqrt(5)) / 2
    improv = Inf
    while improv > line_search.tol
        # Maintain a bracket [left, right], replace worse side based on two interior probes (classic GoldenRatio)
        f_old_left = f(workspace.left)
        f_old_right = f(workspace.right)
        @. workspace.new_vec = workspace.left + (workspace.right - workspace.left) / (1 + gold)
        @. workspace.probe = workspace.new_vec + (workspace.right - workspace.new_vec) / 2

        if f(workspace.probe) <= f(workspace.new_vec)
            workspace.left .= workspace.new_vec
        else
            workspace.right .= workspace.probe
        end
        # Compute stopping criterion quantity
        improv = norm(f(workspace.right) - f_old_right) + norm(f(workspace.left) - f_old_left)
    end

    # Reconstruct gamma from final bracket using projection formula:
    #   x_min = (left + right)/2, and we want gamma s.t. x_min ≈ x - gamma*d.
    # More stable: error in UnsafeGoldenratio scales as 1/|dᵢ|, error in Goldenratio scales as 1/||d||₂, and
    #   |dᵢ| = |<d, eᵢ>| ≤ ||d||₂⋅||eᵢ||₂ = ||d||₂
    den = dot(d, d)
    if den <= eps(float(den))
        return zero(eltype(d))
    end
    num = zero(den)
    @inbounds for i in eachindex(d)
        x_min_i = (workspace.left[i] + workspace.right[i]) / 2
        num += (x[i] - x_min_i) * d[i]
    end
    gamma = num / den
    if !isfinite(gamma)
        return zero(eltype(d))
    end
    # Final guard rail: clamp. Rounding can produce gamma that is tiny negative or
    # slightly above `gamma_max` even if true minimizer is ∈ [0, gamma_max].
    return clamp(gamma, zero(gamma), gamma_max)
end

Base.print(io::IO, ::Goldenratio) = print(io, "Goldenratio")

"""
    Backtracking(limit_num_steps, tol, tau)

Backtracking line search strategy, see
[Pedregosa, Negiar, Askari, Jaggi (2018)](https://arxiv.org/pdf/1806.05123).
"""
struct Backtracking{T} <: LineSearchMethod
    limit_num_steps::Int
    tol::T
    tau::T
end

build_linesearch_workspace(::Backtracking, x, gradient) = similar(x)

function Backtracking(; limit_num_steps=20, tol=1e-10, tau=0.5)
    return Backtracking(limit_num_steps, tol, tau)
end

function perform_line_search(
    line_search::Backtracking,
    _,
    f,
    grad!,
    gradient,
    x,
    d,
    gamma_max,
    storage,
    memory_mode,
)
    gamma = gamma_max * one(line_search.tau)
    i = 0

    dot_gdir = dot(gradient, d)
    if dot_gdir ≤ 0
        @warn "Non-improving"
        return zero(gamma)
    end

    old_val = f(x)
    storage = muladd_memory_mode(memory_mode, storage, x, gamma, d)
    new_val = f(storage)
    while new_val - old_val > -line_search.tol * gamma * dot_gdir
        if i > line_search.limit_num_steps
            if old_val - new_val >= 0
                return gamma
            else
                return zero(gamma)
            end
        end
        gamma *= line_search.tau
        storage = muladd_memory_mode(memory_mode, storage, x, gamma, d)
        new_val = f(storage)
        i += 1
    end
    return gamma
end

Base.print(io::IO, ::Backtracking) = print(io, "Backtracking")

"""
    Secant(; inner_ls=Adaptive(), safe=false, limit_num_steps=40, tol=1e-8, domain_oracle=nothing)
    Secant(limit_num_steps, tol)

Secant line search strategy, which iteratively refines the step size using the secant method
on the directional derivative `phi(gamma) = ⟨∇f(x - gamma * d), d⟩`.
This method is geared towards problems with self-concordant functions (but might require extra structure)
and is potentially faster than the backtracking line search.
The order of convergence is superlinear with exponent 1.618 (Golden Ratio) but not quite quadratic.
Convergence is not guaranteed in general.

The secant iteration starts from the step size of the previous line search. It keeps a bracket
around the root of `phi` and takes a bisection step whenever a secant step would leave it.
It stops once `|phi(gamma)| ≤ tol` and returns `gamma_max` if `phi(gamma_max) ≥ 0`.
If it stops without converging, after `limit_num_steps` steps or because rounding errors stall
it, the fallback line search `inner_ls` is used if `safe == true`. Otherwise, the last iterate is
returned.

# Arguments
- `inner_ls::LSM`: Fallback line search, used only if `safe == true` and the secant iteration does not converge. (default `Adaptive()`)
- `safe::Bool`: Whether to use the fallback line search. If `false`, the last iterate of a secant iteration that does not converge is returned. (default `false`)
- `limit_num_steps::Int`: Maximum number of iterations for the secant method. (default 40)
- `tol::Float64`: Absolute tolerance on `|phi(gamma)|`. For a Frank-Wolfe step, `phi(0)` is the
  Frank-Wolfe gap, so `tol` should be smaller than the `epsilon` of the algorithm. (default 1e-8)
- `domain_oracle`: `nothing` or a function that returns true if its argument is in the domain of `f`. (default `nothing`)

# Reference
> Hendrych, D., Pokutta, S., Besançon, M., and Martínez-Rubio, D. (2025). "Secant line search for Frank-Wolfe algorithms", Proceedings of the 42nd International Conference on Machine Learning.

"""
struct Secant{F,LSM<:LineSearchMethod} <: LineSearchMethod
    inner_ls::LSM
    safe::Bool
    limit_num_steps::Int
    tol::Float64
    domain_oracle::F
end

function Secant(limit_num_steps, tol)
    return Secant(Adaptive(), false, limit_num_steps, tol, nothing)
end

function Secant(;
    inner_ls=Adaptive(),
    safe=false,
    limit_num_steps=40,
    tol=1e-8,
    domain_oracle=nothing,
)
    return Secant(inner_ls, safe, limit_num_steps, tol, domain_oracle)
end

mutable struct SecantWorkspace{XT,GT,IWS}
    inner_ws::IWS
    x::XT
    gradient::GT
    last_gamma::Float64
end

function build_linesearch_workspace(ls::Secant, x, gradient)
    inner_ws = build_linesearch_workspace(ls.inner_ls, x, gradient)
    return SecantWorkspace(inner_ws, similar(x), similar(gradient), 1.0)  # Initialize last_gamma to 1.0
end

function perform_line_search(
    line_search::Secant,
    t,
    f,
    grad!,
    gradient,
    x,
    d,
    gamma_max,
    workspace::SecantWorkspace,
    memory_mode,
)
    # Let phi(gamma) = < nabla f(x - gamma * d), d >.
    # Then given the value of phi at two points, construct the linear interpolation of phi search for its root.
    # The method then uses this root as one of the new two points and repeats until
    # it visits a gamma with |phi(gamma)| < tol.
    # We also add a bracketing approach to avoid certain failure cases.

    # In our setting, phi(0) is known and positive. If phi(gamma_max) is also positive, the root
    # lies outside the relevant interval [0, gamma_max] and we should return gamma_max.
    x_base, gradient_base = x, gradient
    phi_zero = dot(gradient, d)

    if phi_zero == 0
        # Could be a block of block-coordinate Frank-Wolfe that is already optimal (d = 0)
        return zero(gamma_max)
    end
    if phi_zero < 0 || gamma_max == 0
        @warn "Non-improving"
        return zero(gamma_max)
    end

    x, gradient = workspace.x, workspace.gradient

    if line_search.domain_oracle !== nothing
        x = muladd_memory_mode(memory_mode, x, x_base, gamma_max, d)
        while !line_search.domain_oracle(x)
            gamma_max /= 2
            x = muladd_memory_mode(memory_mode, x, x_base, gamma_max, d)
        end
    end

    # Bracket: a root lies somewhere between gamma_left and gamma_right
    gamma_left = zero(gamma_max)
    gamma_right = Inf

    gamma_last, phi_last = zero(gamma_max), phi_zero

    gamma = workspace.last_gamma == 0 ? gamma_max : min(workspace.last_gamma, gamma_max)
    x = muladd_memory_mode(memory_mode, x, x_base, gamma, d)
    grad!(gradient, x)
    phi = dot(gradient, d)

    if phi >= 0
        gamma_left = gamma
    else
        gamma_right = gamma
    end

    if gamma_left == gamma_max
        # Return the constrained minimizer in [0, gamma_max]
        workspace.last_gamma = gamma_max
        return gamma_max
    end

    for _ in 1:line_search.limit_num_steps
        if gamma ≈ gamma_last || abs(phi) < line_search.tol
            # stop because same step size or criterion reached
            break
        end

        gamma_secant = gamma - phi * (gamma - gamma_last) / (phi - phi_last)
        gamma_last, phi_last = gamma, phi
        if gamma_left < gamma_secant < gamma_right
            # Cap is necessary, since gamma_right can be Inf
            gamma = min(gamma_secant, gamma_max)
        else
            # Secant jumped outside the known bracket, fall back to bisection
            gamma = gamma_right == Inf ? gamma_max : (gamma_left + gamma_right) / 2
        end

        x = muladd_memory_mode(memory_mode, x, x_base, gamma, d)
        grad!(gradient, x)
        phi = dot(gradient, d)

        if phi >= 0
            gamma_left = gamma
        else
            gamma_right = gamma
        end

        if gamma_left == gamma_max
            # Return the constrained minimizer in [0, gamma_max]
            workspace.last_gamma = gamma_max
            return gamma_max
        end
    end

    if line_search.safe && abs(phi) > line_search.tol
        gamma = perform_line_search(
            line_search.inner_ls,
            t,
            f,
            grad!,
            gradient_base,
            x_base,
            d,
            gamma_max,
            workspace.inner_ws,
            memory_mode,
        )
    end

    workspace.last_gamma = gamma
    return gamma
end

Base.print(io::IO, ::Secant) = print(io, "Secant")


"""
Slight modification of the
Adaptive Step Size strategy from [Pedregosa, Negiar, Askari, Jaggi (2018)](https://arxiv.org/abs/1806.05123)
```math
    f(x_t + \\gamma_t (x_t - v_t)) - f(x_t) \\leq - \\alpha \\gamma_t \\langle \\nabla f(x_t), x_t - v_t \\rangle + \\alpha^2  \\frac{\\gamma_t^2 \\|x_t - v_t\\|^2}{2} M ~.
```
The parameter `alpha ∈ (0,1]` relaxes the original smoothness condition to mitigate issues with numerical errors. Its default value is `0.5`.
The `Adaptive` struct keeps track of the Lipschitz constant estimate `L_est`.
The keyword argument `relaxed_smoothness` allows testing with an alternative smoothness condition,
```math
    \\langle \\nabla f(x_t + \\gamma_t (x_t - v_t) ) - \\nabla f(x_t), x_t - v_t \\rangle \\leq \\gamma_t M \\|x_t - v_t\\|^2 ~.
```
This condition yields potentially smaller and more stable estimations of the Lipschitz constant
while being more computationally expensive due to the additional gradient computation.

It is also the fallback when the Lipschitz constant estimation fails due to numerical errors.
`perform_line_search` also has a `should_upgrade` keyword argument on
whether there should be a temporary upgrade to `BigFloat` for extended precision.
"""
mutable struct AdaptiveZerothOrder{T,TT,F} <: LineSearchMethod
    eta::T
    tau::TT
    L_est::T
    max_estimate::T
    alpha::T
    verbose::Bool
    relaxed_smoothness::Bool
    domain_oracle::F
end

AdaptiveZerothOrder(eta::T, tau::TT; domain_oracle=x -> true) where {T,TT} =
    AdaptiveZerothOrder{T,TT,typeof(domain_oracle)}(
        eta,
        tau,
        T(Inf),
        T(1e10),
        T(0.5),
        true,
        false,
        domain_oracle,
    )

AdaptiveZerothOrder(;
    eta=0.9,
    tau=2,
    L_est=Inf,
    max_estimate=1e10,
    alpha=0.5,
    verbose=true,
    relaxed_smoothness=false,
    domain_oracle=x -> true,
) = AdaptiveZerothOrder(
    eta,
    tau,
    L_est,
    max_estimate,
    alpha,
    verbose,
    relaxed_smoothness,
    domain_oracle,
)

struct AdaptiveZerothOrderWorkspace{XT,BT}
    x::XT
    xbig::BT
end

build_linesearch_workspace(::AdaptiveZerothOrder, x, gradient) =
    AdaptiveZerothOrderWorkspace(similar(x), big.(x))

function perform_line_search(
    line_search::AdaptiveZerothOrder,
    t,
    f,
    grad!,
    gradient,
    x,
    d,
    gamma_max,
    storage::AdaptiveZerothOrderWorkspace,
    memory_mode::MemoryEmphasis;
    should_upgrade::Val=Val{false}(),
)
    if norm(d) ≤ length(d) * eps(float(eltype(d)))
        if should_upgrade isa Val{true}
            return big(zero(promote_type(eltype(d), eltype(gradient))))
        else
            return zero(promote_type(eltype(d), eltype(gradient)))
        end
    end

    # Deal with not trivial domain
    x_storage = similar(x)
    gamma = gamma_max
    x_storage = muladd_memory_mode(memory_mode, x_storage, x, gamma, d)
    while !line_search.domain_oracle(x_storage)
        gamma_max /= 2
        gamma = min(gamma, gamma_max)
        x_storage = muladd_memory_mode(memory_mode, x_storage, x, gamma, d)
    end
    gamma_max = gamma


    x_storage = storage.x
    if !isfinite(line_search.L_est)
        epsilon_step = min(1e-3, gamma_max)
        gradient_stepsize_estimation = similar(gradient)
        x_storage = muladd_memory_mode(memory_mode, x_storage, x, epsilon_step, d)
        grad!(gradient_stepsize_estimation, x_storage)
        line_search.L_est = norm(gradient - gradient_stepsize_estimation) / (epsilon_step * norm(d))
    end
    M = line_search.eta * line_search.L_est
    (dot_dir, ndir2, x_storage) = _upgrade_accuracy_adaptive(gradient, d, storage, should_upgrade)
    γ = min(max(dot_dir / (M * ndir2), 0), gamma_max)
    x_storage = muladd_memory_mode(memory_mode, x_storage, x, γ, d)
    niter = 0
    α = line_search.alpha
    clipping = false

    gradient_storage = similar(gradient)

    while f(x_storage) - f(x) > -γ * α * dot_dir + α^2 * γ^2 * ndir2 * M / 2 + eps(float(γ)) &&
        γ ≥ 100 * eps(float(γ))

        # Additional smoothness condition
        if line_search.relaxed_smoothness
            grad!(gradient_storage, x_storage)
            if dot(gradient, d) - dot(gradient_storage, d) <= γ * M * ndir2 + eps(float(γ))
                break
            end
        end

        M *= line_search.tau
        γ = min(max(dot_dir / (M * ndir2), 0), gamma_max)
        x_storage = muladd_memory_mode(memory_mode, x_storage, x, γ, d)

        niter += 1
        if M > line_search.max_estimate
            # if this occurs, we hit numerical troubles
            # if we were not using the relaxed smoothness, we try it first as a stable fallback
            # note that the smoothness estimate is not updated at this iteration.
            if !line_search.relaxed_smoothness
                linesearch_fallback = deepcopy(line_search)
                linesearch_fallback.relaxed_smoothness = true
                return perform_line_search(
                    linesearch_fallback,
                    t,
                    f,
                    grad!,
                    gradient,
                    x,
                    d,
                    gamma_max,
                    storage,
                    memory_mode;
                    should_upgrade=should_upgrade,
                )
            end
            # if we are already in relaxed smoothness, produce a warning:
            # one might see negative progess, cycling, or stalling.
            # Potentially upgrade accuracy or use an alternative line search strategy
            if line_search.verbose
                @warn "Smoothness estimate run away -> hard clipping. Convergence might be not guaranteed."
            end
            clipping = true
            break
        end
    end
    if !clipping
        line_search.L_est = M
    end
    γ = min(max(dot_dir / (line_search.L_est * ndir2), 0), gamma_max)
    return γ
end

Base.print(io::IO, ::AdaptiveZerothOrder) = print(io, "AdaptiveZerothOrder")

function _upgrade_accuracy_adaptive(gradient, direction, storage, ::Val{true})
    direction_big = big.(direction)
    dot_dir = dot(big.(gradient), direction_big)
    ndir2 = norm(direction_big)^2
    return (dot_dir, ndir2, storage.xbig)
end

function _upgrade_accuracy_adaptive(gradient, direction, storage, ::Val{false})
    dot_dir = dot(gradient, direction)
    ndir2 = norm(direction)^2
    return (dot_dir, ndir2, storage.x)
end

"""
Modified adaptive line search test from:
> S. Pokutta "The Frank-Wolfe algorithm: a short introduction" (2023), preprint, https://arxiv.org/abs/2311.05313

It replaces the original test implemented in the AdaptiveZerothOrder line search based on:
> Pedregosa, F., Negiar, G., Askari, A., and Jaggi, M. (2020). "Linearly convergent Frank–Wolfe with backtracking line-search", Proceedings of AISTATS.
"""
mutable struct Adaptive{T,TT,F} <: LineSearchMethod
    eta::T
    tau::TT
    L_est::T
    max_estimate::T
    verbose::Bool
    relaxed_smoothness::Bool
    domain_oracle::F
end

Adaptive(eta::T, tau::TT; domain_oracle=x -> true) where {T,TT} =
    Adaptive{T,TT,typeof(domain_oracle)}(eta, tau, T(Inf), T(1e10), true, false, domain_oracle)

Adaptive(;
    eta=0.9,
    tau=2,
    L_est=Inf,
    max_estimate=1e10,
    verbose=true,
    relaxed_smoothness=false,
    domain_oracle=x -> true,
) = Adaptive(eta, tau, L_est, max_estimate, verbose, relaxed_smoothness, domain_oracle)

struct AdaptiveWorkspace{XT,BT,GT}
    x::XT
    xbig::BT
    gradient_storage::GT
end

build_linesearch_workspace(::Adaptive, x, gradient) =
    AdaptiveWorkspace(similar(x), big.(x), similar(gradient))

function perform_line_search(
    line_search::Adaptive,
    t,
    f,
    grad!,
    gradient,
    x,
    d,
    gamma_max,
    storage::AdaptiveWorkspace,
    memory_mode::MemoryEmphasis;
    should_upgrade::Val=Val{false}(),
)
    if norm(d) ≤ length(d) * eps(float(real(eltype(d))))
        if should_upgrade isa Val{true}
            return big(zero(promote_type(eltype(d), eltype(gradient))))
        else
            return zero(promote_type(eltype(d), eltype(gradient)))
        end
    end

    # Deal with not trivial domain
    x_storage = similar(x)
    gamma = gamma_max
    x_storage = muladd_memory_mode(memory_mode, x_storage, x, gamma, d)
    while !line_search.domain_oracle(x_storage)
        gamma_max /= 2
        gamma = min(gamma, gamma_max)
        x_storage = muladd_memory_mode(memory_mode, x_storage, x, gamma, d)
    end
    gamma_max = gamma

    x_storage = storage.x
    if !isfinite(line_search.L_est)
        epsilon_step = min(1e-3, gamma_max)
        gradient_stepsize_estimation = storage.gradient_storage
        x_storage = muladd_memory_mode(memory_mode, x_storage, x, epsilon_step, d)
        grad!(gradient_stepsize_estimation, x_storage)
        line_search.L_est = norm(gradient - gradient_stepsize_estimation) / (epsilon_step * norm(d))
    end
    M = line_search.eta * line_search.L_est
    (dot_dir, ndir2, x_storage) = _upgrade_accuracy_adaptive(gradient, d, storage, should_upgrade)
    γ = min(max(dot_dir / (M * ndir2), 0), gamma_max)
    x_storage = muladd_memory_mode(memory_mode, x_storage, x, γ, d)
    niter = 0
    clipping = false
    gradient_storage = storage.gradient_storage
    f_x = f(x)

    grad!(gradient_storage, x_storage)
    while f(x_storage) > f_x || 0 > dot(gradient_storage, d) && γ ≥ 100 * eps(float(γ))
        M *= line_search.tau
        γ = min(max(dot_dir / (M * ndir2), 0), gamma_max)
        x_storage = muladd_memory_mode(memory_mode, x_storage, x, γ, d)
        grad!(gradient_storage, x_storage)

        niter += 1
        if M > line_search.max_estimate
            # if this occurs, we hit numerical troubles
            # if we were not using the relaxed smoothness, we try it first as a stable fallback
            # note that the smoothness estimate is not updated at this iteration.
            if !line_search.relaxed_smoothness
                linesearch_fallback = deepcopy(line_search)
                linesearch_fallback.relaxed_smoothness = true
                γ = perform_line_search(
                    linesearch_fallback,
                    t,
                    f,
                    grad!,
                    gradient,
                    x,
                    d,
                    gamma_max,
                    storage,
                    memory_mode;
                    should_upgrade=should_upgrade,
                )
                return γ
            end
            # if we are already in relaxed smoothness, produce a warning:
            # one might see negative progess, cycling, or stalling.
            # Potentially upgrade accuracy or use an alternative line search strategy
            if line_search.verbose
                @warn "Smoothness estimate run away -> hard clipping. Convergence might be not guaranteed."
            end
            clipping = true
            break
        end
    end
    if !clipping
        line_search.L_est = M
    end
    γ = min(max(dot_dir / (line_search.L_est * ndir2), 0), gamma_max)
    return γ
end

Base.print(io::IO, ::Adaptive) = print(io, "Adaptive")

"""
    MonotonicStepSize{F}

Represents a monotonic open-loop step size.
Contains a halving factor `N` increased at each iteration until there is primal progress
`gamma = 2 / (t + 2) * 2^(-N)`.
"""
mutable struct MonotonicStepSize{F} <: LineSearchMethod
    domain_oracle::F
    factor::Int
end

MonotonicStepSize(f::F) where {F<:Function} = MonotonicStepSize{F}(f, 0)
MonotonicStepSize() = MonotonicStepSize(x -> true, 0)

Base.print(io::IO, ::MonotonicStepSize) = print(io, "MonotonicStepSize")

function perform_line_search(
    line_search::MonotonicStepSize,
    t,
    f,
    g!,
    gradient,
    x,
    d,
    gamma_max,
    storage,
    memory_mode,
)
    gamma = 2.0^(1 - line_search.factor) / (2 + t)
    storage = muladd_memory_mode(memory_mode, storage, x, gamma, d)
    f0 = f(x)
    while !line_search.domain_oracle(storage) || f(storage) > f0
        line_search.factor += 1
        gamma = 2.0^(1 - line_search.factor) / (2 + t)
        storage = muladd_memory_mode(memory_mode, storage, x, gamma, d)
    end
    return gamma
end

"""
    MonotonicNonConvexStepSize{F}

Represents a monotonic open-loop non-convex step size.
Contains a halving factor `N` increased at each iteration until there is primal progress
`gamma = 1 / sqrt(t + 1) * 2^(-N)`.
"""
mutable struct MonotonicNonConvexStepSize{F} <: LineSearchMethod
    domain_oracle::F
    factor::Int
end

MonotonicNonConvexStepSize(f::F) where {F<:Function} = MonotonicNonConvexStepSize{F}(f, 0)
MonotonicNonConvexStepSize() = MonotonicNonConvexStepSize(x -> true, 0)

Base.print(io::IO, ::MonotonicNonConvexStepSize) = print(io, "MonotonicNonConvexStepSize")

function build_linesearch_workspace(
    ::Union{MonotonicStepSize,MonotonicNonConvexStepSize},
    x,
    gradient,
)
    return similar(x)
end

function perform_line_search(
    line_search::MonotonicNonConvexStepSize,
    t,
    f,
    g!,
    gradient,
    x,
    d,
    gamma_max,
    storage,
    memory_mode,
)
    gamma = 2.0^(-line_search.factor) / sqrt(1 + t)
    storage = muladd_memory_mode(memory_mode, storage, x, gamma, d)
    f0 = f(x)
    while !line_search.domain_oracle(storage) || f(storage) > f0
        line_search.factor += 1
        gamma = 2.0^(-line_search.factor) / sqrt(1 + t)
        storage = muladd_memory_mode(memory_mode, storage, x, gamma, d)
    end
    return gamma
end

struct MonotonicGenericStepsize{LS<:LineSearchMethod,F<:Function} <: LineSearchMethod
    linesearch::LS
    domain_oracle::F
end

MonotonicGenericStepsize(linesearch::LS) where {LS<:LineSearchMethod} =
    MonotonicGenericStepsize(linesearch, x -> true)

Base.print(io::IO, ::MonotonicGenericStepsize) = print(io, "MonotonicGenericStepsize")

struct MonotonicWorkspace{XT,WS}
    x::XT
    inner_workspace::WS
end

function build_linesearch_workspace(ls::MonotonicGenericStepsize, x, gradient)
    return MonotonicWorkspace(similar(x), build_linesearch_workspace(ls.linesearch, x, gradient))
end

function perform_line_search(
    line_search::MonotonicGenericStepsize,
    t,
    f,
    g!,
    gradient,
    x,
    d,
    gamma_max,
    storage::MonotonicWorkspace,
    memory_mode,
)
    f0 = f(x)
    gamma = perform_line_search(
        line_search.linesearch,
        t,
        f,
        g!,
        gradient,
        x,
        d,
        gamma_max,
        storage.inner_workspace,
        memory_mode,
    )
    gamma = min(gamma, gamma_max)
    T = typeof(gamma)
    xst = storage.x
    xst = muladd_memory_mode(memory_mode, xst, x, gamma, d)
    factor = 0
    while !line_search.domain_oracle(xst) || f(xst) > f0
        factor += 1
        gamma *= T(2)^(-factor)
        xst = muladd_memory_mode(memory_mode, xst, x, gamma, d)
        if T(2)^(-factor) ≤ 10 * eps(gamma)
            @error("numerical limit for gamma $gamma, invalid direction?")
            break
        end
    end
    return gamma
end

"""
    BlockAdaptive(blocks, eta, tau, L_est, L_max)

A line search method that adapts the step size for each block.

# Arguments
- `blocks::Vector{Int}`: The blocks to update.
- `eta::T`: The eta parameter for the line search.
- `tau::T`: The tau parameter for the line search.
- `L_est::T`: The estimated value of the Lipschitz constant.
- `L_max::T`: The maximum value of the Lipschitz constant.
"""
mutable struct BlockAdaptive{T} <: FrankWolfe.LineSearchMethod
    blocks::Vector{Int}
    eta::T
    tau::T
    L_est::T
    L_max::T
end

function FrankWolfe.perform_line_search(
    ls::BlockAdaptive,
    t,
    f,
    grad!,
    gradient,
    x,
    d,
    gamma_max,
    storage,
    memory_mode::FrankWolfe.MemoryEmphasis,
)
    # Initialize step sizes and temporary iterate
    gamma = zeros(length(x.blocks))
    x_tilde = similar(x)
    g_tilde = similar(gradient)

    # Update Lipschitz constant estimate
    ls.L_est = ls.eta * ls.L_est

    # Step at least once in the loop
    first_iter = true

    while ls.L_est < ls.L_max || first_iter

        # Compute step sizes gamma
        for i in ls.blocks
            gamma[i] = min(
                1,
                dot(gradient.blocks[i], d.blocks[i]) /
                (ls.L_est * dot(d.blocks[i], d.blocks[i]) + eps(ls.L_est)),
            )
        end

        # Compute temporary iterate x_tilde and its gradient
        copyto!(x_tilde, x)
        FrankWolfe.muladd_memory_mode(memory_mode, x_tilde, gamma, d)
        grad!(g_tilde, x_tilde)

        if f(x) - f(x_tilde) - dot(g_tilde, x - x_tilde) >=
           dot(gradient - g_tilde, gradient - g_tilde) / (2 * ls.L_est)
            break
        else
            ls.L_est = ls.tau * ls.L_est
        end
        first_iter = false
    end

    if ls.L_est >= ls.L_max
        @warn "Smoothness estimate run away -> hard clipping. Convergence might be not guaranteed."
    end

    return gamma
end

"""
    PredefinedDyadicStep(initial_step=1/16, contraction=sqrt(1 - initial_step^2))

Predefined step schedule specific to decomposition-invariant conditional gradient
(DICG), following Garber and Meshi (2016), Algorithm 3, Option 1.
At iteration `t` (starting at 1), round `initial_step * contraction^(t - 1)`
down to the largest feasible power of two. Return zero if the bound is zero.

The defaults are empirical. For the convergence guarantee in Theorem 1,
choose the initial step using the problem-specific bounds in that theorem.
"""
struct PredefinedDyadicStep <: LineSearchMethod
    initial_step::Float64
    contraction::Float64

    function PredefinedDyadicStep(initial_step=1 / 16, contraction=sqrt(1 - initial_step^2))
        0 < initial_step <= 1 || throw(ArgumentError("initial_step must be in (0, 1]"))
        0 < contraction < 1 || throw(ArgumentError("contraction must be in (0, 1)"))
        return new(initial_step, contraction)
    end
end

function perform_line_search(
    ls::PredefinedDyadicStep,
    t,
    f,
    grad!,
    gradient,
    x,
    d,
    gamma_max,
    workspace,
    memory_mode,
)
    eta = ls.initial_step * ls.contraction^(t - 1)
    bound = min(eta, gamma_max)
    return iszero(bound) ? bound : ldexp(one(bound), exponent(bound))
end
