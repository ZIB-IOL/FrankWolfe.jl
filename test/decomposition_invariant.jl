module Test_decomposition_invariant

using FrankWolfe
using Test
using LinearAlgebra
using Random
using SparseArrays
using GLPK
import MathOptInterface
using StableRNGs

const MOI = MathOptInterface
const MOIU = MOI.Utilities

rng = StableRNG(42)
Random.seed!(StableRNG(42), 42)

o = GLPK.Optimizer()
MOI.set(o, MOI.Silent(), true)
MOI.empty!(o)

@testset "Hypercube interface" begin
    # no fixed variable
    cube = FrankWolfe.ZeroOneHypercubeLMO()
    n = 5
    cube_MOI = FrankWolfe.convert_mathopt(cube, o; dimension=n)
    x = fill(0.4, n)
    d = 10 * randn(rng, n)
    gamma_max = FrankWolfe.dicg_maximum_step(cube, d, x)
    gamma_max_MOI = FrankWolfe.dicg_maximum_step(cube_MOI, d, x)
    @test gamma_max > 0
    @test gamma_max_MOI > 0
    # point in the interior => inface away == -v_fw
    v = FrankWolfe.compute_extreme_point(cube, d)
    a = FrankWolfe.compute_inface_extreme_point(cube, d, x)
    a_MOI = FrankWolfe.compute_inface_extreme_point(cube_MOI, d, x)
    @test v == a
    @test v == a_MOI

    # using the maximum step size sets at least one coordinate to 0
    x2 = x - gamma_max * d
    x2_MOI = x - gamma_max_MOI * d
    @test count(xi -> abs(xi * (1 - xi)) ≤ 1e-10, x2) ≥ 1
    @test count(xi -> abs(xi * (1 - xi)) ≤ 1e-10, x2_MOI) ≥ 1
    # one variable fixed to zero
    x_fixed = copy(x)
    x_fixed[3] = 0
    # positive entry in the direction, gamma_max = 0
    d2 = randn(rng, n)
    d2[3] = 1
    gamma_max2 = FrankWolfe.dicg_maximum_step(cube, d2, x_fixed)
    gamma_max2_MOI = FrankWolfe.dicg_maximum_step(cube_MOI, d2, x_fixed)
    @test gamma_max2 == 0
    @test gamma_max2_MOI == 0
    # with a zero direction on the fixed coordinate, positive steps are allowed
    d2[3] = 0
    @test FrankWolfe.dicg_maximum_step(cube, d2, x) > eps()
    @test FrankWolfe.dicg_maximum_step(cube_MOI, d2, x) > eps()
    # fixing a variable to one unfixes it from zero
    x_fixed[3] = 1
    d2[3] = -1
    gamma_max3 = FrankWolfe.dicg_maximum_step(cube, d2, x_fixed)
    gamma_max3_MOI = FrankWolfe.dicg_maximum_step(cube_MOI, d2, x_fixed)
    @test gamma_max3 == 0
    @test gamma_max3_MOI == 0
end

@testset "Simplex interfaces" begin
    @testset "Unit simplex" begin
        lmo = FrankWolfe.UnitSimplexLMO(4.0)
        n = 5
        lmo_MOI = FrankWolfe.convert_mathopt(lmo, o; dimension=n)
        # x interior
        x = fill(0.4, n)
        d = 10 * randn(rng, n)
        gamma_max = FrankWolfe.dicg_maximum_step(lmo, d, x)
        gamma_max_MOI = FrankWolfe.dicg_maximum_step(lmo_MOI, d, x)
        @test gamma_max > 0
        @test gamma_max_MOI > 0
        x2 = x - gamma_max * d
        x2_MOI = x - gamma_max_MOI * d
        @test sum(x2) <= lmo.right_side + 100 * eps()
        @test sum(x2_MOI) <= lmo.right_side + 100 * eps()
        @test count(<=(eps()), x2) >= 1 || sum(x2) ≈ lmo.right_side
        @test count(<=(1e-4), x2_MOI) >= 1 || sum(x2_MOI) ≈ lmo.right_side
        x_fixed = copy(x)
        x_fixed[3] = 0
        # positive entry in the direction, gamma_max = 0
        d2 = randn(rng, n)
        d2[3] = 1
        gamma_max2 = FrankWolfe.dicg_maximum_step(lmo, d2, x_fixed)
        gamma_max2_MOI = FrankWolfe.dicg_maximum_step(lmo_MOI, d2, x_fixed)
        @test gamma_max2 == 0
        @test gamma_max2_MOI == 0
        # only improving direction is fixed to its face -> best vector is zero
        d3 = ones(n)
        d3[3] = -1
        @test FrankWolfe.compute_inface_extreme_point(lmo, d3, x_fixed) == zeros(n)
        @test FrankWolfe.compute_inface_extreme_point(lmo, SparseArrays.sparse(d3), x_fixed) ==
              zeros(n)

        @test FrankWolfe.compute_inface_extreme_point(lmo_MOI, d3, x_fixed) == zeros(n)
        @test FrankWolfe.compute_inface_extreme_point(lmo_MOI, SparseArrays.sparse(d3), x_fixed) ==
              zeros(n)

        # the single in-face point if iterate is zero is zero
        @test FrankWolfe.compute_inface_extreme_point(lmo, randn(rng, n), zeros(n)) == zeros(n)
        @test FrankWolfe.compute_inface_extreme_point(lmo_MOI, randn(rng, n), zeros(n)) == zeros(n)

        # fix iterate on the simplex face
        x_fixed[4] += lmo.right_side - sum(x_fixed)
        @test all(>=(0), x_fixed)
        @test sum(x_fixed) ≈ lmo.right_side

        # away point remains on the simplex face
        @test norm(FrankWolfe.compute_inface_extreme_point(lmo, -ones(n), x_fixed)) ==
              lmo.right_side
        @test norm(FrankWolfe.compute_inface_extreme_point(lmo, ones(n), x_fixed)) == lmo.right_side
        @test norm(
            FrankWolfe.compute_inface_extreme_point(
                lmo,
                FrankWolfe.NegatingArray(ones(n)),
                x_fixed,
            ),
        ) == lmo.right_side

        @test norm(FrankWolfe.compute_inface_extreme_point(lmo_MOI, -ones(n), x_fixed)) ==
              lmo.right_side
        @test norm(FrankWolfe.compute_inface_extreme_point(lmo_MOI, ones(n), x_fixed)) ==
              lmo.right_side
        @test norm(
            FrankWolfe.compute_inface_extreme_point(
                lmo_MOI,
                FrankWolfe.NegatingArray(ones(n)),
                x_fixed,
            ),
        ) == lmo.right_side

        # all point towards zero except the coordinate fixed to 0
        d_test = -ones(n)
        d_test[3] = 10
        FrankWolfe.compute_inface_extreme_point(lmo, d_test, x_fixed)
    end
    @testset "Probability simplex" begin
        lmo = FrankWolfe.ProbabilitySimplexLMO(5.0)
        n = 5
        lmo_MOI = FrankWolfe.convert_mathopt(lmo, o; dimension=n)
        # x in relative interior
        x = fill(1.0, n)
        # creating realistic directions as pairwise
        v1 = FrankWolfe.compute_extreme_point(lmo, randn(rng, n))
        # making sure the two are different
        v2 = FrankWolfe.compute_extreme_point(lmo, v1)
        d = v1 - v2
        gamma_max = FrankWolfe.dicg_maximum_step(lmo, d, x)
        gamma_max_MOI = FrankWolfe.dicg_maximum_step(lmo_MOI, d, x)
        @test gamma_max > 0
        @test gamma_max_MOI > 0
        x2 = x - gamma_max * d
        x2_MOI = x - gamma_max_MOI * d
        @test count(iszero, x2) >= 1
        @test count(iszero, x2_MOI) >= 1
        @test sum(x2) ≈ lmo.right_side
        @test sum(x2_MOI) ≈ lmo.right_side
        idx_zero = v1.val_idx
        @test x2[idx_zero] == 0
        @test x2_MOI[idx_zero] == 0
        # in-face away vertex: should not be the fixed coordinate
        d2 = zeros(n)
        d2[idx_zero] = 1
        v3 = FrankWolfe.compute_inface_extreme_point(lmo, -d2, x2)
        v3_MOI = FrankWolfe.compute_inface_extreme_point(lmo_MOI, -d2, x2)
        val_idx = findall(x -> x !== 0, v3_MOI)
        @test v3.val_idx != idx_zero
        @test val_idx != idx_zero
    end
end

@testset "Birkhoff polytope" begin
    n = 4
    d = randn(rng, n, n)
    lmo = FrankWolfe.BirkhoffPolytopeLMO()
    lmo_MOI = FrankWolfe.convert_mathopt(lmo, o; dimension=n)
    x = ones(n, n) ./ n
    # test without fixings
    v_if = FrankWolfe.compute_inface_extreme_point(lmo, d, x)
    v_if_vec = FrankWolfe.compute_inface_extreme_point(lmo, vec(d), vec(x))
    @test vec(v_if) ≈ v_if_vec
    v_if_MOI = FrankWolfe.compute_inface_extreme_point(lmo_MOI, d, x)
    v_fw = FrankWolfe.compute_extreme_point(lmo, d)
    @test norm(v_fw - v_if) ≤ n * eps()
    @test norm(v_fw - v_if_MOI) ≤ n * eps()
    fixed_col = 2
    fixed_row = 3
    # fix one transition and renormalize
    x2 = copy(x)
    x2[:, fixed_col] .= 0
    x2[fixed_row, :] .= 0
    x2[fixed_row, fixed_col] = 1
    x2 = x2 ./ sum(x2, dims=1)
    v_fixed = FrankWolfe.compute_inface_extreme_point(lmo, d, x2)
    v_fixed_MOI = FrankWolfe.compute_inface_extreme_point(lmo_MOI, d, x2)
    @test v_fixed[fixed_row, fixed_col] == 1
    @test v_fixed_MOI[fixed_row, fixed_col] == 1
    # If matrix is already a vertex, away-step can give only itself
    @test norm(FrankWolfe.compute_inface_extreme_point(lmo, d, v_fixed) - v_fixed) ≤ eps()
    @test norm(FrankWolfe.compute_inface_extreme_point(lmo_MOI, d, v_fixed) - v_fixed) ≤ eps()
    # fixed a zero only
    x3 = copy(x)
    x3[4, 3] = 0
    # fixing zeros by creating a cycle 4->3->1->4->4
    x3[4, 4] += 1 / n
    x3[1, 4] -= 1 / n
    x3[1, 3] += 1 / n
    v_zero = FrankWolfe.compute_inface_extreme_point(lmo, d, x3)
    v_zero_MOI = FrankWolfe.compute_inface_extreme_point(lmo_MOI, d, x3)
    @test v_zero[4, 3] == 0
    @test v_zero[1, 4] == 0
    @test v_zero_MOI[4, 3] == 0
    @test v_zero_MOI[1, 4] == 0
end

@testset "DICG standard run" begin
    n = 100
    xref = fill(0.4, n)
    function f(x)
        return 1 / 2 * (norm(x)^2 - 2 * dot(x, xref) + norm(xref)^2)
    end
    function grad!(storage, x)
        @. storage = x - xref
    end

    @testset "Non-improving descent direction termination" begin
        cube = FrankWolfe.ZeroOneHypercubeLMO()
        cube_MOI = FrankWolfe.convert_mathopt(cube, o; dimension=n)
        x0 = ones(n)

        # At certain iterates, the gradient is zero.
        # In such cases, the line search should return zero.
        res = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_MOI = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube_MOI,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_fw = FrankWolfe.frank_wolfe(f, grad!, cube, copy(x0), verbose=false, trajectory=true)

        res_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_lazy_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            lazy=true,
            verbose=false,
            trajectory=true,
        )

        res_strong_lazy_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            lazy=true,
            use_strong_lazy=true,
            verbose=false,
            trajectory=true,
        )

        if res_fw[4] <= 1e-7
            @test norm(res[1] - res_fw[1]) ≤ n * 1e-4
            @test norm(res_MOI[1] - res_fw[1]) ≤ n * 1e-4
        end
        @test norm(res[1] - res_blended[1]) ≤ n * 1e-4
        @test norm(res[1] - res_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res[1] - res_strong_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_strong_lazy_blended[1]) ≤ n * 1e-4
        @test res.status == FrankWolfe.STATUS_OPTIMAL
        @test res_MOI.status == FrankWolfe.STATUS_OPTIMAL
        @test res_blended.status == FrankWolfe.STATUS_OPTIMAL
        @test res_lazy_blended.status == FrankWolfe.STATUS_OPTIMAL
        @test res_strong_lazy_blended.status == FrankWolfe.STATUS_OPTIMAL
    end

    @testset "Zero-one cube" begin
        cube = FrankWolfe.ZeroOneHypercubeLMO()
        cube_MOI = FrankWolfe.convert_mathopt(cube, o; dimension=n)
        x0 = FrankWolfe.compute_extreme_point(cube, randn(rng, n))

        res = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_MOI = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube_MOI,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_fw = FrankWolfe.frank_wolfe(f, grad!, cube, copy(x0), verbose=false, trajectory=true)

        res_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_lazy_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            lazy=true,
            verbose=false,
            trajectory=true,
        )

        res_strong_lazy_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            lazy=true,
            use_strong_lazy=true,
            verbose=false,
            trajectory=true,
        )

        if res_fw[4] <= 1e-7
            @test norm(res[1] - res_fw[1]) ≤ n * 1e-4
            @test norm(res_MOI[1] - res_fw[1]) ≤ n * 1e-4
        end
        @test norm(res[1] - res_blended[1]) ≤ n * 1e-4
        @test norm(res[1] - res_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res[1] - res_strong_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_strong_lazy_blended[1]) ≤ n * 1e-4
    end

    @testset "LMO: $lmo" for lmo in (
        FrankWolfe.UnitSimplexLMO(1.0),
        FrankWolfe.ProbabilitySimplexLMO(1.0),
        FrankWolfe.convert_mathopt(FrankWolfe.UnitSimplexLMO(1.0), o; dimension=n),
        FrankWolfe.convert_mathopt(FrankWolfe.ProbabilitySimplexLMO(1.0), o; dimension=n),
    )
        lmo = FrankWolfe.UnitSimplexLMO(1.0)

        x0_simplex = FrankWolfe.compute_extreme_point(lmo, randn(rng, n))
        res_di = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo,
            x0_simplex,
            verbose=false,
            trajectory=true,
            epsilon=1e-10,
        )
        x0_simplex = FrankWolfe.compute_extreme_point(lmo, randn(rng, n))
        res_fw = FrankWolfe.frank_wolfe(
            f,
            grad!,
            lmo,
            x0_simplex,
            verbose=false,
            trajectory=true,
            epsilon=1e-10,
        )
        @test f(res_di[1]) < f(res_fw[1]) + 1e-4
    end

    @testset "Birkhoff polytope" begin
        n = 10
        lmo = FrankWolfe.BirkhoffPolytopeLMO()
        lmo_MOI = FrankWolfe.convert_mathopt(lmo, o; dimension=n)
        x0_bk = FrankWolfe.compute_extreme_point(lmo, randn(rng, n, n))
        f0(X) = 1 / 2 * sum(abs2, X)
        grad0!(storage, X) = storage .= X
        # Use epsilon=1e-7 because GLPKs default tolerance is 1e-7
        res_di = FrankWolfe.decomposition_invariant_conditional_gradient(
            f0,
            grad0!,
            lmo,
            x0_bk,
            verbose=false,
            trajectory=true,
            epsilon=1e-7,
        )
        res_di_MOI = FrankWolfe.decomposition_invariant_conditional_gradient(
            f0,
            grad0!,
            lmo_MOI,
            x0_bk,
            verbose=false,
            trajectory=true,
            epsilon=1e-7,
        )
        res_fw = FrankWolfe.frank_wolfe(
            f0,
            grad0!,
            lmo,
            x0_bk,
            verbose=false,
            trajectory=true,
            epsilon=1e-7,
        )
        @test norm(res_di[1] - res_fw[1]) <= 1e-6
        @test norm(res_di_MOI[1] - res_fw[1]) <= 1e-6
    end
end

struct QuadraticExactLineSearch{M} <: FrankWolfe.LineSearchMethod
    hessian::M
end

function FrankWolfe.perform_line_search(
    ls::QuadraticExactLineSearch,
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
    return clamp(dot(gradient, d) / dot(d, ls.hessian, d), 0, gamma_max)
end

# Garber and Meshi (2016), Algorithm 3, Option 1 and Theorem 1.
struct PredefinedDyadicStep <: FrankWolfe.LineSearchMethod
    initial_step::Float64
    contraction::Float64
end

function FrankWolfe.perform_line_search(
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
    step = ldexp(1.0, exponent(eta))
    @assert step <= gamma_max
    return step
end

@testset "DICG counterexample on K-sparse least squares" begin
    lmo = FrankWolfe.UnitHyperSimplexLMO(2, 1.0)
    differences = [1 -1 0 0; 0 1 -1 0; -1 0 1 0]
    design = vcat(Matrix{Int}(I, 4, 4), differences)
    observations = [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]
    hessian = design' * design
    correlations = design' * observations
    f(x) = sum(abs2, design * x - observations) / 2
    function grad!(storage, x)
        mul!(storage, hessian, x)
        storage .-= correlations
        return storage
    end
    tolerance = 1e-8
    b = 1 / 64

    @testset "Exact line search follows a nonoptimal limit" begin
        setprecision(BigFloat, 256) do
            phi = (1 + sqrt(big"5.0")) / 2
            x0 = [phi * b, b, big"0.0", big"0.0"]
            max_iteration = 48
            steps = Ref(0)

            function check_cycle(state, args...)
                s = b / phi^steps[]
                z = circshift(s .* [phi, 1, 0], -mod(steps[], 3))
                @test state.x[1:3] ≈ z
                @test sum(state.x) ≈ (phi + 1) * b
                @test state.dual_gap > 3 / 8
                if state.step_type != FrankWolfe.ST_LAST
                    @test state.gamma ≈ s
                    steps[] += 1
                end
                return true
            end

            result = FrankWolfe.decomposition_invariant_conditional_gradient(
                f,
                grad!,
                lmo,
                x0;
                line_search=QuadraticExactLineSearch(hessian),
                epsilon=BigFloat(tolerance),
                max_iteration,
                callback=check_cycle,
            )
            @test steps[] >= max_iteration
            @test result.status == FrankWolfe.STATUS_MAXITER
            @test result.dual_gap > 3 / 8
        end
    end

    @testset "PCG and BPCG reach the gap tolerance from the same point" begin
        phi = (1 + sqrt(5.0)) / 2
        for solve in
            (FrankWolfe.pairwise_frank_wolfe, FrankWolfe.blended_pairwise_conditional_gradient)
            active_set = FrankWolfe.ActiveSet([
                (1 - phi * b, spzeros(4)),
                ((phi - 1) * b, sparsevec([1], [1.0], 4)),
                (b, sparsevec([1, 2], [1.0, 1.0], 4)),
            ])
            result = solve(
                f,
                grad!,
                lmo,
                active_set;
                line_search=QuadraticExactLineSearch(hessian),
                epsilon=tolerance,
                max_iteration=500,
            )
            @test result.status == FrankWolfe.STATUS_OPTIMAL
            @test 0 <= result.dual_gap <= tolerance
        end
    end

    @testset "DICG with the 2016 predefined schedule reaches the gap tolerance" begin
        lifted_lmo = FrankWolfe.HyperSimplexLMO(2, 1.0)
        lifted_f(y) = f(view(y, 1:4)) + abs2(y[5] - y[6]) / 2
        function lifted_grad!(storage, y)
            grad!(view(storage, 1:4), view(y, 1:4))
            storage[5] = y[5] - y[6]
            storage[6] = -storage[5]
            return storage
        end

        alpha, beta, diameter_squared, optimum_support = 1 / 6, 2, 8, 9
        m1 = sqrt(alpha / (8 * optimum_support))
        m2 = beta * diameter_squared / 2
        initial_step = m1 / (2 * sqrt(m2))
        line_search = PredefinedDyadicStep(initial_step, sqrt(1 - initial_step^2))

        vertex = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        result = FrankWolfe.decomposition_invariant_conditional_gradient(
            lifted_f,
            lifted_grad!,
            lifted_lmo,
            vertex;
            line_search,
            epsilon=tolerance,
            max_iteration=500_000,
        )
        @test result.status == FrankWolfe.STATUS_OPTIMAL
        @test 0 <= result.dual_gap <= tolerance
    end
end

@testset "Float64 DICG cycles on box-constrained K-sparse regression" begin
    rng = StableRNG(52)
    n = 50
    measurements =
        Matrix{Float64}(I, n - 1, n - 1) + (0.25 / sqrt(n - 1)) * randn(rng, n - 1, n - 1)
    measurements ./= sqrt.(sum(abs2, measurements; dims=1))
    signal_couplings = vcat(zeros(3), -0.05 .- 0.1 .* rand(rng, n - 4))
    design = [measurements zeros(n - 1); signal_couplings' 1.0]
    # Mix all observations with a scaled orthogonal matrix. Dyadic entries
    # preserve the zero signal couplings when computing the Gram matrix.
    design = round.(2^16 .* design) ./ 2^16
    design = ((n ÷ 2) * design .- sum(design; dims=1)) / 32
    observations = design[:, end]
    x0 = vcat(0.05 .* rand(rng, 2), zeros(n - 2))

    hessian = design' * design
    correlations = design' * observations
    f(x) = sum(abs2, design * x - observations) / 2
    function grad!(storage, x)
        mul!(storage, hessian, x)
        storage .-= correlations
        return storage
    end

    lmo = FrankWolfe.UnitHyperSimplexLMO(2, 1.0)
    line_search = QuadraticExactLineSearch(hessian)
    epsilon = 1e-8
    best_gap = Ref(Inf)
    iterates = NTuple{n,Float64}[]
    function record_iterate(state, args...)
        best_gap[] = min(best_gap[], state.dual_gap)
        push!(iterates, Tuple(state.x))
        return true
    end

    result = FrankWolfe.decomposition_invariant_conditional_gradient(
        f,
        grad!,
        lmo,
        x0;
        line_search,
        epsilon,
        max_iteration=5000,
        callback=record_iterate,
    )
    @test result.status == FrankWolfe.STATUS_MAXITER
    @test best_gap[] > 0.55

    a, b, next_a, next_b = iterates[end-3:end]
    @test a != b
    @test a == next_a && b == next_b
    @test a[n] == b[n]
    @test a[n] + maximum(abs, a .- b) == a[n]
    @test count(<(0), hessian * result.x - correlations) == 3

    for solve in (FrankWolfe.pairwise_frank_wolfe, FrankWolfe.blended_pairwise_conditional_gradient)
        active_set = FrankWolfe.ActiveSet([
            (1 - sum(x0), spzeros(n)),
            (x0[1], sparsevec([1], [1.0], n)),
            (x0[2], sparsevec([2], [1.0], n)),
        ])
        result = solve(f, grad!, lmo, active_set; line_search, epsilon, max_iteration=500)
        @test result.status == FrankWolfe.STATUS_OPTIMAL
        @test 0 <= result.dual_gap <= epsilon
    end

    lifted_lmo = FrankWolfe.HyperSimplexLMO(2, 1.0)
    lifted_f(y) = f(view(y, 1:n)) + abs2(y[n+1] - y[n+2]) / 2
    function lifted_grad!(storage, y)
        grad!(view(storage, 1:n), view(y, 1:n))
        storage[n+1] = y[n+1] - y[n+2]
        storage[n+2] = -storage[n+1]
        return storage
    end
    vertex = zeros(n + 2)
    vertex[1] = vertex[n+1] = 1.0

    # Curvature bounds, squared diameter, and optimum support in the complemented
    # equality formulation used by the 2016 theorem.
    spectrum = eigvals(Symmetric(hessian))
    alpha = min(first(spectrum) / (1 + n / 2), 2) / 2
    beta = max(last(spectrum), 2) / 2
    diameter_squared, optimum_support = 8, n + 4
    theorem_step = sqrt(alpha / (16 * beta * diameter_squared * optimum_support))
    @testset "$label" for (label, initial_step, tolerance) in (
        ("2016 theorem parameters", theorem_step, 1e-4),
        ("2016 predefined schedule with empirical parameters", 1 / 16, epsilon),
    )
        preset = PredefinedDyadicStep(initial_step, sqrt(1 - initial_step^2))
        result = FrankWolfe.decomposition_invariant_conditional_gradient(
            lifted_f,
            lifted_grad!,
            lifted_lmo,
            vertex;
            line_search=preset,
            epsilon=tolerance,
            max_iteration=5000,
        )
        @test result.status == FrankWolfe.STATUS_OPTIMAL
        @test 0 <= result.dual_gap <= tolerance

        x = view(result.x, 1:n)
        gradient = hessian * x - correlations
        atom = FrankWolfe.compute_extreme_point(lmo, gradient)
        @test 0 <= dot(gradient, x - atom) <= tolerance
    end
end

@testset "DICG Hypersimplex $n $K" for n in (20, 500, 10000), K in (1, n ÷ 10, n ÷ 2)
    for lmo in (FrankWolfe.HyperSimplexLMO(K, 3.0), FrankWolfe.UnitHyperSimplexLMO(K, 3.0))
        K = 4
        n = 10
        lmo = FrankWolfe.HyperSimplexLMO(K, 3.0)
        xref = fill(0.4, n)
        function f(x)
            return 1 / 2 * (norm(x)^2 - 2 * dot(x, xref) + norm(xref)^2)
        end
        function grad!(storage, x)
            @. storage = x - xref
        end
        res_fw = FrankWolfe.frank_wolfe(
            f,
            grad!,
            lmo,
            FrankWolfe.compute_extreme_point(lmo, randn(rng, n)),
        )
        res_dicg = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo,
            FrankWolfe.compute_extreme_point(lmo, randn(rng, n)),
        )
        @test norm(res_fw.x - res_dicg.x) ≤ 1e-4
        lmo_tracking = FrankWolfe.TrackingLMO(lmo)
        res_dicg_tracking = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo_tracking,
            FrankWolfe.compute_extreme_point(lmo, randn(rng, n)),
        )
        @test norm(res_dicg_tracking.x - res_dicg.x) ≤ 1e-4
    end
end

end # module
