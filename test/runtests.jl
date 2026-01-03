using TrustRegionStatic
using Test
using StaticArrays
using LinearAlgebra
using Chairmarks

# ============================================================================
# Problem 1: Unbounded Exponential System
# F_i(x) = exp(x_i) - exp(i/N) for i=1,...,N
# Solution: x_i = i/N
# Jacobian: diagonal with J_ii = exp(x_i)
# ============================================================================

struct ExponentialProblem{N}
    targets::SVector{N,Float64}
end

function ExponentialProblem(::Val{N}) where {N}
    targets = SVector{N,Float64}(ntuple(i -> exp(i / N), Val(N)))
    return ExponentialProblem{N}(targets)
end

function exp_residual(x::SVector{N,T}, p::ExponentialProblem{N}) where {N,T}
    return SVector{N,T}(ntuple(i -> exp(x[i]) - p.targets[i], Val(N)))
end

@generated function exp_jacobian(x::SVector{N,T}, ::ExponentialProblem{N}) where {N,T}
    exprs = [i == j ? :(exp(x[$i])) : :(zero(T)) for j in 1:N for i in 1:N]
    return :(SMatrix{$N,$N,T}(tuple($(exprs...))))
end

function exp_solution(::Val{N}) where {N}
    return SVector{N,Float64}(ntuple(i -> i / N, Val(N)))
end

# ============================================================================
# Problem 2: Bounded Quadratic System
# F_i(x) = x_i^2 - (i/N) for i=1,...,N
# Solution: x_i = sqrt(i/N)
# Jacobian: diagonal with J_ii = 2*x_i
# Bounds: 0.1 <= x_i <= 2.0
# ============================================================================

struct QuadraticProblem{N}
    targets::SVector{N,Float64}
end

function QuadraticProblem(::Val{N}) where {N}
    targets = SVector{N,Float64}(ntuple(i -> i / N, Val(N)))
    return QuadraticProblem{N}(targets)
end

function quad_residual(x::SVector{N,T}, p::QuadraticProblem{N}) where {N,T}
    return SVector{N,T}(ntuple(i -> x[i]^2 - p.targets[i], Val(N)))
end

@generated function quad_jacobian(x::SVector{N,T}, ::QuadraticProblem{N}) where {N,T}
    exprs = [i == j ? :(2 * x[$i]) : :(zero(T)) for j in 1:N for i in 1:N]
    return :(SMatrix{$N,$N,T}(tuple($(exprs...))))
end

function quad_solution(::Val{N}) where {N}
    return SVector{N,Float64}(ntuple(i -> sqrt(i / N), Val(N)))
end

function quad_bounds(::Val{N}) where {N}
    l = SVector{N,Float64}(ntuple(_ -> 0.1, Val(N)))
    u = SVector{N,Float64}(ntuple(_ -> 2.0, Val(N)))
    return l, u
end

# ============================================================================
# Test dimensions
# ============================================================================

const TEST_DIMS = (2, 5, 10, 15, 20)

# ============================================================================
# Correctness Tests
# ============================================================================

@testset "TrustRegionStatic.jl" begin
    @testset "Unbounded Exponential Problem" begin
        @testset "N=$N" for N in TEST_DIMS
            prob = ExponentialProblem(Val(N))
            x0 = SVector{N,Float64}(ntuple(_ -> 0.5, Val(N)))
            expected = exp_solution(Val(N))

            sol = TrustRegionStatic.trustregion(exp_residual, exp_jacobian, x0, prob)

            @test sol.info.ierr == TrustRegionStatic.ok
            @test sol.info.fnrm < 1e-9
            @test isapprox(sol.x, expected, atol=1e-8)
        end
    end

    @testset "Bounded Quadratic Problem" begin
        @testset "N=$N" for N in TEST_DIMS
            prob = QuadraticProblem(Val(N))
            x0 = SVector{N,Float64}(ntuple(_ -> 0.5, Val(N)))
            expected = quad_solution(Val(N))
            l, u = quad_bounds(Val(N))

            sol = TrustRegionStatic.trustregion(x0, prob, quad_residual, quad_jacobian, l, u)

            @test sol.info.ierr == TrustRegionStatic.ok
            @test sol.info.fnrm < 1e-9
            @test isapprox(sol.x, expected, atol=1e-8)
            @test all(sol.x .>= l)
            @test all(sol.x .<= u)
        end
    end

    # ============================================================================
    # Allocation Tests (N=15, 20 for non-trivial sizes)
    # ============================================================================

    @testset "No Allocations" begin
        @testset "Unbounded Exponential N=$N" for N in (15, 20)
            prob = ExponentialProblem(Val(N))
            x0 = SVector{N,Float64}(ntuple(_ -> 0.5, Val(N)))

            # Warmup
            TrustRegionStatic.trustregion(exp_residual, exp_jacobian, x0, prob)

            # Check allocations
            b = @be TrustRegionStatic.trustregion($exp_residual, $exp_jacobian, $x0, $prob)
            allocs = minimum(b).allocs
            @test allocs == 0
        end

        @testset "Bounded Quadratic N=$N" for N in (15, 20)
            prob = QuadraticProblem(Val(N))
            x0 = SVector{N,Float64}(ntuple(_ -> 0.5, Val(N)))
            l, u = quad_bounds(Val(N))

            # Warmup
            TrustRegionStatic.trustregion(quad_residual, quad_jacobian, x0, prob, l, u)

            # Check allocations
            b = @be TrustRegionStatic.trustregion($quad_residual, $quad_jacobian, $x0, $prob, $l, $u)
            allocs = minimum(b).allocs
            @test allocs == 0
        end
    end
end
