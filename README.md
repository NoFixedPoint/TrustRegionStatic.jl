```@meta
EditURL = "docs/readme.jl"
```

# TrustRegionStatic.jl
[![Build Status](https://github.com/NoFixedPoint/TrustRegionStatic.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/NoFixedPoint/TrustRegionStatic.jl/actions/workflows/CI.yml?query=branch%3Amaster)

TrustRegionStatic.jl implements a trust-region dogleg method for solving nonlinear systems of equations. It uses StaticArrays.jl and unrolled LU factorization for zero allocations and KernelAbstractions.jl support.

````julia
using StaticArrays
using TrustRegionStatic

# F_i(x) = x_i³ + x_i + α*mean(x) - p_i
# J[i,i] = 3x_i² + 1 + α/N
# J[i,j] = α/N

function F3(x, p)
    α = 0.5
    m = (x[1] + x[2] + x[3]) / 3
    SVector(
        x[1]^3 + x[1] + α*m - p[1],
        x[2]^3 + x[2] + α*m - p[2],
        x[3]^3 + x[3] + α*m - p[3]
    )
end

function F3Jac(x, p)
    α = 0.5
    c = α / 3
    SMatrix{3,3}(
        3x[1]^2 + 1 + c, c,              c,
        c,              3x[2]^2 + 1 + c, c,
        c,              c,              3x[3]^2 + 1 + c
    )
end

# Solve
x0 = @SVector [0.0, 0.0, 0.0]
p = @SVector [1.0, 2.0, 3.0]
# Default options
sol = TrustRegionStatic.trustregion(F3, F3Jac, x0, p; atol=1e-10, rtol=0.0, maxit=200, maxnf=1000)
sol.x
````

````
3-element StaticArraysCore.SVector{3, Float64} with indices SOneTo(3):
 0.4761624057278432
 0.8867794185631704
 1.132320109006457
````

````julia
dump(sol.info)
````

````
TrustRegionStatic.Info{Float64}
  ierr: TrustRegionStatic.TrustRegionErr TrustRegionStatic.ok
  fnrm: Float64 5.438959822042073e-16
  itc: Int64 6
  nvf: Int64 7
  nvjac: Int64 6

````

Zero allocations for large-sized problems

````julia
# Create a N-variable problem
function F(x::SVector{N}, p::SVector{N}) where N
    α = 0.5
    m = sum(x) / N
    SVector{N}(ntuple(i -> x[i]^3 + x[i] + α*m - p[i], Val(N)))
end

function FJac(x::SVector{N}, p) where N
    α = 0.5
    c = α / N
    SMatrix{N,N}(ntuple(Val(N*N)) do k
        i = (k - 1) % N + 1
        j = (k - 1) ÷ N + 1
        i == j ? 3x[i]^2 + 1 + c : c
    end)
end

N = 20
x0 = @SVector zeros(N)
p = @SVector Float64[i for i in 1:N]
sol = TrustRegionStatic.trustregion(F, FJac, x0, p)
dump(sol.info)
````

````
TrustRegionStatic.Info{Float64}
  ierr: TrustRegionStatic.TrustRegionErr TrustRegionStatic.ok
  fnrm: Float64 4.266751958534854e-12
  itc: Int64 8
  nvf: Int64 10
  nvjac: Int64 8

````

Use Chairmarks.jl to check allocations

````julia
using Chairmarks
@be TrustRegionStatic.trustregion(F, FJac, $x0, $p)
````

````
Benchmark: 3888 samples with 3 evaluations
 min    7.800 μs
 median 7.867 μs
 mean   7.949 μs
 max    24.633 μs
````

Use Enzyme.jl for zero allocation automatic differentiation

````julia
using Enzyme

function FJac_enzyme(x::SVector{N}, p) where N
    v_batch = Enzyme.onehot(x)
    jvp_batch = Enzyme.autodiff(Forward, F, BatchDuplicated(x, v_batch), Const(p))[1]
    jac = reduce(hcat, jvp_batch)
end

sol = TrustRegionStatic.trustregion(F, FJac_enzyme, x0, p)
dump(sol.info)
````

````
TrustRegionStatic.Info{Float64}
  ierr: TrustRegionStatic.TrustRegionErr TrustRegionStatic.ok
  fnrm: Float64 4.266751958534854e-12
  itc: Int64 8
  nvf: Int64 10
  nvjac: Int64 8

````

````julia
@be TrustRegionStatic.trustregion(F, FJac_enzyme, $x0, $p)
````

````
Benchmark: 3477 samples with 2 evaluations
 min    12.650 μs
 median 13.350 μs
 mean   13.452 μs
 max    46.100 μs
````

Bounded problems

````julia
l = @SVector [-1.0 for i in 1:N]
u = @SVector [ 3.0 for i in 1:N]
sol = TrustRegionStatic.trustregion(F, FJac_enzyme, x0, p, l, u)
dump(sol.info)
````

````
TrustRegionStatic.Info{Float64}
  ierr: TrustRegionStatic.TrustRegionErr TrustRegionStatic.ok
  fnrm: Float64 6.661338147750939e-15
  itc: Int64 8
  nvf: Int64 9
  nvjac: Int64 8

````

Float32

````julia
x0_f32 = @SVector Float32[0.0 for i in 1:N]
p_f32 = @SVector Float32[i for i in 1:N]
sol = TrustRegionStatic.trustregion(F, FJac_enzyme, x0_f32, p_f32)
dump(sol.info)
````

````
TrustRegionStatic.Info{Float32}
  ierr: TrustRegionStatic.TrustRegionErr TrustRegionStatic.ok
  fnrm: Float32 4.268727f-12
  itc: Int64 8
  nvf: Int64 10
  nvjac: Int64 8

````

Use KernelAbstractions.jl to solve multiple problems on GPU

````julia
using CUDA
using KernelAbstractions
using Random

KernelAbstractions.@kernel function parallel_nonlinearsolve_kernel!(result, @Const(p_list))
    x0 = @SVector zeros(3)
    i = @index(Global)
    sol = TrustRegionStatic.trustregion(F3, F3Jac, x0, p_list[i])
    result[i] = sol.x
end

function vectorized_solve(p_list; backend = CPU())
    result = KernelAbstractions.allocate(backend, eltype(p_list), length(p_list))
    groupsize = min(length(p_list), 1024)
    kernel! = parallel_nonlinearsolve_kernel!(backend, groupsize, length(p_list))
    kernel!(result, p_list)
    KernelAbstractions.synchronize(backend)
    return result
end

Random.seed!(1234)
p_list = @SVector [@SVector rand(3) for _ in 1:1024]

# CPU using KA
rslt_CPU = vectorized_solve(p_list; backend = KernelAbstractions.CPU())

# GPU using CUDA
rslt_GPU = vectorized_solve(p_list; backend = CUDA.CUDABackend())
typeof(rslt_GPU)
````

````
CUDA.CuArray{StaticArraysCore.SVector{3, Float64}, 1, CUDA.DeviceMemory}
````

Other packages for solving system of equations in Julia
- [NonlinearSolve.jl](https://github.com/SciML/NonlinearSolve.jl): High-Performance and Robust Solvers for Systems of Nonlinear Equations. It implements its own high performant nonlinear solvers and interfaces with many other nonlinear solvers.
- [NonlinearSystem.jl](https://github.com/junyuan-chen/NonlinearSystems.jl): a Julia package for solving nonlinear systems of equations and nonlinear least squares. It features an efficient zero-allocation Broyden method and other methods.
- [NLsolve.jl](https://github.com/JuliaNLSolvers/NLsolve.jl): The NLsolve package solves systems of nonlinear equations. It implements trust-region, Newton, fixed points solver, and mixed complementarity problem solvers.

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

