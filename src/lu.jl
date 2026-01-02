using LinearAlgebra: BlasInt

# =============================================================================
# Out-of-place LU solve: takes SMatrix/SVector, uses internal MMatrix/MVector
# LLVM should stack-allocate the internal mutables since they don't escape
# =============================================================================

"""
    static_lusolve(A::SMatrix{N,N,T}, b::SVector{N,T}) -> SVector{N,T}

Solve A*x = b using LU factorization with partial pivoting.
Takes immutable SMatrix and SVector, returns SVector.
Internal MMatrix/MVector are created inside the generated function and
should be stack-allocated by LLVM since they don't escape.
"""
@inline function static_lusolve(A::SMatrix{N,N,T}, b::SVector{N,T}) where {N,T}
    _static_lusolve_internal(A, b)
end

# Generated LU solve - creates MMatrix/MVector internally, should be stack-allocated
@generated function _static_lusolve_internal(A::SMatrix{N,N,T}, b::SVector{N,T}) where {N,T}
    exprs = Expr[]

    # Create MMatrix from SMatrix - copy element by element
    push!(exprs, :(A_lu = MMatrix{$N,$N,$T}(undef)))
    for i in 1:N
        for j in 1:N
            push!(exprs, :(@inbounds A_lu[$i,$j] = A[$i,$j]))
        end
    end

    # Create MVector for pivot indices
    push!(exprs, :(ipiv = MVector{$N,BlasInt}(undef)))

    # Create MVector for y (RHS, then solution)
    push!(exprs, :(y = MVector{$N,$T}(undef)))
    for i in 1:N
        push!(exprs, :(@inbounds y[$i] = b[$i]))
    end

    # LU factorization with partial pivoting + forward substitution
    for k in 1:N
        kp_sym = Symbol(:kp_, k)
        amax_sym = Symbol(:amax_, k)

        # Find pivot
        push!(exprs, :($kp_sym = $k))
        push!(exprs, :($amax_sym = abs(A_lu[$k, $k])))
        for i in (k+1):N
            push!(exprs, quote
                @inbounds absi = abs(A_lu[$i, $k])
                if absi > $amax_sym
                    $kp_sym = $i
                    $amax_sym = absi
                end
            end)
        end
        push!(exprs, :(@inbounds ipiv[$k] = $kp_sym))

        # Swap rows in A_lu and y
        swap_exprs = Expr[]
        for j in 1:N
            push!(swap_exprs, :(@inbounds tmp = A_lu[$k, $j]; A_lu[$k, $j] = A_lu[$kp_sym, $j]; A_lu[$kp_sym, $j] = tmp))
        end
        push!(swap_exprs, :(@inbounds tmp_y = y[$k]; y[$k] = y[$kp_sym]; y[$kp_sym] = tmp_y))
        push!(exprs, quote
            if $k != $kp_sym
                $(swap_exprs...)
            end
        end)

        # Scale column and update trailing submatrix
        if k < N
            Akkinv_sym = Symbol(:Akkinv_, k)
            push!(exprs, :(@inbounds $Akkinv_sym = inv(A_lu[$k, $k])))
            for i in (k+1):N
                push!(exprs, :(@inbounds A_lu[$i, $k] *= $Akkinv_sym))
            end

            # Update trailing submatrix
            for j in (k+1):N
                Akj_sym = Symbol(:Akj_, k, :_, j)
                push!(exprs, :(@inbounds $Akj_sym = A_lu[$k, $j]))
                for i in (k+1):N
                    push!(exprs, :(@inbounds A_lu[$i, $j] -= A_lu[$i, $k] * $Akj_sym))
                end
            end

            # Forward substitution
            for i in (k+1):N
                push!(exprs, :(@inbounds y[$i] -= A_lu[$i, $k] * y[$k]))
            end
        end
    end

    # Backward substitution
    for k in N:-1:1
        for j in (k+1):N
            push!(exprs, :(@inbounds y[$k] -= A_lu[$k, $j] * y[$j]))
        end
        push!(exprs, :(@inbounds y[$k] /= A_lu[$k, $k]))
    end

    # Convert to SVector (this is the only thing that "escapes")
    push!(exprs, :(SVector{$N,$T}(y)))

    return Expr(:block, exprs...)
end