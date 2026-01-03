module TrustRegionStatic

using StaticArrays
using LinearAlgebra

include("lu.jl")

@enum TrustRegionErr begin
    ok
    max_iterations_reached
    max_fevals_reached
    trust_region_delta_too_small
    no_improvement_for_nonlinear_residual_obtained
    sequence_has_approached_a_minium_of_f_the_box
    overflow_generated_when_computing_scaling_matrix
    init_not_feasible
end

struct Info{T}
    ierr::TrustRegionErr
    fnrm::T
    itc::Int64
    nvf::Int64
    nvjac::Int64
end

struct SolutionStruct{T,S}
    info::Info{S}
    x::T
end

@inline function dmatrici(x::SVector{N,T}, grad, l, u) where {N,T}
    upper_active = (grad .< zero(T)) .& (u .!= T(Inf))
    lower_active = (grad .>= zero(T)) .& (l .!= T(-Inf))
    active = upper_active .| lower_active
    
    diff = ifelse.(upper_active, u .- x, ifelse.(lower_active, x .- l, one(T)))
    
    if any(active .& (diff .< inv(floatmax(T))))
        return overflow_generated_when_computing_scaling_matrix, 
               ones(typeof(x)), ones(typeof(x)), ones(typeof(x))
    end
    
    sqdiff = sqrt.(diff)
    d = ifelse.(active, diff, one(T))
    dsqr = ifelse.(active, sqdiff, one(T))
    dmsqr = ifelse.(active, inv.(sqdiff), one(T))
    
    return ok, d, dsqr, dmsqr
end

function trustregion(
    F,
    Fjac,
    x0::SVector{N,T},
    params,
    l::SVector{N,T} = SVector{N,T}(ntuple(_ -> T(-Inf), Val(N))),
    u::SVector{N,T} = SVector{N,T}(ntuple(_ -> T(Inf), Val(N)));
    atol=1e-10,
    rtol=0.0,
    maxit=200,
    maxnf=1000
) where {N,T}
    nridut = 0
    itc = 0
    nvf = 0
    nvjac = 0
    ierr = ok

    # Feasibility check
    if any((x0 .< l) .| (x0 .> u))
        return SolutionStruct(Info{T}(init_not_feasible, T(Inf), 0, 0, 0), x0)
    end

    x = x0
    fx = F(x, params)
    nvf += 1
    fnrm = norm(fx)
    fnrm2 = fnrm^2

    # Parameter settings
    epsilon = T(100) * eps(T)
    Deltamin = sqrt(eps(T))
    stoptol = atol + rtol * fnrm

    # Internal parameters
    t = T(0.25)
    w = T(0.75)
    delta1 = T(0.25)
    delta2 = T(2)
    thetal = T(0.99995)
    sigma = T(0.99995)

    # Initial
    Delta = one(T)
    Deltas = Delta
    alpha1 = T(Inf)
    local fnrmxpp

    while (fnrm > stoptol && itc < maxit && nvf < maxnf)
        itc += 1
        fnrm0 = fnrm

        # Jacobian evaluation
        jac = Fjac(x, params)
        grad = transpose(jac) * fx
        nvjac += 1

        # Scaling matrices
        ierr, d, dsqr, dmsqr = dmatrici(x, grad, l, u)
        if ierr > ok
            break
        end

        G = dmsqr
        dsqrgrad = dsqr .* grad
        dgrad = d .* grad
        Gdgrad = G .* dgrad
        jdgrad = jac * dgrad
        Gmgrad = grad ./ G

        ndsqrgrad = norm(dsqrgrad)
        ndgrad = norm(dgrad)
        nGdgrad = norm(Gdgrad)
        njdgrad = norm(jdgrad)
        nGmgrad = norm(Gmgrad)

        if ndgrad < epsilon
            ierr = sequence_has_approached_a_minium_of_f_the_box
            break
        end

        # quadratic minimizer along d*grad
        vert = (ndsqrgrad / njdgrad)^2
        pcv = -vert * dgrad

        # initial trust region radius
        if itc == 1
            if Delta == -one(T)
                Delta = one(T)
            elseif Delta == -T(2)
                Delta = nGmgrad
            end
        end

        # newton step
        sn = -static_lusolve(jac, fx)

        # projected newton step
        sn_proj = max.(x .+ sn, l) .- x
        sn_proj = min.(x .+ sn, u) .- x
        if sn_proj != sn
            sn = max(sigma, 1 - norm(sn_proj)) .* sn_proj
        else
            sn = sn_proj
        end

        # trust region loop
        rhof = zero(T)
        nridu = -1
        local p, xpp, fxpp

        while ((rhof < t) && (Delta > Deltamin))
            nridu += 1

            # cauchy point
            if vert * nGdgrad > Delta
                pcv = -Delta * dgrad / nGdgrad
            end

            # truncated cauchy point
            pciv = pcv
            npcv = norm(pcv)
            alp = ifelse.(pcv .!= zero(T),
                max.((l .- x) ./ pcv, (u .- x) ./ pcv),
                T(Inf))
            alpha1 = minimum(alp)
            if alpha1 <= one(T)
                pciv = max(thetal, one(T) - npcv) * alpha1 * pcv
            end

            # path computation
            aa = fx .+ jac * pciv
            seg = sn .- pciv
            bb = jac * seg
            if norm(bb) != zero(T)
                gammamin = -dot(aa, bb) / norm(bb)^2
                a = norm(G .* seg)^2
                b = dot(G .* pciv, G .* seg)
                c = norm(G .* pciv)^2 - Delta^2
                l1 = (-b + sign(-b) * sqrt(b^2 - a * c)) / a
                l2 = c / (l1 * a)
                if gammamin > zero(T)
                    gammaend = max(l1, l2)
                    gamma = min(gammamin, gammaend)
                    if gamma > one(T)
                        alp = ifelse.(seg .!= zero(T),
                            max.((l .- (x .+ pciv)) ./ seg, (u .- (x .+ pciv)) ./ seg),
                            T(Inf))
                        alpha1 = minimum(alp)
                        gamma = min(thetal * alpha1, gamma)
                    end
                else
                    gammaend = min(l1, l2)
                    gamma = max(gammamin, gammaend)
                    if gamma < zero(T)
                        alp = ifelse.(seg .!= zero(T),
                            max.((l .- (x .+ pciv)) ./ (-seg), (u .- (x .+ pciv)) ./ (-seg)),
                            T(Inf))
                        alpha1 = minimum(alp)
                        gamma = max(-thetal * alpha1, gamma)
                    end
                end
            else
                gamma = zero(T)
            end
            p = (one(T) - gamma) .* pciv .+ gamma .* sn

            # trial point evaluation
            xpp = x .+ p
            fxpp = F(xpp, params)
            nvf += 1
            fnrmxpp = norm(fxpp)
            rhof = (fnrm - fnrmxpp) / (fnrm - norm(fx + jac * p))
            Deltas = Delta
            Delta = min(delta1 * Delta, T(0.5) * norm(G .* p))
        end

        if ((Delta <= Deltamin) && (rhof < t))
            nridu += 1
            ierr = trust_region_delta_too_small
            break
        end
        Delta = Deltas

        # updating step
        x = xpp
        del = T(100) * eps(T)

        # boundary adjustment
        x_low = x .< (l .+ del)
        x_high = x .> (u .- del)
        inddel = any(x_low .| x_high)
        x = ifelse.(x_low, l .+ del, ifelse.(x_high, u .- del, x))

        if !inddel
            fx = fxpp
        else
            fx = F(x, params)
            nvf += 1
        end

        fnrm = fnrmxpp
        fnrm2 = fnrm^2
        nridut += nridu

        if (abs(fnrm - fnrm0) <= epsilon * fnrm) && (fnrm > stoptol)
            ierr = no_improvement_for_nonlinear_residual_obtained
            break
        end

        if rhof > w
            Delta = max(Delta, delta2 * norm(G .* p))
        end
    end

    if itc >= maxit
        ierr = max_iterations_reached
    elseif nvf >= maxnf
        ierr = max_fevals_reached
    end
    
    return SolutionStruct(Info{T}(ierr, fnrm, itc, nvf, nvjac), x)
end

end
