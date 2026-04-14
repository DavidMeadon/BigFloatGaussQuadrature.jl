module BigFloatGaussQuadrature

import FastGaussQuadrature

include("Newton.jl")

export gausslegendre


function gausslegendre(a, b, n; T::Type = BigFloat, method::Symbol = :newton_symmetric, maxiter::Int = 12)

    x,w = _gauss_legendre_newton_symmetric(n, T = T, maxiter = maxiter)

    if !(a == -one(T) && b == one(T))
        scale = (1//2)*(b - a)
        shift = (1//2)*(b + a)
        if T == BigFloat
            my_mul_vec!(n, x, scale)
            my_add_vec!(n, x, shift)
            my_mul_vec!(n, w, scale)
        else
            x = shift .+ scale .* x
            w = scale .* w
        end
    end

    return x, w
end

gausslegendre(n::Integer; T::Type = BigFloat, method::Symbol = :newton_symmetric, maxiter::Int = 12) = gausslegendre(-one(T), one(T), n; T = T, method = method, maxiter = maxiter)
gausslegendre(T ::Type, n::Integer; method::Symbol = :newton_symmetric, maxiter::Int = 12) = gausslegendre(-one(T), one(T), n; T = T, method = method, maxiter = maxiter)
gausslegendre(T ::Type, a, b, n; method::Symbol = :newton_symmetric, maxiter::Int = 12) = gausslegendre(a, b, n; T = T, method = method, maxiter = maxiter)


end
