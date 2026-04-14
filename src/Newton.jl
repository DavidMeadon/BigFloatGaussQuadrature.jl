include("BigFloatFunctions.jl")

function _legendre_pair!(pn ::BigFloat, pnm1 ::BigFloat, x::BigFloat, n::Integer, workspace :: BigFloat)
    if n == 0
        setone!(pn)
        setzero!(pnm1)
        return
    end

    setone!(pnm1)
    setvalue_BF!(pn, x)

    if n == 1
        return
    end
    setvalue_BF!(workspace, pn)
    @inbounds for k in 1:(n - 1)
        my_mul!(workspace, x, workspace)
        my_mul!(workspace, workspace, 2k + 1)
        my_mul!(pnm1, pnm1, k)
        my_sub!(workspace, workspace, pnm1)
        my_div!(workspace, workspace, k + 1)
        setvalue_BF!(pnm1, pn)
        setvalue_BF!(pn, workspace)
    end
end
function _legendre_pair(x::T, n::Integer) where {T}
    if n == 0
        return one(T), zero(T)
    end
    pnm1 = one(T)
    pn = x
    if n == 1
        return pn, pnm1
    end
    @inbounds for k in 1:(n - 1)
        pnp1 = ((T(2k + 1) * x * pn) - T(k) * pnm1) / T(k + 1)
        pnm1, pn = pn, pnp1
    end
    return pn, pnm1
end

function _legendre_d1!(dpn::BigFloat, x::BigFloat, n::Integer, pn::BigFloat, pnm1::BigFloat)
    setone!(dpn)
    my_mul!(dpn, x, pn)
    my_sub!(dpn, dpn, pnm1)
    my_mul!(dpn, dpn, n)
    setvalue_BF!(pnm1, x)
    my_mul!(pnm1, pnm1, x)
    my_sub!(pnm1, pnm1, 1)
    my_div!(dpn, dpn, pnm1)
end

@inline function _legendre_d1(x::T, n::Integer, pn::T, pnm1::T) where {T}
    return T(n) * (x * pn - pnm1) / (x * x - one(T))
end

@inline function _legendre_triplet!(pn::BigFloat, pnm1::BigFloat, dpn::BigFloat, x::BigFloat, n::Integer, workspace::BigFloat)
    _legendre_pair!(pn, pnm1, x, n, workspace)

    # Same derivative formula as _legendre_d1!, but keep pnm1 intact.
    setone!(dpn)
    my_mul!(dpn, x, pn)
    my_sub!(dpn, dpn, pnm1)
    my_mul!(dpn, dpn, n)
    setvalue_BF!(workspace, x)
    my_mul!(workspace, workspace, x)
    my_sub!(workspace, workspace, 1)
    my_div!(dpn, dpn, workspace)
    return nothing
end

@inline function _legendre_triplet(x::T, n::Integer) where {T}
    pn, pnm1 = _legendre_pair(x, n)
    dpn = _legendre_d1(x, n, pn, pnm1)
    return pn, pnm1, dpn
end

function _weights_from_roots(x::Vector{T}, n::Integer) where {T}
    w = similar(x)
    @inbounds for i in eachindex(x)
        # pn, pnm1 = _legendre_pair(x[i], n)
        # dpn = _legendre_d1(x[i], n, pn, pnm1)
        pn, pnm1, dpn = _legendre_triplet(x[i], n)
        w[i] = T(2) / ((one(T) - x[i] * x[i]) * dpn * dpn)
    end
    return w
end

function _gauss_legendre_newton_symmetric_BigFloat(n::Integer, xseeds :: Vector{Float64}; maxiter::Int = 12)
    x = BigFloat.(zeros(Int, n))
    w = BigFloat.(zeros(Int, n))
    m = fld(n, 2)
    tol = sqrt(eps(BigFloat))
    work1 = zero(BigFloat)
    work2 = zero(BigFloat)
    work3 = zero(BigFloat)
    work4 = zero(BigFloat)
    @inbounds for j in 1:m
        setvalue_F!(x[j], xseeds[n+1-j])
        for _ in 1:maxiter
            # _legendre_pair!(work1, work2, x[j], n, work3)
            # _legendre_d1!(work3, x[j], n, work1, work2)
            _legendre_triplet!(work1, work2, work3, x[j], n, work4)
            my_div!(work2, work1, work3)
            my_sub!(x[j], x[j], work2)
            my_abs!(work2,work2)
            work2 < tol && break
        end

        # _legendre_pair!(work1, work2, x[j], n, work3)
        # _legendre_d1!(work3, x[j], n, work1, work2)
        _legendre_triplet!(work1, work2, work3, x[j], n, work4)
        my_mul!(work2, work3, work3)
        my_mul!(work1, x[j], x[j])
        my_sub!(work1, 1, work1)
        my_mul!(work1, work1, work2)
        my_div!(work1, 2, work1)

        setvalue_BF!(x[n + 1 - j], x[j])
        neg!(x[j])
        setvalue_BF!(w[j], work1)
        setvalue_BF!(w[n + 1 - j], work1)
    end

    if isodd(n)
        c = m + 1
        setzero!(x[c])
        # _legendre_pair!(work1, work2, x[c], n, work3)
        # _legendre_d1!(work3, x[c], n, work1, work2)
        _legendre_triplet!(work1, work2, work3, x[c], n, work4)
        my_mul!(work1, work3, work3)
        my_div!(work1, 2, work1)
        setvalue_BF!(w[c], work1)
    end

    return x, w
end

function _gauss_legendre_newton_symmetric(n::Integer; T::Type = BigFloat, maxiter::Int = 12)
    xseeds, wseeds = FastGaussQuadrature.gausslegendre(n)
    T == Float64 && return xseeds, wseeds
    T == BigFloat && return _gauss_legendre_newton_symmetric_BigFloat(n, xseeds; maxiter = maxiter)
    x = T.(xseeds)
    w = T.(zeros(Int, n))
    m = fld(n, 2)
    tol = sqrt(eps(T))

    @inbounds for j in 1:m
        xj = x[n+1-j]
        for _ in 1:maxiter
            # pn, pnm1 = _legendre_pair(xj, n)
            # dpn = _legendre_d1(xj, n, pn, pnm1)
            pn, _, dpn = _legendre_triplet(xj, n)
            step = pn / dpn
            xj -= step
            abs(step) < tol && break
        end

        # pn, pnm1 = _legendre_pair(xj, n)
        # dpn = _legendre_d1(xj, n, pn, pnm1)
        _, _, dpn = _legendre_triplet(xj, n)
        wj = T(2) / ((one(T) - xj * xj) * dpn * dpn)

        x[j] = -xj
        x[n + 1 - j] = xj
        w[j] = wj
        w[n + 1 - j] = wj
    end

    if isodd(n)
        c = m + 1
        # pn, pnm1 = _legendre_pair(zero(T), n)
        # dpn = _legendre_d1(zero(T), n, pn, pnm1)
        _, _, dpn = _legendre_triplet(zero(T), n)
        x[c] = zero(T)
        w[c] = T(2) / (dpn * dpn)
        
    end

    return x, w
end

function _valid_gauss_rule(x::AbstractVector{T}, w::AbstractVector{T}) where {T}
    if length(x) == 0 || length(x) != length(w)
        return false
    end
    @inbounds for i in eachindex(x)
        if !(isfinite(x[i]) && isfinite(w[i]))
            return false
        end
        if w[i] <= 0
            return false
        end
        if i > 1 && x[i] <= x[i - 1]
            return false
        end
    end
    return true
end