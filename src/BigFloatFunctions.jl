using Base.MPFR: libmpfr, MPFRRoundingMode, MPFRRoundNearest

"""
    my_div_vec!(n, V, val)

Divides each element of vector `V` of length `n` with the value `val`.
"""
@inline function my_div_vec!(n::Integer, V :: StridedVector{BigFloat}, val :: BigFloat)
    @inbounds begin
        for kk in 1:n
            my_div!(V[kk], V[kk], val)
        end
    end
end

"""
    my_add_vec!(n, V, val)

Adds the value `val` to each element of vector `V` of length `n`.
"""
@inline function my_add_vec!(n::Integer, V :: StridedVector{BigFloat}, val :: BigFloat)
    @inbounds begin
        for kk in 1:n
            my_add!(V[kk], V[kk], val)
        end
    end
end

"""
    my_mul_vec!(n, V, val)

Multiplies each element of vector `V` of length `n` with the value `val`.
"""
@inline function my_mul_vec!(n::Integer, V :: StridedVector{BigFloat}, val :: BigFloat)
    @inbounds begin
        for kk in 1:n
            my_mul!(V[kk], V[kk], val)
        end
    end
end

"""
my_vec_setvalue!(n, A, B)

Sets the vector `A` equal to the elements of vector `B`.
"""
@inline function my_vec_setvalue!(n::Integer, A :: StridedVector{BigFloat}, B :: StridedVector{BigFloat})
    @inbounds begin
        for kk in 1:n
            setvalue_BF!(A[kk], B[kk])
        end
    end
end

"""
    my_fma!(w, z, x, y)

Non-allocating fma (`w = z + x*y`) for `BigFloat`.
"""
function my_fma!(w::BigFloat, z::BigFloat, x::BigFloat, y::BigFloat)
    ccall(("mpfr_fma",Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), w, x, y, z, Base.MPFR.MPFRRoundNearest)
end

# Basic arithmetic without promotion
for (fJ, fC) in ((:my_add!,:add), (:my_mul!,:mul))
    @eval begin
        # BigFloat
        function ($fJ)(z::BigFloat, x::BigFloat, y::BigFloat)
            ccall(($(string(:mpfr_,fC)),libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, x, y, Base.MPFR.MPFRRoundNearest)
        end

        # Unsigned Integer
        function ($fJ)(z::BigFloat, x::BigFloat, c::Culong)
            ccall(($(string(:mpfr_,fC,:_ui)), libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Culong, Base.MPFR.MPFRRoundingMode), z, x, c, Base.MPFR.MPFRRoundNearest)
        end
        ($fJ)(z::BigFloat, c::Culong, x::BigFloat) = ($fJ)(z,x,c)

        # Signed Integer
        function ($fJ)(z::BigFloat, x::BigFloat, c::Clong)
            ccall(($(string(:mpfr_,fC,:_si)), libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Clong, Base.MPFR.MPFRRoundingMode), z, x, c, Base.MPFR.MPFRRoundNearest)
        end
        ($fJ)(z::BigFloat, c::Clong, x::BigFloat) = ($fJ)(z,x,c)

        # Float32/Float64
        function ($fJ)(z::BigFloat, x::BigFloat, c::Cdouble)
            ccall(($(string(:mpfr_,fC,:_d)), libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Cdouble, Base.MPFR.MPFRRoundingMode), z, x, c, Base.MPFR.MPFRRoundNearest)
        end
        ($fJ)(z::BigFloat, c::Cdouble, x::BigFloat) = ($fJ)(z,x,c)

        # BigInt
        function ($fJ)(z::BigFloat, x::BigFloat, c::BigInt)
            ccall(($(string(:mpfr_,fC,:_z)), libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigInt}, Base.MPFR.MPFRRoundingMode), z, x, c, Base.MPFR.MPFRRoundNearest)
        end
        ($fJ)(z::BigFloat, c::BigInt, x::BigFloat) = ($fJ)(z,x,c)
    end
end

for (fJ, fC) in ((:my_sub!,:sub), (:my_div!,:div))
    @eval begin
        # BigFloat
        function ($fJ)(z::BigFloat, x::BigFloat, y::BigFloat)
            ccall(($(string(:mpfr_,fC)),libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, x, y, Base.MPFR.MPFRRoundNearest)
        end

        # Unsigned Int
        function ($fJ)(z::BigFloat, x::BigFloat, c::Culong)
            ccall(($(string(:mpfr_,fC,:_ui)), libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Culong, Base.MPFR.MPFRRoundingMode), z, x, c, Base.MPFR.MPFRRoundNearest)
        end
        function ($fJ)(z::BigFloat, c::Culong, x::BigFloat)
            ccall(($(string(:mpfr_,:ui_,fC)), libmpfr), Int32, (Ref{BigFloat}, Culong, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, c, x, Base.MPFR.MPFRRoundNearest)
        end

        # Signed Integer
        function ($fJ)(z::BigFloat, x::BigFloat, c::Clong)
            ccall(($(string(:mpfr_,fC,:_si)), libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Clong, Base.MPFR.MPFRRoundingMode), z, x, c, Base.MPFR.MPFRRoundNearest)
        end
        function ($fJ)(z::BigFloat, c::Clong, x::BigFloat)
            ccall(($(string(:mpfr_,:si_,fC)), libmpfr), Int32, (Ref{BigFloat}, Clong, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, c, x, Base.MPFR.MPFRRoundNearest)
        end

        # Float32/Float64
        function ($fJ)(z::BigFloat, x::BigFloat, c::Cdouble)
            ccall(($(string(:mpfr_,fC,:_d)), libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Cdouble, Base.MPFR.MPFRRoundingMode), z, x, c, Base.MPFR.MPFRRoundNearest)
        end
        function ($fJ)(z::BigFloat, c::Cdouble, x::BigFloat)
            ccall(($(string(:mpfr_,:d_,fC)), libmpfr), Int32, (Ref{BigFloat}, Cdouble, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, c, x, Base.MPFR.MPFRRoundNearest)
        end

        # BigInt
        function ($fJ)(z::BigFloat, x::BigFloat, c::BigInt)
            ccall(($(string(:mpfr_,fC,:_z)), libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Ref{BigInt}, Base.MPFR.MPFRRoundingMode), z, x, c, Base.MPFR.MPFRRoundNearest)
        end
        # no :mpfr_z_div function
    end
end

"""
    neg!(z)

Non-allocating sets `z = -z`.
"""
function neg!(z::BigFloat)
    ccall(("mpfr_neg", Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, z, Base.MPFR.MPFRRoundNearest)
end

"""
    my_abs!(z, x)

Non-allocating absolute value (`z = abs(x)`) for `BigFloat`.
"""
function my_abs!(z::BigFloat, x::BigFloat)
    ccall(("mpfr_abs", Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, x, Base.MPFR.MPFRRoundNearest)
end

"""
    my_max!(z, x, y)

Non-allocating max selection (`z = max(x, y)`) for `BigFloat`.
"""
function my_max!(z::BigFloat, x::BigFloat, y::BigFloat)
    if x >= y
        setvalue_BF!(z, x)
    else
        setvalue_BF!(z, y)
    end
end

"""
    setzero!(z)

Sets the value of `z` equal to 0.
"""
function setzero!(z::BigFloat)
    ccall(("mpfr_set_ui", Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Culong, Base.MPFR.MPFRRoundingMode), z, 0, Base.MPFR.MPFRRoundNearest)
end

"""
    setone!(z)

Sets the value of `z` equal to 1.
"""
function setone!(z::BigFloat)
    ccall(("mpfr_set_ui", Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Culong, Base.MPFR.MPFRRoundingMode), z, 1, Base.MPFR.MPFRRoundNearest)
end

"""
    setvalue_BF!(z, x)

Sets the value of `z` equal to `x` with both `BigFloat`.
"""
function setvalue_BF!(z::BigFloat, x::BigFloat)
    ccall(("mpfr_set", Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, x, Base.MPFR.MPFRRoundNearest)
end

function setvalue_F!(z::BigFloat, x::Float64)
    ccall(("mpfr_set_d", Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Cdouble, Base.MPFR.MPFRRoundingMode), z, x, Base.MPFR.MPFRRoundNearest)
end

"""
    my_dot!(n, out, x, y)

Computes the BigFloat dot product `out = dot(x, y)` for vectors of length `n`
using non-allocating MPFR helpers.
"""
@inline function my_dot!(n::Integer, out::BigFloat, x::StridedVector{BigFloat}, y::StridedVector{BigFloat})
    setzero!(out)
    @inbounds begin
        for kk in 1:n
            my_fma!(out, out, x[kk], y[kk])
        end
    end
    return out
end

"""
    my_sum!(n, out, x)

Computes `out = sum(x)` for a BigFloat vector of length `n` using
non-allocating MPFR helpers.
"""
@inline function my_sum!(n::Integer, out::BigFloat, x::StridedVector{BigFloat})
    setzero!(out)
    @inbounds begin
        for kk in 1:n
            my_add!(out, out, x[kk])
        end
    end
    return out
end


function cospi!(z::BigFloat, x::BigFloat)
    isnan(x) ? setvalue_BF!(z, x) : ccall(("mpfr_cospi", Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, x, Base.MPFR.MPFRRoundNearest)
    isnan(z) && throw(DomainError(x, "NaN result for non-NaN input."))
end

function cos!(z::BigFloat, x::BigFloat)
    isnan(x) ? setvalue_BF!(z, x) : ccall(("mpfr_cos", Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, x, Base.MPFR.MPFRRoundNearest)
    isnan(z) && throw(DomainError(x, "NaN result for non-NaN input."))
end

function csc!(z::BigFloat, x::BigFloat)
    isnan(x) ? setvalue_BF!(z, x) : ccall(("mpfr_csc", Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, x, Base.MPFR.MPFRRoundNearest)
    isnan(z) && throw(DomainError(x, "NaN result for non-NaN input."))
end

function cot!(z::BigFloat, x::BigFloat)
    isnan(x) ? setvalue_BF!(z, x) : ccall(("mpfr_cot", Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode), z, x, Base.MPFR.MPFRRoundNearest)
    isnan(z) && throw(DomainError(x, "NaN result for non-NaN input."))
end

# z = x^y for BigFloat x and integer y
function pow(z::BigFloat, x::BigFloat, y::Clong)
    ccall((:mpfr_pow_si, libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Clong, Base.MPFR.MPFRRoundingMode), z, x, y, Base.MPFR.MPFRRoundNearest)
end


