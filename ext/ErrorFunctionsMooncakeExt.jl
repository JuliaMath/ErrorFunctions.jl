module ErrorFunctionsMooncakeExt

using Base: IEEEFloat
import ErrorFunctions
using ErrorFunctions: erf, erfc, erfcx, erfi, dawson, faddeeva, erfinv, erfcinv, logerfc,
    logerfcx, logerf
import Mooncake
using Mooncake: DefaultCtx, FloatOrComplex

@static if isdefined(Mooncake, Symbol("@from_chainrules"))
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(erf),FloatOrComplex}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(erf),IEEEFloat,IEEEFloat}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(erfc),FloatOrComplex}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(erfcx),FloatOrComplex}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(erfi),FloatOrComplex}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(dawson),FloatOrComplex}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(faddeeva),FloatOrComplex}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(erfinv),IEEEFloat}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(erfcinv),IEEEFloat}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(logerfc),IEEEFloat}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(logerfcx),IEEEFloat}
    Mooncake.@from_chainrules DefaultCtx Tuple{typeof(logerf),IEEEFloat,IEEEFloat}
else
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(erf),FloatOrComplex}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(erf),IEEEFloat,IEEEFloat}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(erfc),FloatOrComplex}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(erfcx),FloatOrComplex}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(erfi),FloatOrComplex}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(dawson),FloatOrComplex}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(faddeeva),FloatOrComplex}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(erfinv),IEEEFloat}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(erfcinv),IEEEFloat}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(logerfc),IEEEFloat}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(logerfcx),IEEEFloat}
    Mooncake.@from_rrule DefaultCtx Tuple{typeof(logerf),IEEEFloat,IEEEFloat}
end

@static if isdefined(Mooncake, :Nfwd)
    using ErrorFunctions: _deriv1, _deriv2, _deriv2_x, _deriv2_y
    using Mooncake.Nfwd: NDual, ndual_partials, ndual_value

    @inline _scale_ndual(dy::T, p::NTuple{N,T}) where {T<:IEEEFloat,N} =
        ntuple(k -> ifelse(iszero(p[k]), zero(T), dy * p[k]), Val(N))

    @inline function _unary_ndual(f::F, x::NDual{T,N}) where {F,T<:IEEEFloat,N}
        v = ndual_value(x)
        y = f(v)
        return NDual{T,N}(y, _scale_ndual(_deriv1(f, v, y), ndual_partials(x)))
    end

    @inline function _complex_ndual(f::F, z::Complex{NDual{T,N}}) where {F,T<:IEEEFloat,N}
        re_d, im_d = reim(z)
        z0 = Complex(ndual_value(re_d), ndual_value(im_d))
        w = f(z0)
        dw = _deriv1(f, z0, w)
        re_w, im_w = reim(w)
        re_dw, im_dw = reim(dw)
        px, py = ndual_partials(re_d), ndual_partials(im_d)
        px_re, py_im = _scale_ndual(re_dw, px), _scale_ndual(im_dw, py)
        px_im, py_re = _scale_ndual(im_dw, px), _scale_ndual(re_dw, py)
        re_p = ntuple(k -> px_re[k] - py_im[k], Val(N))
        im_p = ntuple(k -> px_im[k] + py_re[k], Val(N))
        return Complex(NDual{T,N}(re_w, re_p), NDual{T,N}(im_w, im_p))
    end

    @inline function _binary_ndual_xy(f::F, x::NDual{T,N}, y::NDual{T,N}) where {F,T<:IEEEFloat,N}
        xv, yv = ndual_value(x), ndual_value(y)
        dx, dy = _deriv2(f, xv, yv)
        px = _scale_ndual(dx, ndual_partials(x))
        py = _scale_ndual(dy, ndual_partials(y))
        return NDual{T,N}(f(xv, yv), ntuple(k -> px[k] + py[k], Val(N)))
    end

    @inline function _binary_ndual_promote(f::F, x::NDual{S,N}, y::NDual{T,N}) where {F,S<:IEEEFloat,T<:IEEEFloat,N}
        R = promote_type(S, T)
        xr = NDual{R,N}(R(ndual_value(x)), R.(ndual_partials(x)))
        yr = NDual{R,N}(R(ndual_value(y)), R.(ndual_partials(y)))
        return _binary_ndual_xy(f, xr, yr)
    end

    @inline function _binary_ndual_x(f::F, x::NDual{T,N}, y::Real) where {F,T<:IEEEFloat,N}
        R = float(promote_type(T, typeof(y)))
        xv, yv = R(ndual_value(x)), R(y)
        dx = _deriv2_x(f, xv, yv)
        return NDual{R,N}(f(xv, yv), _scale_ndual(dx, R.(ndual_partials(x))))
    end

    @inline function _binary_ndual_y(f::F, x::Real, y::NDual{T,N}) where {F,T<:IEEEFloat,N}
        R = float(promote_type(typeof(x), T))
        xv, yv = R(x), R(ndual_value(y))
        dy = _deriv2_y(f, xv, yv)
        return NDual{R,N}(f(xv, yv), _scale_ndual(dy, R.(ndual_partials(y))))
    end

    ErrorFunctions.erf(x::NDual{T,N}) where {T<:IEEEFloat,N} = _unary_ndual(erf, x)
    ErrorFunctions.erfc(x::NDual{T,N}) where {T<:IEEEFloat,N} = _unary_ndual(erfc, x)
    ErrorFunctions.erfcx(x::NDual{T,N}) where {T<:IEEEFloat,N} = _unary_ndual(erfcx, x)
    ErrorFunctions.erfi(x::NDual{T,N}) where {T<:IEEEFloat,N} = _unary_ndual(erfi, x)
    ErrorFunctions.dawson(x::NDual{T,N}) where {T<:IEEEFloat,N} = _unary_ndual(dawson, x)
    ErrorFunctions.erfinv(x::NDual{T,N}) where {T<:IEEEFloat,N} = _unary_ndual(erfinv, x)
    ErrorFunctions.erfcinv(x::NDual{T,N}) where {T<:IEEEFloat,N} = _unary_ndual(erfcinv, x)
    ErrorFunctions.logerfc(x::NDual{T,N}) where {T<:IEEEFloat,N} = _unary_ndual(logerfc, x)
    ErrorFunctions.logerfcx(x::NDual{T,N}) where {T<:IEEEFloat,N} = _unary_ndual(logerfcx, x)

    ErrorFunctions.erf(z::Complex{NDual{T,N}}) where {T<:IEEEFloat,N} = _complex_ndual(erf, z)
    ErrorFunctions.erfc(z::Complex{NDual{T,N}}) where {T<:IEEEFloat,N} = _complex_ndual(erfc, z)
    ErrorFunctions.erfcx(z::Complex{NDual{T,N}}) where {T<:IEEEFloat,N} = _complex_ndual(erfcx, z)
    ErrorFunctions.erfi(z::Complex{NDual{T,N}}) where {T<:IEEEFloat,N} = _complex_ndual(erfi, z)
    ErrorFunctions.dawson(z::Complex{NDual{T,N}}) where {T<:IEEEFloat,N} = _complex_ndual(dawson, z)
    ErrorFunctions.faddeeva(z::Complex{NDual{T,N}}) where {T<:IEEEFloat,N} = _complex_ndual(faddeeva, z)

    ErrorFunctions.erf(x::NDual{T,N}, y::NDual{T,N}) where {T<:IEEEFloat,N} = _binary_ndual_xy(erf, x, y)
    ErrorFunctions.erf(x::NDual{S,N}, y::NDual{T,N}) where {S<:IEEEFloat,T<:IEEEFloat,N} = _binary_ndual_promote(erf, x, y)
    ErrorFunctions.erf(::NDual, ::NDual) = throw(DimensionMismatch("NDual partial widths must match"))
    ErrorFunctions.erf(x::NDual{T,N}, y::Real) where {T<:IEEEFloat,N} = _binary_ndual_x(erf, x, y)
    ErrorFunctions.erf(x::Real, y::NDual{T,N}) where {T<:IEEEFloat,N} = _binary_ndual_y(erf, x, y)

    ErrorFunctions.logerf(x::NDual{T,N}, y::NDual{T,N}) where {T<:IEEEFloat,N} = _binary_ndual_xy(logerf, x, y)
    ErrorFunctions.logerf(x::NDual{S,N}, y::NDual{T,N}) where {S<:IEEEFloat,T<:IEEEFloat,N} = _binary_ndual_promote(logerf, x, y)
    ErrorFunctions.logerf(::NDual, ::NDual) = throw(DimensionMismatch("NDual partial widths must match"))
    ErrorFunctions.logerf(x::NDual{T,N}, y::Real) where {T<:IEEEFloat,N} = _binary_ndual_x(logerf, x, y)
    ErrorFunctions.logerf(x::Real, y::NDual{T,N}) where {T<:IEEEFloat,N} = _binary_ndual_y(logerf, x, y)
end

end # module
