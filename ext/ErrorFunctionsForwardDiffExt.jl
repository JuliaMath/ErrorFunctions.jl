module ErrorFunctionsForwardDiffExt

import ErrorFunctions
using ErrorFunctions: erf, erfc, erfcx, erfi, dawson, faddeeva, erfinv, erfcinv, logerfc,
    logerfcx, logerf, _deriv1, _deriv2, _deriv2_x, _deriv2_y
import ErrorFunctions: _dawson_deriv, _erfcx_deriv, _expmsq
import ForwardDiff
using ForwardDiff: Dual, Partials

# ForwardDiff 0.10 tests only the value of a Dual for zero, ignoring nested partials.
@inline _zero_partial(t) = iszero(t)
@inline _zero_partial(t::Dual) =
    _zero_partial(ForwardDiff.value(t)) && all(_zero_partial, ForwardDiff.partials(t))

# Only suppress 0 * Inf or 0 * NaN. A finite product can carry a derivative even at t = 0.
@inline _mul_partial(dy::A, t::B) where {A,B} =
    !isfinite(dy) && _zero_partial(t) ? zero(promote_type(A, B)) : dy * t
@inline _scale_partials(dy, p::Partials{N}) where {N} =
    Partials(ntuple(i -> _mul_partial(dy, p[i]), Val(N)))
@inline _scale_partials(dy::A, ::Partials{0,B}) where {A,B} =
    Partials{0,promote_type(A, B)}(())

# Route higher-order Duals through the cancellation-free Float32/Float64 tail kernels.
_poly_float(::Type) = nothing
_poly_float(::Type{Float16}) = Float32
_poly_float(::Type{Float32}) = Float32
_poly_float(::Type{Float64}) = Float64
_poly_float(::Type{Dual{T,V,N}}) where {T,V,N} = _poly_float(V)

function _erfcx_deriv(x::D, E::D) where {D<:Dual}
    F = _poly_float(D)
    F === nothing && return invoke(_erfcx_deriv, Tuple{Number,Any}, x, E)
    DF = promote_type(D, F)
    return convert(D, _erfcx_deriv(convert(DF, x), convert(DF, E), F))
end

function _dawson_deriv(x::D, y::D) where {D<:Dual}
    F = _poly_float(D)
    F === nothing && return invoke(_dawson_deriv, Tuple{Number,Any}, x, y)
    DF = promote_type(D, F)
    return convert(D, _dawson_deriv(convert(DF, x), convert(DF, y), F))
end

@inline function _unary_dual(f::F, d::Dual{T}) where {F,T}
    x = ForwardDiff.value(d)
    y = f(x)
    return Dual{T}(y, _scale_partials(_deriv1(f, x, y), ForwardDiff.partials(d)))
end

@inline function _complex_dual(f::F, z::Complex{Dual{T,V,N}}) where {F,T,V,N}
    re_d, im_d = reim(z)
    z0 = Complex(ForwardDiff.value(re_d), ForwardDiff.value(im_d))
    w = f(z0)
    dw = _deriv1(f, z0, w)
    re_w, im_w = reim(w)
    re_dw, im_dw = reim(dw)
    px, py = ForwardDiff.partials(re_d), ForwardDiff.partials(im_d)
    re_p = _scale_partials(re_dw, px) - _scale_partials(im_dw, py)
    im_p = _scale_partials(im_dw, px) + _scale_partials(re_dw, py)
    return Complex(Dual{T}(re_w, re_p), Dual{T}(im_w, im_p))
end

@inline function _binary_dual_xy(f::F, x::Dual{T}, y::Dual{T}) where {F,T}
    vx, vy = ForwardDiff.value(x), ForwardDiff.value(y)
    val = f(vx, vy)
    dx, dy = _deriv2(f, vx, vy)
    px = _scale_partials(dx, ForwardDiff.partials(x))
    py = _scale_partials(dy, ForwardDiff.partials(y))
    return Dual{T}(val, px + py)
end

@inline function _binary_dual_x(f::F, x::Dual{T}, y) where {F,T}
    vx = ForwardDiff.value(x)
    val = f(vx, y)
    dx = _deriv2_x(f, vx, y)
    return Dual{T}(val, _scale_partials(dx, ForwardDiff.partials(x)))
end

@inline function _binary_dual_y(f::F, x, y::Dual{T}) where {F,T}
    vy = ForwardDiff.value(y)
    val = f(x, vy)
    dy = _deriv2_y(f, x, vy)
    return Dual{T}(val, _scale_partials(dy, ForwardDiff.partials(y)))
end

@inline function _binary_dual_mixed(f::F, x::Dual{Tx}, y::Dual{Ty}) where {F,Tx,Ty}
    ForwardDiff.:≺(Ty, Tx) && return _binary_dual_x(f, x, y)
    return _binary_dual_y(f, ForwardDiff.value(Ty, x), y)
end

ErrorFunctions.erf(d::Dual) = _unary_dual(erf, d)
ErrorFunctions.erfc(d::Dual) = _unary_dual(erfc, d)
ErrorFunctions.erfcx(d::Dual) = _unary_dual(erfcx, d)
ErrorFunctions.erfi(d::Dual) = _unary_dual(erfi, d)
ErrorFunctions.dawson(d::Dual) = _unary_dual(dawson, d)
ErrorFunctions.erfinv(d::Dual) = _unary_dual(erfinv, d)
ErrorFunctions.erfcinv(d::Dual) = _unary_dual(erfcinv, d)
ErrorFunctions.logerfc(d::Dual) = _unary_dual(logerfc, d)
ErrorFunctions.logerfcx(d::Dual) = _unary_dual(logerfcx, d)

_expmsq(z::Complex{<:Dual}) = _complex_dual(_expmsq, z)
ErrorFunctions.erf(z::Complex{Dual{T,V,N}}) where {T,V,N} = _complex_dual(erf, z)
ErrorFunctions.erfc(z::Complex{Dual{T,V,N}}) where {T,V,N} = _complex_dual(erfc, z)
ErrorFunctions.erfcx(z::Complex{Dual{T,V,N}}) where {T,V,N} = _complex_dual(erfcx, z)
ErrorFunctions.erfi(z::Complex{Dual{T,V,N}}) where {T,V,N} = _complex_dual(erfi, z)
ErrorFunctions.dawson(z::Complex{Dual{T,V,N}}) where {T,V,N} = _complex_dual(dawson, z)
ErrorFunctions.faddeeva(z::Complex{Dual{T,V,N}}) where {T,V,N} = _complex_dual(faddeeva, z)

ErrorFunctions.erf(x::Dual{T}, y::Dual{T}) where {T} = _binary_dual_xy(erf, x, y)
ErrorFunctions.erf(x::Dual{T}, y::Real) where {T} = _binary_dual_x(erf, x, y)
ErrorFunctions.erf(x::Real, y::Dual{T}) where {T} = _binary_dual_y(erf, x, y)
ErrorFunctions.erf(x::Dual{Tx}, y::Dual{Ty}) where {Tx,Ty} = _binary_dual_mixed(erf, x, y)

ErrorFunctions.logerf(x::Dual{T}, y::Dual{T}) where {T} = _binary_dual_xy(logerf, x, y)
ErrorFunctions.logerf(x::Dual{T}, y::Real) where {T} = _binary_dual_x(logerf, x, y)
ErrorFunctions.logerf(x::Real, y::Dual{T}) where {T} = _binary_dual_y(logerf, x, y)
ErrorFunctions.logerf(x::Dual{Tx}, y::Dual{Ty}) where {Tx,Ty} = _binary_dual_mixed(logerf, x, y)

end # module
