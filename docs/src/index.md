# ErrorFunctions.jl

```@meta
DocTestSetup = :(using ErrorFunctions)
```

ErrorFunctions.jl computes the error function and related functions in pure Julia:

| function | definition | arguments |
|---|---|---|
| [`erf(x)`](@ref erf) | ``\frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2} \, \mathrm{d}t`` | real, complex |
| [`erf(x, y)`](@ref erf(::Real, ::Real)) | ``\operatorname{erf}(y) - \operatorname{erf}(x)`` | real |
| [`erfc(x)`](@ref erfc) | ``1 - \operatorname{erf}(x)`` | real, complex |
| [`erfcx(x)`](@ref erfcx) | ``e^{x^2} \operatorname{erfc}(x)`` | real, complex |
| [`erfi(x)`](@ref erfi) | ``-i \operatorname{erf}(ix) = \frac{2}{\sqrt{\pi}} \int_0^x e^{t^2} \, \mathrm{d}t`` | real, complex |
| [`dawson(x)`](@ref dawson) | ``e^{-x^2} \int_0^x e^{t^2} \, \mathrm{d}t`` | real, complex |
| [`faddeeva(z)`](@ref faddeeva) | ``e^{-z^2} \operatorname{erfc}(-iz)`` | real, complex |
| [`erfinv(x)`](@ref erfinv), [`erfcinv(x)`](@ref erfcinv) | inverses of ``\operatorname{erf}`` and ``\operatorname{erfc}`` | real |
| [`logerfc(x)`](@ref logerfc), [`logerfcx(x)`](@ref logerfcx) | ``\ln \operatorname{erfc}(x)``, ``\ln \operatorname{erfcx}(x)`` | real |
| [`logerf(x, y)`](@ref logerf) | ``\ln(\operatorname{erf}(y) - \operatorname{erf}(x))`` | real |

Real arguments may be `Float16`, `Float32`, `Float64` or `BigFloat`; integers and other
real numbers are converted with `float`. Complex arguments may be `ComplexF16`,
`ComplexF32` or `ComplexF64`. All functions return `missing` for `missing`.

## Installation

```julia
using Pkg
Pkg.add("ErrorFunctions")
```

## Examples

```jldoctest
julia> erf(0.5)
0.5204998778130465

julia> erf(0.5f0)
0.5204999f0

julia> erf(0.5 + 1im)
1.2048475583142182 + 1.024400881608446im
```

`erfc`, `erfcx`, `dawson` and the two-argument forms are accurate where the direct formula
loses precision:

```jldoctest
julia> 1 - erf(10.0)
0.0

julia> erfc(10.0)
2.0884875837625446e-45

julia> erfcx(30.0)    # exp(900) * erfc(30.0) overflows
0.01879588886141675

julia> erf(6.0) - erf(5.0)
1.5374368445009168e-12

julia> erf(5.0, 6.0)    # correct to all printed digits
1.5374382746913223e-12

julia> log(erfc(30.0))
-Inf

julia> logerfc(30.0)
-903.9741171106439
```

The inverse functions are accurate far into the tails:

```jldoctest
julia> erfinv(0.5)
0.4769362762044699

julia> erfcinv(1e-300)
26.209469960516124
```

`BigFloat` arguments are computed at the current precision:

```jldoctest
julia> setprecision(BigFloat, 128) do
           erf(big(1) / 2)
       end
0.5204998778130465376827466538919645287364
```

## Automatic differentiation

Loading [ChainRulesCore](https://github.com/JuliaDiff/ChainRulesCore.jl) activates a
package extension with derivative rules for all functions except `logerf`, for use with
ChainRules-based tools such as [Zygote](https://github.com/FluxML/Zygote.jl).
Dual-number types such as ForwardDiff's `Dual` are not supported: a `Dual` argument
throws a `MethodError`.

## GPUs

Except for `BigFloat` arguments, the functions make no calls into C libraries, so they can
be used inside GPU kernels without device-specific replacements. The complex functions
compute in `ComplexF64` regardless of the argument type, so they need a device with
`Float64` support. See [Accuracy](@ref) for how device math libraries affect the results.
