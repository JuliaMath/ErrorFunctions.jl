# ErrorFunctions.jl

[![CI](https://github.com/JuliaMath/ErrorFunctions.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaMath/ErrorFunctions.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![codecov](https://codecov.io/gh/JuliaMath/ErrorFunctions.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaMath/ErrorFunctions.jl)
[![docs: stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaMath.github.io/ErrorFunctions.jl/stable)
[![docs: dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaMath.github.io/ErrorFunctions.jl/dev)

Pure-Julia implementations of the error function and related functions:

| function | definition |
|---|---|
| `erf(x)` | (2/√π) ∫₀ˣ exp(−t²) dt |
| `erf(x, y)` | `erf(y) - erf(x)`, computed accurately |
| `erfc(x)` | `1 - erf(x)` |
| `erfcx(x)` | `exp(x^2) * erfc(x)` |
| `erfi(x)` | (2/√π) ∫₀ˣ exp(t²) dt |
| `dawson(x)` | exp(−x²) ∫₀ˣ exp(t²) dt |
| `faddeeva(z)` | `exp(-z^2) * erfc(-im*z)` |
| `erfinv(x)`, `erfcinv(x)` | inverses of `erf` and `erfc` |
| `logerfc(x)`, `logerfcx(x)` | `log(erfc(x))`, `log(erfcx(x))` |
| `logerf(x, y)` | `log(erf(x, y))` |

Methods are provided for `Float16`, `Float32`, `Float64` and `BigFloat`. `erf`, `erfc`,
`erfcx`, `erfi`, `dawson` and `faddeeva` also accept complex arguments of these
precisions; the complex methods use the modified trapezoidal rules of
[Al Azah & Chandler-Wilde](https://arxiv.org/abs/2010.05659), with parts derived from the
Faddeeva Package of S. G. Johnson. All methods except those for `BigFloat` also work on GPUs.

Package extensions provide derivative rules for
[ChainRulesCore](https://github.com/JuliaDiff/ChainRulesCore.jl) (e.g.
[Zygote](https://github.com/FluxML/Zygote.jl)),
[ForwardDiff](https://github.com/JuliaDiff/ForwardDiff.jl),
[EnzymeCore](https://github.com/EnzymeAD/Enzyme.jl) and
[Mooncake](https://github.com/chalk-lab/Mooncake.jl).

## Installation

```julia
using Pkg
Pkg.add("ErrorFunctions")
```

## Example

```julia
julia> using ErrorFunctions

julia> erfc(10.0)            # 1 - erf(10.0) == 0.0
2.0884875837625446e-45

julia> erf(5.0, 6.0)         # erf(6.0) - erf(5.0) == 1.5374368445009168e-12
1.5374382746913223e-12

julia> erf(0.5 + 1im)
1.2048475583142182 + 1.024400881608446im

julia> erfcinv(1e-300)
26.209469960516124
```

## Accuracy

For real `Float32` and `Float64` arguments, the maximum errors of `erf`, `erfc`, `erfcx`,
`erfi`, `dawson`, `erfinv` and `erfcinv` range from 0.70 to 1.97 ulp, depending on the
function and type. For `ComplexF64` arguments, the normwise relative error
is at most about 5 eps where the functions are well-conditioned. See the
[documentation](https://JuliaMath.github.io/ErrorFunctions.jl/stable/accuracy/) for
details.
