# ErrorFunctions.jl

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
`erfcx`, `erfi`, `dawson` and `faddeeva` also accept `Complex{Float16}`,
`Complex{Float32}` and `Complex{Float64}`; the complex methods derive from the Faddeeva
Package of S. G. Johnson. Except for `BigFloat`, the methods make no calls into C
libraries, so they can be compiled for GPUs and used with automatic differentiation tools
that trace Julia code. ChainRules are provided through a package extension.

## Accuracy

Maximum error in units of the last place:

| | `Float32`, x ≥ 0 | `Float32`, x < 0 | `Float64`, x ≥ 0 | `Float64`, x < 0 |
|---|---|---|---|---|
| `erf` | 1.15 | 1.15 | 0.80 | 0.80 |
| `erfc` | 0.83 | 0.78 | 2.63 | 0.83 |
| `erfcx` | 1.54 | 1.94 | 1.35 | 1.92 |
| `erfi` | 0.85 | 0.85 | 0.75 | 0.75 |
| `dawson` | 0.79 | 0.79 | 0.69 | 0.69 |

`Float32` values are from all inputs; `Float64` values are the largest seen in 10⁶
random samples, so the true maxima may be somewhat higher. The `x < 0` branch of
`erfcx` uses `expm1`, and on GPUs its accuracy depends on the device's `expm1`.

For complex arguments, the normwise relative error |f(z) − f̂(z)|/|f(z)| was at most
4 eps for `faddeeva`, and at most 5.2 eps for the other functions except where they are
ill-conditioned, in 2·10⁴ random samples of `ComplexF64` arguments. Near the zeros of the
functions and where they cancel, the error stays below 4 eps plus 1/8 of the condition
number |z f′(z)/f(z)|. Near the real axis, each component of the result has an error of
at most 9 ulp, except for the imaginary part of `dawson` near |x| = 0.924, where its
derivative vanishes. `ComplexF32` and `ComplexF16` arguments are computed in `ComplexF64`
and rounded, so on GPUs the complex methods require `Float64` support.
