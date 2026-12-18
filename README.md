# ErrorFunctions.jl

Pure-Julia implementations of the error function and related functions for real
arguments:

| function | definition |
|---|---|
| `erf(x)` | (2/√π) ∫₀ˣ exp(−t²) dt |
| `erf(x, y)` | `erf(y) - erf(x)`, computed accurately |
| `erfc(x)` | `1 - erf(x)` |
| `erfcx(x)` | `exp(x^2) * erfc(x)` |
| `erfi(x)` | (2/√π) ∫₀ˣ exp(t²) dt |
| `dawson(x)` | exp(−x²) ∫₀ˣ exp(t²) dt |
| `erfinv(x)`, `erfcinv(x)` | inverses of `erf` and `erfc` |
| `logerfc(x)`, `logerfcx(x)` | `log(erfc(x))`, `log(erfcx(x))` |
| `logerf(x, y)` | `log(erf(x, y))` |

Methods are provided for `Float16`, `Float32`, `Float64` and `BigFloat`. The
`Float16`/`Float32`/`Float64` methods make no calls into C libraries, so they can be
compiled for GPUs and used with automatic differentiation tools that trace Julia code.
ChainRules are provided through a package extension.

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
