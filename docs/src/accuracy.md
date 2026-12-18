# Accuracy

Errors are given in units in the last place (ulp) of the correctly rounded result,
measured against `BigFloat` references.

## Real arguments

Maximum error in ulp:

| | `Float32`, x ≥ 0 | `Float32`, x < 0 | `Float64`, x ≥ 0 | `Float64`, x < 0 |
|---|---|---|---|---|
| `erf` | 1.15 | 1.15 | 0.80 | 0.80 |
| `erfc` | 0.83 | 0.78 | 2.63 | 0.83 |
| `erfcx` | 1.54 | 1.94 | 1.35 | 1.92 |
| `erfi` | 0.85 | 0.85 | 0.75 | 0.75 |
| `dawson` | 0.79 | 0.79 | 0.69 | 0.69 |

| | `Float32` | `Float64` |
|---|---|---|
| `erfinv` | 1.17 | 1.18 |
| `erfcinv` | 1.23 | 1.23 |

`Float32` values are from all inputs. `Float64` values are the largest seen in about 10⁶
random samples per function, so the true maxima may be somewhat higher; the samples for
the inverses include arguments close to ±1 (`erfinv`) and to 0 and 2 (`erfcinv`),
subnormal ones included. `Float16` arguments are computed in `Float32` and rounded.

For `BigFloat`, `erf` and `erfc` call [MPFR](https://www.mpfr.org/), which rounds
correctly. `erfinv` and `erfcinv` are within 0.5 ulp in tests from 24 to 1000 bits of
precision.

## Complex arguments

For `ComplexF64` arguments, the normwise relative error ``|f(z) - \hat f(z)| / |f(z)|``
was at most 4 eps for `faddeeva`, and at most 5.2 eps for the other functions except where
they are ill-conditioned, in 2·10⁴ random samples. Near the zeros of the functions and
where they cancel, the error stays below 4 eps plus 1/8 of the condition number
``|z f'(z) / f(z)|``.

Near the real axis, each component of the result has an error of at most 9 ulp, except for
the imaginary part of `dawson` near ``|x| = 0.924``, where its derivative vanishes.

`ComplexF32` and `ComplexF16` arguments are computed in `ComplexF64` and rounded.

## GPUs

Inside GPU kernels, elementary functions such as `exp`, `expm1`, `log` and `sin` use the
device's implementations, so the errors can differ from those above. For example, `erfcx`
for ``x < 0`` uses `expm1`, and the tails of `erfinv` and `erfcinv` use `log`. With
OpenCL.jl on the [pocl](https://portablecl.org/) CPU device, results are within about 1 ulp
of those on the host.
