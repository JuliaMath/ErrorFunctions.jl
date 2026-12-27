# Accuracy

Errors are given in units in the last place (ulp) of the correctly rounded result.
`Float64` and complex results are compared with `BigFloat` references; `Float32` results
are compared with `Float64` references, whose errors are negligible at `Float32`
precision.

## Real arguments

Maximum error in ulp:

| | `Float32`, x ≥ 0 | `Float32`, x < 0 | `Float64`, x ≥ 0 | `Float64`, x < 0 |
|---|---|---|---|---|
| `erf` | 0.70 | 0.70 | 0.79 | 0.79 |
| `erfc` | 0.76 | 0.76 | 0.92 | 0.76 |
| `erfcx` | 1.53 | 1.93 | 1.35 | 1.95 |
| `erfi` | 0.85 | 0.85 | 0.72 | 0.74 |
| `dawson` | 0.79 | 0.79 | 0.74 | 0.75 |
| `logerfc` | 2.50 | 1.64 | 2.46 | 1.56 |
| `logerfcx` | 4.36 | 1.59 | 3.87 | 1.59 |

| | `Float32` | `Float64` |
|---|---|---|
| `erfinv` | 1.17 | 1.27 |
| `erfcinv` | 1.23 | 1.24 |

`Float32` values are from all inputs. `Float64` values are the largest seen in more than
10⁷ random samples per function (8·10⁵ per sign for `logerfc` and `logerfcx`), so the
true maxima may be somewhat higher; the samples for the inverses include arguments close
to ±1 (`erfinv`) and to 0 and 2 (`erfcinv`), subnormal ones included, and 4·10⁶ more in
the ranges where their largest errors occur. `Float16` arguments are computed in
`Float32` and rounded.

For `BigFloat`, `erf` and `erfc` round correctly. They call
[MPFR](https://www.mpfr.org/), except `erfc` for large ``x``. `erfinv` and `erfcinv` were within 0.5 ulp in checks at 24 to 1000 bits of
precision.

## Complex arguments

For `ComplexF64` arguments, accuracy was measured in random samples, and in the regions
where a search over `ComplexF32` arguments found the largest errors, by the
normwise relative error ``|f(z) - \hat f(z)| / |f(z)|``. Where the condition number
``\kappa = |z f'(z) / f(z)|`` is at most 4, the error was at most 4 eps for all six
functions. The tests check that the error is at most ``3 + \kappa`` eps everywhere, also at
the zeros of the functions. This is what a backward stable algorithm achieves: the result
is within 3 eps of the exact value at a point within ``|z|`` eps of ``z``.

Near the real axis (``10^{-25} \le |y| \le 0.1`` and ``10^{-3} \le |x| \le 32`` for
``z = x + iy``), each component of the result has an error of at most about 10 ulp (for
`erfi` near ``|x| = 1.6``), except where that component is itself ill-conditioned: the
imaginary part of `dawson` for ``0.8 < |x| < 1.1``, around the zero of its derivative at
``|x| = 0.924``, and the real part of `faddeeva` for ``y < 0``, where it is the difference
of two nearly equal terms.

For `ComplexF32` arguments, the errors are similar in units of the `Float32` precision. In
3·10⁷ random samples per function with ``|x|, |y| < 7``, compared with the `ComplexF64`
results, the normwise relative error was at most 4 eps where ``\kappa \le 4``. `ComplexF16`
arguments are computed in `ComplexF32` and rounded.

`Complex{BigFloat}` results are computed with guard bits. In tests at 24 to 1000 bits of
precision, the normwise relative error was at most 1 eps, except close to a zero of the
function. There, ``\kappa`` is large and the error was at most ``3 + \kappa`` eps, the same
limit as for `ComplexF64`.

These limits are for the result as a whole. If one component is much smaller than the
other, its own relative error can be larger. If both components of ``z`` exceed about
``2^{64}``, there are not enough guard bits to compute the phase of ``e^{-z^2}``, and
results that depend on it are not accurate.

## GPUs

Inside GPU kernels, elementary functions such as `exp`, `expm1`, `log` and `sin` use the
device's implementations, so the errors can differ from those above. For example, `erfcx`
for ``x < 0`` uses `expm1`, and the tails of `erfinv` and `erfcinv` use `log`. With
OpenCL.jl on the [pocl](https://portablecl.org/) CPU device, the real-argument results of
`erf`, `erfc`, `erfcx`, `erfi`, `dawson`, `erfinv` and `erfcinv` differ from those on the
host by at most 3 ulp on a grid of inputs, and their maximum errors on that grid are at
most 0.25 ulp larger than on the host.

For `ComplexF32` arguments, the maximum normwise errors of the six complex functions in
2·10⁴ random samples, ill-conditioned ones included, were 3.3 to 7.1 eps on pocl, about the
same as on the host, and 4.5 to 10.5 eps on an Intel Arc B390 with oneAPI.jl. For
`ComplexF64` arguments, the results differed from those on the host by at most 7.4 eps on
pocl and 16.5 eps on the Arc B390.
