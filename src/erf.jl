@doc raw"""
    erf(x)

Compute the error function of ``x``, defined by

```math
\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x \exp(-t^2) \; \mathrm{d}t
\quad \text{for} \quad x \in \mathbb{C} \, .
```

External links:
[DLMF 7.2.1](https://dlmf.nist.gov/7.2.1),
[Wikipedia](https://en.wikipedia.org/wiki/Error_function).

See also:
[`erfc(x)`](@ref erfc), [`erfcx(x)`](@ref erfcx),
[`erfinv(x)`](@ref erfinv), [`erfcinv(x)`](@ref erfcinv).

# Extended help

## Implementation
- `Float16`: computed in `Float32`.
- `Float32`: polynomial approximations of erf and erfc on four intervals.
- `Float64`: a translation of
  [ARM optimized-routines `erf.c`](https://github.com/ARM-software/optimized-routines/blob/master/math/erf.c)
  (MIT OR Apache-2.0 WITH LLVM-exception).
- `BigFloat`: [MPFR](https://www.mpfr.org/).
- `Complex`: power series near the origin, otherwise as for [`faddeeva`](@ref);
  `ComplexF16` and `ComplexF32` are computed in `ComplexF64`.
"""
erf(x::Number) = _erf(float(x))

# Rational and polynomial approximations on six intervals.
# Highest measured error is 0.80 ulp, at x = 0.827964.
function _erf(x::Float64)
    # top 16 bits, without the sign bit
    ia = (reinterpret(UInt64, x) >> 48) % UInt16 & 0x7fff

    if ia < 0x3feb
        # |x| < 0.84375
        x2 = x * x
        if ia < 0x3fe0
            # |x| < 0.5
            # Minimax approximation of erf of the form x*P(x^2) approximately on [0, 0.5]
            PA = (0.12837916709551256, -0.3761263890318287, 0.11283791670896592,
                  -0.026866170630075903, 0.005223977428649761, -0.0008548312229989974,
                  0.00012054654502151287, -1.4906315067498891e-5, 1.6126444349070824e-6,
                  -1.3074259056679966e-7)
            return fma(x, @inline(evalpoly(x2, PA)), x)  # the fma is required for accuracy
        else
            # 0.5 <= |x| < 0.84375
            # Rational approximation on [0x1p-28, 0.84375]
            NA = (0x1.06eba8214db68p-3, -0x1.4cd7d691cb913p-2, -0x1.d2a51dbd7194fp-6,
                  -0x1.7a291236668e4p-8, -0x1.8ead6120016acp-16)
            DA = (1, 0x1.97779cddadc09p-2, 0x1.0a54c5536cebap-4, 0x1.4d022c4d36b0fp-8,
                  0x1.15dc9221c1a1p-13, -0x1.09c4342a2612p-18)
            return fma(@inline(evalpoly(x2, NA)) / @inline(evalpoly(x2, DA)), x, x)
        end
    elseif ia < 0x3ff4
        # 0.84375 <= |x| < 1.25
        # Rational approximation on [0.84375, 1.25]
        NB = (-0x1.359b8bef77538p-9, 0x1.a8d00ad92b34dp-2, -0x1.7d240fbb8c3f1p-2,
              0x1.45fca805120e4p-2, -0x1.c63983d3e28ecp-4, 0x1.22a36599795ebp-5,
              -0x1.1bf380a96073fp-9)
        DB = (1, 0x1.b3e6618eee323p-4, 0x1.14af092eb6f33p-1, 0x1.2635cd99fe9a7p-4,
              0x1.02660e763351fp-3, 0x1.bedc26b51dd1cp-7, 0x1.88b545735151dp-7)
        C = 0x1.b0ac16p-1
        a = abs(x) - 1.0
        return copysign(C + @inline(evalpoly(a, NB)) / @inline(evalpoly(a, DB)), x)
    elseif ia < 0x4000
        # 1.25 <= |x| < 2.0
        a = abs(x) - 1.25
        # erfc on [1.25, 2]: Sollya::remez(erfc(x+1.25), 15, [0; 0.75], 1, 1e-16)
        PC = (0x1.3bcd133aa0ffcp-4, -0x1.e4652fadcb702p-3, 0x1.2ebf3dcca0446p-2,
              -0x1.571d01c62d66p-3, 0x1.93a9a8f5b3413p-8, 0x1.8281cbcc2cd52p-5,
              -0x1.5cffd86b4de16p-6, -0x1.db4ccf595053ep-9, 0x1.757cbf8684edap-8,
              -0x1.ce7dfd2a9e56ap-11, -0x1.99ee3bc5a3263p-11, 0x1.3c57cf9213f5fp-12,
              0x1.60692996bf254p-14, -0x1.6e44cb7c1fa2ap-14, 0x1.9d4484ac482b2p-16,
              -0x1.578c9e375d37p-19)
        return copysign(1.0 - @inline(evalpoly(a, PC)), x)
    elseif ia < 0x400a
        # 2 <= |x| < 3.25
        a = fma(0.5, abs(x), -1.0)
        # erfc on [2, 3.25]: Sollya::remez(erfc(2x+2), 17, [0; 0.625], 1, 1e-16)
        PD = (0x1.328f5ec350e5p-8, -0x1.529b9e8cf8e99p-5, 0x1.529b9e8cd9e71p-3,
              -0x1.8b0ae3a023bf2p-2, 0x1.1a2c592599d82p-1, -0x1.ace732477e494p-2,
              -0x1.e1a06a27920ffp-6, 0x1.bae92a6d27af6p-2, -0x1.a15470fcf5ce7p-2,
              0x1.bafe45d18e213p-6, 0x1.0d950680d199ap-2, -0x1.8c9481e8f22e3p-3,
              -0x1.158450ed5c899p-4, 0x1.c01f2973b44p-3, -0x1.73ed2827546a7p-3,
              0x1.47733687d1ff7p-4, -0x1.2dec70d00b8e1p-6, 0x1.a947ab83cd4fp-10)
        return copysign(1.0 - @inline(evalpoly(a, PD)), x)
    elseif ia < 0x4012
        # 3.25 <= |x| < 4.5
        a = abs(x) - 3.25
        # Sollya::remez(erfc(x+3.25), 15, [0; 1.25], 1, 1e-32)
        PE = (4.302779463707753e-6, -2.9189025396754986e-5, 9.486433337913454e-5,
              -0.00019580973528519273, 0.00028656966098267845, -0.0003137999213284758,
              0.00026354316698539023, -0.00017004596013480086, 8.179009099315484e-5,
              -2.6177001557562883e-5, 2.6667235974837568e-6, 2.5840073872012914e-6,
              -1.7970865794807476e-6, 6.040008157462737e-7, -1.1384065360475506e-7,
              9.657905491660664e-9)
        return copysign(1.0 - @inline(evalpoly(a, PE)), x)
    elseif ia < 0x4018
        # 4.5 <= |x| < 6.0
        a = abs(x) - 4.5
        # Sollya::remez(erfc(x+4.5), 14, [0; 1.5], 1, 1e-32)
        PF = (1.966160232770269e-10, -1.8112993751963606e-9, 8.150538393058677e-9,
              -2.3841928179141717e-8, 5.086831026559613e-8, -8.405611838790292e-8,
              1.1114551347025387e-7, -1.1927287548359634e-7, 1.0374501165951575e-7,
              -7.205498311583407e-8, 3.885921643476988e-8, -1.558946100318052e-8,
              4.352049759187871e-9, -7.505506222192582e-10, 5.996753601814976e-11)
        return copysign(1.0 - @inline(evalpoly(a, PF)), x)
    elseif isnan(x)
        return x
    else
        return copysign(1.0, x)
    end
end

# Polynomial approximations of erf and erfc on four intervals.
# Highest measured error is 1.12 ulp, at x = 1.232469.
function _erf(x::Float32)
    xabs = abs(x)
    if xabs < 0.5f0
        # erf(x) = x + x*P(x^2) on [0, 0.5]
        # Sollya::remez(erf(sqrt(x))/sqrt(x)-1, 6, [1e-32; 0.5], 1, 1e-32)
        p = (0.12837917f0, -0.37612638f0, 0.11283784f0, -0.026865287f0, 0.005218856f0,
             -0.0008394848f0)
        return copysign(fma(@inline(evalpoly(x^2, p)), x, x), x)
    elseif xabs < 1.25f0
        # Sollya::remez(erfc(x+0.5), 11, [0; 1.25-0.5], 1, 1e-32)
        p = (0.47950011f0, -0.8787826f0, 0.4393913f0, 0.14646415f0, -0.18308467f0,
             -0.007286422f0, 0.04987047f0, -0.0048868246f0, -0.011067663f0, 0.003422347f0,
             0.00073027064f0, -0.0003758171f0)
        return copysign(1f0 - @inline(evalpoly(xabs - 0.5f0, p)), x)
    elseif xabs < 2.5f0
        # Sollya::remez(erfc(x+1.25), 13, [0; 2.5-1.25], 1, 1e-32)
        p = (0.077099875f0, -0.23652112f0, 0.2956514f0, -0.16753574f0, 0.006158593f0,
             0.04718712f0, -0.021331023f0, -0.0035262543f0, 0.005461831f0, -0.00047858673f0,
             -0.0012763853f0, 0.00073386944f0, -0.00017831658f0, 1.7451624f-5)
        return copysign(1f0 - @inline(evalpoly(xabs - 1.25f0, p)), x)
    elseif xabs < 4.0f0
        # Sollya::remez(erfc(x+2.5), 13, [0; 4-2.5], 1, 1e-32)
        p = (0.00040695202f0, -0.002178284f0, 0.0054457085f0, -0.008350053f0, 0.008622011f0,
             -0.006115167f0, 0.0027899458f0, -0.000519395f0, -0.00030461047f0,
             0.00031068458f0, -0.00013866898f0, 3.6909692f-5, -5.682889f-6, 3.929763f-7)
        return copysign(1f0 - @inline(evalpoly(xabs - 2.5f0, p)), x)
    elseif isnan(x)
        return x
    else
        return copysign(1f0, x)
    end
end

_erf(x::Float16) = Float16(_erf(Float32(x)))

# |x| ≤ 1/√2. Comparing with the `Irrational` itself rounds it through BigFloat at run
# time unless the compiler folds the comparison, which GPUCompiler does not.
_le_invsqrt2(x) = abs(x) ≤ oftype(float(x), invsqrt2)

"""
    erf(x, y)

Accurate version of `erf(y) - erf(x)` (for real arguments only).
"""
function erf(x::Real, y::Real)
    if _le_invsqrt2(x) && _le_invsqrt2(y)
        erf(y) - erf(x)
    elseif 0 ≤ x && 0 ≤ y
        erfc(x) - erfc(y)
    elseif x ≤ 0 && y ≤ 0
        erfc(-y) - erfc(-x)
    else
        erf(y) - erf(x)
    end
end
