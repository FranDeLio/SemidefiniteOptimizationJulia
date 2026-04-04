using Pkg
Pkg.activate("julia_venv")

using JuMP
using Graphs
using Hypatia
using LinearAlgebra
import MathOptInterface as MOI

"""
Gegenbauer polynomials normalized so that P_k(1) = 1
"""
function normalized_gegenbauers(n::Int, dmax::Int, x)
    a = (n - 3) // 2
    ret = [one(x)]

    if dmax == 0
        return ret
    end

    push!(ret, x)

    for k = 2:dmax
        push!(ret,
            (2*k + 2*a - 1) // (k + 2*a) * x * ret[end] -
            (k - 1) // (k + 2*a) * ret[end-1]
        )
    end

    return ret
end


"""
LP bound via SOS (Exercise 2)
"""
function lpbound(n::Int, t0::BigFloat, d::Int)
    model = Model(Hypatia.Optimizer)

    set_optimizer_attribute(model, "verbose", false)

    # coefficients a_k
    K = 2d + 1
    @variable(model, a[1:K] >= 0)

    # SOS matrices
    @variable(model, Q0[1:d+1, 1:d+1], PSD)
    @variable(model, Q1[1:d, 1:d], PSD)

    # sample enough points to enforce polynomial identity
    ts = range(BigFloat(-1), t0; length=2d + 5)

    for t in ts
        # Gegenbauer polynomial expansion
        P = normalized_gegenbauers(n, 2d, t)
        f = sum(a[k] * P[k] for k in 1:K)

        # sigma0 (degree 2d)
        z0 = normalized_gegenbauers(n, d, t)
        sigma0 = sum(Q0[i,j] * z0[i] * z0[j]
                     for i in 1:d+1, j in 1:d+1)

        # sigma1 (degree 2d-2)
        if d >= 1
            z1 = normalized_gegenbauers(n, d-1, t)
            sigma1 = sum(Q1[i,j] * z1[i] * z1[j]
                         for i in 1:d, j in 1:d)
        else
            sigma1 = zero(BigFloat)
        end

        # enforce polynomial identity
        @constraint(model,
            f + (t + 1)*(t0 - t)*sigma1 + sigma0 == -1
        )
    end

    # objective
    @objective(model, Min, 1 + sum(a))

    optimize!(model)

    return objective_value(model)
end


"""
Test function for Exercise 2
"""
function test_lpbound()
    println("Running lpbound test...")

    n = 3
    t0 = BigFloat(0.5)
    d = 5

    val = lpbound(n, t0, d)

    println("Result:")
    println(val)

    # Known reference (approximate)
    println("\nExpected (rough reference ~13.1 for higher d)")
    println("Lower d should give smaller bound")

    return val
end



############## AUTO RUN ##############
if abspath(PROGRAM_FILE) == @__FILE__
    test_lpbound()
end