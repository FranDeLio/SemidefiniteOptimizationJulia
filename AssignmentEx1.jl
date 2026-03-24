module AssignmentEx1
using Pkg
Pkg.activate("julia_venv")

using JuMP
using Graphs
using Hypatia
using LinearAlgebra
import MathOptInterface as MOI

export theta, test_theta

# Lovász theta number
function theta(G::SimpleGraph{Int})
    n = nv(G)

    model = Model(Hypatia.Optimizer)
    set_silent(model)

    @variable(model, X[1:n, 1:n], Symmetric)
    @constraint(model, X in PSDCone())

    # trace = 1
    @constraint(model, sum(X[i,i] for i in 1:n) == 1)

    # zero on edges
    for e in edges(G)
        i, j = src(e), dst(e)
        @constraint(model, X[i,j] == 0)
    end

    # maximize sum of all entries
    @objective(model, Max, sum(X[i,j] for i in 1:n, j in 1:n))

    optimize!(model)

    if termination_status(model) != MOI.OPTIMAL
        error("Solver did not converge")
    end

    return objective_value(model)
end


# Known test cases
function test_theta()
    println("Testing Lovász theta...")

    # 1. Complete graph K_n → theta = 1
    G1 = complete_graph(5)
    println("K5: ", theta(G1), " (expected ≈ 1)")

    # 2. Empty graph → theta = n
    G2 = SimpleGraph(5)
    println("Empty graph (n=5): ", theta(G2), " (expected ≈ 5)")

    # 3. Cycle C5 → theta = sqrt(5) ≈ 2.236
    G3 = cycle_graph(5)
    println("C5: ", theta(G3), " (expected ≈ ", sqrt(5), ")")

    # 4. Cycle C7 → known value ≈ 3.317
    G4 = cycle_graph(7)
    println("C7: ", theta(G4), " (expected ≈ 3.317)")
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    using .AssignmentEx1
    AssignmentEx1.test_theta()
end