import Random, SparseArrays

# reset!: reusable solvers.
_solver(nlp; options...) = MadNLPSolver(nlp; print_level = MadNLP.ERROR, options...)
_solved(nlp; options...) = (solver = _solver(nlp; options...); MadNLP.solve!(solver); solver)
# two solves with the same status, iterations, solution, multipliers and objective, bit for bit
_same_solve(a, b) = a.status == b.status && a.iter == b.iter && a.solution == b.solution && a.multipliers == b.multipliers &&
    a.multipliers_L == b.multipliers_L && a.multipliers_U == b.multipliers_U && a.objective == b.objective
# The paths at which the states of two solvers differ, walking fields, array elements and references.
# Never compared: the linear solvers (their reset! is tested on its own), timings, the logger, and
# scratch space that may hold uninitialized memory after a solve (the solver's `_w1`-`_w4`, the
# condensed system's `buffer3`, the Schur system's `wy_eq_buf`, the Krylov iterator's `workspace`, the
# watchdog's reference point).
# A new buffer of this kind fails these comparisons, depending on the memory it gets, until it is
# added here.
_skip_field(a, f) = f in (:linear_solver, :scenario_solvers, :logger, :timer, :start_time, :_w1, :_w2, :_w3, :_w4, :buffer3, :wy_eq_buf, :workspace) ||
    endswith(string(f), "_time") || (a isa MadNLP.WatchdogState && occursin("_ref", string(f)))
# Compared only after a solve: scratch space that the first iteration writes before reading (the
# trial point, the search direction, the condensed system's assembly buffers, the full gradient under
# MakeParameter, the quasi-Newton work vectors) holds uninitialized memory in a new solver. The
# watchdog's and the restoration's states are created at their first use and kept by `reset!`
# (their counters reset, which a testset checks for the restoration).
const _ITERATION_SCRATCH = (
    :x_trial, :c_trial, :x_trial_lr, :x_trial_ur, :d, :p, :dx_lr, :dx_ur,
    :buffer, :buffer2, :aug_com, :diag_buffer, :g_full, :sk, :yk, :bsk, :last_jv, :U, :V, :watchdog, :RR,
)
function _state_diff(a, b, path = "", seen = IdDict{Any, Nothing}(), out = String[]; skip = ())
    typeof(a) == typeof(b) || return push!(out, "$path (type)")
    if a isa Union{Number, Symbol, AbstractString, Enum, Nothing, AbstractDict}
        isequal(a, b) || push!(out, path)
    elseif a isa AbstractArray
        if size(a) != size(b)
            push!(out, "$path (size)")
        elseif isbitstype(eltype(a))
            isequal(a, b) || push!(out, path)
        else
            foreach(i -> _state_diff(a[i], b[i], "$path[$i]", seen, out; skip), eachindex(a))
        end
    elseif !(a isa Union{Function, Type, Module})
        if ismutable(a)
            haskey(seen, a) && return out
            seen[a] = nothing
        end
        for f in fieldnames(typeof(a))
            (_skip_field(a, f) || f in skip) && continue
            isdefined(a, f) == isdefined(b, f) || (push!(out, "$path.$f (definedness)"); continue)
            isdefined(a, f) && _state_diff(getfield(a, f), getfield(b, f), "$path.$f", seen, out; skip)
        end
    end
    return out
end

# State that a solve can leave and a new solver never has: the barrier in monotone mode, a Jacobian
# taken as degenerate, the watchdog's counters, where it exists, and a NaN in the Krylov iterator's
# buffer (as a NaN gradient leaves).
function _perturb!(solver)
    MadNLP.get_barrier_state(solver).free_mode = false
    ic = MadNLP.get_inertia_corrector(solver)
    ic isa MadNLP.InertiaBased && (ic.jac_degenerate = true; ic.degen_iters = 2)
    (wd = MadNLP.watchdog_state(solver)) === nothing || (wd.in_watchdog = true; wd.shortened_iter = wd.trial_iter = 2)
    it = MadNLP.get_iterator(solver)
    hasproperty(it, :op) && fill!(MadNLP.full(it.op.y), NaN)  # a NaN left in the Krylov operator's buffer
    return solver
end

# min -Σ xᵢ² + Σ xᵢ⁴ / 10  s.t.  Σ xᵢ = b,  x₁ = x₂,  -2 ≤ x ≤ 2: nonconvex, so that the condensed KKT
# system retries its equality shift
struct NonconvexEqQP{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
end
NonconvexEqQP(b = 0.5) = NonconvexEqQP(
    NLPModels.NLPModelMeta(
        4; ncon = 2, x0 = fill(0.3, 4), lvar = fill(-2.0, 4), uvar = fill(2.0, 4), lcon = [b, 0.0], ucon = [b, 0.0],
        nnzj = 6, nnzh = 4
    ), NLPModels.Counters()
)
NLPModels.obj(::NonconvexEqQP, x::AbstractVector) = -sum(abs2, x) + sum(x .^ 4) / 10
NLPModels.grad!(::NonconvexEqQP, x::AbstractVector, g::AbstractVector) = (g .= -2 .* x .+ 0.4 .* x .^ 3; g)
NLPModels.cons!(::NonconvexEqQP, x::AbstractVector, c::AbstractVector) = (c[1] = sum(x); c[2] = x[1] - x[2]; c)
NLPModels.jac_structure!(::NonconvexEqQP, rows::AbstractVector, cols::AbstractVector) =
    (copyto!(rows, [1, 1, 1, 1, 2, 2]), copyto!(cols, [1, 2, 3, 4, 1, 2]))
NLPModels.jac_coord!(::NonconvexEqQP, x::AbstractVector, vals::AbstractVector) = copyto!(vals, [1.0, 1.0, 1.0, 1.0, 1.0, -1.0])
NLPModels.hess_structure!(::NonconvexEqQP, rows::AbstractVector, cols::AbstractVector) = (copyto!(rows, 1:4), copyto!(cols, 1:4))
NLPModels.hess_coord!(::NonconvexEqQP, x::AbstractVector, y::AbstractVector, vals::AbstractVector; obj_weight = 1.0) =
    (vals .= obj_weight .* (-2 .+ 1.2 .* x .^ 2); vals)

# Pirnay et al. (2012), the sIPOPT example, with x₁⁴ in the objective and c₃ = x₁² + x₂² ≤ 1
struct WarmPirnayModel{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    θ::Vector{T}
end
WarmPirnayModel(θ) = WarmPirnayModel(
    NLPModels.NLPModelMeta(
        3; ncon = 3, x0 = fill(0.5, 3), lvar = zeros(3), uvar = fill(Inf, 3),
        lcon = [0.0, 0.0, -Inf], ucon = [0.0, 0.0, 1.0], nnzj = 9, nnzh = 3
    ), NLPModels.Counters(), θ
)
_pirnay_jac(nlp, x) = [6 3 2; nlp.θ[2] 1 -1; 2x[1] 2x[2] 0]
NLPModels.obj(nlp::WarmPirnayModel, x::AbstractVector) = sum(abs2, x) + x[1]^4
NLPModels.grad!(nlp::WarmPirnayModel, x::AbstractVector, g::AbstractVector) = copyto!(g, [2x[1] + 4x[1]^3, 2x[2], 2x[3]])
NLPModels.cons!(nlp::WarmPirnayModel, x::AbstractVector, c::AbstractVector) =
    copyto!(c, [6x[1] + 3x[2] + 2x[3] - nlp.θ[1], nlp.θ[2] * x[1] + x[2] - x[3] - 1, x[1]^2 + x[2]^2])
NLPModels.jac_structure!(nlp::WarmPirnayModel, rows::AbstractVector, cols::AbstractVector) =
    (copyto!(rows, repeat(1:3, 3)), copyto!(cols, repeat(1:3; inner = 3)))
NLPModels.jac_coord!(nlp::WarmPirnayModel, x::AbstractVector, vals::AbstractVector) = copyto!(vals, vec(_pirnay_jac(nlp, x)))
NLPModels.hess_structure!(nlp::WarmPirnayModel, rows::AbstractVector, cols::AbstractVector) = (copyto!(rows, 1:3), copyto!(cols, 1:3))
NLPModels.hess_coord!(nlp::WarmPirnayModel, x::AbstractVector, y::AbstractVector, vals::AbstractVector; obj_weight = 1.0) =
    copyto!(vals, obj_weight .* [2 + 12x[1]^2, 2, 2] .+ y[3] .* [2, 2, 0])
NLPModels.jac_dense!(nlp::WarmPirnayModel, x::AbstractVector, J::AbstractMatrix) = copyto!(J, _pirnay_jac(nlp, x))
NLPModels.hess_dense!(nlp::WarmPirnayModel, x::AbstractVector, y::AbstractVector, H::AbstractMatrix; obj_weight = 1.0) =
    copyto!(H, SparseArrays.spdiagm(obj_weight .* [2 + 12x[1]^2, 2, 2] .+ y[3] .* [2, 2, 0]))

# min Σₖ (vₖ - θₖ)² + (d - 1)²  s.t.  vₖ + d = 0, θ = (4, 6, 8): a two-stage QP, for the Schur system
_twostage() = MadNLPTests.build_twostage_qp(;
    ns = 3, nv = 1, nd = 1, nc = 1, hess_v = fill(2.0, 1, 3), hess_d = [2.0], g_v = [-8.0 -12.0 -16.0],
    g_d = [-2.0], A_v = ones(1, 1, 3), A_d = ones(1, 1, 3), lcon = zeros(1, 3), ucon = zeros(1, 3),
    lvar_v = fill(-100.0, 1, 3), uvar_v = fill(100.0, 1, 3), lvar_d = [-100.0], uvar_d = [100.0],
)

# min (x₁ - 2)² + (x₂ - 1)² + x₃²  s.t.  x₁² + x₂² ≤ b,  x₁ - x₂³ + x₃ = 0,  -10 ≤ x ≤ 10: infeasible for
# b < 0, which goes through restoration and the feasibility fallback. Its `meta` can be replaced, to change
# its dimensions or numbers of nonzeros.
mutable struct CircQP{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
end
_circ_meta(b; nvar = 3, ncon = 2, nnzj = 5, nnzh = 3) = NLPModels.NLPModelMeta(
    nvar; ncon, x0 = [0.5, 0.5, 0.1, zeros(nvar - 3)...], lvar = fill(-10.0, nvar), uvar = fill(10.0, nvar),
    lcon = [-Inf; zeros(ncon - 1)], ucon = [b; zeros(ncon - 1)], nnzj, nnzh
)
CircQP(b) = CircQP(_circ_meta(b), NLPModels.Counters())
NLPModels.obj(::CircQP, x::AbstractVector) = (x[1] - 2)^2 + (x[2] - 1)^2 + x[3]^2
NLPModels.grad!(::CircQP, x::AbstractVector, g::AbstractVector) = copyto!(g, [2(x[1] - 2), 2(x[2] - 1), 2x[3]])
NLPModels.cons!(::CircQP, x::AbstractVector, c::AbstractVector) = copyto!(c, [x[1]^2 + x[2]^2, x[1] - x[2]^3 + x[3]])
NLPModels.jac_structure!(::CircQP, rows::AbstractVector, cols::AbstractVector) =
    (copyto!(rows, [1, 1, 2, 2, 2]), copyto!(cols, [1, 2, 1, 2, 3]))
NLPModels.jac_coord!(::CircQP, x::AbstractVector, vals::AbstractVector) = copyto!(vals, [2x[1], 2x[2], 1, -3x[2]^2, 1])
NLPModels.hess_structure!(::CircQP, rows::AbstractVector, cols::AbstractVector) = (copyto!(rows, 1:3), copyto!(cols, 1:3))
NLPModels.hess_coord!(::CircQP, x::AbstractVector, y::AbstractVector, vals::AbstractVector; obj_weight = 1.0) =
    copyto!(vals, [2obj_weight + 2y[1], 2obj_weight + 2y[1] - 6x[2] * y[2], 2obj_weight])

# min or max 1 + Σ (xᵢ - 1)²  s.t.  x₁ + x₂ ≤ 3,  0 ≤ x ≤ 3, with the sense in a `Ref`: a model that can
# change its objective sense in place
struct SenseQP{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    minimize::Base.RefValue{Bool}
end
SenseQP() = SenseQP(
    NLPModels.NLPModelMeta(2; ncon = 1, x0 = fill(0.5, 2), lvar = zeros(2), uvar = fill(3.0, 2), lcon = [-Inf], ucon = [3.0], nnzj = 2, nnzh = 2),
    NLPModels.Counters(), Ref(true)
)
NLPModels.get_minimize(nlp::SenseQP) = nlp.minimize[]
NLPModels.obj(::SenseQP, x::AbstractVector) = 1 + sum(abs2, x .- 1)
NLPModels.grad!(::SenseQP, x::AbstractVector, g::AbstractVector) = (g .= 2 .* (x .- 1); g)
NLPModels.cons!(::SenseQP, x::AbstractVector, c::AbstractVector) = (c[1] = x[1] + x[2]; c)
NLPModels.jac_structure!(::SenseQP, rows::AbstractVector, cols::AbstractVector) = (copyto!(rows, [1, 1]), copyto!(cols, [1, 2]))
NLPModels.jac_coord!(::SenseQP, x::AbstractVector, vals::AbstractVector) = fill!(vals, 1.0)
NLPModels.hess_structure!(::SenseQP, rows::AbstractVector, cols::AbstractVector) = (copyto!(rows, 1:2), copyto!(cols, 1:2))
NLPModels.hess_coord!(::SenseQP, x::AbstractVector, y::AbstractVector, vals::AbstractVector; obj_weight = 1.0) =
    fill!(vals, 2obj_weight)

# An intermediate callback that records whether an iteration ran inside the watchdog
struct WatchdogSeen <: MadNLP.AbstractUserCallback
    seen::Base.RefValue{Bool}
end
(cb::WatchdogSeen)(solver, mode) = (cb.seen[] |= MadNLP.watchdog_active(solver); true)

@testset "reset!" begin
    @testset "reset!: the linear solver is reset (improve!, reanalyze)" begin
        # improve! raises the pivot tolerance for the rest of the solve; a reset solver starts from the
        # options' tolerance again. MUMPS is inside the scaled and shifted wrapper (kkt_scaler), through
        # which reset! forwards.
        nlp = WarmPirnayModel([4.5, 1.0])
        options = (; linear_solver = MumpsSolver, kkt_scaler = MadNLP.RuizScaler())
        solver = _solved(nlp; options...)
        ls = MadNLP.get_kkt(solver).linear_solver
        mumps = ls.wrapped.inner
        @test MadNLP.improve!(ls) && mumps.mumps_struc.cntl[1] > mumps.opt.mumps_pivtol
        # a workspace increase, as `factorize!` makes when MUMPS runs out of memory
        mumps.mumps_struc.icntl = Base.setindex(mumps.mumps_struc.icntl, 2 * mumps.opt.mumps_mem_percent, 14)
        MadNLP.reset!(solver; reanalyze = true)
        @test mumps.mumps_struc.cntl[1] == mumps.opt.mumps_pivtol && mumps.mumps_struc.icntl[14] == mumps.opt.mumps_mem_percent
        MadNLP.factorize!(mumps)
        @test mumps.mumps_struc.job == 4                                   # analysis and factorization
        MadNLP.factorize!(mumps)
        @test mumps.mumps_struc.job == 2                                   # then factorization only
        @test _same_solve(MadNLP.solve!(MadNLP.reset!(solver)), MadNLP.solve!(_solver(nlp; options...)))
        # a factorization that redoes the analysis and runs out of workspace retries without it (job 2)
        rng = Random.Xoshiro(1)
        A = SparseArrays.sprand(rng, 300, 300, 0.02)
        A = A + A' + SparseArrays.spdiagm(0 => randn(rng, 300))
        opt = MadNLP.default_options(MumpsSolver)
        opt.mumps_mem_percent, opt.mumps_pivtol = 1, 0.5       # little workspace, many delayed pivots
        M = MadNLP.create_linear_solver(MumpsSolver, SparseArrays.SparseMatrixCSC{Float64, Int32}(SparseArrays.tril(A)); opt)
        MadNLP.factorize!(MadNLP.reset!(M; reanalyze = true))
        @test M.mumps_struc.icntl[14] > opt.mumps_mem_percent && M.mumps_struc.job == 2 && M.mumps_struc.info[1] >= 0
    end
    @testset "reset!: reset!(kkt) reaches every linear solver and the quasi-Newton approximation" begin
        # MUMPS keeps `reanalyze` until its next factorization
        schur = _solved(
            _twostage(); kkt_system = MadNLP.SchurComplementKKTSystem, linear_solver = MadNLP.LapackCPUSolver,
            kkt_options = merge(MadNLPTests.schur_opts(; ns = 3, nv = 1, nd = 1, nc = 1), Dict(:schur_scenario_linear_solver => MumpsSolver)),
        )
        kkt = MadNLP.reset!(MadNLP.get_kkt(schur); reanalyze = true)
        @test all(s -> s.reanalyze, kkt.scenario_solvers)
        condensed = _solved(NonconvexEqQP(); preset = MadNLP.CondensedPreset, linear_solver = MumpsSolver)
        # MUMPS inside the ScaledShiftedSolver (CondensedPreset shifts the matrix)
        @test MadNLP.reset!(MadNLP.get_kkt(condensed); reanalyze = true).linear_solver.inner.reanalyze
        bfgs = _solved(
            MadNLPTests.DenseDummyQP(zeros(10); m = 5);
            kkt_system = MadNLP.DenseKKTSystem, hessian_approximation = MadNLP.BFGS, linear_solver = MadNLP.LapackCPUSolver,
        )
        kkt = MadNLP.get_kkt(bfgs)
        @test kkt.quasi_newton.is_instantiated[]
        @test !MadNLP.reset!(kkt).quasi_newton.is_instantiated[]
    end
    @testset "reset!: UmfpackSolver" begin
        csc = SparseArrays.SparseMatrixCSC{Float64, Int32}(SparseArrays.sparse([4.0 0.0; 1.0 3.0]))
        um = MadNLP.create_linear_solver(MadNLP.UmfpackSolver, csc; opt = MadNLP.default_options(MadNLP.UmfpackSolver))
        MadNLP.factorize!(um)
        symbolic = um.inner.symbolic
        # reset! undoes improve! and keeps the analysis
        MadNLP.improve!(um)
        @test um.inner.control[4] > um.opt.umfpack_pivtol
        @test MadNLP.reset!(um) === um && um.inner.control[4] == um.opt.umfpack_pivtol
        MadNLP.factorize!(um)
        @test um.inner.symbolic === symbolic
        # with reanalyze, the next factorization redoes the analysis
        MadNLP.reset!(um; reanalyze = true)
        MadNLP.factorize!(um)
        @test MadNLP.is_factorized(um) && um.inner.symbolic !== symbolic
        symbolic = um.inner.symbolic
        MadNLP.factorize!(um)                       # and the one after keeps it
        @test um.inner.symbolic === symbolic
        # with a column pre-ordering, which the new analysis keeps
        csc = SparseArrays.SparseMatrixCSC{Float64, Int32}(SparseArrays.sparse([4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]))
        opt = MadNLP.default_options(MadNLP.UmfpackSolver)
        opt.umfpack_user_perm = [2, 3, 1]          # not UMFPACK's own ordering, [3, 1, 2]
        um = MadNLP.create_linear_solver(MadNLP.UmfpackSolver, csc; opt)
        MadNLP.factorize!(um)
        symbolic = um.inner.symbolic
        MadNLP.factorize!(MadNLP.reset!(um; reanalyze = true))
        @test um.inner.symbolic !== symbolic && um.inner.q == [2, 3, 1]
    end
    @testset "reset!: a failure leaves the solver as it was" begin
        nlp = WarmPirnayModel([4.5, 1.0])
        solver = _solved(nlp)
        status, k, x = MadNLP.get_status(solver), MadNLP.get_cnt(solver).k, copy(MadNLP.full(MadNLP.get_x(solver)))
        unchanged() = MadNLP.get_status(solver) == status && MadNLP.get_cnt(solver).k == k &&
            MadNLP.full(MadNLP.get_x(solver)) == x
        old = nlp.meta.ucon[1]
        nlp.meta.ucon[1] = old + 0.1               # an equality becomes a range
        @test_throws ArgumentError MadNLP.reset!(solver)
        @test unchanged()
        nlp.meta.ucon[1] = old
        solver.opt.output_file = joinpath(tempname(), "missing", "log.txt") # a log file that cannot be opened
        @test_throws SystemError MadNLP.reset!(solver)
        @test unchanged()
    end
    @testset "reset!: the structure of the model is checked" begin
        nlp = WarmPirnayModel([4.5, 1.0])
        solver = _solver(nlp)
        # bound values may change; which rows are equalities and which bounds are finite may not
        for (v, i, value) in [
                (nlp.meta.ucon, 1, 0.1),   # an equality becomes a range
                (nlp.meta.uvar, 1, 10.0),  # an infinite bound becomes finite
            ]
            old = v[i]
            v[i] = value
            @test_throws "which constraints are equalities, which bounds are finite" MadNLP.reset!(solver)
            v[i] = old
        end
        # a lower-only bound that becomes upper-only
        nlp.meta.lvar[1], nlp.meta.uvar[1] = -Inf, 10.0
        @test_throws "which bounds are finite" MadNLP.reset!(solver)
        @test MadNLP.reset!(solver; check_structure = false) === solver
        nlp.meta.lvar[1], nlp.meta.uvar[1] = 0.0, Inf
        # in the inner model of a wrapper model, also inside a model barrier
        for wrap in (nlp -> MadNLP.SparseWrapperModel(Array, nlp), nlp -> MadNLP.ModelBarrier(MadNLP.SparseWrapperModel(Array, nlp)))
            wrapped = _solver(wrap(nlp))
            nlp.meta.ucon[1] = 0.1
            @test_throws "which constraints are equalities" MadNLP.reset!(wrapped)
            nlp.meta.ucon[1] = 0.0
        end
        # the sparsity pattern, with the same number of nonzeros: the Jacobian's entries in another order
        sparse_kkt = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem)
        qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3)
        s = _solver(qp; sparse_kkt...)
        reverse!(qp.jrows)
        reverse!(qp.jcols)
        @test_throws "sparsity pattern" MadNLP.reset!(s)
        @test MadNLP.reset!(s; check_pattern = false) === s
        # under MakeParameter, which drops the entries of the fixed variables x₇ and x₈: one of them
        # becomes an entry of x₁, and the kept entries are unchanged
        qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8])
        s = _solver(qp; sparse_kkt..., fixed_variable_treatment = MadNLP.MakeParameter)
        qp.jcols[end] = 1
        @test_throws "sparsity pattern" MadNLP.reset!(s)
        # ... and the entries in another order, the free variables' entries keeping theirs: (3, 6), an
        # entry of x₆, swaps places with (1, 7), an entry of x₇
        qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8])
        s = _solver(qp; sparse_kkt..., fixed_variable_treatment = MadNLP.MakeParameter)
        @test (qp.jrows[18], qp.jcols[18], qp.jrows[19], qp.jcols[19]) == (3, 6, 1, 7)
        qp.jrows[18:19] .= qp.jrows[[19, 18]]
        qp.jcols[18:19] .= qp.jcols[[19, 18]]
        @test_throws "sparsity pattern" MadNLP.reset!(s)
        # ... and two entries of a free variable, x₁, in each other's places
        qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8])
        s = _solver(qp; sparse_kkt..., fixed_variable_treatment = MadNLP.MakeParameter)
        @test qp.jcols[1] == qp.jcols[2] == 1 && qp.jrows[1] != qp.jrows[2]
        qp.jrows[1:2] .= qp.jrows[[2, 1]]
        @test_throws "sparsity pattern" MadNLP.reset!(s)
        # the Hessian's pattern, also under MakeParameter
        for treatment in (MadNLP.MakeParameter, MadNLP.RelaxBound)
            qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8])
            s = _solver(qp; sparse_kkt..., fixed_variable_treatment = treatment)
            reverse!(qp.hrows)
            reverse!(qp.hcols)
            @test_throws "sparsity pattern" MadNLP.reset!(s)
        end
        # ... and under MakeParameter, an entry of a free variable and one of a fixed variable, (6, 6) and
        # (7, 1), in each other's places: the free entries keep their order but move
        qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8])
        s = _solver(qp; sparse_kkt..., fixed_variable_treatment = MadNLP.MakeParameter)
        @test (qp.hrows[21], qp.hcols[21], qp.hrows[22], qp.hcols[22]) == (6, 6, 7, 1)
        qp.hrows[21:22] .= qp.hrows[[22, 21]]
        qp.hcols[21:22] .= qp.hcols[[22, 21]]
        @test_throws "sparsity pattern" MadNLP.reset!(s)
        # a free variable and a fixed one whose bounds become inconsistent (l > u, or NaN)
        qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8])
        s = _solver(qp; sparse_kkt..., fixed_variable_treatment = MadNLP.MakeParameter)
        for i in (1, 7), (lnew, unew) in ((2.0, 1.5), (NaN, 1.5))
            l, u = qp.meta.lvar[i], qp.meta.uvar[i]
            qp.meta.lvar[i], qp.meta.uvar[i] = lnew, unew
            @test_throws "which bounds are inconsistent" MadNLP.reset!(s)
            qp.meta.lvar[i], qp.meta.uvar[i] = l, u
        end
        # the dimensions (also a variable more and a constraint less), and the numbers of nonzeros,
        # also with check_pattern = false
        circ = CircQP(1.0)
        s = _solver(circ)
        for meta in (_circ_meta(1.0; nvar = 4), _circ_meta(1.0; nvar = 4, ncon = 1))
            circ.meta = meta
            @test_throws "numbers of variables or constraints" MadNLP.reset!(s)
        end
        circ.meta = _circ_meta(1.0; nnzh = 4)
        @test_throws "numbers of nonzeros" MadNLP.reset!(s)
        circ.meta = _circ_meta(1.0; nnzj = 6)
        @test_throws "numbers of nonzeros" MadNLP.reset!(s; check_pattern = false)
        # a wrapper model whose inner model changed before the solver was built, which is built from
        # the wrapper's own data
        nlp = WarmPirnayModel([4.5, 1.0])
        wrapper = MadNLP.SparseWrapperModel(Array, nlp)
        nlp.meta.ucon[1] = 0.1
        @test_throws "which constraints are equalities" MadNLP.reset!(_solver(wrapper))
    end
    @testset "reset!: a wrapper model reads the inner model's current data ($name)" for (name, wrap) in [
            ("SparseWrapperModel", nlp -> MadNLP.SparseWrapperModel(Array, nlp)),
            ("inside a ModelBarrier", nlp -> MadNLP.ModelBarrier(MadNLP.SparseWrapperModel(Array, nlp))),
        ]
        nlp = CircQP(1.0)
        options = (; dual_initialized = true)                # the initial multipliers are read from y0
        solver = _solved(wrap(nlp); options...)
        nlp.meta.lcon[2] = nlp.meta.ucon[2] = 0.5     # the right-hand side of an equality
        nlp.meta.ucon[1] = 2.0
        nlp.meta.x0 .= 0.3
        nlp.meta.y0 .= [0.1, -0.2]
        nlp.meta.lvar[3] = -5.0
        nlp.meta.uvar[1] = 1.0
        again = MadNLP.solve!(MadNLP.reset!(solver))
        @test _same_solve(again, MadNLP.solve!(_solver(wrap(nlp); options...)))
        @test again.solution[1] ≈ 1.0                  # at the new bound
    end
    @testset "reset!: the log file and the garbage collector, as at construction" begin
        file = tempname()
        solver = _solved(WarmPirnayModel([4.5, 1.0]); output_file = file, disable_garbage_collector = true)
        MadNLP.reset!(solver)
        @test isopen(MadNLP.get_logger(solver).file)
        @test !GC.enable(true)                 # disabled again (enabled here for the other tests)
        MadNLP.solve!(solver)
        @test count(contains("EXIT"), eachline(file)) == 1
    end
    @testset "reset!: the restoration's counters" begin
        solver = _solved(CircQP(-1.0))
        RR = MadNLP.get_RR(solver)
        @test RR.n_rescues > 0 && RR.infeasible_seen
        RR.n_feasible_returns = 2
        MadNLP.reset!(solver)
        @test RR.n_feasible_returns == RR.n_rescues == 0 && !RR.infeasible_seen
    end
    @testset "reset!: every variable fixed, so that there is nothing to solve" begin
        options = (;
            callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem, linear_solver = MadNLP.UmfpackSolver,
            fixed_variable_treatment = MadNLP.MakeParameter,
        )
        qp = MadNLPTests.DenseDummyQP(zeros(2); m = 0, fixed_variables = [1, 2])
        solver = _solved(qp; options...)
        qp.meta.lvar .= qp.meta.uvar .= [0.5, -0.5]
        again = MadNLP.solve!(MadNLP.reset!(solver))
        @test again.solution == [0.5, -0.5] && _same_solve(again, MadNLP.solve!(_solver(qp; options...)))
    end
    @testset "reset!: the solver's output, as in a new solver" begin
        solver = _solved(WarmPirnayModel([4.5, 1.0]))
        MadNLP.get_output(solver)[:a] = 1
        @test isempty(MadNLP.get_output(MadNLP.reset!(solver)))
    end
    @testset "reset!: the wall-time limit counts from reset!" begin
        solver = _solved(WarmPirnayModel([4.5, 1.0]))
        t = MadNLP._now()
        MadNLP.reset!(solver)
        @test MadNLP.get_cnt(solver).start_time >= t
    end
    @testset "reset!: a solve that stops at the starting point reports what a new solver does" begin
        nlp = WarmPirnayModel([4.5, 1.0])
        solver = _solved(nlp)
        nlp.θ[2] = NaN                                  # a Jacobian entry
        new_solver = _solver(nlp)
        again, fresh = MadNLP.solve!(MadNLP.reset!(solver)), MadNLP.solve!(new_solver)
        @test again.status == fresh.status == MadNLP.INVALID_NUMBER_JACOBIAN && again.objective == fresh.objective
        # the whole state, except the constraint values, which a new solver holds uninitialized
        @test _state_diff(solver, new_solver; skip = (_ITERATION_SCRATCH..., :c, :c_slk)) == String[]
    end
    @testset "reset!: without reset!, a second solve keeps the objective sense of the first" begin
        nlp = SenseQP()
        solver = _solved(nlp)
        nlp.minimize[] = false
        stats = MadNLP.solve!(solver)
        @test isapprox(stats.solution, [1.0, 1.0]; atol = 1.0e-6) && stats.objective ≈ 1    # the minimum, with its sign
    end
    # Each case: the model, its options, the status of its solve, a check that the solve took the path
    # the case is for, a change to a new instance of the same structure, and a check of the new
    # instance's solve.
    sparse_kkt = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem)
    new_θ!(nlp) = (nlp.θ .= [4.8, 1.2])
    # a maximum (at least 2, at a corner; the minimum is 1), reported with its sign
    maximized(nlp, stats) = stats.objective ≈ NLPModels.obj(nlp, stats.solution) && stats.objective >= 2
    @testset "reset!: a reused solver repeats a new solver's solve ($(case.name))" for case in [
            (; name = "Pirnay", nlp = WarmPirnayModel([4.5, 1.0]), change! = new_θ!),
            (;
                name = "Pirnay, scales ≠ 1", nlp = WarmPirnayModel([4.5, 1.0]), options = (; nlp_scaling_max_gradient = 0.1),
                ran = solver -> MadNLP.get_cb(solver).obj_scale[] != 1, change! = new_θ!,
            ),
            (;
                name = "Pirnay, ShiftedPreset (Krylov iterator)", nlp = WarmPirnayModel([4.5, 1.0]), options = (; preset = MadNLP.ShiftedPreset),
                ran = solver -> hasproperty(MadNLP.get_iterator(solver), :op), change! = new_θ!,
            ),
            (;
                name = "Pirnay, dense, scales ≠ 1", nlp = WarmPirnayModel([4.5, 1.0]),
                options = (;
                    callback = MadNLP.DenseCallback, kkt_system = MadNLP.DenseKKTSystem, linear_solver = MadNLP.LapackCPUSolver,
                    nlp_scaling_max_gradient = 0.1,
                ),
                ran = solver -> MadNLP.get_cb(solver).con_scale[3] != 1, change! = new_θ!,     # the inequality's scale
            ),
            (;
                name = "infeasible, watchdog", nlp = CircQP(-1.0),
                options = (; watchdog_shortened_iter_trigger = 1, intermediate_callback = WatchdogSeen(Ref(false))),
                status = MadNLP.INFEASIBLE_PROBLEM_DETECTED, ran = solver -> MadNLP.get_intermediate_callback(solver).seen[],
                change! = nlp -> (nlp.meta.ucon[1] = 1.0),
            ),
            (;
                name = "QP with fixed variables (MakeParameter)", nlp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8]),
                options = (; sparse_kkt..., fixed_variable_treatment = MadNLP.MakeParameter), change! = nlp -> (nlp.meta.lvar[7] = nlp.meta.uvar[7] = 0.25),
            ),
            (;
                name = "nonconvex, equalities, CondensedPreset", nlp = NonconvexEqQP(), options = (; preset = MadNLP.CondensedPreset),
                ran = solver -> MadNLP.get_kkt(solver).eq_shift.step >= 0,    # the equality shift was retried
                change! = nlp -> (nlp.meta.lcon[1] = nlp.meta.ucon[1] = 0.6),
            ),
            (;
                name = "QP, BFGS", nlp = MadNLPTests.DenseDummyQP(zeros(10); m = 5),
                options = (;
                    kkt_system = MadNLP.DenseKKTSystem, hessian_approximation = MadNLP.BFGS, linear_solver = MadNLP.LapackCPUSolver,
                    nlp_scaling_max_gradient = 0.1,
                ),
                ran = solver -> MadNLP.get_cb(solver).obj_scale[] != 1, change! = nlp -> (nlp.meta.ucon[1] = 0.9),
            ),
            (;
                name = "HS15, L-BFGS", nlp = MadNLPTests.HS15NoHessianModel(), options = (; sparse_kkt..., hessian_approximation = MadNLP.CompactLBFGS),
                change! = nlp -> (nlp.meta.lcon[1] = 1.1),
            ),
            (;
                name = "two-stage QP, Schur complement", nlp = _twostage(),
                options = (;
                    kkt_system = MadNLP.SchurComplementKKTSystem, linear_solver = MadNLP.LapackCPUSolver,
                    kkt_options = MadNLPTests.schur_opts(; ns = 3, nv = 1, nd = 1, nc = 1),
                ),
                change! = nlp -> (nlp.meta.lcon .= nlp.meta.ucon .= 0.5),
            ),
            (;
                name = "infeasible, restoration and the feasibility fallback", nlp = CircQP(-1.0),
                status = MadNLP.INFEASIBLE_PROBLEM_DETECTED, ran = solver -> MadNLP.get_RR(solver).n_rescues > 0,
                change! = nlp -> (nlp.meta.ucon[1] = 1.0),
            ),
            (; name = "a new objective sense", nlp = SenseQP(), change! = nlp -> (nlp.minimize[] = false), solved = maximized),
            (;
                name = "a new objective sense, wrapper model", nlp = MadNLP.SparseWrapperModel(Array, SenseQP()),
                change! = nlp -> (nlp.inner.minimize[] = false), solved = maximized,
            ),
            (;
                name = "a new objective sense, model barrier", nlp = MadNLP.ModelBarrier(MadNLP.SparseWrapperModel(Array, SenseQP())),
                change! = nlp -> (nlp.inner.inner.minimize[] = false), solved = maximized,
            ),
        ]
        nlp, options = case.nlp, get(case, :options, (;))
        reference = _solver(nlp; options...)
        @test MadNLP.solve!(reference).status == get(case, :status, MadNLP.SOLVE_SUCCEEDED)
        @test get(case, :ran, Returns(true))(reference)
        solver = _perturb!(_solved(nlp; options...))
        # the whole state right after the next initialization, field by field
        used = _perturb!(_solved(nlp; options...))
        MadNLP.initialize!(MadNLP.reset!(used))
        unused = _solver(nlp; options...)
        MadNLP.initialize!(unused)
        @test _state_diff(used, unused; skip = _ITERATION_SCRATCH) == String[]
        # and after the solve, scratch space included
        MadNLP.solve!(MadNLP.reset!(solver))
        @test _state_diff(solver, reference) == String[]
        # after solving another instance, the new instance's solve
        case.change!(nlp)
        again = MadNLP.solve!(MadNLP.reset!(solver))
        @test _same_solve(again, MadNLP.solve!(_solver(nlp; options...)))
        @test get(case, :solved, Returns(true))(nlp, again)
    end
end
