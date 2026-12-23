"""
The Julia half of adapters/sparlectra_adapter.py (settings and their
justification are documented there). It lives in the image, not in
adapters/, because it is compiled into it: the workload at the bottom runs
load, solve and solution (and the state-estimation half, se.jl) on a 3-bus MATPOWER case and on Sparlectra's own
CGMES demo (case14, without its SV) at build time, so every fresh process
starts with native code instead of spending its first case in the JIT.
Changing this file needs `docker/build.sh sparlectra`.

It depends on PythonCall (unused here) for the same reason as
GridBenchSienna: juliacall loads PythonCall first, and code compiled without
it is invalidated by PythonCall's method definitions. It loads KLU (unused
here too) because that activates Sparlectra's KLU extension, which makes
KLU the sparse LU of a power-mode solve (UMFPACK otherwise).
"""
module GridBenchSparlectra

using KLU: KLU
using Logging
using PrecompileTools: @compile_workload, @setup_workload
using PythonCall: PythonCall
using Sparlectra
using Sparlectra.Batch: InjectionScenarios, runInjectionBatch
using SparlectraAdapters: SparlectraAdapters

const SP = Sparlectra

struct Model
    net::SP.Net
    vm0::Vector{Union{Nothing,Float64}}   # imported start state, restored before every solve
    va0::Vector{Union{Nothing,Float64}}
    types0::Vector{SP.NodeType}           # bus types as imported, restored before every solve
    nodes::Vector{Int}                    # node index of each id
    ids::Vector{String}                   # MATPOWER bus number, or TopologicalNode mRID
    vn_kV::Vector{Float64}                # 1.0 for MATPOWER (p.u. out), nominal kV for CGMES
end

function Model(net::SP.Net, nodes::Vector{Int}, ids::Vector{String}, vn_kV::Vector{Float64})
    @assert SP.power_mode_linear_solver_backend() === :klu "Sparlectra's KLU extension is not loaded"
    # Isolated buses (MATPOWER type 4, CGMES buses without an energised
    # branch) are excluded from the solve and so from the solution.
    keep = [SP.getNodeType(net.nodeVec[k]) != SP.Isolated for k in nodes]
    # The common flat start, as MATPOWER's runpf and the other adapters use
    # it: PV and slack buses at their generators' voltage setpoints, PQ buses
    # at 1 p.u., every angle 0. Sparlectra's own flat start would take PV
    # magnitudes and the slack angle from the node, i.e. from the case's bus
    # VM/VA columns, which are not setpoints (and on PEGASE not a solution).
    vset = SP._bus_voltage_setpoints_from_prosumers(net)
    V0 = ComplexF64[SP.getNodeType(n) in (SP.PV, SP.Slack) ? vset[k] : 1.0 for (k, n) in enumerate(net.nodeVec)]
    # Star points of three-winding transformers (CGMES; no bus of the case)
    # start at the ratio of their stiffest winding, as in Sparlectra's own
    # flat start: at 1 p.u. cgmes_minigrid diverges.
    SP._aux_bus_flat_start!(V0, net, findfirst(n -> SP.getNodeType(n) == SP.Slack, net.nodeVec))
    m = Model(net, abs.(V0), rad2deg.(angle.(V0)), [n._nodeType for n in net.nodeVec], nodes[keep], ids[keep], vn_kV[keep])
    restore!(m)
    return m
end

"""The flat start and the imported bus types into the nodes. A solve
overwrites both: it writes its internal types back, turning every Isolated
bus into PQ, so a second solve on the same Net would include unconnected
buses and diverge."""
function restore!(m::Model)
    for (k, node) in enumerate(m.net.nodeVec)
        node._vm_pu = m.vm0[k]
        node._va_deg = m.va0[k]
        node._nodeType = m.types0[k]
    end
end

function load_matpower(path::AbstractString)
    net = SparlectraAdapters.createNetFromMatPowerFile(;
        filename = String(path),
        flatstart = true,
        enable_pq_gen_controllers = false,
        bus_shunt_model = :admittance,
        matpower_shift_sign = 1.0,
        matpower_shift_unit = :deg,
        matpower_ratio = :normal,
        tap_changer_model = :ideal,
        matpower_pv_voltage_source = :gen_vg,
        matpower_dcline_mode = :pf_injections,
    )
    # Explicit join: addBus! records each node's MATPOWER bus number.
    n = length(net.nodeVec)
    @assert length(net.busOrigIdxDict) == n "not every node carries its MATPOWER bus number"
    nodes = collect(1:n)
    ids = [string(net.busOrigIdxDict[k]) for k in nodes]
    @assert allunique(ids) "MATPOWER bus numbers are not unique across nodes"
    return Model(net, nodes, ids, ones(n))
end

function load_cgmes(path)   # a file, zip or directory, or a vector of them
    result = SparlectraAdapters.importCGMES(;
        path = path,
        baseMVA = 100.0,
        bus_shunt_model = :admittance,
        require_boundary = true,
        tap_control = false,
        machine_control = false,
        multi_slack = false,
        hvdc_mode = :injections,
        equivalent_injection_as_source = false,
        read_dynamics = false,
    )
    net = result.net
    # Explicit join: the importer names each bus after its TopologicalNode
    # (topo.bus_name); per-side boundary buses and auxiliary buses have no TN
    # of their own and are left out.
    tns = [tn for (tn, bus) in result.topo.bus_name if haskey(net.busDict, bus)]
    nodes = [net.busDict[result.topo.bus_name[tn]] for tn in tns]
    @assert allunique(nodes) "two TopologicalNodes map onto one bus"
    return Model(net, nodes, tns, [result.topo.vn_kV[tn] for tn in tns])
end

"""The solve settings (see adapters/sparlectra_adapter.py). `gpu`: every
Newton step's linear system on cuDSS; power mode keeps a CPU LU, so it is off
then. The loop counts mismatch evaluations, so `max_iterations + 1` allows
exactly `max_iterations` Newton steps. `flatstart = false`: the start is the
one in the nodes (`restore!`)."""
settings(tol::Float64, max_iterations::Int; gpu::Bool = false, power_mode::Bool = !gpu, gpu_fast_mode::Bool = false) =
    SP.PowerFlowConfig(;
        method = :rectangular,
        newton_update = :polar,
        power_mode = power_mode,
        max_iter = max_iterations + 1,
        tol = tol,
        autodamp = false,
        rescue = false,
        wrong_branch_detection = :off,
        wrong_branch_rescue = false,
        merit = SP.MeritLineSearchConfig(enabled = false),
        trust_region = SP.TrustRegionConfig(enabled = false),
        start_mode = SP.StartModeConfig(flatstart = false, angle_mode = :classic, voltage_mode = :classic,
                                        start_projection = false, rotate_behind_pst = false),
        start_current_iteration = SP.StartCurrentIterationConfig(enabled = false),
        apslf_start = SP.ApslfStartConfig(enabled = false),
        qlimits = SP.QLimitConfig(ignore_q_limits = true),
        distributed_slack = SP.DistributedSlackConfig(enabled = false),
        dc = SP.DcPowerFlowConfig(fallback = false),
        compute_backend = SP.ComputeBackendConfig(mode = gpu ? :gpu : :cpu, gpu_precision = :float64,
                                                  gpu_fallback_to_cpu = false, gpu_fast_mode = gpu_fast_mode),
    )

"""One solve from the voltages in the nodes. Returns the number of Newton
steps, or -1 if not converged."""
function runpf!(net::SP.Net, cfg::SP.PowerFlowConfig)
    iters, status = SP.runpf!(net; config = cfg)
    return status == 0 ? iters - 1 : -1
end

"""One solve from the common flat start."""
function solve!(m::Model, cfg::SP.PowerFlowConfig)
    restore!(m)
    return runpf!(m.net, cfg)
end

"""Where the last solve's linear systems were solved, by the solver's own status."""
compute_backend(m::Model) = string(get(SP.rectangular_pf_status(m.net), :compute_backend, :cpu))

"""Ids, |V| (p.u. for MATPOWER, kV for CGMES) and angle in degrees."""
function solution(m::Model)
    nodes = m.net.nodeVec
    vm = [nodes[k]._vm_pu * vn for (k, vn) in zip(m.nodes, m.vn_kV)]
    va = [nodes[k]._va_deg for k in m.nodes]
    return m.ids, vm, va
end

"""
A sweep of operating points on one MATPOWER `Model`, for
`runInjectionBatch` (adapters/sparlectra_batch_adapter.py). Its scenarios are
one factor per bus and scenario on the P and Q of the bus's loads
(`scale`, buses x scenarios); generators keep their setpoints. So:

- a loaded bus without a generator takes the factor of its demand, one for P
  and Q (asserted: a sweep that changes them apart cannot be stated);
- a generator bus takes its dispatch change as the opposite change of its
  load's P. Only the net P of a PV bus enters the equations, so this is the
  same problem; its load's Q is scaled along, which is in no equation either
  (asserted: PV or slack bus). A generator bus without a load gets one of
  1 MW, and its generator 1 MW more.

`numbers`: MATPOWER bus numbers of the rows of the change matrices, joined
through `busOrigIdxDict`.
"""
struct Sweep
    nodes::Vector{Int}          # node of each row
    base::Vector{Float64}       # what row's change is relative to: the bus's load P, or Q where it has no P
    use_q::Vector{Bool}
    scale::Matrix{Float64}      # nodes x scenarios
    result::Base.RefValue{Any}
end

function load_sweep(m::Model, numbers::AbstractVector, dp_load::AbstractMatrix, dq_load::AbstractMatrix,
                    dp_gen::AbstractMatrix)
    net = m.net
    node_of = Dict(Int(n) => k for (k, n) in net.busOrigIdxDict)
    nodes = [node_of[Int(b)] for b in numbers]
    @assert allunique(nodes)
    loads, gens = [Int[] for _ in net.nodeVec], [Int[] for _ in net.nodeVec]
    for (j, p) in enumerate(net.prosumpsVec)
        push!((SP.isGenerator(p) ? gens : loads)[Int(p.comp.cFrom_bus)], j)
    end
    total(js, f) = sum(something(getfield(net.prosumpsVec[j], f), 0.0) for j in js; init = 0.0)
    base, use_q = zeros(length(nodes)), fill(false, length(nodes))
    for (i, node) in enumerate(nodes)
        p, q = total(loads[node], :pVal), total(loads[node], :qVal)
        if any(!=(0.0), view(dp_gen, i, :))
            @assert m.types0[node] in (SP.PV, SP.Slack) "bus $(numbers[i]): a generator whose P changes at a PQ bus"
            @assert !isempty(gens[node]) "bus $(numbers[i]): no generator prosumer"
            if p == 0.0
                SP.addProsumer!(; net = net, busName = net.nodeVec[node].comp.cName, type = "LOAD", p = 1.0, q = 0.0,
                                defer_bus_type_refresh = true)
                net.prosumpsVec[gens[node][1]].pVal = something(net.prosumpsVec[gens[node][1]].pVal, 0.0) + 1.0
                p = 1.0
            end
        else
            @assert all(k -> isapprox(dp_load[i, k] * q, dq_load[i, k] * p; atol = 1e-9 * max(1.0, abs(p * q))),
                        axes(dp_load, 2)) "bus $(numbers[i]): P and Q of the load change by different factors"
            use_q[i] = p == 0.0
        end
        base[i] = use_q[i] ? (q == 0.0 ? 1.0 : q) : p
    end
    s = Sweep(nodes, base, use_q, ones(length(net.nodeVec), size(dp_load, 2)), Ref{Any}(nothing))
    set_inputs!(s, dp_load, dq_load, dp_gen)
    return s
end

"""The values of a sweep in place of those `s` holds."""
function set_inputs!(s::Sweep, dp_load::AbstractMatrix, dq_load::AbstractMatrix, dp_gen::AbstractMatrix)
    for k in axes(dp_load, 2), i in eachindex(s.nodes)
        change = s.use_q[i] ? dq_load[i, k] : dp_load[i, k] - dp_gen[i, k]
        s.scale[s.nodes[i], k] = 1.0 + change / s.base[i]
    end
    return nothing
end

"""The base case from the common flat start and every scenario from its
solution, in one call. Returns how many scenarios did not converge."""
function solve_sweep!(m::Model, s::Sweep, cfg::SP.PowerFlowConfig, workers::Int, executor::Symbol;
                      gpu_strategy::Symbol = :sequential)
    restore!(m)
    s.result[] = runInjectionBatch(m.net, InjectionScenarios(s.scale, :custom, nothing); config = cfg, start = :base,
        backend = cfg.compute_backend.mode, gpu_strategy = gpu_strategy, executor = executor,
        parallel_enabled = workers > 1, max_processes = workers, parallel_max_tasks = workers,
        parallel_min_work_items = 1, blas_threads = 1)
    return count(!, s.result[].converged)
end

"""A Symbol from Python, which has none."""
symbol(s) = Symbol(string(s))

"""Voltages of the last sweep, nodes (in `m.ids` order) x scenarios."""
sweep_solution(m::Model, s::Sweep) = (view(s.result[].vm, m.nodes, :), view(s.result[].va_deg, m.nodes, :))

"""Which executor and how many workers the last sweep ran on."""
sweep_stats(s::Sweep) = (string(s.result[].backend), string(get(s.result[].stats, :executor, :none)),
                         Int(get(s.result[].stats, :workers, 0)))

"""
N-1 on one MATPOWER `Model`, for the contingency benchmark
(adapters/sparlectra_n1_adapter.py): the base case from the common flat
start, then every outage with its branch's status (and both end statuses)
set to 0, as Sparlectra's own scenario engine takes a branch out, started
from the base solution held in the nodes, the branch put back afterwards.
`rows`: 0-based branch rows of the `.m`; Sparlectra's importer makes
`branchVec[row + 1]` of each, asserted by its buses.
"""
struct Outages
    branches::Vector{Int}
    vm::Vector{Float64}   # base solution, written by solve_base!
    va::Vector{Float64}
end

function load_outages(m::Model, rows::AbstractVector, from::AbstractVector, to::AbstractVector)
    number(node) = Int(m.net.busOrigIdxDict[node])
    branches = [Int(r) + 1 for r in rows]
    for (b, f, t) in zip(branches, from, to)
        br = m.net.branchVec[b]
        @assert (number(br.fromBus), number(br.toBus)) == (Int(f), Int(t)) "branch row $(b - 1) is not $f-$t"
    end
    n = length(m.net.nodeVec)
    return Outages(branches, zeros(n), zeros(n))
end

function solve_base!(m::Model, o::Outages, cfg::SP.PowerFlowConfig)
    steps = solve!(m, cfg)
    o.vm .= [node._vm_pu for node in m.net.nodeVec]
    o.va .= [node._va_deg for node in m.net.nodeVec]
    return steps
end

function solve_outage!(m::Model, o::Outages, k::Int, cfg::SP.PowerFlowConfig)
    br = m.net.branchVec[o.branches[k]]
    br.status, br.from_status, br.to_status = 0, 0, 0
    for (i, node) in enumerate(m.net.nodeVec)
        node._vm_pu = o.vm[i]
        node._va_deg = o.va[i]
        node._nodeType = m.types0[i]
    end
    steps = runpf!(m.net, cfg)
    br.status, br.from_status, br.to_status = 1, 1, 1
    return steps
end

include("se.jl")

"""Versions of the packages that make up the tool, for the results' metadata."""
versions() = Dict(
    "Sparlectra" => pkgversion(Sparlectra),
    "SparlectraAdapters" => pkgversion(SparlectraAdapters),
    "AnalyticLoadFlow" => pkgversion(SP.AnalyticLoadFlow),
    "KLU" => pkgversion(KLU),
)

# Info and warning logs off: the importers log per case and per defect,
# which would be timed. Errors still print.
quiet() = Logging.disable_logging(Logging.Warn)

@setup_workload begin
    case = """
    function mpc = gb3
    mpc.version = '2';
    mpc.baseMVA = 100;
    mpc.bus = [
        1 3 0  0  0 0 1 1 0 110 1 1.1 0.9;
        2 2 0  0  0 0 1 1 0 110 1 1.1 0.9;
        3 1 90 30 0 0 1 1 0 110 1 1.1 0.9;
    ];
    mpc.gen = [
        1 0  0 300 -300 1.02 100 1 250 0 0 0 0 0 0 0 0 0 0 0 0;
        2 50 0 300 -300 1.01 100 1 250 0 0 0 0 0 0 0 0 0 0 0 0;
    ];
    mpc.branch = [
        1 2 0.01 0.1 0.02 0 0 0 0    0 1 -360 360;
        2 3 0.01 0.1 0.02 0 0 0 0.98 0 1 -360 360;
        1 3 0.02 0.2 0.04 0 0 0 0    0 1 -360 360;
    ];
    """
    path = joinpath(mktempdir(), "gb3.m")
    write(path, case)
    demo = joinpath(pkgdir(SparlectraAdapters), "data", "cgmes_demo", "sp_case14")
    profiles = [joinpath(demo, f) for f in readdir(demo) if endswith(f, ".xml") && !occursin("_SV", f)]
    @compile_workload begin
        Logging.with_logger(Logging.NullLogger()) do
            redirect_stdout(devnull) do
                cfg = settings(1e-8, 30)
                m = load_matpower(path)
                solve!(m, cfg)
                solution(m)
                sw = load_sweep(m, [2, 3], [0.0 0.0; 9.0 -9.0], [0.0 0.0; 3.0 -3.0], [2.0 -2.0; 0.0 0.0])
                solve_sweep!(m, sw, cfg, 1, :auto)
                sweep_solution(m, sw)
                o = load_outages(m, [0, 2], [1, 1], [2, 3])
                solve_base!(m, o, cfg)
                solve_outage!(m, o, 1, cfg)
                solution(m)
                # vm at 1, P/Q injections at 2 and 3, P/Q from-end flow on row 0
                se = load_se(path, [0, 1, 2, 1, 2, 3, 4], [1, 2, 2, 3, 3, 0, 0], [-1, -1, -1, -1, -1, 0, 0],
                             [0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 2, 2],
                             [1.02, 50.0, 10.0, -90.0, -30.0, 20.0, 5.0], [0.004, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                             1e-8, 30)
                estimate!(se)
                se_solution(se)
                m = load_cgmes(profiles)
                solve!(m, cfg)
                solution(m)
            end
        end
    end
end

end
