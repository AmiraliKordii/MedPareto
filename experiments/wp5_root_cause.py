"""Read-only WP5 diagnostics. Writes only the separate RCA results directory."""

import argparse
from collections import Counter, defaultdict
import ctypes
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort

from medpareto.onnx_bench import benchmark_inputs, environment_metadata
from medpareto.medical_reference import sha256_file


ROOT = Path("results/wp5_models_v1")
OUT = Path("results/wp5_root_cause_v1")
MODELS = ("reference", "A", "B", "C")
LOCK = Path("configs/wp5_selection_lock.json")
LOCK_HASH = "4931a9b0d484db514abd63f7805ea186ea235b6875f112b0d4fd6715e3fe4ead"


def integrity():
    assert sha256_file(LOCK) == LOCK_HASH
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    assert all(sha256_file(Path(path)) == digest for path, digest in lock["files"].items())
    assert not Path(lock["selection_output_dir"]).exists()


def data():
    images, ids, _ = benchmark_inputs(Path("data/wp4_partition_v1/development_only.npz"), Path("data/wp4_partition_v1/partition_manifest.json"), Path("results/wp4_reference_v1/reference_run.json"))
    return [{"image": images[i:i+1]} for i in range(len(images))], ids


def session(name, *, threads=4, spinning=False, optimization="all", profile=None, optimized=None, model_path=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = {"all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL, "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL}[optimization]
    options.add_session_config_entry("session.intra_op.allow_spinning", str(int(spinning)))
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    if profile is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile.resolve())
    if optimized is not None:
        options.optimized_model_filepath = str(optimized)
    path = model_path if model_path is not None else ROOT / f"{name}.onnx"
    result = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    assert result.get_providers() == ["CPUExecutionProvider"]
    return result


def stats(samples):
    a = np.asarray(samples, dtype=float)
    return {"n": len(a), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)), "mean_ms": float(a.mean()), "cv": float(a.std(ddof=1)/a.mean()), "throughput_per_second": float(1000/a.mean())}


def system_cpu_times():
    values = [ctypes.c_ulonglong() for _ in range(3)]
    if ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(v) for v in values)):
        return tuple(v.value for v in values)
    return None


def timed(s, feeds, warmups=20, count=30):
    for feed in feeds[:warmups]: s.run(None, feed)
    start_cpu = system_cpu_times(); process_start = time.process_time(); start_wall = time.perf_counter()
    times = []
    for feed in feeds[:count]:
        start = time.perf_counter_ns(); s.run(None, feed); times.append((time.perf_counter_ns()-start)/1e6)
    wall = time.perf_counter()-start_wall; process = time.process_time()-process_start; end_cpu = system_cpu_times()
    busy = None
    if start_cpu and end_cpu:
        idle,kernel,user = [b-a for a,b in zip(start_cpu,end_cpu)]
        if kernel+user: busy = 100*(1-idle/(kernel+user))
    return times, {"system_cpu_percent":busy,"process_cpu_core_equivalents":process/wall}


def summarize_trace(path, count):
    events = json.loads(path.read_text(encoding="utf-8"))
    runs = [event for event in events if event.get("name") == "model_run" and event.get("ph") == "X"][-count:]
    if len(runs) != count: raise AssertionError(f"Expected {count} run events; got {len(runs)}")
    nodes = defaultdict(list); types = defaultdict(list); providers = Counter(); per_run = []
    for run in runs:
        start,end = run["ts"],run["ts"]+run["dur"]
        selected = [e for e in events if e.get("cat")=="Node" and e.get("name","").endswith("_kernel_time") and start<=e["ts"]<end]
        subtotals = defaultdict(float)
        for event in selected:
            args = event.get("args",{}); op=args.get("op_name","unknown"); name=event["name"].removesuffix("_kernel_time"); duration=event["dur"]/1000
            providers[args.get("provider","unknown")]+=1; subtotals[op]+=duration
            nodes[(name,op)].append(duration)
        for op,value in subtotals.items(): types[op].append(value)
        per_run.append({"model_run_ms":run["dur"]/1000,"node_sum_ms":sum(subtotals.values())})
    return {"count": count,"providers":dict(providers),"run_stats":stats([x["model_run_ms"] for x in per_run]),"mean_node_sum_ms":float(np.mean([x["node_sum_ms"] for x in per_run])),"operators":{op:{"mean_ms_per_run":sum(values)/count,"events_in_runs":len(values)} for op,values in types.items()},"nodes":[{"name":name,"op":op,"mean_ms_per_run":sum(values)/count,"calls":len(values)} for (name,op),values in sorted(nodes.items(),key=lambda item:-sum(item[1]))]}


def profile():
    feeds,ids=data(); report={"environment":environment_metadata(),"unit_ids":ids[:30],"models":{}}
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        for name in MODELS:
            optimized=Path(temporary)/f"{name}.onnx"
            start=time.perf_counter(); s=session(name,profile=OUT/f"trace_{name}",optimized=optimized); load=time.perf_counter()-start
            times,util=timed(s,feeds); trace=Path(s.end_profiling()); del s
            result=summarize_trace(trace,30); graph=onnx.load(optimized)
            result.update({"trace":trace.name,"wall_timing_with_profiler":stats(times),"utilization":util,"session_loading_seconds":load,"optimized_graph_ops":dict(Counter(n.op_type for n in graph.graph.node)),"optimized_graph_nodes":[{"name":n.name,"op":n.op_type,"domain":n.domain,"inputs":list(n.input),"outputs":list(n.output)} for n in graph.graph.node]})
            report["models"][name]=result
            print(name,"profiled",result["run_stats"],flush=True)
    (OUT/"operator_profile.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


def fallback_weight_nodes(name, graph):
    report=json.loads((OUT/"operator_profile.json").read_text())
    weight_names={node["inputs"][1] for node in report["models"][name]["optimized_graph_nodes"] if node["op"]=="Conv"}
    initializers={tensor.name:tensor for tensor in graph.graph.initializer}
    return [node for node in graph.graph.node if node.op_type=="DequantizeLinear" and node.output[0] in weight_names and all(i in initializers for i in node.input)]


def materialize_weight(graph, node):
    from onnx.reference import ReferenceEvaluator
    initializers={tensor.name:onnx.numpy_helper.to_array(tensor) for tensor in graph.graph.initializer}
    value=ReferenceEvaluator(node,opsets={"":17}).run(None,{key:initializers[key] for key in node.input})[0]
    return onnx.numpy_helper.from_array(value,name=node.output[0])


def cached_copy(name, path):
    graph=onnx.load(ROOT/f"{name}.onnx"); nodes=fallback_weight_nodes(name,graph)
    sizes=[]
    for node in nodes:
        value=materialize_weight(graph,node); sizes.append({"node":node.name,"float_bytes":len(value.raw_data)})
        graph.graph.initializer.append(value); graph.graph.node.remove(node)
    onnx.checker.check_model(graph); onnx.save(graph,path)
    return sizes


def micro():
    """Isolate the largest recurring constant weight DQ on allowed real activations."""
    feeds,_=data(); graph=onnx.load(ROOT/"A.onnx")
    node=next(n for n in fallback_weight_nodes("A",graph) if n.name=="onnx::Conv_248_DequantizeLinear")
    conv=next(n for n in graph.graph.node if n.op_type=="Conv" and n.input[1]==node.output[0]); activation=conv.input[0]
    bias_producer=next((n for n in graph.graph.node if conv.input[2] in n.output),None)
    nodes=[node]+([bias_producer] if bias_producer is not None else [])+[conv]
    names={i for n in nodes for i in n.input}; initializers=[t for t in graph.graph.initializer if t.name in names]
    shape=[1,512,4,4]; helper=onnx.helper
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        temp=Path(temp); exposing=temp/"expose.onnx"
        graph.graph.output.append(helper.make_tensor_value_info(activation,onnx.TensorProto.FLOAT,shape)); onnx.save(graph,exposing)
        s=session("A",model_path=exposing); activations=[{activation:s.run([activation],feed)[0]} for feed in feeds[:30]]; del s
        def micro_model(cached):
            path=temp/("cached.onnx" if cached else "runtime.onnx")
            ns=nodes[1:] if cached else nodes
            tensors=initializers+[materialize_weight(graph,node)] if cached else initializers
            graph_def=helper.make_graph(ns,"isolated_fallback_conv",[helper.make_tensor_value_info(activation,onnx.TensorProto.FLOAT,shape)],[helper.make_tensor_value_info(conv.output[0],onnx.TensorProto.FLOAT,shape)],tensors)
            model=helper.make_model(graph_def,opset_imports=list(graph.opset_import),ir_version=graph.ir_version);onnx.checker.check_model(model);onnx.save(model,path);return path
        paths={"runtime_dq":micro_model(False),"cached_weight":micro_model(True)}
        sessions={key:session("A",model_path=path,optimization="disabled") for key,path in paths.items()}
        outputs={key:s.run(None,activations[0])[0] for key,s in sessions.items()};error=float(np.max(np.abs(outputs["runtime_dq"]-outputs["cached_weight"])))
        results={key:stats(timed(s,activations,warmups=15,count=30)[0]) for key,s in sessions.items()}; sessions.clear()
    report={"node":node.name,"conv":conv.name,"input_shape":shape,"weight_float_bytes":len(materialize_weight(graph,node).raw_data),"max_output_error":error,"optimization":"disabled for both micrographs","results":results}
    (OUT/"micro.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2),flush=True)


def cached_diagnostic():
    feeds,_=data(); report={"models":{}}
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        for name in ("A","B","C"):
            path=Path(temp)/f"{name}_cached.onnx"; materialized=cached_copy(name,path)
            baseline=session(name); cached=session(name,model_path=path)
            original=np.array([baseline.run(None,f)[0].item() for f in feeds[:30]]); actual=np.array([cached.run(None,f)[0].item() for f in feeds[:30]])
            timings={"baseline":[],"cached_fallback_weights":[]}; block_results=[]
            for block in range(3):
                order=[("baseline",baseline),("cached_fallback_weights",cached)]
                if block%2: order.reverse()
                for key,s in order:
                    times,util=timed(s,feeds);timings[key].extend(times);block_results.append({"block":block+1,"variant":key,"times_ms":times,"utilization":util})
            report["models"][name]={"materialized_weights":materialized,"max_probability_error":float(np.max(abs(original-actual))),"decision_disagreements":int(np.count_nonzero((original>=.8463851809501648)!=(actual>=.8463851809501648))),"summary":{key:stats(values) for key,values in timings.items()},"blocks":block_results};del baseline,cached,s
            print(name,report["models"][name]["summary"],flush=True)
    (OUT/"cached_diagnostic.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


def fanout_diagnostic():
    """Test whether dedicated activation DQ edges restore convolution fusion."""
    import copy
    feeds,_=data(); graph=onnx.load(ROOT/"A.onnx")
    consumers=defaultdict(list)
    for node in graph.graph.node:
        for i in node.input: consumers[i].append(node)
    replacements={}; clones=[]
    for dq in graph.graph.node:
        if dq.op_type!="DequantizeLinear" or len(consumers[dq.output[0]])<2: continue
        for i,consumer in enumerate(consumers[dq.output[0]][1:],1):
            clone=copy.deepcopy(dq); clone.name=f"{dq.name}_diagnostic_{i}";clone.output[0]=f"{dq.output[0]}_diagnostic_{i}"
            replacements[consumer.name,dq.output[0]]=clone.output[0];clones.append((dq.name,clone))
    ordered=[]
    for node in graph.graph.node:
        for i,value in enumerate(node.input):
            if (node.name,value) in replacements:node.input[i]=replacements[node.name,value]
        ordered.append(node);ordered.extend(clone for parent,clone in clones if parent==node.name)
    del graph.graph.node[:];graph.graph.node.extend(ordered);onnx.checker.check_model(graph)
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        temp=Path(temp); path=temp/"dedicated_dq.onnx";onnx.save(graph,path)
        original=session("A",optimized=temp/"original_optimized.onnx");modified=session("A",model_path=path,optimized=temp/"modified_optimized.onnx")
        actual=np.array([modified.run(None,f)[0].item() for f in feeds[:30]]);expected=np.array([original.run(None,f)[0].item() for f in feeds[:30]])
        counts={key:dict(Counter(n.op_type for n in onnx.load(temp/f"{key}_optimized.onnx").graph.node)) for key in ("original","modified")}
        timings={"original":[],"modified":[]}
        for block in range(3):
            order=[("original",original),("modified",modified)]
            if block%2:order.reverse()
            for key,s in order:timings[key].extend(timed(s,feeds)[0])
        del original,modified,s
    result={"cloned_shared_dq_edges":len(clones),"optimized_ops":counts,"max_probability_error":float(np.max(abs(actual-expected))),"binary_disagreements":int(np.count_nonzero((actual>=.8463851809501648)!=(expected>=.8463851809501648))),"summary":{key:stats(values) for key,values in timings.items()}}
    (OUT/"fanout_diagnostic.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


def controlled():
    feeds,ids=data(); conditions={"baseline":{},"threads_1":{"threads":1},"spinning_on":{"spinning":True},"optimization_extended":{"optimization":"extended"}}
    rng=np.random.default_rng(20261218); report={"unit_ids":ids[:30],"conditions":conditions,"blocks":[],"environment":environment_metadata()}; pooled=defaultdict(list)
    # Matched randomized order, 3 small blocks per setting with 30 timed images each.
    for block in range(3):
        for condition in rng.permutation(list(conditions)):
            for name in rng.permutation(MODELS):
                s=session(name,**conditions[condition]); times,util=timed(s,feeds); del s
                report["blocks"].append({"block":block+1,"condition":condition,"model":name,"times_ms":times,"utilization":util}); pooled[condition,name].extend(times)
                print(block+1,condition,name,round(np.median(times),3),flush=True)
    report["summary"]={condition:{name:stats(pooled[condition,name]) for name in MODELS} for condition in conditions}
    (OUT/"controlled.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("profile","micro","controlled","cached","fanout"));args=parser.parse_args()
    integrity(); OUT.mkdir(exist_ok=True); {"profile":profile,"micro":micro,"controlled":controlled,"cached":cached_diagnostic,"fanout":fanout_diagnostic}[args.stage](); integrity()
