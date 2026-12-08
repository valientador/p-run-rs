"""Render Markdown and a self-contained HTML comparison with local WAV players."""
from html import escape
import json
import math
import statistics

from run_benchmark import read


class Report:
    def __init__(self, reproduction):
        self.blocks = []
        self.reproduction = reproduction

    def section(self, title):
        self.blocks.append(("h2",title))

    def line(self, text):
        self.blocks.append(("p",text))

    def table(self, headers, rows):
        self.blocks.append(("table",headers,rows))

    def markdown(self):
        body = ["# P-Run Native CPU Comparative Benchmark v1\n"]
        for kind, *data in self.blocks:
            if kind == "h2":
                body.append("## "+data[0])
            elif kind == "p":
                body.append(data[0])
            else:
                headers, rows = data
                line = lambda row: "| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |"
                body.append("\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)]))
        body += ["## Reproduction Instructions", "```powershell\n"+self.reproduction+"\n```"]
        return "\n\n".join(body)+"\n"

    def html(self):
        body = []
        for kind, *data in self.blocks:
            if kind in ("h2","p"):
                element = f"<{kind}>{escape(data[0])}</{kind}>"
            else:
                headers, rows = data
                head = "".join(f"<th>{escape(str(cell))}</th>" for cell in headers)
                content = "".join("<tr>"+"".join(f"<td>{escape(str(cell))}</td>" for cell in row)+"</tr>" for row in rows)
                element = f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{content}</tbody></table></div>'
            body.append(element)
        return "\n".join(body)


def amount(value, digits=1):
    return f"{value:,.{digits}f}"


def pct(v):
    return f"{v:.2%}"


def pooled(clips, mistakes, total):
    return sum(c[mistakes] for c in clips) / sum(c[total] for c in clips)


def render(cfg, dataset, rows, root):
    env = read(root / "environment.json")
    model = read(root / "model-manifest.json")["configurations"]
    raw = read(root / "raw-results.json")
    release = env.get("benchmark_group") == "release"
    quality_path = root/"quality.json"
    quality = read(quality_path) if quality_path.exists() else {"clips":{}}
    clips = list(quality["clips"].values())
    main = [r for r in rows if r["phase"] == "main"]
    cases = {c["id"]:c for c in dataset}
    index = {(r["model"],r["threads"],r["case"]):r for r in main}
    label = lambda mid: model[mid]["label"]
    command = ("--phase performance --group release --results .local/release-cpu"
               if release else "--phase all --asr-device auto")
    doc = Report("cargo build --release --example comparative_bench\n"
                 f"python benchmarks/comparative-v1/run_benchmark.py {command}")
    doc.section("Executive Summary")
    doc.line(f"{len(raw)} completed process configurations and {len(main)} main timing rows on {env['cpu']}. The main protocol uses eight denoising steps.")
    for threads in cfg["threads"]:
        group=[r for r in main if r["threads"]==threads]
        best=[]
        for case in ("uk-short","en-medium","de-long"):
            choices=[r for r in group if r["case"]==case]
            if choices:
                winner=min(choices,key=lambda r:r["median_ms"])
                best.append(f"{case} {label(winner['model'])} ({amount(winner['median_ms'],0)} ms)")
        if best:
            doc.line(f"Fastest at {threads} thread(s) — " + " · ".join(best) + ".")
    smallest=min(model,key=lambda mid:model[mid]["model_bytes"])
    doc.line(f"Smallest model file set — {label(smallest)}, {amount(model[smallest]['model_bytes']/2**20,2)} MiB.")
    if main:
        peaks={(mid,t):max(r["peak_mib"] for r in main if r["model"]==mid and r["threads"]==t)
               for mid,t,_ in index}
        for threads in sorted({t for _,t in peaks}):
            key=min((k for k in peaks if k[1]==threads),key=peaks.get)
            doc.line(f"Lowest observed peak over the three main texts at {threads} thread(s) — {label(key[0])}, {amount(peaks[key],2)} MiB.")

    doc.section("Hardware & Software Environment")
    fields = [
        ("CPU",env["cpu"]),("Topology",f"{env['physical_cores']} cores / {env['logical_processors']} logical CPUs"),
        ("Architecture",env["architecture"]),("Installed RAM",f"{env['installed_ram_bytes']/2**30:.1f} GiB"),
        ("Windows",env["os"]),("Power plan",env["power_plan"]),("SIMD",", ".join(env["simd"])),
        ("Affinity",", ".join(f"{key}t {hex(value)}" for key,value in env["affinity"].items())),
        ("L3 domains",", ".join(env["l3_domain_masks"])),("Rust",env["rustc"]),("Python",env["python"]),
        ("NumPy",env["numpy"]),("ONNX Runtime",env["onnxruntime"]),("TTS provider","CPUExecutionProvider"),
        ("P-Run revision",env["engine_commit"]),("Measurement started",env["utc"]),
    ]
    if "asr" in env:
        asr=env["asr"]
        fields.append(("ASR",f"{asr['model']} / {asr['device']} / {asr['compute_type']}"))
        if asr.get("fallback"):
            fields.append(("ASR device fallback",asr["fallback"]))
        if asr.get("gpu"):
            fields.append(("ASR GPU and driver",asr["gpu"]))
    doc.table(["Parameter","Observed"],fields)

    doc.section("Model Size Comparison")
    doc.table(["Configuration","Model bytes","Model MiB","Runtime artifacts MiB","Python support MiB","Model + runtime MiB"],
              [[v["label"],f'{v["model_bytes"]:,}',amount(v["model_bytes"]/2**20,2),amount(v["runtime_bytes"]/2**20,2),
                amount(v.get("runtime_support_bytes",0)/2**20,2),
                amount(v["model_plus_runtime_bytes"]/2**20,2)] for v in model.values()])
    doc.line("Model size includes four graphs, model metadata and M1 style for ONNX, or one complete model package. Native artifacts count the Rust harness executable or the ORT binding and DLLs. The Python support column counts the installed CPython runtime, NumPy and ORT Python modules, excluding caches, tests, headers and documentation. System libraries are shared and excluded.")

    for title,threads in (("Single-thread CPU Performance",1),("Four-thread CPU Performance",4)):
        doc.section(title)
        doc.table(["Configuration","Text","N","P50 ms","Min ms","Max ms","Mean ms","SD ms","CV","Audio s","RTF","Real-time ×"],
            [[label(r["model"]),r["case"],r["n"],*(amount(r[k],1) for k in ("median_ms","min_ms","max_ms","mean_ms","stdev_ms")),
              pct(r["cv"]),amount(r["duration_s"],3),amount(r["rtf"],3),amount(r["realtime_x"],2)]
              for r in sorted(main,key=lambda r:(r["model"],r["case"])) if r["threads"]==threads])

    doc.section("Memory Consumption")
    processes=[]
    for task in raw.values():
        if task["phase"]!="main":
            continue
        task_rows=[r for r in main if r["key"]==task["key"]]
        if task_rows:
            processes.append((task,task_rows,max(task_rows,key=lambda r:r["peak_mib"])))
    doc.table(["Configuration","Threads","Baseline MiB","Post-load MiB","Peak MiB","Peak − baseline MiB"],
        [[label(t["model"]),t["threads"],*(amount(r[k],2) for k in ("baseline_mib","post_load_mib","peak_mib","increment_mib"))]
         for t,_,r in sorted(processes,key=lambda p:(p[0]["threads"],p[0]["model"]))])
    doc.line("Both runtimes use Windows process working-set counters. Peaks are cumulative through the main texts. ORT process working set includes CPython, NumPy and the native binding. Baseline-subtracted results are reported alongside absolute working set.")

    doc.section("Initialization Latency")
    doc.table(["Configuration","Threads","Model/metadata ms","Session ms","Total load ms","First UK request ms"],
        [[label(t["model"]),t["threads"],amount(t["load"]["model_ms"]),amount(t["load"]["session_ms"]),
          amount(t["load"]["model_ms"]+t["load"]["session_ms"]),amount(t["cases"][0]["first"]["ms"])]
         for t,_,_ in sorted(processes,key=lambda p:(p[0]["threads"],p[0]["model"]))])
    doc.line("Load timings come from fresh processes with the Windows file cache intact. ORT graph I/O and optimization both occur during session creation.")

    doc.section("Quantization Impact")
    comparisons=[
        ("01-original-fp32","03-tiny-fp32"),("02-robbiemed-int8","04-tiny-int8"),("02-robbiemed-int8","09-tiny-compact-asym"),
        ("05-tiny-balanced","08-tiny-balanced-asym"),("06-tiny-compact","09-tiny-compact-asym"),
        ("07-tiny-small","10-tiny-small-asym"),
    ]
    if release:
        comparisons = [(ref, candidate) for ref in ("01-original-fp32", "02-robbiemed-int8")
                       for candidate in ("09-tiny-compact-asym", "10-tiny-small-asym")]
    paired=[]
    for base,candidate in comparisons:
        for threads in cfg["threads"]:
            for case in ("uk-short","en-medium","de-long"):
                left,right=index.get((base,threads,case)),index.get((candidate,threads,case))
                if left and right:
                    paired.append([label(base),label(candidate),threads,case,amount(left["median_ms"]),amount(right["median_ms"]),
                                   f'{left["median_ms"]/right["median_ms"]:.2f}×',
                                   f'{right["peak_mib"]-left["peak_mib"]:+.2f}',
                                   f'{(model[candidate]["model_bytes"]-model[base]["model_bytes"])/2**20:+.2f}'])
    doc.table(["Reference","Candidate","Threads","Text","Ref ms","Candidate ms","Ref / candidate","Peak Δ MiB","Model Δ MiB"],paired)

    doc.section("Five-step Low-Latency Comparison")
    doc.table(["Configuration","Threads","Text","N","P50 ms","CV","Audio s","RTF","Peak MiB"],
        [[label(r["model"]),r["threads"],r["case"],r["n"],amount(r["median_ms"]),pct(r["cv"]),
          amount(r["duration_s"],3),amount(r["rtf"],3),amount(r["peak_mib"],2)]
         for r in sorted(rows,key=lambda r:(r["threads"],r["model"])) if r["phase"]=="low"])

    doc.section("Streaming vs Batch")
    doc.table(["Configuration","Mode","Steps","Text","N","TTFA ms","Total P50 ms","Chunks","Audio s","RTF","Peak MiB"],
        [[label(r["model"]),r["phase"].split("-")[1],r["steps"],r["case"],r["n"],
          amount(r["ttfa_median_ms"]) if r["ttfa_median_ms"] else "N/A",amount(r["median_ms"]),r["chunks"] or "N/A",
          amount(r["duration_s"],3),amount(r["rtf"],3),amount(r["peak_mib"],2)]
         for r in sorted(rows,key=lambda r:(r["steps"],r["model"],r["phase"])) if r["phase"].startswith("stream-")])
    doc.line("Streaming uses P-Run W4A8 Asym on four threads. TTFA ends at the first PCM chunk. The tested ONNX batch API has no equivalent streaming measurement.")

    doc.section("Audio Quality")
    score_groups = {mid:[q for q in clips if q["model"]==mid and q["phase"]=="main" and q["role"]=="main" and q["threads"]==4]
                    for mid in model}
    score_summary=[]
    def mel(q,key):
        values=[x["log_mel"][key]["rmse_db"] for x in q if key in x["log_mel"]]
        return amount(statistics.median(values),2) if values else "N/A"
    for mid,group in score_groups.items():
        if group:
            score_summary.append([label(mid),len(group),pct(pooled(group,"word_edits","reference_words")),
                                  pct(pooled(group,"char_edits","reference_chars")),mel(group,"original_fp32"),
                                  mel(group,"within_runtime_fp32"),amount(max(x["peak"] for x in group),4),
                                  pct(max(x["clipping_ratio"] for x in group)),
                                  pct(statistics.mean(x["silence_ratio"] for x in group)),sum(x["nan_inf"] for x in group)])
    doc.table(["Configuration","Clips","Pooled WER","Pooled CER","Mel RMSE vs original (dB)",
               "Mel RMSE within runtime (dB)","Peak amplitude","Max clipping ratio","Mean silence ratio","NaN/Inf"],score_summary)
    eligible=[(mid,x) for mid,x in score_groups.items() if len(x)==3]
    if eligible:
        for title,metric,denom in (("WER","word_edits","reference_words"),("CER","char_edits","reference_chars")):
            best=min(pooled(x,metric,denom) for _,x in eligible)
            winners=[label(mid) for mid,x in eligible if math.isclose(pooled(x,metric,denom),best)]
            doc.line(f"Lowest pooled {title} on the main four-thread clips — {', '.join(winners)} ({pct(best)}).")
    doc.line("WER/CER are token/character edit rates of the local ASR transcript. See quality.json for per-clip transcripts, duration deltas, and candidate omissions, substitutions and repetitions. Spectral values use band-limited temporal alignment and 64 log-mel bands.")
    if reuse := env.get("wav_reuse"):
        doc.line(f"The rerun reproduced {reuse['byte_identical_wav']}/{reuse['wav_files']} WAV files byte for byte. "
                 f"It reused {reuse['reused_quality_rows']} quality rows and ran ASR on "
                 f"{reuse.get('new_asr_passes', 0)} newly encountered PCM inputs.")
    doc.section("Numbers and Dates Stress Set")
    doc.table(["Configuration","Text","WER","CER","Possible omissions","Adjacent repeated words"],
        [[label(q["model"]),q["case"],pct(q["wer"]),pct(q["cer"]),", ".join(q["possible_omissions"]) or "—",
          ", ".join(q["adjacent_repeats"]) or "—"] for q in clips if q["role"]=="stress"])
    doc.line("Written number/date tokens remain in the references. ASR rendering of written and spoken numbers can affect these scores, which are reported separately.")

    doc.section("Audio A/B Player")
    doc.line("Use the HTML report below to compare the same text across configurations. WAV files are stored alongside the reports and linked by relative path.")
    doc.section("Raw Results")
    doc.line("See raw-results.json for individual first, warmup, and timed runs, summary.csv for per-text statistics, input-validation.json for noise and token comparisons, and quality.json for per-clip measurements.")
    doc.section("Methodology")
    doc.line("TTS performance uses CPU only, a persistent session per clean process, M1, speed 1.05, seed 42, sequential execution, two warmups and five measured repeats. A sample CV above 10% triggers one extra five-run set. All measured runs remain in the summary.")
    if not release:
        doc.line("Stress clips run once per model at four threads.")
    doc.line("Token IDs and SplitMix64/Box–Muller latents are compared with Rust traces before timing. Time includes preprocessing, inference, and assembly in both runtimes. Audio writing and ASR are excluded from synthesis timing.")
    doc.section("Limitations")
    checks=read(root/"input-validation.json")
    count=sum(r["noise_bit_identical"] for r in checks)
    trace_reference = "Original FP32 ONNX" if release else "P-Run FP32"
    doc.line(f"{count}/{len(checks)} initial latent records matched bit for bit against {trace_reference}. See input-validation.json for any size or ordering differences.")
    doc.line("Measurements are from one CPU with a warm system file cache. Working-set peaks include the process runtime and memory allocations during synthesis. Automated audio metrics cover intelligibility and spectral differences. Voice naturalness requires listening.")
    if env.get("setup_overlap"):
        doc.line(env["setup_overlap"])
    if env.get("download_conditions"):
        doc.line(env["download_conditions"])

    md=doc.markdown()+"\nRun the benchmark locally to generate the interactive HTML report and WAV files.\n\n[Raw timings](raw-results.json) · [Summary CSV](summary.csv)\n"
    (root/"REPORT.md").write_text(md,encoding="utf-8")
    audio = [dict(model=label(t["model"]),case=c["id"],path=c["wav"])
             for t in raw.values() if t["phase"]=="main" and t["threads"]==4 for c in t["cases"] if "wav" in c]
    data = json.dumps(dict(rows=rows, model={k:v["label"] for k,v in model.items()},audio=audio),
                      ensure_ascii=False).replace("</","<\\/")
    initial = sorted((a for a in audio if a["case"]=="uk-short"),key=lambda a:a["model"])
    initial_paths = [escape(a["path"],quote=True) for a in initial[:2]]
    initial_paths += [""] * (2-len(initial_paths))
    text = HTML.replace("{{BODY}}",doc.html()).replace("{{DATA}}",data).replace("{{REPRO}}",escape(doc.reproduction))
    text = text.replace("{{RAW}}",escape(json.dumps(raw,ensure_ascii=False,indent=2)))
    text = text.replace("{{AUDIO_A}}",initial_paths[0]).replace("{{AUDIO_B}}",initial_paths[1])
    (root/"report.html").write_text(text,encoding="utf-8")


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>P-Run CPU comparison</title>
<style>
:root{color:#141414;background:#fafafa;font:16px/1.55 system-ui,sans-serif;color-scheme:light}
body{margin:0 auto;max-width:78rem;padding:clamp(1rem,4vw,3rem)}
h1,h2{line-height:1.15;letter-spacing:-.02em}h1{font-size:clamp(2rem,6vw,3.6rem)}h2{border-top:1px solid #222;padding-top:1rem;margin-top:2rem}
table{border-collapse:collapse;width:100%;font-size:.85rem}td,th{text-align:left;padding:.45rem .6rem;border-bottom:1px solid #ccc;vertical-align:top;font-variant-numeric:tabular-nums}th{background:#ededed}tr:nth-child(even){background:#f5f5f5}
.scroll{overflow:auto}.controls,.players{display:flex;gap:1rem;flex-wrap:wrap}label{display:grid;gap:.25rem}select{font:inherit;max-width:100%}audio{width:min(100%,320px)}pre{max-height:35rem;overflow:auto;background:#eee;padding:1rem;font-size:.83rem}
.bar{display:grid;grid-template-columns:minmax(9rem,20rem) minmax(4rem,1fr) 6rem;align-items:center;gap:.6rem;margin:.35rem 0}
.track{background:#e6e6e6;height:.75rem}.fill{display:block;background:#222;height:100%}nav a{color:inherit;margin-right:1rem}
</style></head><body>
<header><h1>P-Run Native CPU Comparative Benchmark</h1><nav><a href="#interactive">Latency chart</a><a href="#players">A/B audio</a><a href="#reproduction">Reproduce</a></nav></header>
{{BODY}}
<section id="interactive"><h2>Interactive latency chart</h2><div class="controls">
<label>Threads <select id="threads"><option>1</option><option>4</option></select></label>
<label>Text <select id="chart-case"><option>uk-short</option><option>en-medium</option><option>de-long</option></select></label>
</div><div id="chart"></div></section>
<section id="players"><h2>Compare two recordings</h2><label>Text <select id="audio-case"></select></label>
<div class="players"><div><label>Recording A <select id="select-a"></select></label><audio id="audio-a" controls preload="none" src="{{AUDIO_A}}"></audio></div>
<div><label>Recording B <select id="select-b"></select></label><audio id="audio-b" controls preload="none" src="{{AUDIO_B}}"></audio></div></div>
</section>
<section id="reproduction"><h2>Reproduction Instructions</h2><pre>{{REPRO}}</pre></section>
<details><summary>Raw measured runs (JSON)</summary><pre>{{RAW}}</pre></details>
<script id="results" type="application/json">{{DATA}}</script>
<script>
const data=JSON.parse(document.getElementById("results").textContent);
const byId=id=>document.getElementById(id);
const threads=byId("threads"), chartCase=byId("chart-case"), chart=byId("chart");
function draw() {
  const rows=data.rows.filter(r=>r.phase==="main" && r.threads===Number(threads.value) && r.case===chartCase.value)
    .sort((a,b)=>a.median_ms-b.median_ms);
  chart.replaceChildren();
  if(!rows.length){chart.textContent="No completed timings for this selection.";return;}
  const max=Math.max(...rows.map(r=>r.median_ms));
  for(const r of rows){
    const bar=document.createElement("div");bar.className="bar";
    const name=document.createElement("span");name.textContent=data.model[r.model];
    const track=document.createElement("div");track.className="track";
    const fill=document.createElement("span");fill.className="fill";fill.style.width=(r.median_ms/max*100)+"%";track.append(fill);
    const value=document.createElement("span");value.textContent=r.median_ms.toFixed(1)+" ms";
    bar.append(name,track,value);chart.append(bar);
  }
}
const caseSelect=byId("audio-case"), selectA=byId("select-a"), selectB=byId("select-b");
for(const item of new Set(data.audio.map(a=>a.case)))caseSelect.add(new Option(item,item));
function playback(select,player){
  player.pause();
  if(select.value)player.src=select.value;else player.removeAttribute("src");
  player.load();
}
function audioOptions(){
  const rows=data.audio.filter(a=>a.case===caseSelect.value).sort((a,b)=>a.model.localeCompare(b.model));
  for(const select of [selectA,selectB]){
    select.replaceChildren(...rows.map(o=>new Option(o.model,o.path)));
    select.disabled=!rows.length;
  }
  if(rows.length>1)selectB.selectedIndex=1;
  playback(selectA,byId("audio-a"));playback(selectB,byId("audio-b"));
}
threads.onchange=chartCase.onchange=draw;draw();
caseSelect.onchange=audioOptions;audioOptions();
selectA.onchange=()=>playback(selectA,byId("audio-a"));selectB.onchange=()=>playback(selectB,byId("audio-b"));
</script></body></html>"""
