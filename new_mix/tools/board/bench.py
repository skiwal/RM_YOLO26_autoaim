"""Single process CPU replay benchmark for offline RM27 video. No camera or accelerator use."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from tools.board.sensors import inspect_host, Meter, stable

now = time.perf_counter


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_mutually_exclusive_group(required=True)
    s.add_argument("--probe", action="store_true", help="only report environment and candidate sysfs paths")
    s.add_argument("--smoke", action="store_true", help="short exploratory measurement, no thermal claim")
    s.add_argument("--run", action="store_true", help="sustained timed run, minimum 120 seconds per cell")
    p.add_argument("source", nargs="?", type=Path, help="constant-rate video or ordered JPG/PNG directory")
    p.add_argument("--scene", type=int, choices=(2,3,5))
    p.add_argument("--versions", nargs="+", default=["A0","A1","A2"],
                   help="pipeline version names, or reference for armor.reference.Analyzer")
    p.add_argument("--modes", nargs="+", choices=("cached","paced","decode"), default=["cached","decode"])
    p.add_argument("--target", type=float, default=60, help="simulated arrival rate in Hz")
    p.add_argument("--image-fps", type=float, default=60, help="actual source fps for image directories")
    p.add_argument("--cores", type=str, help="Linux logical CPU list e.g. 4 or 4,5")
    p.add_argument("--scalar", action="store_true", help="use scalar C++ build for native scans")
    p.add_argument("--buffer", type=int, default=48, help="max predecoded frames for cached and paced")
    p.add_argument("--clip-frames", type=int, default=0, help="loop only the first N source frames in all modes")
    p.add_argument("--queue", type=int, default=2, help="waiting packets excluding in-flight work")
    p.add_argument("--ttl-ms", type=float, help="max permitted age from scheduled arrival, default two periods")
    p.add_argument("--warmup", type=float, help="seconds per warmup block, default 30.5 or 0.3 for smoke")
    p.add_argument("--warm-blocks", type=int, default=5, help="maximum warmup blocks if temperature drifts")
    p.add_argument("--seconds", type=float, help="per cell, default 120 or 1 for smoke")
    p.add_argument("--temp-mc", type=Path, help="single read-only temperature in millidegrees Celsius")
    p.add_argument("--freq-khz", type=Path, help="current CPU frequency in kHz")
    p.add_argument("--power-uw", type=Path, help="operator-confirmed instantaneous board input power in microwatts")
    p.add_argument("--note", default="", help="board, cooling, supply and test remarks")
    p.add_argument("--out", type=Path, help="new output directory")
    a = p.parse_args()
    if a.cores:
        if not hasattr(os, "sched_setaffinity") or not re.fullmatch(r"\d+(,\d+)*", a.cores):
            p.error("--cores requires Linux and a comma-separated list of integers")
        chosen = {int(s) for s in a.cores.split(",")}
        if not chosen <= os.sched_getaffinity(0):
            p.error("requested CPU set is not a subset of this process's allowed set")
        os.sched_setaffinity(0, chosen)
        if os.sched_getaffinity(0) != chosen:
            p.error("kernel did not apply requested affinity")
        if len(chosen) == 1 and not a.freq_khz:
            a.freq_khz = Path(f"/sys/devices/system/cpu/cpu{min(chosen)}/cpufreq/scaling_cur_freq")
    if a.probe:
        return a
    if not a.source or not a.source.exists() or not a.out or not a.scene:
        p.error("existing local source, --scene, and --out are required")
    if not all(re.fullmatch(r"(reference|A[012]Q?G?S?)", name) for name in a.versions):
        p.error("expected reference or A0/A1/A2 with optional Q, G, S suffixes in that order")
    if a.out.exists():
        p.error("output directory already exists, use a fresh path")
    if a.seconds is None:
        a.seconds = 1.0 if a.smoke else 120.0
    if a.warmup is None:
        a.warmup = 0.3 if a.smoke else 30.5
    if not (5 < a.target <= 500 and 5 < a.image_fps <= 500):
        p.error("expected a frame rate in (5,500]")
    if a.ttl_ms is None:
        a.ttl_ms = 2000/a.target
    if not all(math.isfinite(x) and x > 0 for x in
               (a.warmup,a.seconds,a.queue,a.buffer,a.warm_blocks,a.ttl_ms)):
        p.error("duration, queue, buffer, warm blocks and TTL must be positive and finite")
    if a.run and (a.seconds < 120 or a.warmup < 30):
        p.error("--run needs at least 30 s warmup and 120 s timed per cell")
    if a.clip_frames < 0:
        p.error("--clip-frames must not be negative")
    if len(set(a.modes)) != len(a.modes) or len(set(a.versions)) != len(a.versions):
        p.error("duplicate modes or versions")
    return a


def init_cpu():
    # Limit pools before numerical libraries are imported or start helper threads.
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
    global cv, np
    import cv2 as cv
    import numpy as np
    import onnxruntime as ort
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    return dict(opencv=cv.__version__, opencv_threads=cv.getNumThreads(),
                opencv_opencl=cv.ocl.useOpenCL(), numpy=np.__version__,
                ort=ort.__version__, providers_available=ort.get_available_providers(),
                cpu_frontend_present=(ROOT/"armor/pipeline.py").is_file())


def make_pipe(version, scene, scalar):
    if version == "reference":
        from armor.reference import Analyzer
        return Analyzer(scene=scene)
    from armor import Pipeline
    return Pipeline(scene=scene, version=version, scalar=scalar)


class Input:
    def __init__(self, a):
        self.source = a.source
        self.is_dir = a.source.is_dir()
        self.cache = []
        self.cap = None
        self.index = 0
        self.cycle = 0
        if self.is_dir:
            def key(path):
                return (0,int(path.stem),path.name) if path.stem.isdigit() else (1,0,path.name)
            self.files = sorted((p for p in self.source.iterdir() if p.is_file()
                                 and p.suffix.lower() in (".jpg",".jpeg",".png")), key=key)
            self.count = len(self.files)
            self.rate = a.image_fps
        else:
            self.open_video()
            self.rate = float(self.cap.get(cv.CAP_PROP_FPS))
            self.count = round(self.cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not self.count or self.count < 0 or not math.isfinite(self.rate) or self.rate <= 5:
            raise ValueError("need nonempty image directory or CFR video with frame count and fps > 5")
        self.source_count = self.count
        if a.clip_frames:
            self.count = min(self.count, a.clip_frames)
        if set(a.modes) - {"decode"}:
            self.cache = [self.fetch() for _ in range(min(self.count,a.buffer))]
        self.close()

    def open_video(self):
        if not hasattr(cv, "CAP_PROP_N_THREADS"):
            raise RuntimeError("Need OpenCV FFmpeg with CAP_PROP_N_THREADS, or a local image directory")
        params = [cv.CAP_PROP_HW_ACCELERATION,cv.VIDEO_ACCELERATION_NONE,cv.CAP_PROP_N_THREADS,1]
        self.cap = cv.VideoCapture(str(self.source), cv.CAP_FFMPEG, params)
        if not self.cap.isOpened() or self.cap.get(cv.CAP_PROP_HW_ACCELERATION) != 0:
            raise RuntimeError("OpenCV CPU-only FFmpeg open failed. Use a supported CFR file or images.")
        if self.cap.get(cv.CAP_PROP_N_THREADS) != 1:
            raise RuntimeError("FFmpeg did not confirm a single decode thread")

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def start(self, mode):
        self.close()
        self.index = self.cycle = 0
        self.cached = mode != "decode"
        if not self.cached and not self.is_dir:
            self.open_video()

    def fetch(self):
        if self.is_dir:
            image = cv.imdecode(np.fromfile(self.files[self.index], np.uint8), cv.IMREAD_COLOR)
        else:
            ok,image = self.cap.read()
            if not ok:
                image = None
        if image is None:
            raise RuntimeError(f"decode failed at frame {self.index}, cannot treat this as a dropped frame")
        if image.shape[0]*16 != image.shape[1]*9:
            raise ValueError("16:9 input expected, cannot infer calibration for a different aspect")
        if image.shape[:2] != (720,1280):
            image = cv.resize(image, (1280,720), interpolation=cv.INTER_AREA)
        self.index += 1
        return np.ascontiguousarray(image)

    def next_frame(self):
        if self.index == (len(self.cache) if self.cached else self.count):
            self.index = 0
            self.cycle += 1
            if not self.cached and not self.is_dir:
                self.close()
                self.open_video()
        idx = self.index
        if self.cached:
            image = self.cache[idx]
            self.index += 1
        else:
            image = self.fetch()
        return self.cycle, idx, image


def percentiles(values):
    if not values:
        return None
    return dict(zip(("p50","p95","p99"), map(float,np.percentile(values, [50,95,99]))))


def csv_rows(file, rows):
    if not rows:
        return
    with file.open("x",encoding="utf8",newline="") as f:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def write_json(path, data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False,ensure_ascii=False,indent=2,default=str)


def produce(source, args, start, stop, q, released, ended, failures, cancel):
    """Paced file replay. Arrival slots missed by the producer do not consume file frames."""
    period = 1/args.target
    slot = 0
    try:
        while not cancel.is_set():
            due = start + period*slot
            if due >= stop:
                break
            delay = due-now()
            if delay > 0:
                time.sleep(delay)
                if cancel.is_set():
                    break
            begin = now()
            if begin >= stop:
                break
            slot = max(slot,int((begin-start)*args.target))
            due = start + period*slot
            if due >= stop:
                break
            cycle,idx,image = source.next_frame()
            ready = now()
            rec = dict(slot=slot,cycle=cycle,frame=idx,scheduled_s=due-start,
                       start_lag_ms=(begin-due)*1000,read_ms=(ready-begin)*1000)
            released.append(rec)
            while True:
                try:
                    q.put_nowait((rec, image, due, ready))
                    break
                except queue.Full:
                    try:
                        old = q.get_nowait()
                        old[0]["status"] = "evicted"
                    except queue.Empty:
                        continue
            slot += 1
        if not cancel.is_set():
            time.sleep(max(0.0, stop-now()))
    except BaseException as exc:
        failures.append(exc)
    finally:
        ended.set()

def measure(source, pipe, mode, duration, args):
    paced = mode != "cached"
    source.start(mode)
    pipe.reset()
    meter = Meter(args)
    period_ms = 1000 / args.target
    events = []
    last = None
    q = queue.Queue(maxsize=args.queue)
    failures = []
    ended, cancel = threading.Event(), threading.Event()
    worker = None
    meter.begin()
    process_start = time.process_time()
    start = now()
    stop = start + duration
    try:
        if paced:
            worker = threading.Thread(target=produce, name="file-replay",
                                      args=(source,args,start,stop,q,events,ended,failures,cancel),
                                      daemon=True)
            worker.start()
        while True:
            if paced:
                try:
                    rec,image,due,ready = q.get(timeout=.003)
                except queue.Empty:
                    if ended.is_set() and q.empty():
                        break
                    continue
                tick = now()
                rec["wait_ms"] = (tick-ready)*1000
                if (tick-due)*1000 > args.ttl_ms:
                    rec["status"] = "expired_before"
                    continue
                cycle,idx = rec["cycle"],rec["frame"]
            else:
                if now() >= stop:
                    break
                cycle,idx,image = source.next_frame()
                rec = dict(slot=len(events),cycle=cycle,frame=idx)
                events.append(rec)
                due = ready = now()
            step_dt = 1/source.rate
            reset = False
            if last is not None:
                dt = (idx-last[1])/source.rate
                if cycle != last[0] or not 0 < dt <= .2:
                    pipe.reset()
                    reset = True
                else:
                    step_dt = dt
            last = (cycle,idx)
            before = now()
            result = pipe.step(image,step_dt)
            after = now()
            service_ms = 1000*(after-before)
            age_ms = (after-due)*1000 if paced else service_ms
            detections = result["detections"]
            rec.update(status="completed",service_ms=service_ms,age_ms=age_ms,
                       dt_s=step_dt,reset=int(reset),done_s=after-start,
                       detected=len(detections),side=sum(p.get("source")=="side" for p in detections),
                       modelled=int(result["model"] is not None),
                       over_period=int(service_ms > period_ms),late=int(age_ms > period_ms),
                       expired_after=int(paced and age_ms > args.ttl_ms))
            if paced:
                rec["read_to_done_ms"] = 1000*(after-ready) + rec["read_ms"]
            for name,value in (getattr(pipe,"last_ms",None) or {}).items():
                if isinstance(value,(int,float,np.number)) and math.isfinite(value):
                    rec["stage_"+str(name)] = float(value)
            for name,value in getattr(pipe,"counts",{}).items():
                rec["count_"+name] = int(value)
        if failures:
            raise failures[0]
    finally:
        finish = now()
        cputime = time.process_time()-process_start
        cancel.set()
        if worker is not None:
            worker.join()
        meter.finish()
        source.close()
    elapsed = finish-start
    done = [r for r in events if r["status"]=="completed"]
    completed = len(done)
    evicted = sum(r["status"]=="evicted" for r in events)
    expired_before = sum(r["status"]=="expired_before" for r in events)
    assert completed+evicted+expired_before == len(events)
    late = sum(r["late"] for r in done)
    ontime = completed-late
    expired_after = sum(r["expired_after"] for r in done)
    slots = max(1,math.ceil(duration*args.target-1e-8)) if paced else None
    if paced:
        assert len(events) <= slots
    timing = {}
    for field in sorted({k for r in events for k in r if k.endswith("_ms") or k.startswith("stage_")}):
        timing[field] = percentiles([r[field] for r in events if field in r])
    totals = dict(backend=getattr(pipe,"backend","reference"), measured_s=elapsed, scheduled=slots,
                  unserved_slots=slots-len(events) if paced else None, submitted=len(events),
                  evicted=evicted if paced else None, expired_before=expired_before if paced else None,
                  completed=completed, compute_over_period=sum(r["over_period"] for r in done),
                  deadline_missed=late, ontime=ontime, expired_after=expired_after if paced else None,
                  physical_camera_drops=None, completed_fps=completed/elapsed,
                  ontime_fps=ontime/elapsed, valid_fps=(completed-expired_after)/elapsed if paced else None,
                  reset_count=sum(r["reset"] for r in done), cpu_core_seconds_per_second=cputime/elapsed,
                  empty_detections=sum(r["detected"]==0 for r in done),
                  with_side=sum(r["side"]>0 for r in done),
                  with_model=sum(r["modelled"] for r in done),
                  status="ok" if completed else "no_completed_frames")
    return totals,timing,events,meter


def fingerprint(paths):
    sha = hashlib.sha256()
    for p in paths:
        with p.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024**2), b""):
                sha.update(chunk)
    return sha.hexdigest()


def run_cell(a, version, mode, src):
    pipe = make_pipe(version,a.scene,a.scalar)
    path = a.out/(version+"_"+mode)
    path.mkdir()
    warm_stats = []
    for block in range(1, a.warm_blocks + 1):
        tw,_,_,mw = measure(src,pipe,mode,a.warmup,a)
        csv_rows(path/f"warmup_{block}.csv",mw.rows)
        warm_ok = stable(mw.rows)
        warm_stats.append(dict(seconds=tw["measured_s"],completed=tw["completed"],stable=warm_ok))
        if warm_ok is not False or a.smoke:
            break
    print(f"{version} {mode} measuring {a.seconds:g} s at {time.time_ns()} epoch_ns", flush=True)
    totals,timing,events,m = measure(src,pipe,mode,a.seconds,a)
    csv_rows(path/"frames.csv",events)
    csv_rows(path/"sensors.csv",m.rows)
    power = m.stats(totals["completed"],totals["ontime"])
    end_ok = stable(m.rows)
    all_temps = [sample["temp_c"] for sample in m.rows]
    span = None if None in all_temps else max(all_temps)-min(all_temps)
    if a.smoke:
        state = "smoke_only"
    elif not totals["completed"]:
        state = "no_completed_work"
    elif warm_ok is False or end_ok is False or (span is not None and span > 3):
        state = "temperature_drift"
    elif warm_ok is None or end_ok is None or power["temp_c"]["mean"] is None:
        state = "temperature_unknown"
    else:
        state = "passed_temperature_screen"
    count_fields = sorted({k for e in events for k in e if k.startswith("count_")})
    counts = {k[6:]:sum(e.get(k,0) for e in events) for k in count_fields}
    result = dict(version=version, mode=mode, warmup=warm_stats, stage_counts=counts,
                  thermal_status=state, last_30s_stable=end_ok, temperature_span_c=span,
                  begin_epoch_ns=m.rows[0]["epoch_ns"],end_epoch_ns=m.rows[-1]["epoch_ns"],
                  **totals,percentiles=timing,sensors=power)
    write_json(path/"summary.json",result)
    row = dict(version=version,mode=mode,thermal_status=state,**totals,
               mean_w=power["watts"]["mean"],max_temp_c=power["temp_c"]["max"],
               mean_mhz=power["freq_mhz"]["mean"],j_per_completed=power["j_per_completed"],
               j_per_ontime=power["j_per_ontime"])
    for key,stats in timing.items():
        for p,v in stats.items():
            row[f"{key}_{p}"] = v
    print(version,mode,totals["status"],totals["completed"],"completed,",
          round(totals["ontime_fps"],2),"on time/s, service ms",timing.get("service_ms"),
          state,flush=True)
    return row


def main():
    a = parse()
    env = inspect_host()
    if a.probe:
        try:
            env["runtime"] = init_cpu()
        except ImportError as exc:
            env["runtime_error"] = str(exc)
        print(json.dumps(env,ensure_ascii=False,indent=2))
        return
    env["runtime"] = init_cpu()
    src = Input(a)
    a.out.mkdir(parents=True)
    # Record portable names and the full model inputs, including the fallback glyph atlas.
    extra = sorted(p for p in (ROOT/"armor").rglob("*")
                   if p.is_file() and (p.suffix in (".cpp",".so",".dll",".pyd",".py",".h",".hpp",".onnx")
                                       or p.name in ("gates.json","glyphs.png"))
                   and "build" not in p.relative_to(ROOT).parts and not p.is_relative_to(a.out.resolve()))
    material = [ROOT/"benchmark.py", ROOT/"tools/build.py", ROOT/"tools/__init__.py",
                *sorted(HERE.glob("*.py"))]
    files = {p.relative_to(ROOT).as_posix():fingerprint([p]) for p in extra+material if p.is_file()}
    config = vars(a).copy()
    config["source"] = a.source.name
    config["out"] = a.out.name
    metadata = dict(config=config,host=env,source_frames=src.source_count,
                    replay_frames=src.count,source_fps=src.rate,
                    source_sha256=fingerprint(src.files if src.is_dir else [src.source]),
                    files_sha256=files,predecoded_frames=len(src.cache),
                    predecoded_bytes=sum(v.nbytes for v in src.cache),
                    source_type="images" if src.is_dir else "opencv_ffmpeg_software")
    write_json(a.out/"run.json",metadata)
    stats = []
    for version in a.versions:
        for mode in a.modes:
            stats.append(run_cell(a,version,mode,src))
    csv_rows(a.out/"summary.csv",stats)
    if any(r["completed"] == 0 for r in stats):
        raise SystemExit("At least one cell completed no frames. Check decode time and TTL in the saved reports.")


if __name__ == "__main__":
    main()
