"""CPU scan contract test. Only NumPy and OpenCV are needed for the C ABI checks.
No model files, camera or video directory are needed. Optional --adapter also checks Pipeline.Scan.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parents[1] / 'armor' / 'native'
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def reference(frame, step):
    """Independent full-image colour arithmetic, then label occupied cells with OpenCV."""
    h,w = frame.shape[:2]
    full = np.maximum(frame[:,:,0],frame[:,:,2]).astype(np.int16) - frame[:,:,1] > 41
    sampled = full[::step,::step]
    cy,cx = 8//step,16//step
    padded = np.pad(sampled, ((0, -sampled.shape[0] % cy),(0, -sampled.shape[1] % cx)))
    spans = padded.reshape(padded.shape[0], -1, cx).any(axis=2)
    occupied = spans.reshape(-1,cy,spans.shape[1]).any(axis=1)
    count, components = cv.connectedComponents(occupied.astype(np.uint8), connectivity=8)
    py,px = np.nonzero(sampled)
    group = components[py//cy,px//cx]
    x,y = px*step,py*step
    left,top = np.full(count,w),np.full(count,h)
    right,bottom = np.full(count,-1),np.full(count,-1)
    np.minimum.at(left,group,x)
    np.minimum.at(top,group,y)
    np.maximum.at(right,group,x)
    np.maximum.at(bottom,group,y)
    roi = np.zeros_like(full)
    skipped = area = 0
    for i in range(1,count):
        if right[i]-left[i]+step < 3 or bottom[i]-top[i]+step < 5:
            skipped += 1
            continue
        x0,x1 = max(0,left[i]-4),min(w,right[i]+5)
        y0,y1 = max(0,top[i]-4),min(h,bottom[i]+5)
        roi[y0:y1,x0:x1] = True
        area += (y1-y0)*(x1-x0)
    return (full & roi).astype(np.uint8)*255, [
        sampled.size, int(spans.sum()), count-1, skipped, count-1-skipped, int(area)
    ]


class Scanner:
    """Use one context and persistent output for all input sizes, with sentinel padding."""
    def __init__(self, name):
        path = HERE/(name+(".dll" if os.name=="nt" else ".so"))
        lib = self.lib = C.CDLL(str(path))
        ptr = C.c_void_p
        lib.search_backend.argtypes = []
        lib.search_backend.restype = C.c_char_p
        lib.search_new.argtypes = []
        lib.search_new.restype = ptr
        lib.search_free.argtypes = [ptr]
        lib.search_free.restype = None
        lib.search_mask.argtypes = [ptr,ptr,C.c_int,C.c_int,C.c_int,C.c_int,ptr,ptr]
        lib.search_mask.restype = C.c_int
        self.backend = lib.search_backend().decode()
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.ctx = lib.search_new()
        check(self.ctx,"could not allocate scan context")
        self.bytes = np.empty(0,np.uint8)
        self.stats = np.full(8,-777,np.int32)

    def close(self):
        self.lib.search_free(self.ctx)

    def run(self, image, step):
        h,w = image.shape[:2]
        # The C ABI represents only interleaved BGR with a positive row pitch.
        if image.strides[1:] != (3,1) or image.strides[0] < 3*w:
            image = np.ascontiguousarray(image)
        if len(self.bytes) != h*w+64:
            self.bytes = np.full(h*w+64,0xA5,np.uint8)
        # Deliberately leave old output and stats in place. Native code must clear them.
        mask = self.bytes[32:-32].reshape(h,w)
        stats = self.stats[1:-1]
        code = self.lib.search_mask(self.ctx,image.ctypes.data,w,h,image.strides[0],step,
                                    mask.ctypes.data,stats.ctypes.data)
        check(code==0, f"{self.backend} returned {code}")
        check((self.bytes[:32]==0xA5).all() and (self.bytes[-32:]==0xA5).all(),
              "unexpected write outside mask")
        check(self.stats[0]==self.stats[-1]==-777,"unexpected write outside counters")
        return mask.copy(),stats.tolist()

    def empty_inputs(self):
        a = np.zeros((3,5,3),np.uint8)
        b = np.full((3,5),77,np.uint8)
        counts = np.full(6,10,np.int32)
        for w,h in [(0,3),(5,0)]:
            for step in (1,2):
                status = self.lib.search_mask(self.ctx,a.ctypes.data,w,h,a.strides[0],step,
                                              b.ctypes.data,counts.ctypes.data)
                check(status==-1 and (b==77).all() and (counts==10).all(),
                      "zero-sized input must be rejected without writes")


def cases():
    for channel in (0,2):
        for green in (0,113,213):
            for delta in (41,42):
                im = np.zeros((9,35,3),np.uint8)
                im[:,:,1] = green
                im[:,:,channel] = green + delta
                yield f"threshold_{channel}_{green}_{delta}",im,[0,0] if delta==41 else [315,315]
    yield "green_no_wrap",np.full((19,33,3),(255,255,255),np.uint8),[0,0]
    # Isolate all 16 SIMD positions. A narrow reference band prevents tiny-group rejection.
    for lane in range(16):
        im = np.zeros((9,32,3),np.uint8)
        im[:,16:19,2] = 42
        im[:,lane,0] = 42
        yield f"lane_{lane}",im,None
    # At odd offset every individual edge is on an unsampled row or column.
    for shift in (0,1):
        im = np.zeros((33,67,3),np.uint8)
        x,y = 15+shift,11+shift
        cv.rectangle(im,(x,y),(x+16,y+12),(255,0,0),1)
        yield f"thin_ring_{'odd' if not shift else 'even'}",im,[56,0 if not shift else 56]
    im = np.zeros((17,37,3),np.uint8)
    im[1:16,9,0] = im[1:16,13,0] = 255
    yield "two_odd_strokes",im,[30,0]
    im = np.zeros((17,37,3),np.uint8)
    im[1:16,9,0] = 255
    yield "single_narrow_group",im,[0,0]
    im = np.zeros((73,129,3),np.uint8)
    for row in (slice(0,7),slice(-7,None)):
        for col in (slice(0,6),slice(-6,None)):
            im[row,col,2] = 255
    yield "four_corners",im,[168,168]
    yield "full_odd",np.full((73,129,3),(0,0,255),np.uint8),[73*129]*2
    yield "clear_after_full",np.zeros_like(im),[0,0]
    rng = np.random.default_rng(20261231)
    sizes = [(1,1),(2,3),(5,2),(5,3),(7,15),(8,16),(9,17),(15,31),
             (16,32),(17,33),(31,47),(33,63),(35,65),(45,127),(65,129),
             (91,191),(119,321),(113,639),(117,641),(721,1281)]
    for h,w in sizes:
        # Offset and odd padding exercise the native row stride and unaligned loads.
        stride = w*3 + 7
        raw = np.full(h*stride+16,255,np.uint8)
        a = np.ndarray((h,w,3),dtype=np.uint8,buffer=raw,offset=5,strides=(stride,3,1))
        a[:] = rng.integers(0,256,size=a.shape,dtype=np.uint8)
        if h > 300:
            a[10:-10,20:-20] = 0
        yield f"padded_{h}_{w}",a,None
    for h,w in [(43,59),(65,119),(163,512)]:
        a = rng.integers(0,256,(h,w,3),np.uint8)
        yield f"row_view_{h}",a[::2,3:-2],None
        yield f"column_view_{h}",a[:,1::2],None
        yield f"negative_stride_{h}",a[::-1,::-1],None
        yield f"transposed_{h}",a.transpose(1,0,2),None
    for i in range(24):
        a = np.zeros((123,275,3),np.uint8)
        for _ in range(18):
            x,y = rng.integers([0,0],[275,123])
            w,h = rng.integers([1,1],[22,22])
            a[y:y+h,x:x+w] = rng.choice([0,41,42,128,255],size=3)
        yield f"sparse_{i}",a,None

def files(folder, limit):
    paths = sorted((p for p in folder.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")),
                   key=lambda p: (0,int(p.stem)) if p.stem.isdigit() else (1,p.name))
    check(paths,f"no image files in {folder}")
    for index in np.linspace(0,len(paths)-1,min(len(paths),limit),dtype=int):
        p = paths[int(index)]
        im = cv.imdecode(np.fromfile(p,np.uint8), cv.IMREAD_COLOR)
        check(im is not None,f"failed to decode {p.name}")
        yield p.name,im,None


def check_group(group, items, scanners, adapters):
    result = dict(group=group,images=0,unequal_steps=0,only_dense=0,only_sparse=0,
                  hot_dense=0,hot_sparse=0)
    for name,frame,expected in items:
        original = frame.copy()
        masks = []
        for step in (1,2):
            want,stats = reference(frame,step)
            if expected is not None:
                check(np.count_nonzero(want)==expected[step-1],
                      f"{name} step={step} failed independent hand count")
            for lib in ("scalar","scan"):
                backend = scanners[lib,step]
                got,counts = backend.run(frame,step)
                prefix = f"{group}/{name} step={step} {backend.backend}"
                check(np.array_equal(got,want),prefix+" mask mismatch")
                check(counts==stats,f"{prefix} count mismatch: {counts} != {stats}")
                if adapters:
                    wrapper = adapters[lib,step]
                    check(np.array_equal(wrapper(frame),want),prefix+" adapter mask mismatch")
                    check(list(wrapper.info)==stats,prefix+" adapter counters mismatch")
                check(np.array_equal(frame,original),prefix+" modified its input")
            masks.append(want!=0)
        a,b = masks
        if "first_difference" not in result and not np.array_equal(a,b):
            y,x = np.argwhere(a!=b)[0]
            result["first_difference"] = dict(image=name,x=int(x),y=int(y),bgr=frame[y,x].tolist(),
                                              dense=bool(a[y,x]),sparse=bool(b[y,x]))
        result["unequal_steps"] += int(not np.array_equal(a,b))
        result["only_dense"] += int(np.count_nonzero(a & ~b))
        result["only_sparse"] += int(np.count_nonzero(b & ~a))
        result["hot_dense"] += int(np.count_nonzero(a))
        result["hot_sparse"] += int(np.count_nonzero(b))
        result["images"] += 1
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames",action="append",type=Path,default=[],help="optional image folder, repeatable")
    p.add_argument("--limit",type=int,default=12,help="maximum uniformly sampled images per folder")
    p.add_argument("--adapter",action="store_true",help="also use armor.pipeline.Scan, needs Python pipeline dependencies")
    p.add_argument("--require-simd",action="store_true",help="fail if the optimized library reports a scalar backend")
    a = p.parse_args()
    if a.limit < 1:
        p.error("--limit must be positive")
    adapters,scanners = {},{}
    if a.adapter:
        sys.path.insert(0,str(HERE.parents[1]))
        from armor.pipeline import Scan
    try:
        for lib in ("scalar","scan"):
            for step in (1,2):
                scanners[lib,step] = Scanner(lib)
                if a.adapter:
                    adapters[lib,step] = Scan(step=step,scalar=lib=="scalar")
        optimized = scanners["scan",1].backend
        check(scanners["scalar",1].backend=="portable-scalar","incorrect scalar library")
        vector = optimized in ("x86-ssse3","aarch64-neon")
        if a.require_simd:
            check(vector,f"no SIMD backend detected: {optimized}")
        for lib in ("scalar","scan"):
            scanners[lib,1].empty_inputs()
        groups = [check_group("synthetic",cases(),scanners,adapters)]
        for folder in a.frames:
            groups.append(check_group(folder.name,files(folder,a.limit),scanners,adapters))
        images = sum(r["images"] for r in groups)
        print(json.dumps(dict(ok=True,simd_checked=vector,adapter=bool(adapters),
                              libraries={k:dict(backend=scanners[k,1].backend,
                                                sha256=scanners[k,1].sha256)
                                         for k in ("scalar","scan")},
                              native_image_checks=4*images,
                              adapter_image_checks=len(adapters)*images,
                              zero_size_checks=8, groups=groups),indent=2))
    finally:
        for backend in scanners.values():
            backend.close()


if __name__ == "__main__":
    main()
