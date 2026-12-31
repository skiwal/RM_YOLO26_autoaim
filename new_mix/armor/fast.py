"""ctypes adapter to the double-precision C++ step in orbit_cpu.cpp.

Use one object per independent video stream. The camera parameters are copied
once when the object is constructed. Recreate it to change calibration.
"""
import ctypes as C
import os
from pathlib import Path
import weakref
from functools import lru_cache

_HERE = Path(__file__).resolve().parent / 'native'
_D = C.c_double
_P = C.POINTER(_D)


@lru_cache(maxsize=1)
def _library():
    path = _HERE / ('orbit_cpu.dll' if os.name == 'nt' else 'liborbit_cpu.so')
    if not path.is_file():
        raise FileNotFoundError(f'Build {path.name} first. Run python tools/build.py.')
    lib = C.CDLL(str(path))
    lib.orbit_new.argtypes = [_P]
    lib.orbit_new.restype = C.c_void_p
    lib.orbit_free.argtypes = [C.c_void_p]
    lib.orbit_free.restype = None
    lib.orbit_clear.argtypes = [C.c_void_p]
    lib.orbit_clear.restype = None
    lib.orbit_step.argtypes = [C.c_void_p, _P, C.c_int, _D, _P]
    lib.orbit_step.restype = C.c_int
    return lib


def _quad(a, i):
    return [a[i:i+2], a[i+2:i+4], a[i+4:i+6], a[i+6:i+8]]


class FastOrbit:
    """Same constructor, clear() and step() protocol as armor.orbit.Orbit."""

    def __init__(self, cam):
        self.cam = cam
        self._lib = _library()
        params = (_D * 17)(cam.focal, *cam.zero, cam.s, cam.c, *cam.dx, *cam.dy, *cam.dz)
        self._handle = self._lib.orbit_new(params)
        if not self._handle:
            raise MemoryError('orbit_new')
        self._cleanup = weakref.finalize(self, self._lib.orbit_free, self._handle)
        self._out = (_D * 68)()
        self._input = (_D * 40)()
        self.track = 0
        self.key = None
        self.age = self.missing = 0

    def clear(self):
        self._lib.orbit_clear(self._handle)
        self.key = None
        self.age = self.missing = 0

    def step(self, ps, dt):
        if not 0 < dt <= .2:
            raise ValueError(dt)
        if not hasattr(ps, '__len__'):
            ps = list(ps)
        n = len(ps)
        if 10 * n > len(self._input):
            self._input = (_D * (10 * n))()
        for i, row in enumerate(ps):
            if len(row) != 10:
                raise ValueError('Expected [class, score, x0, y0, ..., x3, y3].')
            self._input[i*10:i*10+10] = row
        rc = self._lib.orbit_step(self._handle, self._input, n, dt, self._out)
        if rc < 0:
            raise ValueError('Invalid orbit_step arguments')
        if not rc:
            self.key = None
            self.age = self.missing = 0
            return None
        a = self._out[:]
        self.track, self.key, self.age, self.missing = int(a[0]), int(a[1]), int(a[2]), a[3]
        obs, conf = {}, {}
        for j in range(int(a[5])):
            slot = str(int(a[6 + 2*j]))
            row = ps[int(a[7 + 2*j])]
            if not isinstance(row, list):
                row = list(row)
            obs[slot] = _quad(row, 2)
            conf[slot] = row[1]
        return dict(epoch=self.track, key=self.key, age=self.age, gap=self.missing,
                    state=a[10:16], velocity=a[16:22], raw_velocity=a[22:28],
                    q=[_quad(a, i) for i in (28, 36, 44, 52)],
                    future=_quad(a, 60) if self.age >= 6 else None,
                    obs=obs, conf=conf, fit=a[4] if a[4] >= 0 else None)
