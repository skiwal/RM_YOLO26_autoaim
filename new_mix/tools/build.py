"""Build the four CPU libraries locally. No downloads or external C++ libraries."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess

HERE = Path(__file__).resolve().parents[1] / 'armor' / 'native'
SOURCES = {'scalar': 'scan.cpp', 'scan': 'scan.cpp', 'edges': 'edges.cpp', 'orbit_cpu': 'orbit_cpu.cpp'}

def win_compiler():
    if shutil.which('cl.exe') and os.getenv('VSCMD_ARG_TGT_ARCH') == 'x64':
        return None
    for var in ['ProgramFiles', 'ProgramFiles(x86)']:
        if var not in os.environ:
            continue
        vs = Path(os.environ[var]) / 'Microsoft Visual Studio'
        match = next(vs.glob('*/*/VC/Auxiliary/Build/vcvars64.bat'), None)
        if match:
            return match
    raise SystemExit('Install MSVC C++ x64 tools or run from the x64 Native Tools Command Prompt.')

def build(targets):
    arch = platform.machine().lower()
    win = os.name == 'nt'
    x64 = arch in ('amd64', 'x86_64')
    if win and not x64:
        raise SystemExit('Use x64 on Windows, or native Linux for ARM64.')
    vc = win_compiler() if win else None
    for name in targets:
        print('Building', name, 'for', arch, flush=True)
        if win:
            extra = ['/DRM_SCALAR'] if name == 'scalar' else ['/DRM_SSSE3'] if name == 'scan' else []
            args = ['cl', '/nologo', '/EHsc', '/std:c++17', '/O2', '/MT', '/LD', '/W4',
                    '/fp:precise', *extra, SOURCES[name], '/Fo'+name+'.obj', '/Fe'+name+'.dll']
            if vc:
                command = 'call "'+str(vc)+'" >nul && '+subprocess.list2cmdline(args)
                subprocess.run(command, cwd=HERE, shell=True, check=True)
            else:
                subprocess.run(args, cwd=HERE, check=True)
        else:
            extra = ['-DRM_SCALAR'] if name == 'scalar' else ['-mssse3'] if x64 and name == 'scan' else []
            output = ('lib' if name == 'orbit_cpu' else '') + name + '.so'
            subprocess.run([os.getenv('CXX','g++'), '-std=c++17', '-O3', '-Wall', '-Wextra',
                            '-ffp-contract=off', '-fPIC', '-shared', *extra, SOURCES[name],
                            '-o', output], cwd=HERE, check=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=SOURCES, nargs='+')
    build(parser.parse_args().only or SOURCES)
