"""CUDA through the driver library and NVRTC, with no toolkit and no wrapper package.

Enough to compile one source, allocate buffers, launch a kernel and copy results back.
"""
import ctypes, glob, os, site

def _library(patterns):
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            try:
                return ctypes.CDLL(path)
            except OSError:
                pass
    raise RuntimeError(f"none of {patterns} loads")

_site = [site.getusersitepackages()] + site.getsitepackages()
cuda = _library(["libcuda.so.1"] + ["/usr/lib/x86_64-linux-gnu/libcuda.so.1"])
nvrtc = _library([os.path.join(s, "nvidia/cuda_nvrtc/lib/libnvrtc.so.*") for s in _site] + ["libnvrtc.so"])

def _check(code, what):
    if code != 0:
        raise RuntimeError(f"{what} failed with CUDA error {code}")

class Device:
    def __init__(self, index=0):
        _check(cuda.cuInit(0), "cuInit")
        device = ctypes.c_int()
        _check(cuda.cuDeviceGet(ctypes.byref(device), index), "cuDeviceGet")
        name = ctypes.create_string_buffer(128)
        cuda.cuDeviceGetName(name, 128, device)
        self.name = name.value.decode()
        major, minor = ctypes.c_int(), ctypes.c_int()
        cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, device)   # COMPUTE_CAPABILITY_MAJOR
        cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, device)
        self.capability = (major.value, minor.value)
        self.context = ctypes.c_void_p()
        _check(cuda.cuCtxCreate_v2(ctypes.byref(self.context), 0, device), "cuCtxCreate")

    def compile(self, source, name="kernels.cu", options=()):
        """CUDA C++ source to a loaded module."""
        program = ctypes.c_void_p()
        _check(nvrtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), name.encode(), 0, None, None), "nvrtcCreateProgram")
        flags = [f"--gpu-architecture=compute_{self.capability[0]}{self.capability[1]}", "-std=c++17", *options]
        array = (ctypes.c_char_p * len(flags))(*[flag.encode() for flag in flags])
        code = nvrtc.nvrtcCompileProgram(program, len(flags), array)
        size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(program, log)
        if code != 0:
            raise RuntimeError("NVRTC:\n" + log.value.decode()[-4000:])
        nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size))
        ptx = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetPTX(program, ptx)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
        module = ctypes.c_void_p()
        _check(cuda.cuModuleLoadData(ctypes.byref(module), ptx), "cuModuleLoadData")
        return Module(module, len(ptx.value))

    def alloc(self, bytes_):
        pointer = ctypes.c_uint64()
        _check(cuda.cuMemAlloc_v2(ctypes.byref(pointer), ctypes.c_size_t(max(bytes_, 8))), f"cuMemAlloc of {bytes_} bytes")
        return pointer

    def upload(self, array):
        pointer = self.alloc(array.nbytes)
        _check(cuda.cuMemcpyHtoD_v2(pointer, array.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(array.nbytes)), "cuMemcpyHtoD")
        return pointer

    def write(self, pointer, array):
        _check(cuda.cuMemcpyHtoD_v2(pointer, array.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(array.nbytes)), "cuMemcpyHtoD")

    def download(self, pointer, array):
        _check(cuda.cuMemcpyDtoH_v2(array.ctypes.data_as(ctypes.c_void_p), pointer, ctypes.c_size_t(array.nbytes)), "cuMemcpyDtoH")
        return array

    def free(self, pointer):
        cuda.cuMemFree_v2(pointer)

    def wait(self):
        _check(cuda.cuCtxSynchronize(), "cuCtxSynchronize")

class Module:
    def __init__(self, handle, ptx_bytes):
        self.handle, self.ptx_bytes = handle, ptx_bytes

    def function(self, name):
        function = ctypes.c_void_p()
        _check(cuda.cuModuleGetFunction(ctypes.byref(function), self.handle, name.encode()), f"cuModuleGetFunction({name})")
        return function

    def variable(self, name):
        """Device address of a global variable of the module."""
        pointer, size = ctypes.c_uint64(), ctypes.c_size_t()
        _check(cuda.cuModuleGetGlobal_v2(ctypes.byref(pointer), ctypes.byref(size), self.handle, name.encode()), f"cuModuleGetGlobal({name})")
        return pointer

def launch(function, threads, arguments, block=128):
    """One thread per lane. Arguments are ctypes values, passed by address."""
    pointers = (ctypes.c_void_p * len(arguments))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in arguments])
    blocks = (threads + block - 1) // block
    _check(cuda.cuLaunchKernel(function, blocks, 1, 1, block, 1, 1, 0, None, pointers, None), "cuLaunchKernel")
