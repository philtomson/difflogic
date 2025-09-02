
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='difflogic_hip',
    ext_modules=[
        CppExtension(
            'difflogic_hip',
            ['difflogic/hip/difflogic.hip.cpp', 'difflogic/hip/difflogic_kernel.hip'],
            extra_compile_args={
                'cxx': ['-O3'],
                'hipcc': ['-O3', '--offload-arch=gfx1151']
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    })
