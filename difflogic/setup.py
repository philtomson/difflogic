
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='difflogic_hip',
    ext_modules=[
        CppExtension(
            'difflogic_hip',
            ['cuda/difflogic.hip.cpp', 'cuda/difflogic_kernel.hip.cu'],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': ['-O3', '--offload-arch=gfx1151']
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    })
