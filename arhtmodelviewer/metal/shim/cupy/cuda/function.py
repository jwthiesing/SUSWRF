"""cupy.cuda.function on the CPU."""
from arhtmodelviewer.metal.kernels import Function, Module  # noqa: F401


def CNumpyArray(value):
    """A scalar already made what the driver reads (ArWen 3.1.4 keeps the words of a launch to issue it again): the scalar."""
    return value[()]


def CIntptr(value):
    """An address as an argument: the address."""
    return int(value)
