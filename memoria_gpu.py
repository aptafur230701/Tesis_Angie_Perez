"""
memoria_gpu.py
==============
La memoria de la GPU, para dimensionar los bloques de trabajo (los planes de B2 y B3, los escenarios de UB-IM, los bancos) y para
reaccionar cuando un bloque no cabe.
"""

import torch

FRAC_MEMORIA_LIBRE = 0.9      # de la memoria libre de la GPU que ocupan los bloques; el resto, para los tensores chicos que no
                              # entran en las estimaciones


def memoria_libre(device) -> int:
    """Bytes que este proceso puede ocupar todavía en la GPU: lo libre según el driver más lo que PyTorch tiene
    reservado sin usar. None fuera de la GPU."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    libre, _ = torch.cuda.mem_get_info(dev)
    return int(libre + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))


def es_falta_de_memoria(e: BaseException) -> bool:
    return isinstance(e, MemoryError) or isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or \
        (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())
