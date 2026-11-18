import os

# Apple Silicon: run PyTorch ops that have no MPS (Apple GPU) kernel on the CPU instead of
# raising NotImplementedError. PyTorch reads this once, when torch is first imported, so it is
# set here: this package's __init__ runs before any src module (or worker process) imports torch.
# setdefault keeps an explicit PYTORCH_ENABLE_MPS_FALLBACK=0 from the shell, e.g. to find slow ops.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
