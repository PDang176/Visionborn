import os

# Apple Silicon: run PyTorch ops that have no MPS (Apple GPU) kernel on the CPU instead of
# raising NotImplementedError. PyTorch reads this once, when torch is first imported, so it is
# set here: this package's __init__ runs before any src module (or worker process) imports torch.
# setdefault keeps an explicit PYTORCH_ENABLE_MPS_FALLBACK=0 from the shell, e.g. to find slow ops.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# macOS: the faiss-cpu and torch wheels each bundle libomp.dylib, and loading both copies crashes
# the process. This links faiss's copy to torch's the first time it finds them separate (e.g. in
# a fresh venv), so no setup step is needed. It must run before anything imports faiss.
from src._openmp import ensure_single_libomp  # noqa: E402

ensure_single_libomp()
