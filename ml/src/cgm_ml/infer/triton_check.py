"""Check that Triton can JIT-compile and run a kernel, and what flash-linear-attention selects.

Run on a GPU node: python -m cgm_ml.infer.triton_check
(@triton.jit needs its source in a real file, so this cannot live in a shell heredoc.)
"""

import fla.utils as fla_utils
import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n, block: tl.constexpr):  # noqa: ANN001
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def main() -> None:
    x = torch.randn(4096, device="cuda")
    y = torch.randn_like(x)
    out = torch.empty_like(x)
    _add_kernel[(4,)](x, y, out, 4096, block=1024)
    torch.cuda.synchronize()
    print("triton", triton.__version__, "kernel ok", bool(torch.allclose(out, x + y)))
    print(
        "fla device/platform",
        {k: getattr(fla_utils, k) for k in dir(fla_utils) if k.startswith("device")},
    )


if __name__ == "__main__":
    main()
