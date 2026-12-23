"""AdamW whose full-precision weights and state live in main memory.

The GPU holds only the bf16 weights and gradients. Small updates build up in
the float32 copy instead of being rounded away. With dtype=torch.bfloat16 it
behaves like the release, which updates the bf16 weights directly.
"""
import torch


class HostAdamW:
    def __init__(self, params, lr, weight_decay=0.01, dtype=torch.float32):
        self.dtype = dtype
        self.params = [p for p in params if p.requires_grad]
        self.master = [torch.nn.Parameter(p.detach().to("cpu", dtype, copy=True))
                       for p in self.params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=weight_decay,
                                     fused=dtype == torch.float32)

    @property
    def param_groups(self):
        return self.opt.param_groups

    @torch.no_grad()
    def step(self, clip=None):
        for p, m in zip(self.params, self.master):
            m.grad = None if p.grad is None else p.grad.detach().to("cpu", self.dtype, copy=True)
        if clip:
            torch.nn.utils.clip_grad_norm_(self.master, clip)
        self.opt.step()
        for p, m in zip(self.params, self.master):
            p.copy_(m.to(p.device, p.dtype))

    def zero_grad(self):
        for p in self.params:
            p.grad = None
