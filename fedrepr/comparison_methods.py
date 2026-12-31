"""Paper-based FLUTE updates and bottleneck-preserving nonlinear controls.

FLUTE linear: Liu et al. (2024), Algorithm 1, Eqs. (5)-(6).
General FLUTE: Algorithm 2, Eqs. (49)-(51), full participation.
These implementations are original; see FLUTE_EXPERIMENTS.md for conventions.
"""

import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def split_moment_matrix(x, y):
    """Report Eq. (3); client axis first, scalar or multi-output labels.

    Return the symmetric estimator and the two transmitted vectors/matrices.
    An odd last sample is discarded to give equal, independent halves.
    """
    x, y = np.asarray(x), np.asarray(y)
    if y.ndim == 2:
        y = y[..., None]
    half = x.shape[1] // 2
    if half < 1:
        raise ValueError("At least two observations per client are required")
    first = np.einsum("mnd,mnc->mdc", x[:, :half], y[:, :half]) / half
    second = np.einsum("mnd,mnc->mdc", x[:, half:2*half], y[:, half:2*half]) / half
    matrix = np.mean(first @ second.transpose(0, 2, 1) +
                     second @ first.transpose(0, 2, 1), axis=0) / 2
    return matrix, first, second


def second_moment_matrix(x, y):
    """Classical scalar y^2 xx^T initializer; population shift preserves eigenvectors."""
    return np.einsum("mn,mnd,mne->de", y*y, x, x) / (x.shape[0]*x.shape[1])


def top_basis(matrix, k):
    return np.linalg.eigh(matrix)[1][:, -k:]


def flute_linear_step(b, w, gram, cross, local_lr, server_lr,
                      gamma1=.25, gamma2=.125, chunk_size=32):
    """Literal Algorithm 1 updates with squared-loss gradients (factor two).

    cross has already been scaled for the chosen task convention. grad_B is a
    SUM, grad_W is client-specific. Both regularizer gradients use old B and W.
    w has shape (clients,k,outputs); W in the paper concatenates these blocks.
    """
    bt_b = b.T @ b
    ww_t = torch.einsum("mkc,mlc->kl", w, w)
    gb_total = torch.zeros_like(b)
    next_w = torch.empty_like(w)
    with torch.no_grad():
        for first in range(0, len(w), chunk_size):
            last = first + chunk_size
            g = torch.as_tensor(gram[first:last], dtype=b.dtype, device=b.device)
            z = torch.as_tensor(cross[first:last], dtype=b.dtype, device=b.device)
            old_w = w[first:last]
            residual = (g @ b) @ old_w - z
            gb_total += 2*(residual @ old_w.transpose(-1,-2)).sum(0)
            gw = 2*(b.T @ residual)
            reg_w = -2*gamma1*(bt_b @ old_w) + 4*gamma2*(ww_t @ old_w)
            next_w[first:last] = old_w - local_lr*gw - server_lr*reg_w
        reg_b = -2*gamma1*(b @ ww_t) + 4*gamma2*(b @ bt_b)
        next_b = b - local_lr*gb_total - server_lr*reg_b
    return next_b, next_w


def nc_penalty(heads, present, eps=1e-12):
    """General FLUTE Eq. (51), unsquared Frobenius norm and observed-class mask."""
    classes = heads.shape[-1]
    if classes < 2:
        raise ValueError("Neural-collapse penalty requires at least two classes")
    gram = heads.transpose(-1,-2) @ heads
    norm = torch.linalg.matrix_norm(gram, ord="fro", dim=(-2,-1), keepdim=True)
    target = (torch.eye(classes, dtype=heads.dtype, device=heads.device) -
              torch.ones((classes,classes),dtype=heads.dtype,device=heads.device)/classes)
    target = target * (present[..., :, None]*present[..., None, :]) / np.sqrt(classes-1)
    return torch.linalg.matrix_norm(gram/norm.clamp_min(eps)-target, ord="fro", dim=(-2,-1))


class BottleneckControl(nn.Module):
    """Matched two-layer linear/nonlinear representations: all logits pass through k."""
    def __init__(self, d, k, hidden=256, nonlinear=False):
        super().__init__()
        self.first = nn.Linear(d, hidden)
        self.last = nn.Linear(hidden, k)
        self.nonlinear = nonlinear

    def forward(self, x):
        h = self.first(x)
        return self.last(F.gelu(h) if self.nonlinear else h)


def cpu_state(state):
    if isinstance(state, torch.Tensor):
        return state.detach().cpu().clone()
    if isinstance(state, dict):
        return {k: cpu_state(v) for k,v in state.items()}
    return copy.deepcopy(state)


class ClientBatches:
    def __init__(self, clients, device, dtype, size=16):
        self.clients,self.device,self.dtype,self.size = clients,device,dtype,size
        self.m,self.d,self.c = len(clients),clients[0].x.shape[1],clients[0].y.shape[1]
        # Group similarly sized clients to avoid unnecessary padding.
        self.groups = [ids for ids in np.array_split(
            np.argsort([len(c.x) for c in clients],kind="stable"),
            max(1,int(np.ceil(len(clients)/size)))) if len(ids)]

    def tensors(self, ids, split="train"):
        pairs = [(getattr(self.clients[i], {"train":"x","val":"vx","test":"tx"}[split]),
                  getattr(self.clients[i], {"train":"y","val":"vy","test":"ty"}[split]))
                 for i in ids]
        lengths = np.asarray([len(x) for x,y in pairs])
        if np.any(lengths == 0):
            raise ValueError("Every client needs nonempty train/validation/test splits")
        x = np.zeros((len(ids),max(lengths),self.d),dtype=np.float32)
        y = np.zeros((len(ids),max(lengths),self.c),dtype=np.float32)
        mask = np.zeros((len(ids),max(lengths)),dtype=np.float32)
        for i,(xx,yy) in enumerate(pairs):
            x[i,:len(xx)],y[i,:len(xx)],mask[i,:len(xx)] = xx,yy,1
        tensor = lambda a: torch.as_tensor(a,dtype=self.dtype,device=self.device)
        return tensor(x),tensor(y),tensor(mask),tensor(lengths)


def client_ce(logits, y, mask, lengths):
    loss = -(y * logits.log_softmax(-1)).sum(-1)
    return (loss*mask).sum(-1)/lengths


class LinearFlute:
    name = "flute-linear"
    def __init__(self, clients, k, seed, device, lr, init_scale=.01,
                 gamma1=.25, gamma2=.125, **kwargs):
        self.clients,self.device,self.lr = clients,device,lr
        self.gamma1,self.gamma2 = gamma1,gamma2
        self.m,self.d,self.c = len(clients),clients[0].x.shape[1],clients[0].y.shape[1]
        rng = np.random.default_rng(seed)
        self.b = torch.tensor(rng.normal(scale=init_scale,size=(self.d,k)),
                              dtype=torch.float64,device=device)
        self.w = torch.tensor(rng.normal(scale=init_scale,size=(self.m,k,self.c)),
                              dtype=torch.float64,device=device)
        # Algorithm 1 on y_i / sqrt(M); effective output heads are sqrt(M)*w_i.
        # This fixes the task-spectrum scale as client count changes, while
        # preserving original-label predictions after rescaling the heads.
        self.gram = np.stack([c.x.T@c.x/len(c.x) for c in clients])
        self.cross = np.stack([c.x.T@c.y/len(c.x)/np.sqrt(self.m) for c in clients])

    def step(self):
        self.b,self.w = flute_linear_step(
            self.b,self.w,self.gram,self.cross,self.lr,self.lr,self.gamma1,self.gamma2)

    def state(self):
        return dict(basis=cpu_state(self.b),heads=cpu_state(self.w))

    def load(self, state):
        self.b,self.w = state["basis"].to(self.device),state["heads"].to(self.device)

    def predict(self, ids, x):
        return (x.to(torch.float64) @ self.b) @ (self.w[ids]*np.sqrt(self.m))

    @property
    def payload(self):
        # One basis and one head-block download and gradient upload per client.
        return 2*self.m*(self.b.numel()+self.w[0].numel())*8


class GeneralFlute:
    name = "flute-general"
    def __init__(self, clients, k, seed, device, lr, server_lr=.5,
                 feature_penalty=.0005, head_penalty=.0025, nc_weight=.25,
                 local_steps=1, client_batch=16, **kwargs):
        self.clients,self.device,self.lr = clients,device,lr
        self.server_lr,self.local_steps = server_lr,local_steps
        self.feature_penalty,self.head_penalty,self.nc_weight = feature_penalty,head_penalty,nc_weight
        self.batches = ClientBatches(clients,device,torch.float32,client_batch)
        m,d,c = self.batches.m,self.batches.d,self.batches.c
        generator = torch.Generator().manual_seed(seed)
        self.b = (torch.randn(d,k,generator=generator)/np.sqrt(d)).to(device)
        self.h = (torch.randn(m,k,c,generator=generator)/np.sqrt(k)).to(device)
        self.bias = torch.zeros(m,c,device=device)
        self.present = torch.tensor(np.stack([c.y.sum(0)>0 for c in clients]),
                                    dtype=torch.float32,device=device)

    def step(self):
        total = torch.zeros_like(self.b)
        for ids in self.batches.groups:
            x,y,mask,lengths = self.batches.tensors(ids)
            b = self.b[None].expand(len(ids),-1,-1).clone().detach()
            h,bias = self.h[ids].detach(),self.bias[ids].detach()
            present = self.present[ids]
            for _ in range(self.local_steps):
                h.requires_grad_(True)
                features = x @ b
                loss = (client_ce(features@h+bias[:,None],y,mask,lengths).sum() +
                        self.head_penalty*h.square().sum() +
                        self.nc_weight*nc_penalty(h,present).sum())
                h = (h-self.lr*torch.autograd.grad(loss,h)[0]).detach()
                bias.requires_grad_(True)
                loss = client_ce(features@h+bias[:,None],y,mask,lengths).sum()
                bias = (bias-self.lr*torch.autograd.grad(loss,bias)[0]).detach()
                b.requires_grad_(True)
                features = x @ b
                loss = (client_ce(features@h+bias[:,None],y,mask,lengths).sum() +
                        self.feature_penalty*
                        ((features.square().sum(-1)*mask).sum(-1)/lengths).sum())
                b = (b-self.lr*torch.autograd.grad(loss,b)[0]).detach()
            total += b.sum(0)
            # Algorithm 2 server head update: gradient of R=sum_i NC_i(H_i).
            h.requires_grad_(True)
            grad = torch.autograd.grad(nc_penalty(h,present).sum(),h)[0]
            self.h[ids] = (h-self.server_lr*grad).detach()
            self.bias[ids] = bias
        self.b = total/self.batches.m

    def state(self):
        return dict(basis=cpu_state(self.b),heads=cpu_state(self.h),bias=cpu_state(self.bias))

    def load(self,state):
        self.b,self.h,self.bias = (state[key].to(self.device) for key in ("basis","heads","bias"))

    def predict(self,ids,x):
        return (x@self.b)@self.h[ids]+self.bias[ids,None]

    @property
    def payload(self):
        m=self.batches.m
        # Algorithm 2: B and H down/up; local biases uploaded.
        return m*(2*self.b.numel()+2*self.h[0].numel()+self.bias.shape[-1])*4


class AlternatingControl:
    """Exact-ridge/MSE or CE head steps, followed by an averaged shared gradient."""
    def __init__(self, clients,k,seed,device,lr,name,hidden=256,ridge=.001,
                 head_steps=5,head_lr=.1,client_batch=16,**kwargs):
        self.name,self.clients,self.device,self.lr = name,clients,device,lr
        self.ridge,self.head_steps,self.head_lr = ridge,head_steps,head_lr
        self.ce = name.endswith("-ce")
        self.batches = ClientBatches(clients,device,torch.float32,client_batch)
        torch.manual_seed(seed)
        self.rep = BottleneckControl(self.batches.d,k,hidden,name.startswith("nonlinear")).to(device)
        generator = torch.Generator().manual_seed(seed+9001)
        self.h = (torch.randn(self.batches.m,k,self.batches.c,generator=generator)/np.sqrt(k)).to(device)
        self.bias = torch.zeros(self.batches.m,self.batches.c,device=device)
        self.optimizer = torch.optim.Adam(self.rep.parameters(),lr=lr)
        self.refresh_heads()

    def refresh_heads(self):
        for ids in self.batches.groups:
            x,y,mask,lengths = self.batches.tensors(ids)
            with torch.no_grad():
                features = self.rep(x)
            if not self.ce:
                with torch.no_grad():
                    ft = features.transpose(-1,-2)
                    g = ft@(features*mask[:,:,None])/lengths[:,None,None]
                    z = ft@y/lengths[:,None,None]
                    eye = torch.eye(g.shape[-1],device=self.device)
                    self.h[ids] = torch.linalg.solve(g+self.ridge*eye,z)
            else:
                h,bias = self.h[ids].detach(),self.bias[ids].detach()
                for _ in range(self.head_steps):
                    h.requires_grad_(True); bias.requires_grad_(True)
                    loss = client_ce(features@h+bias[:,None],y,mask,lengths).sum()
                    gh,gb = torch.autograd.grad(loss,(h,bias))
                    h,bias = (h-self.head_lr*gh).detach(),(bias-self.head_lr*gb).detach()
                self.h[ids],self.bias[ids] = h,bias

    def step(self):
        self.refresh_heads()
        self.optimizer.zero_grad(set_to_none=True)
        for ids in self.batches.groups:
            x,y,mask,lengths = self.batches.tensors(ids)
            logits = self.rep(x)@self.h[ids]+self.bias[ids,None]
            if self.ce:
                loss = client_ce(logits,y,mask,lengths).sum()/self.batches.m
            else:
                loss = (((logits-y).square().sum(-1)*mask).sum(-1)/lengths).sum()/(2*self.batches.m)
            loss.backward()
        self.optimizer.step()

    def state(self):
        return dict(representation=cpu_state(self.rep.state_dict()),heads=cpu_state(self.h),
                    bias=cpu_state(self.bias),optimizer=cpu_state(self.optimizer.state_dict()))

    def load(self,state):
        self.rep.load_state_dict(state["representation"])
        self.h,self.bias = state["heads"].to(self.device),state["bias"].to(self.device)
        self.optimizer.load_state_dict(state["optimizer"])

    def predict(self,ids,x):
        return self.rep(x)@self.h[ids]+self.bias[ids,None]

    @property
    def payload(self):
        return 2*self.batches.m*sum(p.numel() for p in self.rep.parameters())*4


def make_model(name,clients,k,seed,device,lr,**kwargs):
    if name=="flute-linear":
        return LinearFlute(clients,k,seed,device,lr,**kwargs)
    if name=="flute-general":
        return GeneralFlute(clients,k,seed,device,lr,**kwargs)
    if name not in ("deep-linear-mse","nonlinear-mse","deep-linear-ce","nonlinear-ce"):
        raise ValueError(name)
    return AlternatingControl(clients,k,seed,device,lr,name,**kwargs)


def evaluate_model(model,clients,split):
    batches = ClientBatches(clients,model.device,
        torch.float64 if isinstance(model,LinearFlute) else torch.float32,16)
    accuracies,losses,sizes = [],[],[]
    with torch.no_grad():
        for ids in batches.groups:
            x,y,mask,lengths = batches.tensors(ids,split)
            logits = model.predict(ids,x)
            correct = ((logits.argmax(-1)==y.argmax(-1))*mask).sum(-1)/lengths
            mse = ((logits-y).square().sum(-1)*mask).sum(-1)/lengths
            accuracies.extend(correct.cpu().tolist())
            losses.extend(mse.cpu().tolist())
            sizes.extend(lengths.cpu().tolist())
    return dict(macro=float(np.mean(accuracies)),micro=float(np.average(accuracies,weights=sizes)),
                p10=float(np.quantile(accuracies,.1)),mse=float(np.mean(losses)))
