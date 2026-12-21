"""Constrained LSTM policy, adaptive reward and optimizer."""
import heapq
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .grammar import BINARY, UNARY

GAMMA, ALPHA, QUEUE_SIZE, FLOOR, FREE_NODES = 0.9, 0.9, 64, 1e-12, 8


class AdaptiveBaseline:
    def __init__(self, gamma=GAMMA, alpha=ALPHA, queue_size=QUEUE_SIZE):
        self.gamma, self.alpha, self.queue_size = gamma, alpha, queue_size
        self.value = None
        self.top = []

    def log_rewards(self, vanilla):
        # Invalid terminals have zero base utility and a fixed positive reward for log-TB.
        baseline = self.value if self.value is not None else sum(vanilla)/len(vanilla)
        result = [
            math.log(max(FLOOR, r*(1 - self.gamma + self.gamma*r/baseline))) if r else math.log(FLOOR)
            for r in vanilla
        ]
        for r in vanilla:
            if len(self.top) < self.queue_size:
                heapq.heappush(self.top, r)
            elif r > self.top[0]:
                heapq.heapreplace(self.top, r)
        if baseline > 0:
            self.value = self.alpha*baseline + (1 - self.alpha)*sum(self.top)/len(self.top)
        return result

def policy_optimizer(model, lr, lr_z):
    if not all(math.isfinite(v) and v > 0 for v in (lr, lr_z)):
        raise ValueError('Learning rates must be finite and positive')
    return torch.optim.Adam([
        dict(params=[v for k,v in model.named_parameters() if k != 'log_z'], lr=lr),
        dict(params=[model.log_z], lr=lr_z)])

def training_log_rewards(baseline, raw, trees, penalty, free_nodes=FREE_NODES, reward_power=1.):
    if not math.isfinite(reward_power) or reward_power <= 0:
        raise ValueError('reward_power must be finite and positive')
    # Update the adaptive baseline from unpenalized utilities. Count the
    # expanded prefix including the fitted outer multipliers and leaves.
    # Apply the numerical floor before exponentiation, entirely in log space.
    logs = [reward_power * x for x in baseline.log_rewards(raw)]
    if penalty:
        floor = reward_power * math.log(FLOOR)
        logs = [max(floor, value - penalty * max(0, len(tree) - free_nodes))
                for value, tree in zip(logs, trees, strict=True)]
    return torch.tensor(logs, dtype=torch.float32)

class Policy(nn.Module):
    def __init__(self, grammar, width=250, layers=2):
        super().__init__()
        self.grammar = grammar
        n = grammar.blank
        self.lstm = nn.LSTM(2*(n+1), width, num_layers=layers, batch_first=True)
        self.head = nn.Linear(width,n)
        self.log_z = nn.Parameter(torch.tensor(1.))

    def logits(self, context, hidden=None):
        onehot = F.one_hot(context,self.grammar.blank+1).flatten(-2).float()
        out, hidden = self.lstm(onehot,hidden)
        return self.head(out),hidden

    @torch.no_grad()
    def draw(self, batch):
        device = self.log_z.device
        grammar = self.grammar
        blank = grammar.blank
        # A slot records the parent's token, the depth, the index of the left
        # sibling's root in the prefix (for a right child), and trig ancestry.
        stacks = [[(blank,0,-1,False)] for _ in range(batch)]
        prefixes = [[] for _ in stacks]
        frames = [() for _ in stacks] if hasattr(grammar, 'advance') else None
        contexts, masks, actions, alive = [], [], [], []
        hidden = None
        while any(stacks):
            context = np.full((batch,2),blank,dtype=np.int64)
            allowed = np.ones((batch,blank),dtype=bool)
            active = [bool(s) for s in stacks]
            slots = [s.pop() if s else None for s in stacks]
            for i,slot in enumerate(slots):
                if slot is None:
                    continue
                parent,depth,sibling,trig = slot
                context[i] = parent, prefixes[i][sibling] if sibling >= 0 else blank
                if frames is None:
                    allowed[i] = grammar.mask(parent,depth,sibling>=0,trig)
                else:
                    allowed[i] = grammar.allowed(frames[i])
            c,m = torch.from_numpy(context).to(device),torch.from_numpy(allowed).to(device)
            logits,hidden = self.logits(c[:,None],hidden)
            ids = torch.multinomial(logits[:,0].masked_fill(~m,-torch.inf).softmax(-1),1)[:,0]
            contexts.append(c); masks.append(m); actions.append(ids); alive.append(torch.tensor(active))
            for i,k in enumerate(ids.tolist()):
                if not active[i]:
                    continue
                _,depth,_,trig = slots[i]
                prefixes[i].append(k)
                if frames is not None:
                    frames[i] = grammar.advance(frames[i], grammar.tokens[k])
                inside = trig or grammar.tokens[k] in ('sin','cos')
                if grammar.arity[k] == 2:
                    stacks[i].append((k,depth+1,len(prefixes[i]),inside))
                if grammar.arity[k]:
                    stacks[i].append((k,depth+1,-1,inside))
        return [tuple(grammar.tokens[k] for k in p) for p in prefixes], tuple(
            torch.stack(seq,1).to(device) for seq in (contexts,masks,actions,alive))

    def log_forward(self, trace):
        context,mask,action,active = trace
        logits,_ = self.logits(context)
        logp = logits.masked_fill(~mask,-torch.inf).log_softmax(-1)
        chosen = logp.gather(-1,action.unsqueeze(-1)).squeeze(-1)
        return (chosen*active).sum(1)

def replay(g, trees):
    """Build recurrent inputs independently from a recursive prefix traversal."""
    n,m = len(trees), max(map(len,trees))
    ctx=np.full((n,m,2),g.blank,dtype=np.int64)
    mask=np.ones((n,m,g.blank),dtype=bool)
    action=np.zeros((n,m),dtype=np.int64)
    active=np.zeros((n,m),dtype=bool)
    for i, t in enumerate(trees):
        state=()
        def visit(j,parent,sibling):
            nonlocal state
            op=t[j]
            token=g.tokens.index(op)
            ctx[i,j]=(parent,sibling)
            mask[i,j]=g.allowed(state)
            assert mask[i,j,token]
            action[i,j]=token
            active[i,j]=True
            state=g.advance(state,op)
            assert state is not None
            if op in BINARY:
                right=visit(j+1,token,g.blank)
                return visit(right,token,g.tokens.index(t[j+1]))
            if op in UNARY:
                return visit(j+1,token,g.blank)
            return j+1
        assert visit(0,g.blank,g.blank)==len(t) and state==()
    return tuple(map(torch.from_numpy,(ctx,mask,action,active)))
