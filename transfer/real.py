"""Load real, cached Hugging Face tasks with train-only feature statistics."""
from hashlib import sha256
from pathlib import Path
import tarfile

import torch

from loops.domains import normalize


def index_grid(root):
    """Recover recording order from the original archive used by loops.domains."""
    src = root
    allowed = {line.split("|")[0] for name in ("train","test")
               for line in (src/f"{name}.txt").read_text().splitlines()}
    with tarfile.open(src/"grid.tar.gz","r|gz") as archive:
        ids = [Path(t.name).stem for t in archive if t.isfile()
               and t.name.endswith(".mpg") and Path(t.name).stem in allowed]
    if set(ids)!=allowed or len(ids)!=len(allowed):
        raise ValueError("GRID archive and transcripts disagree")
    (root/"grid.ids").write_text("\n".join(ids))


def speakers(root):
    ids = (root/"grid.ids").read_text().splitlines()
    if len(set(ids))!=len(ids):
        raise ValueError("duplicate recording")
    return torch.tensor([int(key.split("_")[0][1:]) for key in ids])


def gqa(root):
    seen = set()
    features,words,labels,split = [],[],[],[]
    for path in sorted((root/"gqa").glob("*_balanced-*.pt")):
        keys,images,records = torch.load(path,weights_only=True,map_location="cpu")
        if len(set(keys))!=len(keys) or seen.intersection(keys):
            raise ValueError("duplicate GQA image")
        seen.update(keys)
        ids,_,questions,y = zip(*records)
        features.append(images[list(ids)])
        words.extend(questions)
        labels.extend(y)
        split.extend(2 if path.name.startswith("val_") else int(int(keys[i][:8],16)%10==0)
                     for i in ids)
    return [torch.cat(features)[:,None],torch.tensor(words)],torch.tensor(labels)[:,None],torch.tensor(split)


def load(name,root=Path("runs/domains"),*,stats=None):
    """Return CPU streams, targets, split (0 train, 1 validation, 2 held out)."""
    root = Path(root)
    if name=="gqa":
        xs,y,split = gqa(root)
    elif name in ("audio","grid","numbers","image","text"):
        xs,y,groups = torch.load(root/f"{name}.pt",weights_only=True,map_location="cpu",mmap=True)
        if name=="audio":
            fold,source = groups.unbind(1)
            split = torch.isin(source,source[fold==4]).long()
            split[torch.isin(source,source[fold==5])] = 2
        elif name=="grid":
            ids = speakers(root)
            if not torch.equal(ids%5==0,groups.bool()):
                raise ValueError("GRID speakers do not match cache order")
            split = (ids%5==1).long()+2*groups
        else:
            split = 2*groups
            split[(groups==0)&(torch.arange(len(y))%10==0)] = 1
            # Keep held-out copies in preference to identical training inputs.
            hashes = [sha256(row).digest() for row in xs[0].contiguous().numpy()]
            keep = {}
            for i in split.argsort(stable=True).tolist():
                keep[hashes[i]] = i
            ids = torch.tensor(sorted(keep.values()))
            xs,y,split = [xs[0][ids]],y[ids],split[ids]
    else:
        raise ValueError(name)
    if split.unique().tolist()!=[0,1,2] or len(y)!=len(split):
        raise ValueError("incomplete split")
    train = split==0
    if y.min()<0 or (y.amax(0)>y[train].amax(0)).any():
        raise ValueError("unseen label")
    moments = []
    features = []
    for x in xs:
        if x.is_floating_point():
            features.append(normalize(x,train,stats=moments))
        else:
            features.append(x)
            moments.append(None)
    if stats is not None:
        stats[name] = moments
    return features,y.long(),split.long()
