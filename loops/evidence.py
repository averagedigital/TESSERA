"""Measure document preservation in frozen MuSiQue block memories."""
import argparse
import json
from pathlib import Path
import random

import torch

from loops.context_reader import Model, SEEDS, prepare, predictions

from loops.context_reader import read_batch, split
from loops.contextual import texts

DOCS = 20


def layout(row, meta):
    docs = texts(row)
    owner = {s: i for i, s in enumerate(docs)}
    windows = [owner[s] for s in meta["texts"]]
    chain = [q["paragraph_support_idx"] for q in row["question_decomposition"]]
    support = [i for i, p in enumerate(row["paragraphs"]) if p["is_supporting"]]
    if (len(docs) > DOCS or sorted(chain) != support or len(windows) != len(meta["lengths"])
            or sorted(set(windows)) != list(range(len(docs))) or windows != sorted(windows)):
        raise ValueError("invalid document alignment")
    return windows, chain


def pool(x, lengths):
    h = x["states"].float()
    n = len(lengths)
    sizes = h.new_tensor([v+[0]*(DOCS-len(v)) for v in lengths], dtype=torch.long)
    doc = torch.arange(n*DOCS, device=h.device).repeat_interleave(sizes.flatten(), output_size=len(h))
    bins = x["bins"]
    blocks = x["blocks"].flatten(0, 1)
    def means(values):
        sums = h.new_zeros(n*DOCS, h.size(1)).index_add_(0, doc, values)
        return sums.view(n, DOCS, -1)/sizes.clamp_min(1)[..., None]

    low = doc.new_full((len(blocks),), n*DOCS).scatter_reduce_(0, bins, doc, "amin")
    high = doc.new_full((len(blocks),), -1).scatter_reduce_(0, bins, doc, "amax")
    pure = torch.bincount(low[low == high], minlength=n*DOCS).view(n, DOCS)>0
    return means(h), means(blocks[bins]), pure


def encoder(folder):
    from transformers import AutoModel
    return AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                     add_pooling_layer=False).eval().bfloat16().cuda()


@torch.no_grad()
def build(data, cache, folder, output):
    train, held, skip, rows = split(data, cache)
    output.mkdir(parents=True)
    model = encoder(folder)
    for part, paths in (("dev", sorted(cache.glob("dev-*.pt"))), ("held", held), ("train", train)):
        source = "dev" if part == "dev" else "train"
        lines = (data/f"musique_ans_v1.0_{source}.jsonl").read_text().splitlines()
        if part != "dev":
            random.Random(307).shuffle(lines)
        result = []
        ids = []
        for b, path in enumerate(paths):
            x, meta = read_batch(path, skip, None if part == "dev" else rows, model)
            begin = int(path.stem.split("-")[-1])*32
            lengths, labels = [], []
            keep = list(range(len(meta))) if part == "dev" else x["labeled"].tolist()
            for i, r in enumerate(meta):
                row = json.loads(lines[begin+i])
                if row["id"] != r["name"]:
                    raise ValueError("cache order mismatch")
                owners, chain = layout(row, r)
                sizes = [0]*len(row["paragraphs"])
                for j, length in zip(owners, r["lengths"], strict=True):
                    sizes[j] += length
                lengths.append(sizes)
                labels.append(chain+[-1]*(4-len(chain)))
            ids.extend(meta[i]["name"] for i in keep)
            batch = (*pool(x, lengths), torch.tensor(list(map(len, lengths))), torch.tensor(labels))
            result.append(tuple(v[keep].cpu() for v in batch))
            if b % 100 == 0:
                print(part, b, len(ids), flush=True)
        raw, pooled, pure, counts, gold = map(torch.cat, zip(*result))
        if not len(ids) or len(set(ids)) != len(ids):
            raise ValueError("invalid example IDs")
        torch.save(dict(raw=raw, pooled=pooled, counts=counts, gold=gold, ids=ids, pure=pure), output/f"{part}.pt")
        supported = pure.gather(1, gold.clamp_min(0))[gold>=0]
        print(part, len(ids), supported.float().mean().item(), flush=True)


def remove_document(states, row, owners, drop):
    keep, present = [], False
    start = 0
    for i, size in enumerate(row["lengths"]):
        if owners[i] != drop:
            keep.append(i)
            present |= any(start <= a < start+size for a, _ in row["spans"])
        start += size

    def subset(tensor):
        parts = tensor.split(row["lengths"])
        return torch.cat([parts[i] for i in keep])

    meta = dict(row, spans=[], texts=[row["texts"][i] for i in keep],
                lengths=[row["lengths"][i] for i in keep], offsets=subset(row["offsets"]))
    return subset(states), meta, present


@torch.no_grad()
def ablate(data, cache, folder, weights, output):
    model = encoder(folder)
    lines = (data/"musique_ans_v1.0_dev.jsonl").read_text().splitlines()
    readers = {}
    for kind in ("base", "transformer", "dynamic", "stop"):
        for seed in SEEDS:
            key = f"{seed}-{kind}"
            m = Model(kind, normalize=json.loads((weights/"config.json").read_text())["normalize"])
            m.load_state_dict(torch.load(weights/f"{key}.pt", map_location="cpu", weights_only=True))
            readers[key] = m.cuda().eval()
    outputs = {k: {name: [] for name in readers} for k in ("full", "bridge", "control", "final")}
    present = {k: [] for k in outputs}
    output.mkdir(parents=True)
    for b, path in enumerate(sorted(cache.glob("dev-*.pt"))):
        x, meta = read_batch(path, set(), None, model)
        pieces = x["states"].split([sum(m["lengths"]) for m in meta])
        plans = []
        for i, r in enumerate(meta):
            row = json.loads(lines[32*b+i])
            if row["id"] != r["name"]:
                raise ValueError("dev order mismatch")
            owners, chain = layout(row, r)
            sizes = [0]*len(row["paragraphs"])
            for j, length in zip(owners, r["lengths"], strict=True):
                sizes[j] += length
            other = min((j for j in range(len(sizes)) if j not in chain),
                        key=lambda j: abs(sizes[j]-sizes[chain[0]]))
            plans.append((owners, dict(bridge=chain[0], control=other, final=chain[-1])))
        for case, results in outputs.items():
            if case == "full":
                inputs, info = x, meta
                present[case].extend(bool(r["spans"]) for r in meta)
            else:
                tensors, info, found = zip(*(remove_document(h, r, owners, plan[case])
                                             for h, r, (owners, plan) in zip(pieces, meta, plans, strict=True)))
                inputs = prepare(torch.cat(tensors), info)
                present[case].extend(found)
            for name, reader in readers.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    scores, depth = reader(inputs)
                results[name].extend(predictions(scores, depth, info))
        if b % 20 == 0:
            print(b, flush=True)
    for name in readers:
        if outputs["full"][name] != json.loads((weights/"dev"/f"{name}.json").read_text())["rows"]:
            raise ValueError(f"baseline mismatch for {name}")
    (output/"deletion.json").write_text(json.dumps(dict(outputs=outputs, present=present), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "folder", "output"):
        parser.add_argument(name, type=Path)
    torch.set_num_threads(2)
    parser.add_argument("--ablate", type=Path, help="evaluate existing reader weights under document deletion")
    args = parser.parse_args()
    if args.ablate:
        ablate(args.data, args.cache, args.folder, args.ablate, args.output)
    else:
        build(args.data, args.cache, args.folder, args.output)
