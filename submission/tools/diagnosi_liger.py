#!/usr/bin/env python3
"""Diagnosi del test LigerGpuTests fallito (9/12/2026). Non modifica niente.

Uso, dalla radice del repository con .venv attivo:
    python /workspace/diagnosi_liger.py 2>&1 | tee runs/diagnosi_liger.txt

Domanda: l'errore sul gradiente di `sink_logits` viene dal percorso MTP
oppure e' il normale errore numerico di Liger rispetto al backend `chunked`?

Per ogni caso (softmax completa / campionata, fp32 / bf16) calcola i gradienti di
tutti i parametri in quattro modi sullo stesso modello minuscolo dei test:
  - liger   + MTP      (il percorso nuovo)
  - chunked + MTP      (il riferimento usato dal test)
  - liger   senza MTP  (codice del corso, invariato)
  - chunked senza MTP  (codice del corso, invariato)
e li confronta con un riferimento esplicito in float64 (logit -> log_softmax ->
media per offset, la stessa funzione `reference_terms` dei test CPU).
Stampa l'errore relativo ||g - g64|| / ||g64|| di ogni parametro.

Come leggere il risultato:
  - se "liger senza MTP" ha su sink_logits un errore dello stesso ordine di
    "liger + MTP", l'errore e' di Liger (codice del corso), non dell'MTP;
  - se "liger + MTP" e' molto peggio di "liger senza MTP" e di "chunked + MTP",
    c'e' un problema nel percorso MTP con Liger: fermarsi.
"""
import sys
from pathlib import Path

import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import mtp  # noqa: E402
import test_mtp as T  # noqa: E402
from sampled_softmax import CandidateBuilder  # noqa: E402

WEIGHTS = (0.5, 0.25)


def setup_case(sampled, device):
    x, y, chunk = T.packed_batch(batch=4, seq_len=64, seed=7)
    x, y = x.to(device), y.to(device)
    kwargs, labels, cand = {}, y, None
    if sampled:
        c, pos, _ = CandidateBuilder(32768).build(10_240, chunk[1:].numpy())
        cand = torch.from_numpy(c).to(device)
        kwargs = {"sampled_candidates": cand, "sampled_targets": torch.from_numpy(pos).to(device)}
        labels = kwargs["sampled_targets"].view(y.shape)
    return x, y, kwargs, labels, cand


def run(backend, use_mtp, sampled, bf16, device):
    x, y, kwargs, labels, _ = setup_case(sampled, device)
    model = T.tiny_model(backend, dtype=torch.float32).to(device)
    ctx = (torch.autocast(device.type, dtype=torch.bfloat16) if bf16
           else torch.autocast(device.type, enabled=False))
    with ctx:
        if use_mtp:
            terms = model(x, y, mtp_labels=mtp.future_labels(labels, 2), **kwargs)
            loss = T.combine(terms, WEIGHTS)
        else:
            loss = model(x, y, **kwargs)
    loss.backward()
    return float(loss.detach()), T.gradients(model)


def reference(use_mtp, sampled, device):
    x, y, _, _, cand = setup_case(sampled, device)
    # Stessi pesi iniziali dei modelli fp32: costruito in fp32, poi portato a float64.
    model = T.tiny_model("chunked", dtype=torch.float32).double().to(device)
    terms = T.reference_terms(model, x, y, 2 if use_mtp else 0, candidates=cand)
    loss = T.combine(terms, WEIGHTS) if use_mtp else terms[0]
    loss.backward()
    return float(loss.detach()), T.gradients(model)


def rel(g, ref):
    return ((g.double() - ref).norm() / ref.norm().clamp_min(1e-300)).item()


def main():
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    fast = "liger" if cuda else "torch"  # senza GPU solo prova dello script
    print(f"torch {torch.__version__}, device {device}, backend veloce: {fast}")
    for sampled in (False, True):
        for bf16 in (False, True):
            name = f"{'campionata' if sampled else 'completa'}, {'bf16' if bf16 else 'fp32'}"
            print(f"\n=== softmax {name} ===")
            results = {}
            for use_mtp in (True, False):
                ref_loss, ref_g = reference(use_mtp, sampled, device)
                tag = "MTP" if use_mtp else "noMTP"
                for backend in (fast, "chunked"):
                    loss, g = run(backend, use_mtp, sampled, bf16, device)
                    results[f"{backend}+{tag}"] = {k: rel(g[k], ref_g[k]) for k in ref_g}
                    print(f"  {backend:7s} {tag:5s}: loss {loss:.8f} (rif. f64 {ref_loss:.8f}), "
                          f"errore relativo max {max(results[f'{backend}+{tag}'].values()):.2e}")
            cols = list(results)
            print("  parametro".ljust(34) + "".join(c.rjust(15) for c in cols))
            for param in results[cols[0]]:
                row = [results[c][param] for c in cols]
                if "sink" in param or max(row) > 1e-5:
                    print(f"  {param:32s}" + "".join(f"{v:15.2e}" for v in row))
            ref_norms = reference(True, sampled, device)[1]
            print("  norma del gradiente f64 di sink_logits (MTP):",
                  {k: f"{v.norm().item():.2e}" for k, v in ref_norms.items() if "sink" in k})


if __name__ == "__main__":
    main()
