"""Leave-one-seizure-out training: python -m neuroai.train"""
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .analysis import predict
from .config import DATA, EPOCHS, MODEL_PATH, MODELS, WIN_SEC
from .data_loader import load_edf
from .dataset import labels, plan
from .metrics import alarms, predicted
from .model import CNNLSTM
from .preprocessing import make_windows

THRESHOLDS = np.linspace(0.2, 0.9, 15)

def fit(parts, dev):
    """Train on a list of (X, y), using only labelled windows."""
    X = np.concatenate([x[y >= 0] for x, y in parts])
    y = np.concatenate([y[y >= 0] for x, y in parts])
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y).float()),
                        batch_size=32, shuffle=True)
    model = CNNLSTM().to(dev)
    weight = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb.to(dev)), yb.to(dev))
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"  epoch {epoch:02d} loss {total / len(loader):.3f}")
    return model

def evaluate(model, fold, thr, files, data):
    """Return (seizure predicted?, false alarms, interictal hours)."""
    times = [files[f][0] + t for f in fold["pre"]
             for t, _ in alarms(predict(model, data[f][0]), thr)]
    X = data[fold["inter"]][0]
    return (predicted(times, fold["onset"]), len(alarms(predict(model, X), thr)),
            len(X) * WIN_SEC / 3600)

def main():
    torch.manual_seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files, seizures, folds = plan(DATA / "chb01-summary.txt")
    data = {}
    for f in sorted({f for k in folds for f in k["pre"] + [k["inter"]]}):
        print("Loading", f)
        X = make_windows(load_edf(DATA / f))
        data[f] = X, labels(files[f][0], len(X), seizures)

    def parts(chosen):
        names = dict.fromkeys(f for k in chosen for f in k["pre"] + [k["inter"]])
        return [data[f] for f in names]

    hits, false, hours, n = 0, 0, 0.0, len(folds)
    for i, test in enumerate(folds):
        val = next(v for k in range(1, n)      # must share no file with the test fold
                   if not set((v := folds[(i + k) % n])["pre"]) & set(test["pre"]))
        held = set(test["pre"] + [test["inter"]] + val["pre"] + [val["inter"]])
        train = [data[f] for f in data if f not in held]
        print(f"Fold {i + 1}/{n}")
        model = fit(train, dev)

        def score(t):     # catch the validation seizure, then fewest false alarms
            hit, fa, _ = evaluate(model, val, t, files, data)
            return hit, -fa, -abs(t - 0.5)
        thr = max(THRESHOLDS, key=score)
        hit, fa, h = evaluate(model, test, thr, files, data)
        print(f"  seizure predicted: {hit}, false alarms: {fa}, threshold {thr:.2f}")
        hits, false, hours = hits + int(hit), false + fa, hours + h

    result = {"seizures": n, "predicted": hits, "sensitivity": hits / n,
              "false_alarms_per_hour": false / hours, "interictal_hours": hours}
    print("LEAVE-ONE-SEIZURE-OUT:", result)

    print("Training the GUI model")
    val = folds[-1]
    held = set(val["pre"] + [val["inter"]])
    model = fit([data[f] for f in data if f not in held], dev)
    thr = max(THRESHOLDS, key=lambda t: (evaluate(model, val, t, files, data)[0],
                                         -evaluate(model, val, t, files, data)[1], -abs(t - 0.5)))
    MODELS.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "threshold": float(thr)}, MODEL_PATH)
    (MODELS / "metrics.json").write_text(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
