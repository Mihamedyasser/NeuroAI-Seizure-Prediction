"""Download part of patient chb01 from CHB-MIT (PhysioNet), about 700 MB."""
import time
from urllib.request import urlretrieve
from .config import DATA
from .dataset import plan

BASE = "https://physionet.org/files/chbmit/1.0.0/chb01/"

def fetch(name, label, tries=3):
    target = DATA / name
    if target.exists():
        print(label, name, "already downloaded")
        return
    tmp = DATA / (name + ".part")
    last = [-1]

    def hook(blocks, size, total):
        pct = min(100, blocks * size * 100 // total) if total > 0 else 0
        if pct // 5 != last[0]:
            last[0] = pct // 5
            print(f"{label} {name}: {pct}%")

    for attempt in range(1, tries + 1):
        try:
            urlretrieve(BASE + name, tmp, hook)
            tmp.replace(target)
            return
        except OSError as e:
            print(f"{name}: attempt {attempt} failed ({e})")
            if attempt == tries:
                raise
            time.sleep(5)

def main():
    DATA.mkdir(parents=True, exist_ok=True)
    fetch("chb01-summary.txt", "[summary]")
    folds = plan(DATA / "chb01-summary.txt")[2]
    names = sorted({f for k in folds for f in k["pre"] + [k["inter"]]})
    for n, name in enumerate(names, 1):
        fetch(name, f"[{n}/{len(names)}]")
    print("Download complete")

if __name__ == "__main__":
    main()
