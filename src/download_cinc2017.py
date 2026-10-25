import os
import re
import time
import requests
from concurrent.futures import ThreadPoolExecutor

BASE = "https://archive.physionet.org/pn3/challenge/2017/training/"
OUT = os.path.join("data", "cinc2017")
os.makedirs(OUT, exist_ok=True)

def list_files(url, rel=""):
    html = requests.get(url, timeout=60).text
    files = []
    for href in re.findall(r'href="([^"?#]+)"', html):
        if href.startswith(("/", "..", "http", "mailto:")):
            continue
        if href.endswith("/"):
            files += list_files(url + href, rel + href)
        else:
            files.append(rel + href)
    return files

failed = []

def download(rel):
    path = os.path.join(OUT, os.path.basename(rel))
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    for attempt in range(3):
        try:
            r = requests.get(BASE + rel, timeout=60)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
            return
        except Exception:
            time.sleep(2)
    failed.append(rel)

files = list_files(BASE)
print(f"Found {len(files)} files")

with ThreadPoolExecutor(max_workers=8) as ex:
    for i, _ in enumerate(ex.map(download, files), 1):
        if i % 500 == 0:
            print(f"{i}/{len(files)}")

print("Done. Files saved in", OUT)
if failed:
    print(f"{len(failed)} files failed. Run the script again to retry them.")
    print(failed[:10])