from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
import sqlite3
import urllib.request

DATA_DIR = Path(__file__).resolve().parent
ROOT_DIR = DATA_DIR.parent
DB_PATH = DATA_DIR / "lorcana_cards.db"
IMAGES_DIR = ROOT_DIR / "images"
# The image host rejects urllib's default User-Agent with 403
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def local_path(url):
    # https://host/images/en/set1/1_<hash>.jpg -> <root>/images/set1/1_<hash>.jpg
    parts = urlparse(url).path.split("/")
    return IMAGES_DIR / parts[-2] / parts[-1]


def download(url):
    path = local_path(url)
    if path.exists() and path.stat().st_size > 0:
        return url, path, "cached"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp name first so an interrupted run never leaves a partial image
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        return url, path, "downloaded"
    except Exception as e:
        return url, None, f"failed: {e}"


def main():
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            "SELECT full_identifier, image_url FROM cards WHERE image_url IS NOT NULL"
        ).fetchall()
        urls = sorted({url for _, url in rows})

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = {url: (path, status) for url, path, status in pool.map(download, urls)}

        # Store paths relative to the project root (images/set1/...) so the db stays portable
        conn.executemany(
            "UPDATE cards SET image = ? WHERE full_identifier = ?",
            [(results[url][0].relative_to(ROOT_DIR).as_posix(), fid) for fid, url in rows if results[url][0]],
        )
        conn.commit()

        failed = [(u, s) for u, (p, s) in results.items() if p is None]
        new = sum(1 for p, s in results.values() if s == "downloaded")
        print(f"Images: {new} downloaded, {len(results) - new - len(failed)} already present, {len(failed)} failed.")
        for u, s in failed[:10]:
            print(f"  {u}: {s}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
