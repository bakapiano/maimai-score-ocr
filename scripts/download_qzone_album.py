"""
Download all photos from a QQ Zone album.
Album URL: https://user.qzone.qq.com/2514965141/4/V51bfJ4m16HagV4Cg5bK3CMt4U0a9KGD
"""

import httpx
import json
import os
import re
import hashlib

QQ = "2514965141"
ALBUM_ID = "V51bfJ4m16HagV4Cg5bK3CMt4U0a9KGD"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "training", "raw_images")

COOKIES = {
}

HEADERS = {
}


def calc_gtk(p_skey: str) -> int:
    h = 5381
    for c in p_skey:
        h = ((h << 5) + h + ord(c)) & 0x7FFFFFFF
    return h


def fetch_photo_list(client: httpx.Client, g_tk: int, page: int = 0, page_size: int = 100):
    """Fetch photo list from QQ Zone album API."""
    url = "https://h5.qzone.qq.com/proxy/domain/photo.qzone.qq.com/fcgi-bin/cgi_list_photo"
    params = {
        "g_tk": g_tk,
        "callback": "_Callback",
        "mode": 0,
        "idcNum": 4,
        "hostUin": QQ,
        "topicId": ALBUM_ID,
        "noTopic": 0,
        "uin": QQ,
        "pageStart": page * page_size,
        "pageNum": page_size,
        "skipCmt498": 0,
        "singleurl": 1,
        "batchId": "",
        "notice": 0,
        "appid": 4,
        "inCharset": "utf-8",
        "outCharset": "utf-8",
        "source": "qzone",
        "plat": "qzone",
        "outstyle": "json",
        "format": "jsonp",
        "json_esc": 1,
    }
    resp = client.get(url, params=params)
    text = resp.text
    # Strip JSONP callback
    match = re.search(r'_Callback\((.*)\);?\s*$', text, re.DOTALL)
    if match:
        text = match.group(1)
    return json.loads(text)


def download_photo(client: httpx.Client, url: str, filepath: str):
    """Download a single photo."""
    resp = client.get(url, follow_redirects=True, timeout=30)
    if resp.status_code == 200:
        with open(filepath, "wb") as f:
            f.write(resp.content)
        return True
    return False


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    g_tk = calc_gtk(COOKIES["p_skey"])
    print(f"g_tk: {g_tk}")

    client = httpx.Client(cookies=COOKIES, headers=HEADERS, timeout=30)

    total_downloaded = 0
    page = 0

    while True:
        print(f"\nFetching page {page}...")
        data = fetch_photo_list(client, g_tk, page=page)

        if data.get("code") != 0:
            print(f"API error: {data.get('message', data)}")
            break

        photos = data.get("data", {}).get("photoList", [])
        if not photos:
            print("No more photos.")
            break

        total = data.get("data", {}).get("totalInAlbum", "?")
        print(f"Got {len(photos)} photos (total in album: {total})")

        for i, photo in enumerate(photos):
            # Try to get the best quality URL
            url = (
                photo.get("raw")       # 原图
                or photo.get("url")    # 大图
                or photo.get("custom_url")
                or photo.get("origin_url")
            )
            if not url:
                print(f"  Skip photo {i}: no URL found")
                continue

            if url.startswith("//"):
                url = "https:" + url

            # Use rawshoottime (precise) for filename, fallback to shoottime, then uploadtime
            shoottime = (
                photo.get("rawshoottime", "").strip()
                or photo.get("shoottime", "").strip()
                or photo.get("uploadtime", "").strip()
                or f"unknown_{page}_{i}"
            )
            # Format: "2023-10-22 21:09:49" → "2023-10-22_2109"
            # Keep seconds to avoid collisions within the same minute
            name = re.sub(r'[:/]', '', shoottime).replace(' ', '_').replace('-', '-')
            # "2023-10-22_210949" format
            parts = shoottime.split()
            if len(parts) >= 2:
                date_part = parts[0]  # "2023-10-22"
                time_part = parts[1].replace(':', '')  # "210949"
                name = f"{date_part}_{time_part}"
            else:
                name = re.sub(r'[^\w\-.]', '_', shoottime)

            if not name.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.webp')):
                name += ".jpg"

            filepath = os.path.join(OUTPUT_DIR, name)
            # Handle collision: append _1, _2, etc.
            base, ext = os.path.splitext(filepath)
            counter = 1
            while os.path.exists(filepath):
                filepath = f"{base}_{counter}{ext}"
                counter += 1

            print(f"  Downloading {name}...", end=" ")
            ok = download_photo(client, url, filepath)
            print("OK" if ok else "FAILED")
            if ok:
                total_downloaded += 1

        if len(photos) < 100:
            break
        page += 1

    print(f"\nDone! Downloaded {total_downloaded} photos to {OUTPUT_DIR}")
    client.close()


if __name__ == "__main__":
    main()
