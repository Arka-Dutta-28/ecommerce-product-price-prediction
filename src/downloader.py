import os
import sys
import asyncio
import aiohttp
import aiofiles
import pandas as pd
from aiohttp import ClientSession, ClientTimeout
from tqdm.asyncio import tqdm

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

MAX_CONCURRENT = 100
TIMEOUT = 15


async def download_image(session: ClientSession, url: str, filename: str, output_dir: str, semaphore: asyncio.Semaphore):
    """Download a single image asynchronously."""
    async with semaphore:
        try:
            async with session.get(url, timeout=ClientTimeout(total=TIMEOUT)) as resp:
                if resp.status == 200:
                    file_path = os.path.join(output_dir, filename)
                    async with aiofiles.open(file_path, "wb") as f:
                        await f.write(await resp.read())
                else:
                    print(f"⚠️ Failed [{resp.status}] {url}")
        except Exception as e:
            print(f"⚠️ Error downloading {url}: {e}")


async def download_images_from_csv(
    csv_path: str,
    output_dir: str = "None",
    url_col: str = "image_link",
    id_col: str = "sample_id",
    max_concurrent: int = MAX_CONCURRENT,
    timeout: int = TIMEOUT,
):
    """
    Asynchronously download images listed in a CSV file.

    Args:
        csv_path (str): Path to CSV containing URLs and IDs.
        output_dir (str): Folder to save images (defaults to <csv_dir>/images).
        url_col (str): Column name containing image URLs.
        id_col (str): Column name containing sample IDs.
        max_concurrent (int): Number of concurrent downloads.
        timeout (int): Request timeout in seconds.
    """
    # Auto-set output directory
    if output_dir is None:
        csv_dir = os.path.dirname(csv_path)
        output_dir = os.path.join(csv_dir, "images")

    os.makedirs(output_dir, exist_ok=True)

    # Read CSV safely
    df = pd.read_csv(csv_path, on_bad_lines="skip", engine="python")
    urls = df[url_col].astype(str).tolist()
    ids = df[id_col].astype(str).tolist()

    semaphore = asyncio.Semaphore(max_concurrent)

    async with aiohttp.ClientSession() as session:
        tasks = [
            download_image(session, url, f"{sid}.jpg", output_dir, semaphore)
            for url, sid in zip(urls, ids)
        ]

        for chunk_start in range(0, len(tasks), 1000):
            chunk = tasks[chunk_start : chunk_start + 1000]
            await tqdm.gather(*chunk)

    print(f"✅ Download complete — saved to: {output_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python download_images.py <path_to_csv>")
        sys.exit(1)

    csv_path = sys.argv[1]
    asyncio.run(download_images_from_csv(csv_path))
