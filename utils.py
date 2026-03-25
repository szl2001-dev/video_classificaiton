import os
import tempfile
from typing import Optional, Dict, Any, List
import json
import numpy as np
import time
import requests
from functools import lru_cache

import sys
import decord
decord.bridge.set_bridge('native')
decord.logging.set_level(decord.logging.ERROR)

# 屏蔽 ffmpeg C 库的 stderr 警告（如 h264 mmco: unref short failure）
# 同时保留 Python 的 sys.stderr 正常输出
_real_stderr = os.dup(2)
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
sys.stderr = os.fdopen(_real_stderr, 'w')


TMP_DIR = "/home/work/tmp"


def _download_to_temp(url: str, timeout: float) -> str:
    try:
        resp = requests.get(url, timeout=(2, timeout), stream=True)
        resp.raise_for_status()

        os.makedirs(TMP_DIR, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(suffix='.mp4', dir=TMP_DIR)

        with os.fdopen(fd, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

        return temp_path

    except requests.Timeout:
        raise RuntimeError(f"Download timeout: {url}")
    except Exception as e:
        raise RuntimeError(f"Download failed: {e}")


class DecordReader:

    def __init__(self, filename: str, is_url: bool = False,
                 num_threads: int = 1, width: int = -1, height: int = -1,
                 timeout: float = 30.0):
        self._temp_file = None

        if is_url:
            self._temp_file = _download_to_temp(filename, timeout)
            local_path = self._temp_file
        else:
            local_path = filename

        self._vr = decord.VideoReader(local_path, num_threads=num_threads,
                                      width=width if width > 0 else 0,
                                      height=height if height > 0 else 0)

    def __len__(self) -> int:
        return len(self._vr)

    def get_avg_fps(self) -> float:
        return float(self._vr.get_avg_fps())

    def get_batch(self, indices: List[int]) -> '_Batch':
        if not indices:
            return _Batch(np.zeros((0, 480, 640, 3), dtype=np.uint8))
        frames = self._vr.get_batch(indices).asnumpy()
        return _Batch(frames)

    def close(self):
        self._vr = None
        if self._temp_file and os.path.exists(self._temp_file):
            try:
                os.remove(self._temp_file)
            except:
                pass
            self._temp_file = None

    def __del__(self):
        self.close()


class _Batch:
    def __init__(self, data: np.ndarray):
        self._data = data

    def asnumpy(self) -> np.ndarray:
        return self._data


class DecordInit:
    def __init__(self, num_threads: int = 1, urlopen_timeout: float = 4.0, max_retries: int = 0):
        self.num_threads = num_threads
        self.urlopen_timeout = urlopen_timeout
        self.max_retries = max_retries

    def __call__(self, filename: str, is_url: bool = False,
                 width: int = -1, height: int = -1) -> DecordReader:
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                return DecordReader(
                    filename=filename,
                    is_url=is_url,
                    num_threads=self.num_threads,
                    width=width,
                    height=height,
                    timeout=self.urlopen_timeout
                )
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2 ** attempt))

        raise RuntimeError(f"Failed to open video: {last_error}")

    def __repr__(self):
        return f'{self.__class__.__name__}(timeout={self.urlopen_timeout})'


@lru_cache(maxsize=200000)
def _get_video_info_from_mms_vid(mms_vid: str, timeout: float = 10.0, retries: int = 1) -> Optional[Dict[str, Any]]:
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    if not mms_vid.startswith('br-'):
        return None

    url = "http://inner.mms.shopee.com.br/common/api/v1/media/getvideoinfo"
    headers = {"Content-Type": "application/json"}
    payload = {
        "vids": [mms_vid],
        "biz": 177,
        "_version": 1,
        "_secretId": "9702c480810ffbce5f86d882521d559d",
    }

    session = requests.Session()
    retry_strategy = Retry(
        total=retries,
        backoff_factor=0.3,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=10)
    session.mount("http://", adapter)

    try:
        resp = session.post(url, data=json.dumps(payload), headers=headers, timeout=timeout)
        data = json.loads(resp.text)

        if not data.get("data") or data["data"][0] is None:
            return None

        video_info = data["data"][0]
        format_info = video_info["format_list"][0]

        return {
            "url": format_info["url"],
            "duration_ms": format_info.get("duration", 0),
            "size_bytes": format_info.get("size", 0),
            "width": format_info.get("width", 0),
            "height": format_info.get("height", 0),
            "fps": format_info.get("fps", 0),
        }
    except:
        return None
    finally:
        session.close()


def _get_url_from_mms_vid(mms_vid: str, timeout: float = 10.0, retries: int = 1) -> Optional[str]:
    info = _get_video_info_from_mms_vid(mms_vid, timeout, retries)
    return info["url"] if info else None


def _parse_hhmmss_to_seconds(ts: str) -> float:
    parts = ts.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    elif len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    else:
        raise ValueError(f"Invalid timestamp: {ts}")
