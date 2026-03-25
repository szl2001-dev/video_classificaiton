import numpy as np

from utils import DecordInit, _get_video_info_from_mms_vid

MAX_VIDEO_SIZE_MB = 1000
MAX_VIDEO_DURATION_SEC = 10800  ## 最长三个小时


def _get_clip_infos_list(clip_infos):
    if clip_infos is None:
        return []
    if isinstance(clip_infos, str):
        try:
            import json
            parsed = json.loads(clip_infos)
            return parsed if isinstance(parsed, list) else []
        except (json.JSONDecodeError, ValueError):
            return []
    if isinstance(clip_infos, np.ndarray):
        return clip_infos.tolist()
    if isinstance(clip_infos, list):
        return clip_infos
    return []


def load_single_video(row_tuple, sample_frames=8):
    """
    处理一行数据，返回 (metadata, frames) 或 (metadata, None)

    视频级别处理：取第一个 clip 的 mms_vid 获取整个视频，均匀采样帧。
    """
    idx, row = row_tuple
    local_reader_init = DecordInit(num_threads=4, urlopen_timeout=4.0)

    video_id = row.get('videoID', str(idx))
    clip_infos = _get_clip_infos_list(row.get('clip_infos'))

    metadata = {
        'videoID': video_id,
        'row_idx': idx,
    }

    # 快速路径：行里直接有 mms_url（如 youku 数据），跳过 clip_infos 和 API 调用
    direct_url = row.get('mms_url')
    if direct_url:
        video_url = direct_url
        metadata['mms_url'] = video_url
        if row.get('mms_vid'):
            metadata['mms_vid'] = row['mms_vid']
        duration_sec = row.get('duration', 0) / 1000.0
        size_mb = row.get('size', 0) / (1024 * 1024)
        fps = float(row.get('fps', 30) or 30)
        if fps <= 0:
            fps = 30.0
        total_frames = int(duration_sec * fps)
    else:
        if len(clip_infos) == 0:
            metadata['error'] = 'no_clip_infos'
            return (metadata, None)

        first_clip = clip_infos[0]
        mms_vid = first_clip.get('mms_vid') if isinstance(first_clip, dict) else None

        if not mms_vid:
            metadata['error'] = 'no_mms_vid'
            return (metadata, None)

        metadata['mms_vid'] = mms_vid

        video_info = _get_video_info_from_mms_vid(mms_vid)

        if not video_info:
            metadata['error'] = 'mms_api_failed'
            return (metadata, None)

        video_url = video_info["url"]
        duration_sec = video_info["duration_ms"] / 1000.0
        size_mb = video_info["size_bytes"] / (1024 * 1024)
        fps = video_info.get("fps") or 30.0
        if fps <= 0:
            fps = 30.0
        total_frames = int(duration_sec * fps)

    metadata['mms_url'] = video_url

    if size_mb > MAX_VIDEO_SIZE_MB:
        metadata['error'] = f'video_too_large:{size_mb:.1f}MB'
        return (metadata, None)

    if duration_sec > MAX_VIDEO_DURATION_SEC:
        metadata['error'] = f'video_too_long:{duration_sec:.0f}s'
        return (metadata, None)

    if total_frames <= 0:
        metadata['error'] = 'no_frames'
        return (metadata, None)

    try:
        reader = local_reader_init(video_url, is_url=True)
        actual_frames = len(reader)  # 从 Decord reader 获取实际帧数

        # 均匀采样 sample_frames 帧（基于实际帧数）
        if actual_frames <= sample_frames:
            frame_indices = list(range(actual_frames))
        else:
            frame_indices = [int(i * (actual_frames - 1) / (sample_frames - 1)) for i in range(sample_frames)]

        frames = reader.get_batch(frame_indices).asnumpy()
        reader.close()

        return (metadata, frames)

    except Exception as e:
        metadata['error'] = str(e)[:200]
        return (metadata, None)
