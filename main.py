import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import warnings
warnings.filterwarnings("ignore")

import glob
import time
import queue
import shutil
import threading
import multiprocessing as mp
import pandas as pd
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from classifier import frames_to_jpeg_bytes, get_prompt_text
from video_loader import load_single_video


@dataclass
class Config:
    # dataset_path: str = '/home/work/mllm_datas/zhengliang/data/sample_10000.parquet'
    # output_dir: str = '/home/work/mllm_datas/zhengliang/video_classificaiton_latest/output'
    dataset_path: str = '/home/work/mllm_datas/zhengliang/youku_process/data/youku_data_with_info.parquet'
    output_dir: str = '/home/work/mllm_datas/zhengliang/youku_process/output'
    tmp_dir: str = '/home/work/tmp'
    model_path: str = '/home/work/models/Qwen3-VL-8B-Instruct'

    # GPU
    num_gpus: int = 8
    gpu_per_instance: int = 1
    batch_size: int = 64

    # 并发
    loader_workers: int = 128       # 抽帧 CPU 线程数
    sample_frames: int = 8          # 视频采样帧数
    num_infer_frames: int = 8       # 实际送入模型的帧数
    queue_size: int = 256           # 生产者-消费者队列大小（背压控制）

    # 图片
    max_pixels: int = 384 * 384
    min_pixels: int = 64 * 28 * 28
    jpeg_quality: int = 50

    resume: bool = False
    debug: bool = False

    @property
    def num_workers(self) -> int:
        return self.num_gpus // self.gpu_per_instance


# ---------------------------------------------------------------------------
# 数据发现：支持 Hive 分区目录结构
# ---------------------------------------------------------------------------

def discover_input_files(dataset_path: str) -> list:
    if os.path.isfile(dataset_path) and dataset_path.endswith('.parquet'):
        return [dataset_path]

    direct = sorted(glob.glob(os.path.join(dataset_path, "*.parquet")))
    direct = [f for f in direct if os.path.getsize(f) > 1000]
    if direct:
        return direct

    all_files = []
    for partition_dir in sorted(glob.glob(os.path.join(dataset_path, "part-*"))):
        if not os.path.isdir(partition_dir):
            continue
        for f in sorted(glob.glob(os.path.join(partition_dir, "*.parquet"))):
            if os.path.getsize(f) > 1000:
                all_files.append(f)
    return all_files


def get_output_name(input_file: str, dataset_path: str) -> str:
    if os.path.isfile(dataset_path):
        return os.path.basename(input_file)
    rel = os.path.relpath(input_file, dataset_path)
    return rel.replace(os.sep, '__')


# ---------------------------------------------------------------------------
# Producer: 下载 + 抽帧 + JPEG 编码，放入 mp.Queue
# ---------------------------------------------------------------------------

def _extract_and_encode(args):
    """CPU 线程中完成：下载视频 → 抽帧 → 降采样 → JPEG bytes"""
    row_tuple, sample_frames, num_infer_frames, jpeg_quality, max_pixels = args
    metadata, raw_frames = load_single_video(row_tuple, sample_frames)

    if raw_frames is None:
        return metadata, None

    jpeg_list = frames_to_jpeg_bytes(raw_frames, num_infer_frames, jpeg_quality, max_pixels)
    del raw_frames
    return metadata, jpeg_list


def producer_thread(extract_tasks, task_queue, num_consumers, config, pbar):
    """生产者线程：在线程池中抽帧编码，完成一个就放入 queue 一个"""
    with ThreadPoolExecutor(max_workers=config.loader_workers) as pool:
        futures = [pool.submit(_extract_and_encode, t) for t in extract_tasks]

        for future in as_completed(futures):
            try:
                metadata, jpeg_list = future.result()
            except Exception as e:
                print(f"\n[Extract ERROR] {e}", flush=True)
                pbar.update(1)
                continue

            task_queue.put((metadata, jpeg_list))
            pbar.update(1)

    pbar.close()

    # 发送结束信号：每个消费者一个 None
    for _ in range(num_consumers):
        task_queue.put(None)


# ---------------------------------------------------------------------------
# Consumer: GPU Worker 进程 — 从 mp.Queue 取数据，vLLM 进程内推理
# ---------------------------------------------------------------------------

def worker_process(rank, gpu_id, task_queue, result_queue, config):
    """
    GPU Worker：每个进程绑定一张 GPU，加载 vLLM 模型，
    从 task_queue 取数据 → 攒批 → llm.generate → 解析结果 → 放入 result_queue
    """
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id

    # 延迟导入，只在 GPU 进程中加载
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info
    from classifier import jpeg_bytes_to_pil, parse_classification_result

    print(f"[GPU{rank}] Loading model on GPU {gpu_id}...", flush=True)

    try:
        llm = LLM(
            model=config.model_path,
            tensor_parallel_size=config.gpu_per_instance,
            trust_remote_code=True,
            gpu_memory_utilization=0.85,
            max_model_len=8192,
            max_num_seqs=config.batch_size,
            limit_mm_per_prompt={"image": config.num_infer_frames, "video": 0},
            mm_processor_kwargs={
                "max_pixels": config.max_pixels,
                "min_pixels": config.min_pixels,
            },
        )
        sampling_params = SamplingParams(temperature=0.1, max_tokens=512)
        processor = AutoProcessor.from_pretrained(config.model_path)
    except Exception as e:
        print(f"[GPU{rank}] Model init failed: {e}", flush=True)
        result_queue.put(None)
        return

    prompt_text = get_prompt_text()
    print(f"[GPU{rank}] Model loaded, starting inference.", flush=True)

    batch_meta = []
    batch_inputs = []
    done = False

    while not done:
        # ---- 攒批 ----
        while len(batch_inputs) < config.batch_size:
            try:
                item = task_queue.get(timeout=10)
            except queue.Empty:
                if batch_inputs:
                    break       # 超时但已有数据，先处理
                continue        # 超时且无数据，继续等

            if item is None:    # 结束信号
                done = True
                break

            metadata, jpeg_list = item
            video_id = metadata.get('videoID', '')

            # 视频加载失败的直接报告
            if jpeg_list is None:
                result_queue.put({
                    'videoID': video_id,
                    'metadata': metadata,
                    'classification': {
                        'primary_categories': [],
                        'secondary_categories': [],
                        'video_caption': '',
                        'talking_head': None,
                        'error': metadata.get('error', 'load_failed'),
                    }
                })
                continue

            # 构建 vLLM 输入
            try:
                pil_frames = jpeg_bytes_to_pil(jpeg_list)
                del jpeg_list

                messages = [{"role": "user", "content": [
                    *[{"type": "image", "image": img} for img in pil_frames],
                    {"type": "text", "text": prompt_text},
                ]}]

                image_inputs, _ = process_vision_info(messages)[:2]
                mm_data = {"image": image_inputs} if image_inputs else {}

                llm_input = {
                    "prompt": processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True),
                    "multi_modal_data": mm_data,
                }
                batch_meta.append(metadata)
                batch_inputs.append(llm_input)
            except Exception as e:
                result_queue.put({
                    'videoID': video_id,
                    'metadata': metadata,
                    'classification': {
                        'primary_categories': [],
                        'secondary_categories': [],
                        'video_caption': '',
                        'talking_head': None,
                        'error': f'preprocess: {str(e)[:100]}',
                    }
                })

        # ---- 批推理 ----
        if batch_inputs:
            try:
                outputs = llm.generate(
                    batch_inputs, sampling_params=sampling_params, use_tqdm=False)
                for meta, out in zip(batch_meta, outputs):
                    raw_text = out.outputs[0].text
                    classification = parse_classification_result(raw_text)
                    result_queue.put({
                        'videoID': meta.get('videoID', ''),
                        'metadata': meta,
                        'classification': classification,
                    })
            except Exception as e:
                print(f"[GPU{rank}] Inference error: {e}", flush=True)
                for meta in batch_meta:
                    result_queue.put({
                        'videoID': meta.get('videoID', ''),
                        'metadata': meta,
                        'classification': {
                            'primary_categories': [],
                            'secondary_categories': [],
                            'video_caption': '',
                            'talking_head': None,
                            'error': f'inference: {str(e)[:100]}',
                        }
                    })
            batch_meta = []
            batch_inputs = []

    print(f"[GPU{rank}] Worker done.", flush=True)
    result_queue.put(None)  # 通知主进程该 Worker 已结束


# ---------------------------------------------------------------------------
# Pipeline: 单文件处理
# ---------------------------------------------------------------------------

def process_single_file(input_file: str, output_file: str, config: Config):
    t0 = time.time()

    needed_cols = ['videoID', 'clip_infos']
    try:
        df = pd.read_parquet(input_file, columns=needed_cols)
    except Exception:
        df = pd.read_parquet(input_file)

    if config.debug:
        df = df.iloc[:500]

    total_rows = len(df)
    print(f"  Total rows: {total_rows}")

    if 'videoID' in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=['videoID'], keep='first')
        if before != len(df):
            print(f"  Deduped: {before} -> {len(df)} rows")

    df = df.reset_index(drop=True)
    rows = list(df.iterrows())
    del df

    extract_tasks = [
        (row_tuple, config.sample_frames, config.num_infer_frames,
         config.jpeg_quality, config.max_pixels)
        for row_tuple in rows
    ]
    del rows

    total_videos = len(extract_tasks)
    num_workers = config.num_workers

    print(f"  Pipeline: {num_workers} GPU workers (in-process vLLM), batch={config.batch_size}, "
          f"loader_workers={config.loader_workers}, queue={config.queue_size}")

    # 共享队列
    task_queue = mp.Queue(maxsize=config.queue_size)
    result_queue = mp.Queue()

    # 启动 GPU Worker 进程
    workers = []
    for i in range(num_workers):
        if config.gpu_per_instance > 1:
            gpu_id = ",".join(str(i * config.gpu_per_instance + j)
                              for j in range(config.gpu_per_instance))
        else:
            gpu_id = str(i)
        p = mp.Process(target=worker_process,
                       args=(i, gpu_id, task_queue, result_queue, config))
        p.start()
        workers.append(p)

    # 启动生产者线程
    pbar_ext = tqdm(total=total_videos, desc="Extract ", ncols=100)
    producer = threading.Thread(
        target=producer_thread,
        args=(extract_tasks, task_queue, num_workers, config, pbar_ext),
        daemon=True,
    )
    producer.start()

    # 主线程收集结果
    all_results = {}
    pbar_cls = tqdm(total=total_videos, desc="Classify", ncols=100)

    workers_done = 0
    while workers_done < num_workers:
        try:
            item = result_queue.get(timeout=30)
        except queue.Empty:
            alive = sum(1 for w in workers if w.is_alive())
            if alive == 0 and workers_done < num_workers:
                print(f"\n  WARNING: All workers dead, only {workers_done}/{num_workers} finished",
                      flush=True)
                break
            continue

        if item is None:
            workers_done += 1
            continue

        video_id = item['videoID']
        all_results[video_id] = {
            'metadata': item['metadata'],
            'classification': item['classification'],
        }
        pbar_cls.update(1)

    pbar_cls.close()

    # 等待生产者线程
    producer.join(timeout=60)

    # 清理 Worker 进程
    for p in workers:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()

    del extract_tasks

    # 构建输出
    output_rows = []
    for video_id, result in all_results.items():
        meta = result['metadata']
        cls = result['classification']
        output_rows.append({
            'videoID': meta.get('videoID', ''),
            'mms_url': meta.get('mms_url', ''),
            'primary_categories': cls.get('primary_categories', []),
            'secondary_categories': cls.get('secondary_categories', []),
            'video_caption': cls.get('video_caption', ''),
            'talking_head': cls.get('talking_head', None),
            'error': cls.get('error', ''),
        })
    del all_results

    elapsed = time.time() - t0

    if output_rows:
        output_df = pd.DataFrame(output_rows)
        tmp_output = output_file + '.tmp'
        output_df.to_parquet(tmp_output, compression='zstd', index=False)
        os.rename(tmp_output, output_file)

        n_ok = (output_df['error'] == '').sum()
        n_err = (output_df['error'] != '').sum()
        print(f"  Saved {len(output_df)} rows ({n_ok} ok, {n_err} errors) "
              f"to {os.path.basename(output_file)} [{elapsed:.0f}s]")
    else:
        print(f"  No results to save [{elapsed:.0f}s]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config: Config):
    input_files = discover_input_files(config.dataset_path)

    if not input_files:
        print(f"No parquet files found in {config.dataset_path}")
        return

    print(f"Found {len(input_files)} parquet files in {config.dataset_path}")
    print(f"Model: {config.model_path}")
    print(f"GPUs: {config.num_gpus}, {config.gpu_per_instance} per instance = {config.num_workers} workers")
    print(f"Resume: {config.resume}")

    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.tmp_dir, exist_ok=True)

    # Resume: 收集已完成的输出文件
    processed_files = set()
    if config.resume:
        existing = glob.glob(os.path.join(config.output_dir, "*.parquet"))
        for f in existing:
            if f.endswith('.tmp'):
                os.remove(f)
                print(f"  Removed incomplete tmp file: {f}")
            elif os.path.getsize(f) > 0:
                processed_files.add(os.path.basename(f))
        if processed_files:
            print(f"  Skipping {len(processed_files)} already processed files")

    total_files = len(input_files)
    skipped = 0

    for file_idx, input_file in enumerate(input_files):
        output_name = get_output_name(input_file, config.dataset_path)
        output_file = os.path.join(config.output_dir, output_name)

        if output_name in processed_files:
            skipped += 1
            continue

        msg = f"\n[{file_idx+1}/{total_files}] Processing {os.path.basename(input_file)}"
        if skipped:
            msg += f"  (skipped {skipped})"
        print(msg)

        try:
            process_single_file(input_file, output_file, config)
        except Exception as e:
            print(f"  [FILE ERROR] {e}", flush=True)
        finally:
            # 清理临时视频文件
            if os.path.exists(config.tmp_dir):
                shutil.rmtree(config.tmp_dir, ignore_errors=True)
            os.makedirs(config.tmp_dir, exist_ok=True)

    print(f"\nFinished! Results saved to {config.output_dir}")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    config = Config(
        num_gpus=8,
        gpu_per_instance=1,
        batch_size=64,
        loader_workers=128,
    )
    main(config)
