import argparse
import csv
import json
import subprocess
import threading
import time
from pathlib import Path


def query_gpu(gpu_index):
    command = [
        'nvidia-smi',
        f'--id={gpu_index}',
        '--query-gpu=timestamp,memory.used,utilization.gpu,power.draw',
        '--format=csv,noheader,nounits',
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    fields = [field.strip() for field in result.stdout.strip().split(',')]
    return {
        'timestamp': fields[0],
        'memory_used_mb': float(fields[1]),
        'gpu_utilization_percent': float(fields[2]),
        'power_draw_w': float(fields[3]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--summary-json', required=True)
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--interval', type=float, default=0.2)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        parser.error('A command is required after --')

    csv_path = Path(args.csv)
    summary_path = Path(args.summary_json)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    samples = []
    stop_event = threading.Event()

    def monitor():
        while not stop_event.is_set():
            try:
                sample = query_gpu(args.gpu_index)
                sample['elapsed_seconds'] = time.perf_counter() - start_time
                samples.append(sample)
            except Exception as error:
                samples.append({
                    'elapsed_seconds': time.perf_counter() - start_time,
                    'query_error': str(error),
                })
            stop_event.wait(args.interval)

    start_time = time.perf_counter()
    process = subprocess.Popen(command)
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    return_code = process.wait()
    stop_event.set()
    monitor_thread.join(timeout=max(1.0, args.interval * 3))
    elapsed_seconds = time.perf_counter() - start_time

    fieldnames = [
        'elapsed_seconds',
        'timestamp',
        'memory_used_mb',
        'gpu_utilization_percent',
        'power_draw_w',
        'query_error',
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(samples)

    valid_samples = [sample for sample in samples if 'memory_used_mb' in sample]
    summary = {
        'command': command,
        'return_code': return_code,
        'elapsed_seconds': elapsed_seconds,
        'sample_count': len(valid_samples),
        'peak_memory_used_mb': max(
            (sample['memory_used_mb'] for sample in valid_samples),
            default=None,
        ),
        'mean_gpu_utilization_percent': (
            sum(sample['gpu_utilization_percent'] for sample in valid_samples) / len(valid_samples)
            if valid_samples else None
        ),
    }
    with open(summary_path, 'w', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2)

    raise SystemExit(return_code)


if __name__ == '__main__':
    main()
