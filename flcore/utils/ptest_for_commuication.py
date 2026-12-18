"""评估通信实验保存的 Actor 模型，并将指定日期的调度成本写入 JSON。"""

import argparse
import json
import math
import os
import re
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from flcore.utils.dispatch_evaluation import evaluate_training_day


RUN_NAME = re.compile(r"(?P<method>.+)_k(?P<neighbors>\d+)_seed(?P<seed>\d+)")


def find_runs(directory: Path) -> list[tuple[Path, re.Match[str]]]:
    """查找通信实验的组目录，支持传入批次、单组目录或该组的 models 目录。"""
    candidate = directory.parent if directory.name == "models" else directory
    folders = [candidate] if RUN_NAME.fullmatch(candidate.name) else sorted(directory.iterdir())
    runs = []
    for folder in folders:
        match = RUN_NAME.fullmatch(folder.name)
        if match and folder.is_dir():
            runs.append((folder, match))
    return runs


def evaluate_runs(
    runs: list[tuple[Path, re.Match[str]]], evaluation_date: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """在指定日期关闭探索噪声评估各组 Actor，返回成本记录和无法评估的组。

    批次配置和 actions.json 用于恢复训练时的动作空间。缺失或损坏的权重
    会单独记录原因，其他组仍继续评估。
    """
    config_path = runs[0][0].parent / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    results = []
    skipped = []
    for run, match in runs:
        model_directory = run / "models"
        metadata = {
            "method": match["method"],
            "neighbors": int(match["neighbors"]),
            "seed": int(match["seed"]),
            "model_directory": str(model_directory),
        }
        compact_actions = bool(config.get("bandwidth_comparison")) or (run / "actions.json").is_file()
        try:
            if not model_directory.is_dir():
                raise FileNotFoundError(f"未找到模型目录 {model_directory}")
            metrics = evaluate_training_day(
                model_directory, evaluation_date, compact_actions=compact_actions,
            )
            if metrics["evaluation_hours"] != 24 or metrics["evaluation_date"] != evaluation_date:
                raise ValueError("评估结果未覆盖指定日期的完整 24 小时")
            if not all(math.isfinite(metrics[key]) for key in ("system_cost_cny", "system_carbon_cost_cny")):
                raise ValueError("评估得到非有限成本")
        except Exception as exc:
            # 各组独立评估，保留异常类型和上下文，避免坏模型导致其他组的结果丢失。
            skipped.append({**metadata, "error_type": type(exc).__name__, "reason": str(exc)})
            print(f"跳过 {run.name}：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            continue

        results.append({**metadata, **metrics})
        print(f"{run.name}：系统日调度成本 {metrics['system_cost_cny']:.2f} 元", flush=True)
    return results, skipped


def main() -> None:
    """读取目录和日期，在所指定的目录写入带日期的评估汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, help="通信实验批次目录、组目录或 models 目录")
    parser.add_argument("--date", "--eval-date", required=True, help="评估日期，格式为 YYYY-MM-DD")
    args = parser.parse_args()

    result_dir = args.result_dir.resolve()
    if not result_dir.is_dir():
        parser.error(f"目录不存在：{result_dir}")
    try:
        evaluation_date = date.fromisoformat(args.date).isoformat()
    except ValueError:
        parser.error("--date 必须为有效日期，格式为 YYYY-MM-DD")

    runs = find_runs(result_dir)
    if not runs:
        parser.error(f"未找到通信实验组（<算法>_k<K>_seed<种子>）：{result_dir}")

    import torch

    # 评估工具通过项目内相对路径加载数据，先解析输入目录再切换工作目录。
    os.chdir(PROJECT_ROOT)
    torch.set_num_threads(1)
    results, skipped = evaluate_runs(runs, evaluation_date)
    output_path = result_dir / f"evaluation_{evaluation_date}.json"
    report = {
        "result_directory": str(result_dir),
        "evaluation_date": evaluation_date,
        "evaluated_count": len(results),
        "skipped_count": len(skipped),
        "results": results,
        "skipped": skipped,
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"已保存 {len(results)} 组结果，跳过 {len(skipped)} 组。输出文件：{output_path}", flush=True)
    if not results:
        sys.exit(1)


if __name__ == "__main__":
    main()
