"""比较联邦聚合权重的逐轮变化与训练后期调整幅度。"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter
import numpy as np

RESULT_ROOT = Path(__file__).resolve().parents[2] / "result"
OUTPUT_RESULT_PATH = RESULT_ROOT / "fed_weights"
DEFAULT_SEED_DIR = RESULT_ROOT / "heterogeneous_dsfa" / "20261127_213328_078989" / "seed_0"
DEFAULT_DSFA = DEFAULT_SEED_DIR / "HeterogeneousDSFA" / "fed_weights.npz"
DEFAULT_ALLDSFA = DEFAULT_SEED_DIR / "AllDSFA" / "fed_weights.npz"
PLOT_METHOD_LABELS = {"HeterogeneousDSFA": "ASA", "AllDSFA": "AllASA"}


def load_ies4_weights(file_path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """读取完整矩阵序列，返回 IES4 的四个来源权重及可用的轮次编号。

    NPZ 文件须包含 weights 和 episodes，旧 NPY 文件的轮次编号返回 None。
    权重须为至少两组 4×4 有限数值矩阵，行索引为接收方，列索引为模型来源。
    """
    loaded = np.load(file_path, allow_pickle=False)
    episodes = None
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded as archive:
            if not {"weights", "episodes"}.issubset(archive.files):
                raise ValueError(f"NPZ 缺少 weights 或 episodes: {file_path}")
            data = archive["weights"]
            episodes = archive["episodes"]
    else:
        data = loaded
    if data.ndim != 3 or data.shape[1:] != (4, 4) or data.shape[0] < 2:
        raise ValueError(f"需要完整的 (episode, 4, 4) 权重矩阵: {file_path}, shape={data.shape}")
    data = np.asarray(data, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError(f"权重包含非有限值: {file_path}")
    if episodes is not None and (
        episodes.shape != (data.shape[0],)
        or not np.issubdtype(episodes.dtype, np.integer)
        or np.any(episodes[1:] <= episodes[:-1])
    ):
        raise ValueError(f"episodes 必须是与权重矩阵逐条对应的递增整数序列: {file_path}")
    return data[:, 3, :], episodes


def plot_comparison(
    dsfa: np.ndarray,
    all_dsfa: np.ndarray,
    output_dir: Path,
    late_fraction: float = 0.5,
    *,
    episodes: np.ndarray | None = None,
    dsfa_label: str = "DSFA",
    all_dsfa_label: str = "AllDSFA",
) -> plt.Figure:
    """生成上下排列的变化热图与后期点图，并保存 PDF。

    热图展示 IES4 的 W41、W44；点图展示 W41、W42、W43、W44。
    热图取每 200 个 episode 的原始权重的极差（最大值减最小值），尾窗按实际样本计算。
    下方指标只对末段窗口内相邻记录作差，至少需要两组权重。
    episodes 指定横轴轮次，省略时从 0 开始编号。
    """
    if dsfa.shape != all_dsfa.shape or dsfa.ndim != 2 or dsfa.shape[1] != 4:
        raise ValueError("两组数据形状必须一致，且包含 IES4 的四个来源权重")
    if not 0 < late_fraction <= 1:
        raise ValueError("late_fraction 必须在 (0, 1] 内")
    rounds = dsfa.shape[0]
    if episodes is None:
        episodes = np.arange(rounds)
    start = int(rounds * (1 - late_fraction))
    if rounds - start < 2:
        raise ValueError("后期区间至少需要两个轮次")
    changes = [np.diff(values[start:], axis=0) for values in (dsfa, all_dsfa)]
    metrics = np.array([np.abs(delta).mean(axis=0) for delta in changes])
    # 热图直接计算原始权重的窗口极差，不对逐轮差分求极差。
    window_size = 200
    window_starts = np.arange(0, rounds, window_size)
    heat_methods = [(dsfa, dsfa_label), (all_dsfa, all_dsfa_label)]
    # 即使命令行交换了输入顺序，热图也将 AllDSFA 放在每组下方。
    if dsfa_label == "AllDSFA":
        heat_methods.reverse()
    raw_heat = np.array([values[:, i] for i in (0, 3) for values, _ in heat_methods])
    heat_data = np.column_stack([
        np.ptp(raw_heat[:, left:left + window_size], axis=1)
        for left in window_starts
    ])
    edges = np.append(episodes[window_starts] - 0.5, episodes[-1] + 0.5)
    norm = Normalize(vmin=0, vmax=max(float(heat_data.max()), 0.25))
    cmap = LinearSegmentedColormap.from_list(
        "adjustment_magnitude", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
    colors = ["#2479ad", "#d87522"]
    labels = [dsfa_label, all_dsfa_label]
    comparison_label = "HeterogeneousDSFA" if "HeterogeneousDSFA" in labels else dsfa_label
    left = 0.26 if comparison_label == "HeterogeneousDSFA" else 0.19
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig = plt.figure(figsize=(11, 11), facecolor="white")
        ax_heat = fig.add_axes([left, 0.59, 0.87 - left, 0.34])
        # 同一来源权重的两种方法相邻；明确窗口边界，最后一个窗口不拉伸。
        heat = ax_heat.pcolormesh(edges, np.arange(5) - 0.5, heat_data,
                                 cmap=cmap, norm=norm, shading="flat",
                                 edgecolors="white", linewidth=0.35)
        ax_heat.set_ylim(3.5, -0.5)
        ax_heat.set_xticks([1000, 4000, 8000])
        ax_heat.set_xlim(edges[0], edges[-1])
        episode_formatter = ScalarFormatter(useMathText=True)
        episode_formatter.set_powerlimits((3, 3))
        ax_heat.xaxis.set_major_formatter(episode_formatter)
        ax_heat.set_yticks(range(4), [f"{weight} · {PLOT_METHOD_LABELS.get(label, label)}"
                                    for weight in (r"$W_{41}$", r"$W_{44}$")
                                    for _, label in heat_methods], fontsize=15)
        ax_heat.axhline(1.5, color="white", linewidth=3)
        ax_heat.axvline(episodes[start] - 0.5, color="#303030", linestyle="--", linewidth=1.3)
        ax_heat.set_title("(a) Weight variation range", loc="left", fontsize=15, fontweight="bold", pad=14)
        ax_heat.set_xlabel("Episode", fontsize=16, labelpad=10)
        ax_heat.tick_params(axis="x", labelsize=15)
        ax_heat.grid(False)
        cax = fig.add_axes([0.90, 0.59, 0.022, 0.34])
        ticks = [0.00, 0.15, 0.25] if norm.vmax == 0.25 else np.linspace(0, norm.vmax, 5)
        cb = fig.colorbar(heat, cax=cax, ticks=ticks, format="%.2f")
        cb.ax.tick_params(labelsize=16)
        cb.ax.set_title(r"$\Delta W_{4i}$", fontsize=18, pad=12)
        ax = fig.add_axes([left, 0.125, 0.87 - left, 0.325])
        ax.set_title("(b) Late-training adjustment", loc="left", fontsize=15, fontweight="bold", pad=15)
        ax.axhspan(2.63, 3.37, color="#f2f3f5", zorder=0)
        for i in range(4):
            ax.plot(metrics[:, i], [i, i], color="#b6bdc5", linewidth=2.5, zorder=1)
        for method in range(2):
            ax.scatter(metrics[method], range(4), s=180, color=colors[method],
                       marker="o" if method == 0 else "D",
                       label=PLOT_METHOD_LABELS.get(labels[method], labels[method]), zorder=3,
                       edgecolors="white", linewidths=1)
            for i, value in enumerate(metrics[method]):
                ax.annotate(f"{value:.4f}", (value, i), xytext=(0, 16 if method == 0 else -25),
                            textcoords="offset points", ha="center", fontsize=15, color=colors[method])
        ax.set_yticks(range(4), [rf"$W_{{4{i + 1}}}$" for i in range(4)], fontsize=16)
        ax.get_yticklabels()[3].set_fontweight("bold")
        ax.set_ylim(3.65, -0.85)
        ax.set_xlim(0, max(float(metrics.max()) * 1.2, 1e-5))
        ax.set_xlabel(
            r"$\frac{1}{T}\sum_{t=1}^{T}"
            r"\left|W_{4i}^{(t)}-W_{4i}^{(t-1)}\right|$",
            fontsize=16, labelpad=10,
        )
        ax.set_xticks(np.linspace(0, ax.get_xlim()[1], 4))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.3f}"))
        ax.tick_params(axis="x", labelsize=15)
        ax.grid(axis="x", color="#e8e8e8", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", bbox_to_anchor=(1, 1.0), ncol=2,
                  frameon=False, fontsize=14, markerscale=1.15,
                  handletextpad=0.6, columnspacing=1.3)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"fed_weights_{comparison_label}_comparison_ENG.pdf"
        fig.savefig(output_path, dpi=600, facecolor="white")
        print(f"已保存 PDF: {output_path}")
        print(f"后期区间: {episodes[start]}-{episodes[-1]}，{rounds - start} 条记录，{len(changes[0])} 个相邻差")
        display_labels = [PLOT_METHOD_LABELS.get(label, label) for label in labels]
        print(f"后期平均调整幅度（行：{' / '.join(display_labels)}；列：W41 / W42 / W43 / W44）:\n{metrics}")
        return fig


def main() -> None:
    """解析输入文件、输出目录及后期比例；默认保存图片，--show 可交互查看。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsfa", type=Path, default=DEFAULT_DSFA)
    parser.add_argument("--all-dsfa", type=Path, default=DEFAULT_ALLDSFA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_RESULT_PATH)
    parser.add_argument("--late-fraction", type=float, default=0.5)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    dsfa, dsfa_episodes = load_ies4_weights(args.dsfa)
    all_dsfa, all_dsfa_episodes = load_ies4_weights(args.all_dsfa)
    if dsfa_episodes is not None and all_dsfa_episodes is not None:
        if not np.array_equal(dsfa_episodes, all_dsfa_episodes):
            raise ValueError("两组数据的 episodes 不一致，无法按同一轮次比较")
    episodes = dsfa_episodes if dsfa_episodes is not None else all_dsfa_episodes
    method_names = {"DSFA", "AllDSFA", "HeterogeneousDSFA"}
    dsfa_label = args.dsfa.parent.name if args.dsfa.parent.name in method_names else "DSFA"
    all_dsfa_label = args.all_dsfa.parent.name if args.all_dsfa.parent.name in method_names else "AllDSFA"
    fig = plot_comparison(dsfa, all_dsfa, args.output_dir, args.late_fraction,
                          episodes=episodes, dsfa_label=dsfa_label, all_dsfa_label=all_dsfa_label)
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()


