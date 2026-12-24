"""日志统计与绘图脚本：读取 raw_run_logs.csv（及可选已打分的 manual_review.csv），输出汇总表与图表。"""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings


def configure_chinese_font():
    """自动选择系统可用的中文字体，避免图表中中文变成方框。"""
    from matplotlib import font_manager
    candidates = [
        "Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC",
        "WenQuanYi Zen Hei", "Source Han Sans SC", "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def merge_manual_review(df_raw: pd.DataFrame, review_csv: Path, key_csv: Path) -> pd.DataFrame:
    if not (review_csv.exists() and key_csv.exists()):
        return df_raw
    df_rev = pd.read_csv(review_csv, encoding="utf-8-sig", dtype=str).fillna("")
    df_key = pd.read_csv(key_csv, encoding="utf-8-sig", dtype=str).fillna("")
    merged = df_key.merge(
        df_rev[["review_id", "human_correctness", "human_faithfulness", "human_refusal_ok", "error_type"]],
        on="review_id",
        how="left",
    )
    out = df_raw.drop(columns=["human_correctness", "human_faithfulness", "human_refusal_ok", "error_type"], errors="ignore")
    out = out.merge(
        merged[["query_id", "experiment_group", "human_correctness", "human_faithfulness", "human_refusal_ok", "error_type"]],
        on=["query_id", "experiment_group"],
        how="left",
    )
    return out


def mean_numeric(series: pd.Series):
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.mean()) if not vals.empty else np.nan


def median_numeric(series: pd.Series):
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.median()) if not vals.empty else np.nan


def summarize_groups(df: pd.DataFrame, settings) -> pd.DataFrame:
    records = []
    for grp, sub in df.groupby("experiment_group", sort=False):
        n = len(sub)
        rec = mean_numeric(sub["recall_at_k"])
        prec = mean_numeric(sub["precision_at_k"])
        corr = mean_numeric(sub["human_correctness"])
        faith = mean_numeric(sub["human_faithfulness"])
        refusal_values = sub["should_refuse"]
        refusal_numeric = pd.to_numeric(refusal_values, errors="coerce").eq(1)
        refusal_text = refusal_values.astype("string").str.strip().str.lower().isin(
            {"1", "1.0", "true", "yes", "y", "是"}
        )
        refus_sub = sub[refusal_numeric | refusal_text]
        refus_auto = np.nan
        if not refus_sub.empty and refus_sub["human_refusal_ok"].astype(str).str.strip().ne("").any():
            refus = mean_numeric(refus_sub["human_refusal_ok"])
        elif not refus_sub.empty:
            refus_auto = mean_numeric(refus_sub["refused"])
            refus = np.nan
        else:
            refus = np.nan

        cit_rate = mean_numeric(sub["citation_ok"])
        t_route = mean_numeric(sub["tool_route_ok"]) if "tool_route_ok" in sub.columns else np.nan
        ret_ms_med = median_numeric(sub["retrieval_ms"])
        gen_ms_med = median_numeric(sub["generation_ms"])
        tot_ms_med = median_numeric(sub["latency_ms"])
        tot_s_med = (tot_ms_med / 1000.0) if pd.notna(tot_ms_med) else np.nan
        in_tok = mean_numeric(sub["prompt_tokens"])
        out_tok = mean_numeric(sub["completion_tokens"])
        est_cost_100 = (
            ((in_tok * 100 / 1e6) * settings.price_in_per_m + (out_tok * 100 / 1e6) * settings.price_out_per_m)
            if pd.notna(in_tok) and pd.notna(out_tok)
            else np.nan
        )

        comp_score = np.nan
        if pd.notna(corr) and pd.notna(faith) and pd.notna(refus) and pd.notna(tot_s_med):
            rec_for_score = rec if pd.notna(rec) else 0.0
            s_spd = max(0.0, 1.0 - tot_s_med / settings.latency_max_s)
            comp_score = (
                settings.w_recall * rec_for_score
                + settings.w_correctness * corr
                + settings.w_faithfulness * faith
                + settings.w_refusal * refus
                + settings.w_speed * s_spd
            )

        records.append(
            {
                "experiment_group": grp,
                "n": n,
                "recall_at_k_mean": round(rec, 4) if pd.notna(rec) else "",
                "precision_at_k_mean": round(prec, 4) if pd.notna(prec) else "",
                "citation_ok_rate": round(cit_rate, 4) if pd.notna(cit_rate) else "",
                "tool_route_ok_rate": round(t_route, 4) if pd.notna(t_route) else "",
                "auto_refusal_rate_on_neg": round(refus_auto, 4) if pd.notna(refus_auto) else "",
                "human_correctness_mean": round(corr, 4) if pd.notna(corr) else "",
                "human_faithfulness_mean": round(faith, 4) if pd.notna(faith) else "",
                "human_refusal_ok_rate": round(refus, 4) if pd.notna(refus) else "",
                "retrieval_ms_median": round(ret_ms_med, 1) if pd.notna(ret_ms_med) else "",
                "generation_ms_median": round(gen_ms_med, 1) if pd.notna(gen_ms_med) else "",
                "latency_ms_median": round(tot_ms_med, 1) if pd.notna(tot_ms_med) else "",
                "prompt_tokens_mean": round(in_tok, 1) if pd.notna(in_tok) else "",
                "completion_tokens_mean": round(out_tok, 1) if pd.notna(out_tok) else "",
                "est_cost_per_100q_yuan": round(est_cost_100, 4) if pd.notna(est_cost_100) else "",
                "formula3_score": round(comp_score, 4) if pd.notna(comp_score) else "",
                "errors": int((sub["error_status"] != "ok").sum()),
            }
        )
    return pd.DataFrame(records)


def save_charts(summary_df: pd.DataFrame, raw_df: pd.DataFrame, out_dir: Path):
    configure_chinese_font()

    exp1 = summary_df[summary_df["experiment_group"].str.startswith("G")].copy()
    if not exp1.empty:
        exp1["rec"] = pd.to_numeric(exp1["recall_at_k_mean"], errors="coerce")
        exp1["prec"] = pd.to_numeric(exp1["precision_at_k_mean"], errors="coerce")
        if exp1["rec"].notna().any():
            x = np.arange(len(exp1))
            w = 0.36
            fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
            b1 = ax.bar(x - w / 2, exp1["rec"].fillna(0), w, label="Recall@K", color="#2B6CB0")
            b2 = ax.bar(x + w / 2, exp1["prec"].fillna(0), w, label="Precision@K", color="#68D391")
            ax.set_xticks(x)
            ax.set_xticklabels(exp1["experiment_group"])
            ax.set_ylim(0, 1.12)
            ax.set_ylabel("得分")
            ax.set_title("实验一：不同分块与检索策略的 Recall@K / Precision@K 对比")
            ax.grid(axis="y", linestyle="--", alpha=0.45)
            ax.legend(frameon=False)
            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    if h > 0:
                        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
            fig.tight_layout()
            fig.savefig(out_dir / "fig_exp1_retrieval.png")
            plt.close(fig)

    exp2 = summary_df[summary_df["experiment_group"].str.startswith("E-")].copy()
    if not exp2.empty:
        exp2["cit"] = pd.to_numeric(exp2["citation_ok_rate"], errors="coerce")
        exp2["lat"] = pd.to_numeric(exp2["latency_ms_median"], errors="coerce")
        fig, ax1 = plt.subplots(figsize=(7.5, 4.2), dpi=160)
        x = np.arange(len(exp2))
        bars = ax1.bar(x, exp2["cit"].fillna(0), width=0.45, color="#3182CE", label="引用规范率")
        ax1.set_xticks(x)
        ax1.set_xticklabels(exp2["experiment_group"])
        ax1.set_ylim(0, 1.15)
        ax1.set_ylabel("引用规范率", color="#2B6CB0")
        ax1.set_title("实验二：不同提示与工具策略的引用规范率及中位耗时")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        if exp2["lat"].notna().any():
            ax2 = ax1.twinx()
            ax2.plot(x, exp2["lat"].fillna(0), color="#DD6B20", marker="o", linewidth=2, label="中位耗时 (ms)")
            ax2.set_ylabel("端到端中位耗时 (ms)", color="#C05621")
        fig.tight_layout()
        fig.savefig(out_dir / "fig_exp2_overview.png")
        plt.close(fig)

    if "error_type" in raw_df.columns:
        errs = raw_df["error_type"].astype(str).str.strip()
        errs = errs[(errs != "") & (errs != "nan") & (errs != "无")]
        if not errs.empty:
            counts = errs.value_counts()
            fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=160)
            bars = ax.bar(counts.index, counts.values, color="#4A5568")
            ax.set_ylabel("出现频次")
            ax.set_title("典型失败案例错误类型分布（E1~E5）")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{int(h)}", ha="center", va="bottom", fontsize=9)
            fig.tight_layout()
            fig.savefig(out_dir / "fig_error_distribution.png")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="汇总实验日志并绘制图表")
    parser.add_argument("--logs", type=str, default="outputs/raw_run_logs.csv")
    parser.add_argument("--review", type=str, default="outputs/manual_review.csv")
    parser.add_argument("--key", type=str, default="outputs/review_key_hidden.csv")
    parser.add_argument("--out-dir", type=str, default="outputs")
    args = parser.parse_args()

    settings = get_settings()
    logs_path = Path(args.logs)
    out_dir = Path(args.out_dir)
    if not logs_path.exists():
        print(f"[错误] 未找到日志文件：{logs_path}")
        return

    df_raw = pd.read_csv(logs_path, encoding="utf-8-sig")
    df_merged = merge_manual_review(df_raw, Path(args.review), Path(args.key))
    summary = summarize_groups(df_merged, settings)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "summary_metrics.csv"
    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    save_charts(summary, df_merged, out_dir)

    print("=== 统计汇总完成 ===")
    print(summary.to_string(index=False))
    print(f"\n汇总表已保存至: {summary_csv}")
    print(f"图表输出目录  : {out_dir}")


if __name__ == "__main__":
    main()
