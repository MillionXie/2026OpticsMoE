"""Render the fixed-CCD position readout diagnostic from verified run outputs."""

import argparse
from html import escape
from pathlib import Path

import numpy as np

from .position_token_probe import SPLITS, assert_digest, digest, metrics, paired, read, write


NAMES = {"kather": "Kather2016", "blood": "BloodMNIST128"}
MODES = ("locked_optical", "ccd_linear", "position_additive", "content_matched", "position_matched")
SWAPS = ("all_samples", "within_same_ordered_slots")
STYLE = """
body{margin:0;color:#172534;background:#f3f6f8;font:15px/1.55 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1120px;margin:36px auto;padding:0 24px 40px}
h1{font-size:29px;margin-bottom:4px;line-height:1.2}
h2{font-size:21px;margin-top:28px}
p{max-width:900px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}
th,td{padding:9px 12px;border-bottom:1px solid #dbe3e8;text-align:right;white-space:nowrap}
th{background:#e3edf1}th:first-child,td:first-child{text-align:left}
caption{text-align:left;margin-bottom:8px;color:#405366;font-size:14px}
a{color:#174e7e}
"""


def describe(name):
    dataset, seed = name.split("_s")
    return f"{NAMES[dataset]} · {seed}"


def accuracy(row):
    return f'{row["accuracy"]*100:.2f}% ({row["correct"]:,}/{row["total"]:,})'


def pp(delta, total):
    return f"{100*delta/total:+.2f}"


def cell_rows(headers, rows, caption):
    parts = [
        '<div class="scroll"><table><caption>', escape(caption), "</caption><thead><tr>",
        "".join(f'<th scope="col">{escape(t)}</th>' for t in headers), "</tr></thead><tbody>",
    ]
    for row in rows:
        parts.extend(("<tr>", "".join(f"<td>{escape(str(value))}</td>" for value in row), "</tr>"))
    parts.append("</tbody></table></div>")
    return "".join(parts)


def checked_results(run):
    files = read(run / "manifest.json")
    for filename, expected in files.items():
        assert_digest(run / filename, expected)
    raw = read(run / "result.json")
    if read(run / "status.json")["state"] != "complete" or raw["config"]["only_coordinates"]:
        raise ValueError("Expected a completed probe with full CCD features")
    for name, result in raw["runs"].items():
        with np.load(run / f"{name}_predictions.npz", allow_pickle=False) as output:
            for variant, record in {"locked_optical": result["locked_optical"], **result["variants"]}.items():
                for split in SPLITS:
                    if metrics(output[f"{split}_{variant}"], output[f"{split}_labels"]) != record[split]:
                        raise ValueError(f"Prediction counts differ in {name}/{variant}/{split}")
                for mode, intervention in record.get("test_coordinate_swap", {}).items():
                    switched = output[f"test_{variant}_{mode}"]
                    comparison = paired(output[f"test_{variant}"], switched, output["test_labels"])
                    if any(intervention[key] != value for key, value in
                           {**comparison, **metrics(switched, output["test_labels"])}.items()):
                        raise ValueError(f"Intervention counts differ in {name}/{variant}/{mode}")
            if result["variants"]["position_matched"]["parameters"] != result["variants"]["content_matched"]["parameters"]:
                raise ValueError(f"Mismatched readout parameter counts in {name}")
    return raw


def report(raw):
    main, side, controls = [], [], []
    for name, result in raw["runs"].items():
        variants = {"locked_optical": result["locked_optical"], **result["variants"]}
        counts = [variants[m]["test"] for m in MODES]
        matched_delta = counts[-1]["correct"] - counts[-2]["correct"]
        main.append([describe(name), *(accuracy(x) for x in counts),
                     pp(matched_delta, counts[-1]["total"])])
        position = variants["position_only"]
        side.append([describe(name), accuracy(variants["slot_only"]["test"]), accuracy(position["test"]),
                     *(accuracy(position["test_coordinate_swap"][swap]) for swap in SWAPS)])
        conditioned = variants["position_matched"]
        controls.append([describe(name), accuracy(conditioned["test"]), *(
            f'{accuracy(conditioned["test_coordinate_swap"][swap])} '
            f'({conditioned["test_coordinate_swap"][swap]["net_correct"]:+d} 张)' for swap in SWAPS)])
    chunks = [
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>给固定 CCD 特征加落点信息</title><style>{STYLE}</style><main>",
        "<h1>给固定 CCD 特征加落点信息</h1>",
        "<p>光学部分使用同一批已锁权重，CCD 图像、Top-2 选择和光功率逐例保持一致。"
        "下面只重新拟合电子分类读出。标准化、PCA 和岭回归只在 TRAIN 拟合，VAL 选择正则系数。"
        "表中的准确率来自既有开发 TEST。</p>",
        "<h2>坐标能否改善同一份 CCD 的分类？</h2>",
        "<p>两列同参数对照都保留全部 784 个 CCD 特征，并增设 3 个条件量和 192 个交互项。"
        "一组的条件量来自 CCD 内容本身，另一组来自 Top-2 槽位和像素位移。"
        "直接加坐标的一列只加 3 个条件量。原光学权重一列保留原有分类读出。</p>",
        cell_rows(["数据集 · 种子", "原权重", "CCD 线性", "CCD 加坐标", "内容条件", "坐标条件",
                   "坐标减内容（百分点）"], main, "正确数和准确率"),
        "<h2>位置本身包含多少类别线索？</h2>",
        "<p>这里的分类器只接收路由信息。位移来自图像，坐标可携带类别线索。"
        "同组选中的两个槽位保持相同，仅更换图与位移的配对，即可检查细粒度位移是否有额外信息。</p>",
        cell_rows(["数据集 · 种子", "仅槽位", "槽位加位移", "跨所有样本换码", "同有序 Top-2 内换码"], side, "仅路由信息的分类"),
        "<h2>分类时给错位置码会怎样？</h2>",
        "<p>同一电子读出和 CCD 特征保持固定，只交换提供给读出的坐标信息。"
        "各列括号内为相对正常位置码的正确数变化。光学传播没有发生改变。</p>",
        cell_rows(["数据集 · 种子", "正常坐标", "跨所有样本换码", "同有序 Top-2 内换码"], controls, "位置条件读出干预"),
        '<p><a href="results.json">完整 TRAIN、VAL、TEST 数字及数据身份</a></p>',
        "</main></html>",
    ]
    return "\n".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = checked_results(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "results.json", {**raw, "probe_run": args.run.name,
                                      "probe_manifest_sha256": digest(args.run / "manifest.json")})
    (args.out / "results.html").write_text(report(raw) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
