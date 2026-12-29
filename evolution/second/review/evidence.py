"""Assemble a portable, credential-free evidence directory and test it in isolation."""

from __future__ import annotations
from pathlib import Path
import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from ..design import check, read, save, digest, third
from ..inference.kit import archive, as_json

ROOT = Path(__file__).resolve().parents[3]
VERIFIER = [
    "evolution/arena/__init__.py",
    "evolution/arena/engine.py",
    *(
        "evolution/second/" + name + ".py"
        for name in (
            "__init__",
            "verify_run",
            "design",
            "runtime",
            "bridge/__init__",
            "bridge/engine",
            "mechanics/__init__",
            "mechanics/summary",
            "mechanics/checks",
            "mechanics/windows",
            "mechanics/report",
            "review/__init__",
            "review/search_audit",
            "review/manifest_audit",
            "review/exposure",
            "sampling/__init__",
            "sampling/lineage",
        )
    ),
]
FRONT = (
    "dev.lock.json",
    "test.lock.json",
    "extra.lock.json",
    "results.json",
    "state.json",
    "ranking.csv",
    "resources.jsonl",
)
TYPES = {
    "actors": {".relay"},
    "models": {".head", ".rly"},
    "s1": {".npz"},
    "training": {".npz", ".json"},
    "log": {".json"},
    "generations": {".npz", ".json"},
    "replay": {".npz"},
    "dev": {".npz"},
    "test": {".npz"},
    "extra": {".npz"},
}
PANEL = {".f32", ".json", ".simc", ".npz", ".rly", ".head", ".sha256", ".zip"}
DANGER = re.compile(
    rb"-----BEGIN [A-Z ]*PRIVATE KEY|ya29[.]|AIza[A-Za-z0-9_-]{30}|(?:refresh_token|access_token|client_secret)[\"']?\s*[:=]\s*[\"'][A-Za-z0-9_-]{8}|(?:/home/[^/]+/|/content/relay-m[23]-)[a-zA-Z0-9_.-]|relay-m[23]-[a-f0-9]{12}|@gmail[.]com",
    re.I,
)
DESCRIPTION = """# Relay · 神经网络 APL 复核包

在独立 Linux 目录解压。需要 Python 3.11 或更新版本、NumPy 和 SciPy，不需要 Colab、游戏、PyTorch 或仿真引擎。使用本地文件执行下面的检查。

```sh
python3 -I -B verify.py
```

程序核对文件摘要，随后从原始分数与配置重新核查训练日志顺序、筛选与回归、权重冻结、配对种子、开发选择、统计判据和每个专精的计分场次。只读，不发起远程任务。SHA-256 可发现文件不一致，无法对文件来源作数字签名担保。

- `campaign/panel` 保留训练角色、静态编码、协议和两份封存配置。仅在本轮结束后用于复核。后续训练不可把开发或盲测样本放回样本库。
- `campaign/src` 是发送到 Colab 的代码快照。随附的 `evolution` 只包含复核所需的最小依赖。它与实际训练时执行的代码目录分开。
- `campaign/archive/run` 是云端归档。演练包改用 `campaign/results`。`state.json` 与 `log` 记录阶段边界及检查点。`models` 保存候选和消融参数，`actors` 只含开发集封存的每专精唯一模型。
- `dev.lock.json`、`test.lock.json`、可能存在的 `extra.lock.json` 对应独立的矩阵。`entries` 中的 `id` 是分片键前缀。`<id>_score` 的三维顺序为种子批次、实际执行的策略、每批迭代。按 `arms` 和 `index` 取策略。首个种子为 `seeds[批次] + 1`，后续按 `stride` 递增。相同权重可复用一次调用。附加复测单独保留。
- `generations` 是逐代筛选分数和采纳记录。`s1` 含每组固定配置的第一场轨迹及整组分数。`replay` 是训练记忆。部署后的接口测试和本地回放存于 `checks`，不计入训练或盲测成绩。
- 按矩阵分别核算的场次见 `campaign/verified.json` 的 verification.test 和 verification.extra。交付版表格使用复算后的分项。
- 第三轮延用部分文件名。`v1` 是基础 MLP，`previous` 是上轮封存模型，`v2` 是本轮正式提交，可沿用上轮。若有 `proposal`，它是开发集选出的最强且参数区别于上轮的新候选，只用于描述，不能据盲测结果换模。
- 第三轮额外的 `<id>_mechanism` 数组按 `<id>_arms` 关联批次与实际调用，最后一维见 checks/mechanics/summary.py。资源和被动事件统计包含合法接管前缀，决策帧统计仅涵盖接管后的可决策步。
- `checks/bridge` 提供与训练二进制摘要一致的仿真桥对照记录。包括只观察模式、教师查询隔离、接管前缀以及原生伤害和 DPS 对照。该批测试在训练前完成，仅用于验证接口。
- `checks/training-probes` 存放封存后的训练人物回放。其独立种子不参与训练和盲测，按逐场计数核验毒药、符文、漩涡武器和选定目标。副目标施法与切换主目标分列。这些回放只解释行为，不计入主盲测。
- `checks/trajectories` 每个专精一份封存权重的额外本地诊断。使用训练人物、原生起手、30 秒接管、双波增援和独立诊断种子。decisions.csv 列出非强制决策。只含输入的 .frame 可由模型包中的 relay_demo 读取。分数差是模型前两名动作的分数差，不能换算为 DPS。
- `resources.jsonl` 是原始测量。Colab 容器的 cgroup CPU 读数可能只覆盖控制进程。资源统计使用计分任务子进程累计 CPU 秒及当前任务进程树抽样，见 `checks/telemetry.json`。GPU 是定时间隔采样，会漏掉短时峰值。
- 硬盘镜像、凭据、端点、Colab 控制目录、编译后的 SimC 二进制和无关的历史工程未打包。SimC 的固定提交和生成库版本见 `campaign/panel/protocol.json`。

"""


def add_tree(entries, src, prefix, extensions):
    for path in sorted(src.rglob("*")):
        if path.is_dir():
            continue
        check(
            path.is_file() and not path.is_symlink() and path.suffix in extensions,
            "unexpected evidence type " + str(path.relative_to(src)),
        )
        entries[prefix + "/" + path.relative_to(src).as_posix()] = path


def member_sha(data):
    return digest(data) if isinstance(data, Path) else hashlib.sha256(data).hexdigest()


def finalize(entries, prefix, folder):
    for name, value in entries.items():
        check(
            all(
                q not in name.split("/")
                for q in (
                    "private",
                    ".git",
                    ".env",
                    "__pycache__",
                    "scratch",
                    "payload",
                )
            ),
            "not distributable " + name,
        )
        if Path(name).suffix in (
            ".py",
            ".sh",
            ".md",
            ".txt",
            ".csv",
            ".json",
            ".jsonl",
            ".simc",
            ".html",
            ".css",
            ".js",
            ".hpp",
            ".inc",
            ".cpp",
        ):
            raw = value.read_bytes() if isinstance(value, Path) else value
            check(not DANGER.search(raw), "unexpected path or credentials in " + name)
    entries["SHA256SUMS"] = (
        "".join(member_sha(v) + "  " + k + "\n" for k, v in sorted(entries.items()))
    ).encode()
    dest = folder / (prefix + ".zip")
    archive(dest, entries, prefix)
    return dict(
        sha256=digest(dest),
        file=dest.name,
        files=len(entries),
        bytes=dest.stat().st_size,
    )


def evidence(root, folder):
    folder.mkdir(exist_ok=True, parents=True)
    plan = read(root / "panel/protocol.json")
    rc = "results" if plan["dry"] else "archive/run"
    run = root / rc
    verified = read(root / "verified.json")
    data = read(root / "review/data.json")
    check(
        verified["valid"]
        and data["proof"] == verified
        and plan["dry"] == verified["dry"],
        "verification mismatch",
    )
    check(verified["phase"] in ("complete", "partial"), "not complete")
    stem = ("Relay-Gen3-Evidence" if third(plan) else "Relay-Gen2-Evidence") + ("-QA" if plan["dry"] else "")
    entries = {p: ROOT / p for p in VERIFIER}
    entries["COPYING"] = (ROOT / "LICENSE")
    entries["verify.py"] = Path(__file__).parent / "check_archive.py"
    stamp = (
        "仅训练集演练。所有结果不参与正式评估。"
        if plan["dry"]
        else "正式计算轮次。仅统计条件全部满足的场景可以视为通过，覆盖场景数与通过数分开。"
    )
    entries["README.md"] = (DESCRIPTION + stamp + "\n").encode()
    entries["campaign/verified.json"] = root / "verified.json"
    if not plan["dry"]:
        check(data["host"]["status"] == "released", "must release the assignment first")
        delivery = read(root / "delivery.json")
        check(
            set(delivery) == {"files", "archives", "nonce", "pilot", "protocol"},
            "delivery receipt changed",
        )
        entries["campaign/delivery.json"] = root / "delivery.json"
        if "mode_audit" in verified:
            for name in ("coverage.json", "state.json"):
                entries["campaign/archive/smoke/" + name] = root / "archive/smoke" / name
        for p, sha in delivery["files"].items():
            file = root / "src" / p
            check(digest(file) == sha, "frozen source")
            entries["campaign/src/" + p] = file
    add_tree(entries, root / "panel", "campaign/panel", PANEL)
    for a in FRONT:
        if (run / a).is_file():
            entries[f"campaign/{rc}/" + a] = run / a
    for name, suffix in TYPES.items():
        if (run / name).exists():
            add_tree(entries, run / name, f"campaign/{rc}/" + name, suffix)
    for name in (
        "inference.json",
        "postflight.json",
        "roundtrip.json",
        "behavior.json",
        "target-audit.json",
        "browser.json",
    ):
        q = root / "review" / name
        if q.exists():
            entries["checks/" + name] = q
    for name in ("cpp20.json", "report-qa.json"):
        q = folder / name
        if q.exists():
            entries["checks/" + name] = q
    if data["kit"].get("local_fights"):
        check(
            read(root / "review/tracepack.json") == data["kit"]["local_fights"],
            "replay mismatch",
        )
        entries["checks/tracepack.json"] = root / "review/tracepack.json"
        add_tree(
            entries,
            root / "review/trajectories",
            "checks/trajectories",
            {".json", ".frame", ".csv"},
        )
    for name in ("summary.json", "summary.md"):
        entries["checks/features/" + name] = ROOT / "out/v2/audit" / name
    add_tree(
        entries, ROOT / "out/v2/audit/specs", "checks/features/specs", {".md", ".json"}
    )
    bridge = ROOT / ("out/v3/bridge" if third(plan) else "out/v2/bridge")
    if third(plan):
        for name in ("summary.py", "schema.py", "README.md"):
            entries["checks/mechanics/" + name] = ROOT / "evolution/second/mechanics" / name
        entries["checks/bridge/checks.md"] = bridge / "checks.md"
        if plan.get("compare_proposal"):
            from ..mechanics.report import verify_locked
            probes = root / "review/mechanics"
            verify_locked(probes, root)
            add_tree(entries, probes, "checks/training-probes", {".json", ".md", ".npz"})
    receipt = read(bridge / "verification.json")
    check(
        all(receipt["binaries"].get(k) == v for k, v in plan["engines"].items())
        and set(receipt["audits"])
        == {"core", "extra", "sub", "team", "scenarios", "warmup", "scoring"}
        | ({"targets"} if third(plan) else set()),
        "incompatible bridge evidence",
    )
    entries["checks/bridge/verification.json"] = bridge / "verification.json"
    if receipt.get("observer_sha256"):
        observer = bridge / "observer.json"
        check(digest(observer) == receipt["observer_sha256"] and read(observer) == receipt["observer"],
              "observer audit changed")
        entries["checks/bridge/observer.json"] = observer
    for name, sha in receipt["audits"].items():
        path = bridge / (name + ".json")
        check(digest(path) == sha, "stale bridge evidence")
        entries["checks/bridge/" + name + ".json"] = path
    public = {
        k: data[k]
        for k in (
            "cpu",
            "resource",
            "stats",
            "time",
            "project",
            "elapsed",
            "fit_seconds",
            "optimizer",
            "hardware",
        )
    }
    public["host"] = {
        k: v
        for k, v in data["host"].items()
        if k
        in (
            "requested",
            "status",
            "attempt_count",
            "restored",
            "released",
            "snapshot_count",
            "local_reconnections",
        )
    }
    entries["checks/telemetry.json"] = as_json(public)
    evidence = finalize(entries, stem, folder)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        with zipfile.ZipFile(folder / evidence["file"]) as z:
            z.extractall(tmp)
        env = dict(
            PATH=os.defpath,
            LANG="C.UTF-8",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            HOME=str(Path(tmp).resolve()),
        )
        job = subprocess.run(
            [sys.executable, "-I", "-B", "verify.py"],
            env=env,
            cwd=Path(tmp) / stem,
            capture_output=True,
            text=True,
            timeout=900,
        )
        if job.returncode:
            raise RuntimeError(job.stderr[-1900:])
        check(
            verified["protocol"] in job.stdout,
            "independent verification did not complete",
        )
        print(job.stdout, flush=True)
    evidence.update(protocol=verified["protocol"], isolated_verification=True)
    save(folder / "evidence.json", evidence)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    print(evidence(a.root, a.out or a.root / "release"))
