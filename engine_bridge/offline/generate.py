"""从固定头文件生成独立的 C++20 离线推理头文件。"""

import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADER = HERE.parents[1] / "combat_ai/policy.hpp"
FROZEN = "4c74d2ae5643199198ec2853e862b8899aac9581a107e641533b6d9e9f1b64c0"
OUTPUT = "relay_optimized_policy.hpp"

SHORTCUT = """        // 验证外部随机数和全部特征。归一化截断与已核实的权重范围保证网络输出有限。
        if constexpr (SkipWait) {
            if (bounded_ && legal == 1 && x.size() == dims_[0] &&
                std::isfinite(temperature) && temperature >= 0.0f && uniform >= 0.0 && uniform < 1.0 &&
                std::all_of(x.begin(), x.end(), [](float t) { return std::isfinite(t); })) {
                if (logp)
                    *logp = 0.0f;
                return 0;
            }
        }
"""
NORMALIZE = """#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__FMA__)
        if (Kernel == 2 && __builtin_cpu_supports("avx2")) {
            if (!normalize(w, x.data(), scaled.data(), n))
                return false;
        } else
#endif
"""


def generated(path=HEADER):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN:
        raise ValueError("策略源码已变更，不能直接套用探针")
    text = raw.decode("utf8")

    def replace(needle, value):
        nonlocal text
        if text.count(needle) != 1:
            raise ValueError(f"探针锚点不唯一 {needle}")
        text = text.replace(needle, value)

    replace(
        "namespace combat_ai {\nclass Policy {",
        "namespace experiment {\ntemplate <int Kernel, bool SkipWait>\nclass Policy {\n    bool bounded_ = false;",
    )
    replace(
        "        weights_.swap(data);",
        """        weights_.swap(data);
        if constexpr (SkipWait)
            bounded_ = std::all_of(weights_.begin(), weights_.end(), [](float t) { return std::abs(t) <= 16777216.0f; });""",
    )
    anchor = "        std::array<float, max_actions> scores;"
    replace(anchor, SHORTCUT + anchor)
    # 与 rotation_lab/CMakeLists.txt 的宽度列表及循环展开设置同步。
    widths = (72, 80, 104, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256)
    text = text.replace("#pragma GCC unroll 12", "#pragma GCC unroll 16")
    anchor = "            if (m == 96)"
    routes = "            if constexpr (Kernel == 1) {\n"
    routes += "".join(
        f"                if (m == {v}) return hidden_avx<{v}>(w, x, y, n);\n"
        for v in widths
    )
    routes += "            } else if constexpr (Kernel == 2) {\n"
    routes += "".join(
        f"                if (m == {v}) return split<{v}>(w, x, y, n);\n"
        for v in (128, 160, 208)
    )
    routes += "            }\n"
    replace(anchor, routes + anchor)
    anchor = "    template <unsigned Width>\n"
    replace(anchor, (HERE / "kernels.inc").read_text() + "\n" + anchor)
    anchor = "        for (unsigned i = 0; i < n; ++i) {\n            if (!std::isfinite(x[i]))"
    replace(anchor, NORMALIZE + anchor)
    return text


def optimized(path=HEADER):
    """导出与并排测试相同的第二条计算路径，并保留原来的类名与接口。"""
    text = generated(path)
    marker = (
        "namespace experiment {\ntemplate <int Kernel, bool SkipWait>\nclass Policy {"
    )
    if text.count(marker) != 1:
        raise ValueError("找不到候选策略类")
    return text.replace(
        marker,
        """namespace combat_ai {
class Policy {
    static constexpr int Kernel = 2;
    static constexpr bool SkipWait = true;""",
    )


def export(out, source=HEADER, check=False):
    content = optimized(source).encode("utf8")
    root = out.resolve()
    target = root / OUTPUT
    if target.is_symlink():
        raise ValueError("目标头文件不能是符号链接")
    if check or target.exists():
        if not target.is_file() or target.read_bytes() != content:
            raise ValueError("文件缺失或与本版本不同，请使用新的输出目录")
    else:
        if any(
            root.is_relative_to((HERE.parents[1] / d).resolve())
            for d in (
                "build/relay-simc-src",
                "build/relay-simc",
                "combat_ai",
                "out/benchmark",
            )
        ):
            raise ValueError("不可写入已归档程序、源码或原策略目录")
        root.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content)
    return hashlib.sha256(content).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="独立输出目录")
    parser.add_argument(
        "--source", type=Path, default=HEADER, help="冻结版 combat_ai/policy.hpp"
    )
    parser.add_argument(
        "--check", action="store_true", help="只判断现有文件内容是否与候选版本一致"
    )
    args = parser.parse_args()
    try:
        print(export(args.out, args.source, args.check), args.out / OUTPUT)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
