"""从 InferRT 源码与 CMake 真相源装配离线说明文档并验证产物完整性。"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

try:
    from docs_integrity import verify_site_files
    from docs_runtime import compile_html, publish_html
except ModuleNotFoundError:
    from .docs_integrity import verify_site_files
    from .docs_runtime import compile_html, publish_html


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads((ROOT / "config/doc_contract.json").read_text(encoding="utf-8"))
DOC_DIR_NAME = CONTRACT["doc_dir_name"]
DOC_ENTRY_FILE = CONTRACT["doc_entry_file"]
COMPONENT_DOC_URL_PATTERN = CONTRACT["component_doc_url_pattern"]
MANIFEST = "doc_manifest.json"
HEADER_SUFFIXES = {".h", ".hpp", ".hh", ".hxx"}
GENERATED_HEADER_NAMES = {"Export.h", "VersionDef.h"}

FAMILY_META = OrderedDict(
    [
        ("AlexNet", ("AlexNet 分类", "固定输入（由权重反推池化尺寸）", "是（featureOnly）")),
        ("GoogLeNet", ("GoogLeNet (Inception v1)", "支持动态 batch，ceil_mode=True 池化", "是（stem/inception/avgpool）")),
        ("VGG", ("VGG 11/13/16/19", "固定输入（自适应 512x7x7）", "是（blockN/avgpool/fc）")),
        ("ResNet", ("ResNet / WideResNet", "支持动态 batch（V1.5 stride）", "是（stem/layer1..4/avgpool）")),
        ("MobileNet", ("MobileNet V2 / V3", "支持动态 batch（通道 8 对齐）", "是（stem/features.N/classifier）")),
        ("ViT", ("Vision Transformer (timm/HF)", "固定 batch=1（禁用动态 batch）", "是（patch_embed/blocks.N/cls）")),
        ("DINO", ("DINOv2 / DINOv3", "支持动态 batch + 可移植 ONNX 图", "是（tokens/blocks.N/x_norm_patchtokens）")),
        ("LingBotVision", ("LingBot-Vision ViT-16", "支持动态 batch + 可移植 ONNX 图（512x512）", "是（复用 DINOv3 token 语义）")),
        ("YOLO", ("YOLOv5 / YOLOv8 检测与分割", "支持动态 batch（32 倍数尺寸，默认 640）", "多输出（检测框或 output0..2+proto）")),
        ("RFDETR", ("RF-DETR / RF-DETR-Seg", "支持动态 batch + 可移植 ONNX 图", "多输出（dets/labels/masks）")),
        ("SAM", ("SAM / EdgeSAM / SAM2 / SAM3", "5 输入 3 输出；SAM3 建图返回 ERROR_NOT_IMPLEMENTED", "图像掩码与 IoU 预测")),
        ("ONNXModel", ("通用外部 ONNX 图", "由 ONNX 模型输入输出决定；非 TRT 走 ORT/OV", "需在导出图时显式公开特征输出")),
    ]
)


class DocumentationError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def project_version(root: Path = ROOT) -> str:
    cmake = (root / "CMakeLists.txt").read_text(encoding="utf-8")
    match = re.search(r'project\s*\(\s*"?InferRT"?\s+.*?VERSION\s+([0-9]+(?:\.[0-9]+)*)', cmake, re.S)
    if not match:
        raise DocumentationError("无法从 CMakeLists.txt 解析项目版本号")
    return match.group(1)


def parse_component_closure(root: Path = ROOT) -> dict[str, dict]:
    template = (root / "cmake/InferRTConfig.cmake.in").read_text(encoding="utf-8")
    closures: dict[str, list[str]] = {}
    branch_pattern = re.compile(
        r"(?:else)?if\(_inferrt_requested_component STREQUAL ([a-z_]+)\)\s*(.*?)"
        r"(?=(?:\n    elseif\(_inferrt_requested_component STREQUAL )|\n    endif\(\))",
        re.S,
    )
    append_pattern = re.compile(r"list\(APPEND _inferrt_load_components ([^)]+)\)")
    for comp, body in branch_pattern.findall(template):
        deps: list[str] = []
        for chunk in append_pattern.findall(body):
            for item in chunk.split():
                if item not in deps:
                    deps.append(item)
        closures[comp] = deps

    cuda_block = re.search(r"if\(([^)]+)\)\s*set\(_inferrt_need_cuda ON\)", template, re.S)
    opencv_block = re.search(r"if\(([^)]+)\)\s*set\(_inferrt_need_opencv ON\)", template, re.S)
    need_cuda = set(re.findall(r"_inferrt_component STREQUAL ([a-z_]+)", cuda_block.group(1))) if cuda_block else set()
    need_opencv = set(re.findall(r"_inferrt_component STREQUAL ([a-z_]+)", opencv_block.group(1))) if opencv_block else set()

    result: dict[str, dict] = {}
    for comp, deps in closures.items():
        ext: list[str] = []
        if any(d in need_cuda for d in deps):
            ext.append("CUDAToolkit")
        if any(d in need_opencv for d in deps):
            ext.append("OpenCV")
        if comp == "model":
            ext.append("TensorRT (私有链接; 可选 ONNXRuntime/OpenVINO)")
        elif comp == "features":
            ext.append("TensorRT / cuBLAS (私有链接)")
        elif comp == "search":
            ext.append("Faiss / MKL (私有链接)")
        elif comp == "task":
            ext.append("TensorRT / Faiss (可选，按启用组件)")
        result[comp] = {"closure": deps, "external_deps": ext}

    result["python"] = {
        "closure": ["core", "ops"],
        "external_deps": ["Python (pybind11)", "NumPy / DLPack"],
    }
    return result


def _extract_header_summary(header: Path) -> str:
    text = header.read_text(encoding="utf-8", errors="replace")
    brief = re.search(r"@brief\s+(.+)", text)
    if brief:
        return brief.group(1).strip().rstrip("。")
    return "—"


def collect_component_sources(root: Path, component_id: str) -> list[dict]:
    if component_id == "python":
        py_dir = root / "src/python"
        items = []
        for cpp in sorted(py_dir.glob("*.cpp")):
            items.append(
                {
                    "kind": "python_module",
                    "rel_path": f"src/python/{cpp.name}",
                    "name": cpp.stem,
                    "summary": "Python pybind11 扩展绑定源码",
                    "sha256": sha256_bytes(cpp.read_bytes()),
                }
            )
        return items

    inc_root = root / "src" / component_id / "include"
    if not inc_root.is_dir():
        raise DocumentationError(f"组件公共头目录缺失：{inc_root}")
    items = []
    for header in sorted(inc_root.rglob("*")):
        if not header.is_file() or header.suffix.lower() not in HEADER_SUFFIXES:
            continue
        rel_inside = header.relative_to(inc_root)
        if "detail" in rel_inside.parts:
            continue
        items.append(
            {
                "kind": "public_header",
                "rel_path": rel_inside.as_posix(),
                "name": header.name,
                "summary": _extract_header_summary(header),
                "sha256": sha256_bytes(header.read_bytes()),
            }
        )
    return items


def parse_presets(root: Path = ROOT) -> list[dict]:
    data = json.loads((root / "CMakePresets.json").read_text(encoding="utf-8"))
    presets = {p["name"]: p for p in data["configurePresets"]}

    def variables(preset, seen):
        name = preset["name"]
        if name in seen:
            raise ValueError(f"Cyclic preset inheritance at {name}")
        parents = preset.get("inherits", [])
        if isinstance(parents, str):
            parents = [parents]
        result = {}
        for parent in reversed(parents):
            result.update(variables(presets[parent], seen | {name}))
        result.update(preset.get("cacheVariables", {}))
        return result

    return [dict(p, cacheVariables=variables(p, set())) for p in presets.values()]


def parse_dependencies(root: Path = ROOT) -> list[dict]:
    data = json.loads((root / "tools/dependencies.json").read_text(encoding="utf-8"))
    return list(data.get("dependencies", []))


def _extract_class_bodies(text: str) -> list[tuple[str, str]]:
    """Strip #define macro definitions and extract (class_name, body) by matching braces."""
    stripped = re.sub(r"^[ \t]*#define\b(?:[^\n]*\\\r?\n)*[^\n]*", "", text, flags=re.M)
    results: list[tuple[str, str]] = []
    for m in re.finditer(r"\bclass\s+(\w+)\s*:\s*public\s+\w+[^{;]*\{", stripped):
        cls = m.group(1)
        pos = m.end()
        depth = 1
        while pos < len(stripped) and depth > 0:
            ch = stripped[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            results.append((cls, stripped[m.end() : pos - 1]))
    return results


def parse_registered_models(root: Path = ROOT) -> list[dict]:
    priv_dir = root / "src/model/priv"
    class_keys: dict[str, tuple[str, str, str | None]] = {}
    key_pattern = re.compile(
        r'static\s+(?:constexpr\s+)?const\s+char\s*\*\s*key\s*\(\s*\)[^{]*\{\s*return\s+"([^"]+)"\s*;',
        re.S,
    )
    alias_pattern = re.compile(
        r'INFERRT_\w+_ALIAS_CLASS\s*\(\s*(\w+)\s*,\s*(\w+)\s*,\s*"([^"]+)"\s*\)'
    )
    canonical_pattern = re.compile(r'canonicalKey\s*\(\s*\)[^{]*\{\s*return\s+"([^"]+)"\s*;')
    canonical_keys: dict[str, str] = {}

    for path in sorted(list(priv_dir.glob("*.hpp")) + list(priv_dir.glob("*.cpp"))):
        text = path.read_text(encoding="utf-8")
        family = path.stem
        for cls, body in _extract_class_bodies(text):
            m = key_pattern.search(body)
            if m:
                class_keys[cls] = (m.group(1), family, None)
                if target := canonical_pattern.search(body):
                    canonical_keys[m.group(1)] = target.group(1)
        for cls, base, key_lit in alias_pattern.findall(text):
            class_keys[cls] = (key_lit, family, base)

    registered: list[dict] = []
    seen_keys: set[str] = set()
    reg_pattern = re.compile(r"^\s*INFERRT_REGISTER_MODEL\s*\(\s*(\w+)\s*\)", re.M)
    for cpp in sorted(priv_dir.glob("*.cpp")):
        text = cpp.read_text(encoding="utf-8")
        for cls in reg_pattern.findall(text):
            if cls not in class_keys:
                raise DocumentationError(f"无法解析注册模型类的 key：{cpp.name}: {cls}")
            key_lit, family, alias_base = class_keys[cls]
            if key_lit in seen_keys:
                raise DocumentationError(f"发现重复模型注册 key：{key_lit}")
            seen_keys.add(key_lit)
            if alias_base:
                if alias_base not in class_keys:
                    raise DocumentationError(f"未找到模型别名 {key_lit} 的目标类 {alias_base}")
                canonical_keys[key_lit] = class_keys[alias_base][0]
            registered.append(
                {
                    "class_name": cls,
                    "key": key_lit,
                    "family": cpp.stem,
                    "alias_of": None,
                }
            )
    if not registered:
        raise DocumentationError("未发现任何 INFERRT_REGISTER_MODEL 注册条目")
    for model in registered:
        key = model["key"]
        visited = set()
        while key in canonical_keys:
            if key in visited:
                raise DocumentationError(f"模型别名循环引用 {key}")
            visited.add(key)
            key = canonical_keys[key]
        if key not in seen_keys:
            raise DocumentationError(f"模型别名 {model['key']} 指向未注册的 {key}")
        if visited:
            model["alias_of"] = key
    return registered


def parse_samples(root: Path = ROOT) -> list[dict]:
    samples_dir = root / "samples"
    entries: list[dict] = []
    for cmake_file in sorted(samples_dir.rglob("CMakeLists.txt")):
        text = cmake_file.read_text(encoding="utf-8")
        for m in re.finditer(r"\badd_inferrt_sample\s*\(\s*(\w+)", text):
            name = m.group(1)
            rel_dir = cmake_file.parent.relative_to(root).as_posix()
            readme_rel = f"{rel_dir}/README.md" if (cmake_file.parent / "README.md").is_file() else "—"
            entries.append(
                {
                    "name": name,
                    "target": f"inferrt_sample_{name}",
                    "dir": rel_dir,
                    "readme": readme_rel,
                }
            )
    return entries


def md_table(headers: tuple[str, ...], rows: list[tuple]) -> str:
    def cells(row):
        return "| " + " | ".join(str(v).replace("|", r"\|").replace("\n", " ") for v in row) + " |"

    return "\n".join([cells(headers), cells(["---"] * len(headers)), *(cells(r) for r in rows)])


def _render_meta_bar(comp: dict, closure: dict, item_count: int) -> str:
    unit = "绑定源码" if comp["id"] == "python" else "公共头数"
    badges = [
        ("组件 ID", comp["id"], True),
        ("CMake 目标", comp["cmake_target"], True),
        ("所属层级", comp["layer"], False),
        ("启用条件", comp["enable_condition"], True),
        ("内部依赖闭包", ", ".join(closure["closure"]), True),
        (unit, str(item_count), False),
    ]
    items = []
    for label, val, is_code in badges:
        rendered = f"<code>{html.escape(val)}</code>" if is_code else html.escape(val)
        items.append(
            f'<span class="meta-badge"><span class="meta-badge-label">{html.escape(label)}</span>'
            f'<span class="meta-badge-value">{rendered}</span></span>'
        )
    return '<div class="meta-bar">\n' + "\n".join(items) + "\n</div>"


def _render_component_spec(comp: dict, closure: dict, sources: list[dict]) -> str:
    lines = [_render_meta_bar(comp, closure, len(sources))]
    ext = ", ".join(closure["external_deps"]) if closure["external_deps"] else "无第三方运行依赖"
    lines.append(f"**外部依赖**：{ext}")
    if comp["id"] == "python":
        rows = [(f"`{s['rel_path']}`", f"`{s['name']}`", s["summary"]) for s in sources]
        lines.append("## 扩展源码与暴露模块\n\n" + md_table(("源码路径", "模块标识", "说明"), rows))
    else:
        rows = [(f"`{s['rel_path']}`", s["summary"]) for s in sources]
        lines.append("## 公共头文件清单\n\n" + md_table(("安装包含路径 (`#include <...>`) ", "职责摘要"), rows))
    return "\n\n".join(lines)


def _render_component_overview(manifest_comps: list[dict], closures: dict, source_map: dict[str, list[dict]]) -> str:
    rows = []
    for c in manifest_comps:
        cid = c["id"]
        cl = closures[cid]
        ext = " / ".join(cl["external_deps"]) if cl["external_deps"] else "无"
        rows.append(
            (
                f"[{c['title']}]({cid}.md)",
                f"`{c['cmake_target']}`",
                c["layer"],
                f"`{c['enable_condition']}`",
                "、".join(f"`{d}`" for d in cl["closure"]),
                ext,
                str(len(source_map[cid])),
            )
        )
    return md_table(("组件", "CMake 目标", "层级", "启用条件", "内部依赖闭包", "外部依赖", "公开头/模块数"), rows)


def _render_presets_table(presets: list[dict]) -> str:
    flags = [
        "INFERRT_ENABLE_OPENCV",
        "INFERRT_ENABLE_CUDA",
        "INFERRT_BUILD_TENSORRT",
        "INFERRT_BUILD_SEARCH",
        "INFERRT_BUILD_PYTHON",
        "INFERRT_BUILD_ONNX",
        "INFERRT_BUILD_OPENVINO",
        "INFERRT_BUILD_TESTS",
        "INFERRT_BUILD_SAMPLES",
        "INFERRT_BUILD_BENCHMARK",
    ]
    rows = []
    for p in presets:
        cv = p.get("cacheVariables", {})
        row = [
            f"`{p['name']}`",
            p.get("displayName", ""),
            *(cv.get(f, "OFF") for f in flags),
        ]
        rows.append(tuple(row))
    headers = ("Preset", "说明", "OpenCV", "CUDA", "TensorRT", "Search", "Python", "ONNX", "OpenVINO", "Tests", "Samples", "Bench")
    return md_table(headers, rows)


def _render_dependencies_table(deps: list[dict]) -> str:
    rows = []
    for d in deps:
        req = " & ".join(f"`{r}`" for r in d.get("requires", [])) or "始终启用"
        cmake_mod = f"`{d['cmake']}`" if d.get("cmake") else "—"
        root_var = f"`{d['root']}`" if d.get("root") else "—"
        win_pat = ", ".join(f"`{p}`" for p in d.get("windows", [])) or "—"
        linux_pat = ", ".join(f"`{p}`" for p in d.get("linux", [])) or "—"
        rows.append((f"`{d['name']}`", req, cmake_mod, root_var, win_pat, linux_pat))
    return md_table(("依赖项", "启用条件", "CMake 配置", "根目录变量", "Windows 运行库模式", "Linux 运行库模式"), rows)


def _render_model_catalog(models: list[dict]) -> str:
    by_family: dict[str, list[dict]] = {}
    for m in models:
        by_family.setdefault(m["family"], []).append(m)

    unknown = sorted(set(by_family) - set(FAMILY_META))
    if unknown:
        raise DocumentationError(f"发现未登记的模型族文件：{unknown}")

    total_keys = len(models)
    alias_count = sum(1 for m in models if m["alias_of"])
    primary_count = total_keys - alias_count

    summary_rows = []
    detail_sections = []
    for fam, (title, batch_note, feat_note) in FAMILY_META.items():
        items = by_family.get(fam, [])
        if not items:
            continue
        prim = [i["key"] for i in items if not i["alias_of"]]
        alias = [i["key"] for i in items if i["alias_of"]]
        summary_rows.append((title, str(len(items)), f"{len(prim)} 主键 / {len(alias)} 别名", batch_note, feat_note))

        fam_rows = []
        for i in items:
            kind = f"别名 (`{i['alias_of']}`)" if i["alias_of"] else "主注册键"
            fam_rows.append((f"`{i['key']}`", f"`{i['class_name']}`", kind))
        detail_sections.append(f"### {title}（{len(items)} 项）\n\n" + md_table(("模型注册键", "实现类", "类型"), fam_rows))

    intro = (
        f"当前共注册 **{total_keys}** 个模型键（**{primary_count}** 个主注册键、**{alias_count}** 个兼容别名），"
        f"覆盖 **{len(summary_rows)}** 个模型族。"
    )
    overview = md_table(("模型族", "总数", "组成", "输入与动态 Batch", "特征/输出能力"), summary_rows)
    return "\n\n".join([intro, overview, "## 按模型族注册明细", *detail_sections])


def _render_samples_table(samples: list[dict]) -> str:
    rows = [(f"`{s['target']}`", f"`{s['dir']}`", f"`{s['readme']}`" if s["readme"] != "—" else "—") for s in samples]
    return md_table(("CMake 目标 / 可执行文件名", "源码目录", "目录说明"), rows)


def _extract_image_refs(markdown_text: str) -> list[str]:
    refs: list[str] = []
    for raw in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", markdown_text):
        cleaned = raw.strip().split()[0].strip("<>")
        if cleaned:
            refs.append(cleaned)
    for raw in re.findall(r"```\{(?:figure|image)\}\s+([^\s`]+)", markdown_text):
        refs.append(raw.strip())
    return refs


def load_manual_manifest(source_dir: Path, closures: dict[str, dict]) -> list[dict]:
    manifest_path = source_dir / "manifest.json"
    if not manifest_path.is_file():
        raise DocumentationError(f"缺少手册清单：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise DocumentationError("不支持的手册 manifest schema_version")
    comps = manifest.get("components", [])
    ids = [c["id"] for c in comps]
    if len(ids) != len(set(ids)):
        raise DocumentationError("manifest.json 包含重复组件 ID")
    expected_ids = set(closures.keys())
    if set(ids) != expected_ids:
        raise DocumentationError(
            f"manifest.json 与 CMake 组件集合不一致：缺少 {sorted(expected_ids - set(ids))}，多余 {sorted(set(ids) - expected_ids)}"
        )
    comp_dir = source_dir / "components"
    actual_pages = {p.stem for p in comp_dir.glob("*.md") if p.stem != "index"}
    if actual_pages != expected_ids:
        raise DocumentationError(
            f"components/ 页面与清单不一致：缺少 {sorted(expected_ids - actual_pages)}，多余 {sorted(actual_pages - expected_ids)}"
        )
    return comps


def stage_manual(root: Path, source_dir: Path, destination: Path) -> dict:
    closures = parse_component_closure(root)
    manifest_comps = load_manual_manifest(source_dir, closures)
    presets = parse_presets(root)
    deps = parse_dependencies(root)
    models = parse_registered_models(root)
    samples = parse_samples(root)
    source_map = {c["id"]: collect_component_sources(root, c["id"]) for c in manifest_comps}

    images_dir = source_dir / "_images"
    if images_dir.is_dir():
        for f in images_dir.rglob("*"):
            if f.is_symlink() or (f.is_file() and f.suffix.lower() not in {".png", ".svg"}):
                raise DocumentationError(f"不支持的图片资源：{f}")

    # 计算需要展开的占位符映射
    replacements: dict[str, dict[str, str]] = {
        "index.md": {
            "AUTO_COMPONENT_TOCTREE": "```{toctree}\n:maxdepth: 2\n:hidden:\n:caption: 组件参考\n\ncomponents/index\n"
            + "\n".join(f"components/{c['id']}" for c in manifest_comps)
            + "\n```"
        },
        "components/index.md": {
            "AUTO_COMPONENT_OVERVIEW": _render_component_overview(manifest_comps, closures, source_map),
        },
        "getting_started/build_and_install.md": {
            "AUTO_PRESETS_TABLE": _render_presets_table(presets),
            "AUTO_DEPENDENCIES_TABLE": _render_dependencies_table(deps),
        },
        "models/catalog.md": {
            "AUTO_MODEL_CATALOG": _render_model_catalog(models),
        },
        "samples/index.md": {
            "AUTO_SAMPLES_TABLE": _render_samples_table(samples),
        },
    }
    for c in manifest_comps:
        cid = c["id"]
        replacements[f"components/{cid}.md"] = {
            "AUTO_COMPONENT_SPEC": _render_component_spec(c, closures[cid], source_map[cid])
        }

    shutil.copytree(source_dir, destination, dirs_exist_ok=True)
    # 校验并替换全部 Markdown 文件
    source_root = source_dir.resolve()
    for md in sorted(source_dir.rglob("*.md")):
        rel = md.relative_to(source_dir).as_posix()
        text = md.read_text(encoding="utf-8")
        if "\u00b7" in text:
            raise DocumentationError(f"文档包含非法 U+00B7 字符：{rel}")
        for img in _extract_image_refs(text):
            resolved = (md.parent / img).resolve()
            if not resolved.is_relative_to(source_root) or not resolved.is_file():
                raise DocumentationError(f"缺少图片：{rel}: {img}")

        expected_markers = replacements.get(rel, {})
        for marker, value in expected_markers.items():
            tag = f"<!-- {marker} -->"
            if text.count(tag) != 1:
                raise DocumentationError(f"文档占位符缺失或重复：{rel}: {tag}")
            text = text.replace(tag, value)
        if "<!-- AUTO_" in text:
            raise DocumentationError(f"文档存在未识别或未替换占位符：{rel}")
        out = destination / rel
        out.write_text(text, encoding="utf-8")

    return {
        "components": manifest_comps,
        "closures": closures,
        "source_map": source_map,
        "model_count": len(models),
        "preset_count": len(presets),
        "sample_count": len(samples),
    }


def verify_documentation_integrity(
    doc_dir: Path,
    *,
    install_dir: Path | None = None,
    expected_components: set[str] | None = None,
) -> list[str]:
    errors = verify_site_files(doc_dir, DOC_ENTRY_FILE)
    try:
        m = json.loads((doc_dir / MANIFEST).read_text(encoding="utf-8"))
        if (
            m.get("schema_version") != 1
            or m.get("product") != "InferRT"
            or m.get("entry") != DOC_ENTRY_FILE
            or m.get("component_doc_url_pattern") != COMPONENT_DOC_URL_PATTERN
        ):
            errors.append("离线站点清单与路径契约不一致")
        comps = m.get("components", {})
        for cid, row in comps.items():
            expected_url = COMPONENT_DOC_URL_PATTERN.format(component_id=cid)
            if row.get("url") != expected_url:
                errors.append(f"{cid} 组件页 URL 无效：{row.get('url')}")
            else:
                page = doc_dir / expected_url
                if not page.is_file() or page.stat().st_size == 0:
                    errors.append(f"{cid} 组件页缺失或为空")
        if expected_components is not None and set(comps.keys()) != expected_components:
            errors.append("组件页面集合与清单不一致")
        if install_dir is not None:
            inc_root = install_dir / "include"
            if not inc_root.is_dir():
                errors.append(f"安装目录缺少 include 目录：{inc_root}")
            else:
                inventory = install_dir / "share/InferRT/components.json"
                # Older installations have no inventory. Keep their full-package checks.
                enabled = json.loads(inventory.read_text(encoding="utf-8")) if inventory.is_file() else dict.fromkeys(comps)
                if not isinstance(enabled, dict) or "core" not in enabled or enabled.keys() - comps.keys():
                    raise ValueError(f"安装组件清单无效：{inventory}")
                for cid, row in comps.items():
                    if cid == "python":
                        continue
                    comp_inc = inc_root / "inferrt" / cid
                    if cid not in enabled:
                        if comp_inc.exists() or any(comp_inc.parent.glob(f"{cid}.*")):
                            errors.append(f"未启用的组件残留公共头：{cid}")
                        continue
                    expected_headers = {
                        h["rel_path"]: h["sha256"]
                        for h in row.get("headers", [])
                        if h.get("kind") == "public_header"
                    }
                    subset = enabled[cid]
                    if subset is not None:
                        if not isinstance(subset, list) or not subset or not all(isinstance(h, str) for h in subset):
                            raise ValueError(f"组件头文件清单无效：{cid}")
                        selected = {f"inferrt/{cid}/{h}" for h in subset}
                        if selected - expected_headers.keys():
                            errors.append(f"{cid} 安装清单声明了文档中不存在的头文件")
                        expected_headers = {k: v for k, v in expected_headers.items()
                                            if k in selected or Path(k).parent == Path("inferrt")}
                    if not comp_inc.is_dir():
                        errors.append(f"安装目录缺少组件头文件目录：{comp_inc}")
                        continue
                    actual_headers: dict[str, Path] = {}
                    for h in (*comp_inc.rglob("*"), *comp_inc.parent.glob(f"{cid}.*")):
                        if not h.is_file() or h.suffix.lower() not in HEADER_SUFFIXES:
                            continue
                        if h.name in GENERATED_HEADER_NAMES or "detail" in h.relative_to(inc_root).parts:
                            continue
                        actual_headers[h.relative_to(inc_root).as_posix()] = h
                    if set(actual_headers) != set(expected_headers):
                        missing = sorted(set(expected_headers) - set(actual_headers))
                        extra = sorted(set(actual_headers) - set(expected_headers))
                        errors.append(f"{cid} 安装公共头集合与文档清单不一致：缺少 {missing}，多余 {extra}")
                    for rel_path in sorted(set(actual_headers) & set(expected_headers)):
                        actual_sha = sha256_bytes(actual_headers[rel_path].read_bytes())
                        if actual_sha != expected_headers[rel_path]:
                            errors.append(f"{cid} 公共头摘要漂移：{rel_path}")
    except (ValueError, OSError, KeyError, TypeError) as e:
        errors.append(str(e))
    return errors


def build_docs(
    root: Path,
    source_dir: Path,
    output_dir: Path,
    python_exe: str | Path | None = None,
    version: str | None = None,
) -> Path:
    if version is None:
        version = project_version(root)

    def build(work: Path, site: Path) -> None:
        stage = work / "source"
        staged = stage_manual(root, source_dir, stage)
        compile_html(stage, site, python_exe, work / "cache", version=version)

        components_manifest = {}
        for c in staged["components"]:
            cid = c["id"]
            components_manifest[cid] = {
                "title": c["title"],
                "layer": c["layer"],
                "cmake_target": c["cmake_target"],
                "enable_condition": c["enable_condition"],
                "closure": staged["closures"][cid]["closure"],
                "url": COMPONENT_DOC_URL_PATTERN.format(component_id=cid),
                "headers": [
                    {"kind": s["kind"], "rel_path": s["rel_path"], "sha256": s["sha256"]}
                    for s in staged["source_map"][cid]
                ],
            }
        manifest = {
            "schema_version": 1,
            "product": "InferRT",
            "version": version,
            "entry": DOC_ENTRY_FILE,
            "search_page": "search.html",
            "component_doc_url_pattern": COMPONENT_DOC_URL_PATTERN,
            "model_count": staged["model_count"],
            "preset_count": staged["preset_count"],
            "sample_count": staged["sample_count"],
            "components": components_manifest,
        }
        (site / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        errors = verify_documentation_integrity(site, expected_components=set(components_manifest))
        if errors:
            raise DocumentationError("\n".join(errors))

    return publish_html(output_dir, build)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=None)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check-sync", action="store_true")
    modes.add_argument("--output", type=Path)
    modes.add_argument("--check-only", type=Path)
    parser.add_argument("--install-dir", type=Path, default=None)
    parser.add_argument("--python", default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    source_dir = args.source.resolve() if args.source else root / "docs/manual"
    try:
        if args.check_sync:
            with tempfile.TemporaryDirectory() as temp:
                stage_manual(root, source_dir, Path(temp) / "staged")
        elif args.check_only:
            problems = verify_documentation_integrity(args.check_only, install_dir=args.install_dir)
            if problems:
                raise DocumentationError("\n".join(problems))
        else:
            build_docs(root, source_dir, args.output, python_exe=args.python)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
