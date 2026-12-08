"""检查离线 HTML、锚点以及 HTML 和 CSS 引用的本地资源。"""
from __future__ import annotations

from html.parser import HTMLParser
from itertools import chain
from pathlib import Path
import re
import urllib.parse


def extract_css_references(css: str) -> list[tuple[str, str]]:
    """按 CSS 语法扫描 @import 与 url(...) 引用，跳过注释与字符串字面量。"""
    refs: list[tuple[str, str]] = []
    i = 0
    n = len(css)

    while i < n:
        ch = css[i]
        if ch == "/" and i + 1 < n and css[i + 1] == "*":
            end = css.find("*/", i + 2)
            if end == -1:
                break
            i = end + 2
            continue

        if ch in " \t\r\n\f":
            i += 1
            continue

        if ch == "@" and css[i : i + 7].lower() == "@import":
            if i + 7 < n and (css[i + 7].isalnum() or css[i + 7] in "_-"):
                i += 7
                continue
            i += 7
            while i < n:
                if css[i] in " \t\r\n\f":
                    i += 1
                elif css[i] == "/" and i + 1 < n and css[i + 1] == "*":
                    end = css.find("*/", i + 2)
                    if end == -1:
                        break
                    i = end + 2
                else:
                    break
            if i >= n:
                break

            if css[i] in ('"', "'"):
                quote = css[i]
                start = i + 1
                i += 1
                while i < n and css[i] != quote:
                    if css[i] == "\\" and i + 1 < n:
                        i += 2
                    else:
                        i += 1
                target = css[start:i]
                if i < n:
                    i += 1
                refs.append(("import", target))
            elif css[i : i + 4].lower() == "url(":
                i += 4
                while i < n:
                    if css[i] in " \t\r\n\f":
                        i += 1
                    elif css[i] == "/" and i + 1 < n and css[i + 1] == "*":
                        end = css.find("*/", i + 2)
                        if end == -1:
                            break
                        i = end + 2
                    else:
                        break
                if i < n and css[i] in ('"', "'"):
                    quote = css[i]
                    start = i + 1
                    i += 1
                    while i < n and css[i] != quote:
                        if css[i] == "\\" and i + 1 < n:
                            i += 2
                        else:
                            i += 1
                    target = css[start:i]
                    if i < n:
                        i += 1
                else:
                    start = i
                    while i < n and css[i] not in (")", " ", "\t", "\r", "\n", "\f"):
                        i += 1
                    target = css[start:i]
                while i < n and css[i] != ")":
                    i += 1
                if i < n:
                    i += 1
                refs.append(("import", target))
            continue

        if css[i : i + 4].lower() == "url(" and (i == 0 or not (css[i - 1].isalnum() or css[i - 1] in "_-")):
            i += 4
            while i < n:
                if css[i] in " \t\r\n\f":
                    i += 1
                elif css[i] == "/" and i + 1 < n and css[i + 1] == "*":
                    end = css.find("*/", i + 2)
                    if end == -1:
                        break
                    i = end + 2
                else:
                    break
            if i < n and css[i] in ('"', "'"):
                quote = css[i]
                start = i + 1
                i += 1
                while i < n and css[i] != quote:
                    if css[i] == "\\" and i + 1 < n:
                        i += 2
                    else:
                        i += 1
                target = css[start:i]
                if i < n:
                    i += 1
            else:
                start = i
                while i < n and css[i] not in (")", " ", "\t", "\r", "\n", "\f"):
                    i += 1
                target = css[start:i]
            while i < n and css[i] != ")":
                i += 1
            if i < n:
                i += 1
            refs.append(("url", target))
            continue

        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n and css[i] != quote:
                if css[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            if i < n:
                i += 1
            continue

        i += 1

    return refs


def parse_srcset_urls(srcset_value: str) -> list[str]:
    """从 srcset 属性中解析图片候选 URL，正确处理包含逗号的 data: URL。"""
    urls: list[str] = []
    pattern = re.compile(
        r'\s*(data:[^,\s]*,[^\s,]*|[^\s,]+)(?:\s+[0-9.]+[wx])?\s*(?:,|$)',
        re.IGNORECASE,
    )
    for match in pattern.finditer(srcset_value):
        url = match.group(1).strip()
        if url:
            urls.append(url)
    return urls


class _DocumentationHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.links: list[str] = []
        self.assets: list[str] = []
        self.srcsets: list[str] = []
        self.inline_styles: list[str] = []
        self.style_blocks: list[str] = []
        self.body_chunks: list[str] = []
        self._current_tag: str | None = None
        self._style_buffer: list[str] = []
        self._skip_text_depth: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_dict = {k.lower(): (v or "") for k, v in attrs}
        tag_lower = tag.lower()
        self._current_tag = tag_lower
        if tag_lower in {"script", "style"}:
            self._skip_text_depth += 1

        element_id = attr_dict.get("id")
        if element_id:
            self.ids.add(element_id)

        style = attr_dict.get("style")
        if style:
            self.inline_styles.append(style)

        if tag_lower == "a":
            name = attr_dict.get("name")
            if name:
                self.ids.add(name)
            href = attr_dict.get("href")
            if href:
                self.links.append(href)
        elif tag_lower in {"img", "script", "video", "audio", "source", "iframe"}:
            src = attr_dict.get("src")
            if src:
                self.assets.append(src)
            srcset = attr_dict.get("srcset")
            if srcset:
                self.srcsets.append(srcset)
        elif tag_lower == "link":
            href = attr_dict.get("href")
            if href:
                self.assets.append(href)
        elif tag_lower == "style":
            self._style_buffer = []

    def handle_data(self, data: str) -> None:
        if self._current_tag == "style":
            self._style_buffer.append(data)
        if self._skip_text_depth == 0:
            self.body_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower == "style":
            if self._style_buffer:
                self.style_blocks.append("".join(self._style_buffer))
                self._style_buffer = []
        if tag_lower in {"script", "style"} and self._skip_text_depth > 0:
            self._skip_text_depth -= 1
        self._current_tag = None


def verify_site_files(doc_dir: Path, entry: str, owned_files: set[str] | None = None) -> list[str]:
    """校验指定目录中的离线手册完整性、无缺失资源、无未展开占位符且无远程依赖。"""
    problems: list[str] = []
    if not doc_dir.is_dir():
        return [f"documentation directory not found: {doc_dir}"]

    required_entries = [entry, "search.html", "searchindex.js", "doc_manifest.json"]
    for req in required_entries:
        path = doc_dir / req
        if not path.is_file():
            problems.append(f"missing documentation entry: {req}")
        elif path.stat().st_size == 0:
            problems.append(f"empty documentation entry: {req}")

    files = list(doc_dir.rglob("*")) if owned_files is None else [doc_dir / name for name in owned_files]
    for file in files:
        if not file.exists():
            continue
        if {"_sources", ".doctrees", ".buildinfo"}.intersection(file.relative_to(doc_dir).parts) or file.suffix == ".md":
            problems.append(f"离线站点含源码或构建缓存：{file.relative_to(doc_dir)}")

    root = doc_dir.resolve()
    html_pages: dict[Path, _DocumentationHTMLParser] = {}
    assets: list[tuple[Path, str]] = []
    for file in files:
        if file.suffix.lower() not in {".html", ".css"} or not file.is_file():
            continue
        try:
            text = file.read_text(encoding="utf-8")
            if file.suffix.lower() == ".css":
                assets.extend((file, ref) for _, ref in extract_css_references(text))
                continue
            if "<!-- AUTO_" in text:
                problems.append(f"{file.relative_to(doc_dir).as_posix()} 存在未展开占位符")
            parser = _DocumentationHTMLParser()
            parser.feed(text)
            parser.close()
            visible_text = "".join(parser.body_chunks)
            if "\u00b7" in visible_text:
                problems.append(f"{file.relative_to(doc_dir).as_posix()} 包含非法 U+00B7 字符")
            html_pages[file.resolve()] = parser
            assets.extend((file, ref) for ref in parser.assets)
            assets.extend((file, ref) for srcset in parser.srcsets for ref in parse_srcset_urls(srcset))
            for css in parser.inline_styles + parser.style_blocks:
                assets.extend((file, ref) for _, ref in extract_css_references(css))
        except (OSError, UnicodeError, ValueError) as error:
            problems.append(f"{file}: {error}")

    links = ((f, ref, True) for f, parser in html_pages.items() for ref in parser.links)
    for file, value, link in chain(((f, ref, False) for f, ref in assets), links):
        value = value.strip()
        if not value:
            continue
        parsed = urllib.parse.urlsplit(value)
        if parsed.scheme == "data" and not link:
            continue
        if parsed.scheme or parsed.netloc:
            if not (link and parsed.scheme in {"http", "https", "mailto", "ftp"}):
                problems.append(f"{file.name} 引用了非离线资源：{value}")
            continue
        path = urllib.parse.unquote(parsed.path)
        target = (file.parent / path if path else file).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            problems.append(f"{file.name} 的本地目标缺失或越界：{value}")
        elif (
            link
            and parsed.fragment
            and target in html_pages
            and urllib.parse.unquote(parsed.fragment) not in html_pages[target].ids
        ):
            problems.append(f"{file.name} 的锚点不存在：{value}")
    return problems
