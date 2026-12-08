# Configuration file for the Sphinx documentation builder.
# InferRT 离线 SDK 说明文档配置

project = "InferRT"
copyright = "InferRT"
author = "InferRT Team"

extensions = [
    "myst_parser",
]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
]
myst_heading_anchors = 3

source_suffix = {
    ".md": "markdown",
}

language = "zh_CN"
html_search_language = "zh"

html_theme = "furo"
html_title = "InferRT 说明文档"
html_copy_source = False
html_show_sourcelink = False
html_show_search_summary = False

html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#009688",
        "color-brand-content": "#009688",
        "color-brand-visited": "#009688",
        "color-admonition-title--note": "#00796B",
        "color-admonition-title-background--note": "#E6F4F1",
        "color-admonition-title--tip": "#00796B",
        "color-admonition-title-background--tip": "#E6F4F1",
    },
    "dark_css_variables": {
        "color-brand-primary": "#26A69A",
        "color-brand-content": "#26A69A",
        "color-brand-visited": "#26A69A",
        "color-admonition-title--note": "#4DB6AC",
        "color-admonition-title-background--note": "rgba(38, 166, 154, 0.14)",
        "color-admonition-title--tip": "#4DB6AC",
        "color-admonition-title-background--tip": "rgba(38, 166, 154, 0.14)",
    },
}

html_static_path = ["_static"]
html_js_files = ["chinese_search.js"]
html_css_files = ["custom.css"]
