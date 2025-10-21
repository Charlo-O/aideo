import os
import io
import csv
import json
import base64
from typing import List, Tuple

import gradio as gr
from PIL import Image

try:
    # 新版 SDK（>=1.0）
    from openai import OpenAI
except Exception:  # 兼容性兜底（避免导入期报错）
    OpenAI = None


def image_to_base64(img: Image.Image) -> str:
    """PIL Image -> base64 data URL content without header."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_instruction(style: str) -> str:
    if style == "英文标签（Stable Diffusion风格）":
        return (
            "你是资深提示工程师。请基于给定图片，严格输出一行英文逗号分隔的关键标签，"
            "用于Stable Diffusion/SDXL等文生图模型。内容包含主体、环境、构图、光照、材质、"
            "风格与细节（如: 1girl, portrait, close-up, soft lighting, bokeh, detailed skin, illustration, anime style）。"
            "不要解释，不要编号，不要换行，只输出标签串。"
        )
    # 默认中文描述
    return (
        "请详细描述这张图片，用流畅中文概述主体、场景、风格、光照、构图与细节。"
        "目标是得到可直接用作AI绘画提示词的描述。"
    )


def load_images(files: List) -> List[Tuple[str, Image.Image]]:
    """从 gr.Files 返回值中读入图片，返回 [(filename, PIL Image)]。"""
    results = []
    if not files:
        return results
    for f in files:
        # gr.Files 可能返回 dict 带有 'path'，或直接是路径字符串
        path = None
        if isinstance(f, dict):
            path = f.get("path") or f.get("name")
        elif isinstance(f, str):
            path = f
        elif hasattr(f, "name"):
            path = getattr(f, "name")
        if not path:
            continue
        try:
            img = Image.open(path).convert("RGB")
            filename = os.path.basename(path)
            results.append((filename, img))
        except Exception:
            # 跳过无法读取的文件
            continue
    return results


def batch_reverse_prompt(
    api_key: str,
    api_base: str,
    model: str,
    style: str,
    system_prompt: str,
    files: List,
    temperature: float = 0.2,
    max_tokens: int = 300,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
):
    # 基本校验
    if not api_key or not api_base:
        return [], "错误：请输入 API 密钥和基础 URL。"
    if not files:
        return [], "错误：请上传至少一张图片。"
    if OpenAI is None:
        return [], "错误：未找到可用的 OpenAI SDK，请先安装 openai>=1.0。"

    # 初始化客户端
    try:
        client = OpenAI(api_key=api_key, base_url=api_base)
    except Exception as e:
        return [], f"错误：无法初始化 OpenAI 客户端：{e}"

    pairs = load_images(files)
    if not pairs:
        return [], "错误：未能读取到有效图片文件。"

    instruction = build_instruction(style)
    rows = []  # [[filename, prompt], ...]
    all_prompts = []

    n = len(pairs)
    for idx, (name, img) in enumerate(pairs, start=1):
        progress((idx - 1) / n, desc=f"处理 {name} ({idx}/{n})…")
        b64 = image_to_base64(img)
        try:
            messages = []
            if system_prompt and system_prompt.strip():
                messages.append({"role": "system", "content": system_prompt.strip()})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            )

            resp = client.chat.completions.create(
                model=model or "gpt-4o-mini",
                messages=messages,
                temperature=float(temperature or 0.2),
                max_tokens=int(max_tokens or 300),
            )
            prompt = resp.choices[0].message.content.strip()
        except Exception as e:
            prompt = f"[错误] {e}"

        rows.append([name, prompt])
        all_prompts.append(f"# {name}\n{prompt}")

    progress(1.0, desc="完成")
    return rows, "\n\n".join(all_prompts)


PROMPT_STORE_FILE = os.path.join(os.getcwd(), "prompt_store.json")


def _load_store() -> dict:
    try:
        with open(PROMPT_STORE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_store(store: dict) -> Tuple[bool, str]:
    try:
        with open(PROMPT_STORE_FILE, "w", encoding="utf-8") as f:
            json.dump(store, f, ensure_ascii=False, indent=2)
        return True, "已保存"
    except Exception as e:
        return False, f"保存失败：{e}"


def list_templates_update():
    names = sorted(_load_store().keys())
    return gr.update(choices=names)


def save_template(name: str, text: str):
    if not name:
        return gr.update(), "错误：请输入模板名称"
    store = _load_store()
    store[name] = text or ""
    ok, msg = _save_store(store)
    names = sorted(store.keys())
    note = f"已保存模板：{name}" if ok else msg
    return gr.update(choices=names, value=name), note


def delete_template(name: str):
    store = _load_store()
    if name in store:
        del store[name]
        ok, msg = _save_store(store)
        names = sorted(store.keys())
        note = f"已删除模板：{name}" if ok else msg
        return gr.update(choices=names, value=None), note, "", ""
    names = sorted(store.keys())
    return gr.update(choices=names), "未找到该模板", None, None


def load_template(name: str):
    store = _load_store()
    text = store.get(name, "")
    return name or "", text


with gr.Blocks(title="图片反推提示词 | OpenAI 兼容") as demo:
    gr.Markdown(
        """
        # 图片反推提示词
        - 支持批量上传图片，调用 OpenAI 兼容接口（如 gpt-4o / gpt-4o-mini）生成提示词。
        - 在左侧输入 API Key 与 Base URL，选择模型与输出风格，右侧上传图片后点击“生成提示”。
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            api_key = gr.Textbox(label="API 密钥", type="password", placeholder="sk-... 或其它兼容密钥")
            api_base = gr.Textbox(label="基础 URL", placeholder="如 https://api.openai.com/v1 或其它兼容地址")
            model = gr.Textbox(label="模型名称", value="gpt-4o-mini")
            style = gr.Radio(
                ["中文描述", "英文标签（Stable Diffusion风格）"],
                value="中文描述",
                label="输出风格",
            )
            with gr.Accordion("AI 提示词管理（系统提示词）", open=False):
                system_prompt = gr.Textbox(
                    label="系统提示词（System Prompt）",
                    lines=6,
                    placeholder="可在此设置系统级指令，例如：你是资深视觉提示工程师…",
                    show_copy_button=True,
                )
                with gr.Row():
                    tpl_select = gr.Dropdown(label="选择模板", choices=[], allow_custom_value=False)
                    tpl_name = gr.Textbox(label="模板名称")
                with gr.Row():
                    save_btn = gr.Button("保存/更新")
                    load_btn = gr.Button("载入到编辑区")
                    del_btn = gr.Button("删除模板")
                    refresh_btn = gr.Button("刷新列表")
                status_md = gr.Markdown(visible=True)
            temperature = gr.Slider(0.0, 1.2, value=0.2, step=0.1, label="Temperature")
            max_tokens = gr.Slider(32, 1024, value=300, step=1, label="Max Tokens")
            run_btn = gr.Button("生成提示", variant="primary")
            clear_btn = gr.Button("清空")

        with gr.Column(scale=2):
            files = gr.Files(label="批量上传图片", file_types=["image"], file_count="multiple")
            with gr.Tabs():
                with gr.TabItem("表格"):
                    table = gr.Dataframe(headers=["文件名", "提示词"], interactive=False, label="结果")
                with gr.TabItem("汇总"):
                    summary = gr.Textbox(label="合并输出", lines=14, show_copy_button=True)

    run_btn.click(
        fn=batch_reverse_prompt,
        inputs=[api_key, api_base, model, style, system_prompt, files, temperature, max_tokens],
        outputs=[table, summary],
        show_progress=True,
        queue=True,
    )
    clear_btn.click(lambda: ([], ""), inputs=None, outputs=[table, summary])

    # 模板管理交互
    demo.load(fn=list_templates_update, inputs=None, outputs=[tpl_select])
    refresh_btn.click(fn=list_templates_update, inputs=None, outputs=[tpl_select])
    save_btn.click(fn=save_template, inputs=[tpl_name, system_prompt], outputs=[tpl_select, status_md])
    del_btn.click(fn=delete_template, inputs=[tpl_select], outputs=[tpl_select, status_md, tpl_name, system_prompt])
    load_btn.click(fn=load_template, inputs=[tpl_select], outputs=[tpl_name, system_prompt])


if __name__ == "__main__":
    demo.queue().launch()
