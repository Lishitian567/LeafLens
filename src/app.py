"""Local leaf identification and field guide. --classic keeps the original Gradio UI."""
import argparse
import os
import socket
import sys

import gradio as gr

from src.gradcam import activation_map, blend_overlay, cam_forward, render_maps
from src.inference import (CHINESE_LABELS, CLASS_NAMES_10, CLASS_NAMES_38, build_classifier,
                           predict_topk, rank_logits)
from src.photo_guard import screen_photo

# Make any console print render correctly regardless of the Windows codepage.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)   # project root (or deploy root)


def _ckpt(run):
    """Prefer slimmed deploy weights (weights/<run>.pth), else the training
    checkpoint (results/<run>/best.pth)."""
    slim = os.path.join(_ROOT, "weights", run + ".pth")
    if os.path.exists(slim):
        return slim
    return os.path.join(_ROOT, "results", run, "best.pth")


# (display name -> model spec). Backbone/attention/checkpoint match the report.
MODELS = {
    "ResNet50 + SE + PlantDoc 微调（原版）": dict(
        backbone="resnet50", attention="se", reduction=16, num_classes=38,
        checkpoint=_ckpt("finetune_plantdoc")),
    "ResNet50 + SE（实验室图最优 F1）": dict(
        backbone="resnet50", attention="se", reduction=16, num_classes=38,
        checkpoint=_ckpt("resnet50_se")),
    "ResNet50 + CBAM": dict(
        backbone="resnet50", attention="cbam", reduction=16, num_classes=38,
        checkpoint=_ckpt("resnet50_cbam")),
    "ResNet50（迁移基线）": dict(
        backbone="resnet50", attention="none", reduction=16, num_classes=38,
        checkpoint=_ckpt("baseline_resnet50")),
    "EfficientNet-B3（迁移基线）": dict(
        backbone="efficientnet_b3", attention="none", reduction=16, num_classes=38,
        checkpoint=_ckpt("efficientnet_b3")),
    "EfficientNet-B3 + CBAM": dict(
        backbone="efficientnet_b3", attention="cbam", reduction=16, num_classes=38,
        checkpoint=_ckpt("efficientnet_b3_cbam")),
    "Hybrid CNN+Transformer（最优准确率）": dict(
        backbone="hybrid", attention="none", reduction=16, num_classes=38,
        checkpoint=_ckpt("hybrid")),
    "番茄细粒度子集 + CBAM（10 类）": dict(
        backbone="resnet50", attention="cbam", reduction=16, num_classes=10,
        checkpoint=_ckpt("tomato_resnet50_cbam")),
}

if os.path.isfile(_ckpt("field_v2")):
    MODELS = {
        "ResNet50 + SE（真实照片增强版，推荐）": dict(
            backbone="resnet50", attention="se", reduction=16, num_classes=38,
            checkpoint=_ckpt("field_v2")),
        **MODELS,
    }

AUTO = "自动识别"
MIN_GLOBAL_SCORE = 0.15
MIN_CROP_SCORE = 0.01  # Specified crop retains scores from all 38 classes.
CAUTION_SCORE = 0.60
NEAR_TIE = 0.10
CROPS = {
    "番茄": "Tomato", "马铃薯": "Potato", "苹果": "Apple", "玉米": "Corn_(maize)",
    "葡萄": "Grape", "甜椒": "Pepper,_bell", "桃": "Peach",
    "樱桃": "Cherry_(including_sour)", "草莓": "Strawberry",
    "蓝莓": "Blueberry", "柑橘": "Orange", "覆盆子": "Raspberry",
    "大豆": "Soybean", "南瓜": "Squash",
}
CROP_CLASSES = {
    zh: {name for name in CLASS_NAMES_38 if name.split("___")[0] == key}
    for zh, key in CROPS.items()
}

_cache = {}
_MAX_CACHED = int(os.environ.get("LEAF_MAX_CACHED", "1"))  # 2C2G server: keep 1


def get_model(name):
    if name not in _cache:
        spec = MODELS[name]
        class_names = (CLASS_NAMES_10 if spec["num_classes"] == 10
                       else CLASS_NAMES_38)
        model, device = build_classifier(
            spec["backbone"], len(class_names), attention=spec["attention"],
            reduction=spec["reduction"], checkpoint=spec["checkpoint"])
        # Evict the oldest cached model(s) beyond the cap so RAM stays flat.
        while len(_cache) >= _MAX_CACHED:
            del _cache[next(iter(_cache))]
        _cache[name] = (model, device, class_names)
    return _cache[name]


def diagnose(image, model_name, crop=AUTO):
    """Classification-only path for the evaluation scripts."""
    return _assess(image, model_name, crop, explain=False)[:2]


def _assess(image, model_name, crop, explain):
    if not model_name or not crop:
        return None, "请选择模型和作物。不确定作物时，请选择自动识别。", None
    tomato_only = MODELS[model_name]["num_classes"] == 10
    if tomato_only and crop not in (AUTO, "番茄"):
        return None, "当前模型仅适用于番茄。请切换到真实照片增强版，或将作物改为番茄。", None
    allowed = None
    if crop != AUTO:
        allowed = CROP_CLASSES.get(crop)
        if not allowed:
            return None, "暂不支持该作物，请重新选择。", None
        if len(allowed) == 1:
            only = CHINESE_LABELS[next(iter(allowed))]
            return None, (f"目前{crop}只有「{only}」一个类别，无法区分健康和患病，"
                          "也无法比较不同病害。"), None
    if image is None:
        return None, "请上传一张叶片照片。", None
    issue = screen_photo(image)
    if issue:
        return None, issue, None
    model, device, class_names = get_model(model_name)
    # Rank every class before filtering. Keep the original softmax scale.
    count = len(class_names) if allowed else 5
    if explain:
        logits, features, box = cam_forward(model, image, device)
        top = rank_logits(logits, class_names, count)
    else:
        top = predict_topk(model, image, class_names, device=device, topk=count)
    if top[0][2] < MIN_GLOBAL_SCORE:
        return None, ("**暂不识别** · 所有候选的得分都很低。请拍清叶片轮廓和病斑，"
                      "并确认作物在模型支持范围内。"), None
    if allowed:
        top = [item for item in top if item[0] in allowed][:5]
    top1_zh, top1_p = top[0][1], top[0][2]
    if allowed and top1_p < MIN_CROP_SCORE:
        return None, ("**暂不识别** · 照片与指定作物的匹配得分过低。"
                      "请核对作物种类，或切换到自动识别。"), None
    labels = {zh: p for _, zh, p in top}
    if top1_p < CAUTION_SCORE:
        reason = ("前两个候选得分接近" if top1_p - top[1][2] < NEAR_TIE
                  else "第一候选得分偏低")
        summary = (f"**⚠ 置信度低** · {reason}，请勿据此判断病害。"
                   "建议换一张对焦清楚、光照均匀的叶片近照再试。")
    else:
        summary = f"第一候选是「{top1_zh}」，得分 {top1_p * 100:.1f}%。请先核对作物种类。"
    if tomato_only:
        summary = "**番茄专用模型** · 仅比较番茄的 10 个类别。\n\n" + summary
    elif allowed:
        summary = (f"**已指定{crop}** · 只显示{crop}的候选，保留原始得分。\n\n" + summary)
    maps = None
    if explain:
        target = class_names.index(top[0][0])
        response = activation_map(logits, features, target)
        if response is None:
            summary += "\n\n该候选没有明显的正向热点，本次不显示热力图。"
        else:
            maps = render_maps(image, response, box)
    return labels, summary, maps


def diagnose_web(image, model_name, crop=AUTO, opacity=55):
    labels, summary, maps = _assess(image, model_name, crop, explain=True)
    if maps is None:
        return labels, summary, None, None, None, None, "", gr.update(visible=False)
    original, heat, state = maps
    title = f"### Grad-CAM 关注区域 · {next(iter(labels))}"
    return (labels, summary, original, heat, blend_overlay(state, opacity), state,
            title, gr.update(visible=True))


def build_demo():
    with gr.Blocks(title="农作物叶片病害识别") as demo:
        gr.Markdown(
            "# 🌿 农作物叶片病害识别\n"
            "请把一片叶子放在画面中央，拍清轮廓和病斑。上传照片后可查看最多 5 个候选。"
        )
        with gr.Row():
            with gr.Column():
                crop = gr.Dropdown(
                    choices=[AUTO, *CROPS], value=AUTO, label="作物种类",
                    info="知道是哪种作物时，可直接指定。拿不准就保留自动识别。",
                    filterable=False)
                image = gr.Image(type="pil", label="上传叶片照片", height=320)
                model_name = gr.Dropdown(
                    choices=list(MODELS.keys()), value=list(MODELS.keys())[0],
                    label="选择模型")
                btn = gr.Button("开始诊断", variant="primary")
            with gr.Column():
                out_summary = gr.Markdown()
                out_labels = gr.Label(label="候选结果（模型得分）", num_top_classes=5)
        with gr.Group(visible=False) as cam_panel:
            cam_title = gr.Markdown()
            with gr.Row():
                original = gr.Image(label="原图", interactive=False, format="png", height=300)
                heat = gr.Image(label="热力图", interactive=False, format="png", height=300)
                overlay = gr.Image(label="叠加图", interactive=False, format="png", height=300)
            opacity = gr.Slider(0, 100, value=55, step=1, label="热力图不透明度（%）")
            gr.Markdown(
                "🔵 蓝色较弱　🟢 绿色居中　🔴 红色较强　·　深灰色边缘未参与识别。\n\n"
                "颜色表示这张照片中各区域对第一候选的相对支持程度。"
                "红色不代表病斑边界或病情严重程度，低置信度时请谨慎解读。"
            )
        cam_state = gr.State()
        gr.on(triggers=[btn.click, image.change, crop.change, model_name.change],
              fn=diagnose_web, inputs=[image, model_name, crop, opacity],
              outputs=[out_labels, out_summary, original, heat, overlay, cam_state,
                       cam_title, cam_panel], trigger_mode="always_last",
              concurrency_id="leaf", concurrency_limit=1)
        opacity.release(blend_overlay, inputs=[cam_state, opacity], outputs=overlay,
                        trigger_mode="always_last", concurrency_id="leaf", concurrency_limit=1)
        gr.Markdown(
            "> 系统会检查图片质量和叶片相似度。出现“暂不识别”时不显示候选。"
            "相似的未知叶片仍可能通过检查，即使得分很高也请核对作物和病斑。"
        )
    return demo


def get_lan_ip():
    """Best-effort LAN IP (no packets actually sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # only picks the route, sends nothing
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="叶片病害识别网页服务")
    parser.add_argument("--share", action="store_true",
                        help="尝试生成公网共享链接（需能访问国外网络）")
    parser.add_argument("--no-browser", action="store_true",
                        help="启动后不自动打开浏览器")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--classic", action="store_true", help="使用原 Gradio 网页")
    parser.add_argument("--lan", action="store_true", help="允许局域网访问新版网页")
    args = parser.parse_args()

    default = list(MODELS.keys())[0]
    get_model(default)  # preload the default model so the first request is fast
    if not args.classic and not args.share:
        from src.site_api import serve
        if args.lan:
            print(f"局域网地址 http://{get_lan_ip()}:{args.port}")
        serve(MODELS, CROPS, diagnose_web, args.port, args.lan, not args.no_browser)
        raise SystemExit(0)
    lan_ip = get_lan_ip()

    print("=" * 58)
    print("🌿 叶片病害识别已启动")
    print(f"  本机打开:  http://127.0.0.1:{args.port}")
    print(f"  组员打开:  http://{lan_ip}:{args.port}  （需与你连同一网络）")
    if args.share:
        print("  正在尝试生成公网共享链接（依赖国外网络，可能失败）...")
    print("=" * 58)

    demo = build_demo()
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share,
                inbrowser=not args.no_browser)
