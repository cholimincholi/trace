#!/usr/bin/env python3
import json, os, re
from flask import Flask, render_template, request, jsonify, send_file

app = Flask(__name__)

AUDIO_DIR       = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/audios/train"
QUEUE_FILE      = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/queue.json"
CACHE_FILE      = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/segments_cache.json"
ANNOTATION_FILE = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/annotations.json"

_flat = None


def build_flat():
    global _flat
    with open(QUEUE_FILE) as f:
        queue = json.load(f)
    with open(CACHE_FILE) as f:
        cache = json.load(f)
    _flat = []
    for item in queue:
        aid  = item["audiocap_id"]
        segs = cache.get(str(aid), [{"start": 0.0, "end": item["audio_len"]}])
        for i, seg in enumerate(segs):
            _flat.append({
                "key":         f"{aid}__{i}",
                "audiocap_id": aid,
                "caption":     item["caption"],
                "audio_len":   item["audio_len"],
                "seg_idx":     i,
                "start":       seg["start"],
                "end":         seg["end"],
            })


def get_flat():
    if _flat is None:
        build_flat()
    return _flat


def load_annotations():
    if os.path.exists(ANNOTATION_FILE):
        with open(ANNOTATION_FILE) as f:
            return json.load(f)
    return {}


def save_annotations(ann):
    with open(ANNOTATION_FILE, "w") as f:
        json.dump(ann, f, indent=2, ensure_ascii=False)


def is_done(item, ann):
    # new key format: "aid__segidx", legacy: str(aid)
    return item["key"] in ann or str(item["audiocap_id"]) in ann


@app.route("/")
def index():
    flat = get_flat()
    ann  = load_annotations()
    total = len(flat)
    done  = sum(1 for it in flat if is_done(it, ann))

    current = None
    for it in flat:
        if not is_done(it, ann):
            current = it
            break

    return render_template("index.html", current=current, done=done, total=total)


@app.route("/audio/<int:audiocap_id>")
def serve_audio(audiocap_id):
    path = os.path.join(AUDIO_DIR, f"{audiocap_id}.wav")
    if not os.path.exists(path):
        return jsonify({"error": "not found"}), 404
    file_size = os.path.getsize(path)
    range_header = request.headers.get("Range")
    if range_header:
        byte_start, byte_end = 0, file_size - 1
        m = re.search(r"bytes=(\d+)-(\d*)", range_header)
        if m:
            byte_start = int(m.group(1))
            if m.group(2):
                byte_end = int(m.group(2))
        length = byte_end - byte_start + 1
        with open(path, "rb") as f:
            f.seek(byte_start)
            data = f.read(length)
        rv = app.response_class(data, 206, mimetype="audio/wav")
        rv.headers["Content-Range"]  = f"bytes {byte_start}-{byte_end}/{file_size}"
        rv.headers["Accept-Ranges"]  = "bytes"
        rv.headers["Content-Length"] = length
        return rv
    return send_file(path, mimetype="audio/wav", conditional=True)


@app.route("/annotate", methods=["POST"])
def annotate():
    data = request.json
    ann  = load_annotations()
    ann[data["key"]] = {
        "audiocap_id": data["audiocap_id"],
        "caption":     data["caption"],
        "start":       data["start"],
        "end":         data["end"],
        "accepted":    data["accepted"],
    }
    save_annotations(ann)
    return jsonify({"ok": True})


@app.route("/status")
def status():
    flat = get_flat()
    ann  = load_annotations()
    done     = sum(1 for it in flat if is_done(it, ann))
    accepted = sum(1 for v in ann.values() if isinstance(v, dict) and v.get("accepted") is True)
    return jsonify({"total": len(flat), "done": done, "remaining": len(flat) - done, "accepted": accepted})


if __name__ == "__main__":
    build_flat()
    app.run(host="0.0.0.0", port=7860, debug=False)
